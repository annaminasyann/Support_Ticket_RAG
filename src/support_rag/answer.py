"""Answer generation: an offline extractive answerer and an LLM client.

The LLM client talks to any OpenAI-compatible ``/chat/completions`` endpoint
(OpenAI, Azure OpenAI, a local vLLM or Ollama server, and so on). It is only
used when ``LLM_BASE_URL`` and ``LLM_MODEL`` are set. Without them the
extractive answerer is used, so the project runs with no API key.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from support_rag.kb import Chunk
from support_rag.retrieval import Hit, TermWeights
from support_rag.text import detect_language, normalize, split_sentences

CITATION = re.compile(r"\[(KB-\d{3})\]")

NOT_FOUND = {
    "en": "I could not find this in the help center. Please contact support.",
    "ru": "Я не нашёл ответа в справочном центре. Пожалуйста, напишите в поддержку.",
    "hy": "Օգնության կենտրոնում պատասխան չգտա։ Խնդրում ենք կապվել աջակցման թիմի հետ։",
}

SYSTEM_PROMPT = (
    "You answer customer questions for the Acme Sites help center. Use only the "
    "context articles. After each sentence, cite the article id in square brackets, "
    "for example [KB-010]. If the context does not answer the question, reply exactly "
    "with NOT_FOUND. Answer in the language of the question, in at most three sentences."
)


@dataclass
class Answer:
    """Answer text, the cited article ids and how it was produced."""

    text: str
    citations: list[str]
    abstained: bool
    backend: str
    contexts: list[Chunk] = field(default_factory=list)


class ExtractiveAnswerer:
    """Pick the sentences from the retrieved chunks that best match the question.

    Each sentence gets the IDF-weighted share of question terms it contains,
    plus a smaller character n-gram cosine (which helps with word forms the
    stemmer misses) and a small bonus for higher ranked chunks. The answer is
    the best sentence, the sentence that follows it, and one more sentence
    from the same article when it scores close to the best one.
    """

    name = "extractive"

    def __init__(self, corpus: list[str], terms: TermWeights, max_sentences: int = 3) -> None:
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            preprocessor=normalize,
        ).fit(corpus)
        self.terms = terms
        self.max_sentences = max_sentences

    def answer(self, question: str, hits: list[Hit], n_chunks: int = 3) -> Answer:
        """Build an answer from the top ``n_chunks`` hits."""
        cands: list[tuple[int, int, str, Chunk]] = []
        seen: set[str] = set()
        for rank, hit in enumerate(hits[:n_chunks]):
            for pos, sent in enumerate(split_sentences(hit.chunk.text)):
                if sent not in seen:  # overlapping chunks repeat sentences
                    seen.add(sent)
                    cands.append((rank, pos, sent, hit.chunk))
        if not cands:
            return Answer(NOT_FOUND[detect_language(question)], [], True, self.name)
        q = self.vectorizer.transform([question])
        cosine = (self.vectorizer.transform([c[2] for c in cands]) @ q.T).toarray().ravel()
        score = np.array(
            [
                self.terms.coverage(question, sent) + 0.3 * cos + 0.05 * (n_chunks - rank)
                for (rank, _, sent, _), cos in zip(cands, cosine, strict=True)
            ]
        )
        order = np.argsort(-score, kind="stable")
        best = int(order[0])
        chosen = [best]
        # The sentence right after the best match often holds the actual
        # detail ("... in Design > Fonts. Supported formats are WOFF2 ..."),
        # so it is always included when it exists.
        follow = [
            i
            for i, c in enumerate(cands)
            if c[3].chunk_id == cands[best][3].chunk_id and c[1] == cands[best][1] + 1
        ]
        chosen += follow
        for i in order[1:]:
            if len(chosen) == self.max_sentences:
                break
            same_article = cands[i][3].article_id == cands[best][3].article_id
            if i not in chosen and same_article and score[i] >= 0.6 * score[best]:
                chosen.append(int(i))
        chosen.sort(key=lambda i: (cands[i][0], cands[i][1]))
        parts = [f"{cands[i][2]} [{cands[i][3].article_id}]" for i in chosen]
        cites = list(dict.fromkeys(cands[i][3].article_id for i in chosen))
        return Answer(" ".join(parts), cites, False, self.name, [h.chunk for h in hits[:n_chunks]])


@dataclass
class LLMConfig:
    """Settings for an OpenAI-compatible chat completions endpoint."""

    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 30.0
    temperature: float = 0.0

    @classmethod
    def from_env(cls) -> LLMConfig | None:
        """Read ``LLM_BASE_URL``, ``LLM_MODEL`` and ``LLM_API_KEY``; None if unset."""
        base, model = os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_MODEL")
        if not base or not model:
            return None
        return cls(base.rstrip("/"), model, os.environ.get("LLM_API_KEY"))


def build_messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    """Chat messages with the retrieved chunks as numbered context."""
    context = "\n\n".join(f"[{h.chunk.article_id}] {h.chunk.title}\n{h.chunk.text}" for h in hits)
    user = f"Context articles:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class LLMAnswerer:
    """Generate an answer with an OpenAI-compatible chat model."""

    def __init__(self, config: LLMConfig, client: httpx.Client | None = None) -> None:
        self.config = config
        self.client = client or httpx.Client(timeout=config.timeout)
        self.name = f"llm:{config.model}"

    def answer(self, question: str, hits: list[Hit], n_chunks: int = 4) -> Answer:
        """Call the endpoint; citations outside the given context are dropped."""
        ctx = hits[:n_chunks]
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload = {
            "model": self.config.model,
            "messages": build_messages(question, ctx),
            "temperature": self.config.temperature,
        }
        resp = self.client.post(
            f"{self.config.base_url}/chat/completions", json=payload, headers=headers
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        if "NOT_FOUND" in text:
            return Answer(NOT_FOUND[detect_language(question)], [], True, self.name)
        allowed = {h.chunk.article_id for h in ctx}
        cites = [c for c in dict.fromkeys(CITATION.findall(text)) if c in allowed]
        return Answer(text, cites, False, self.name, [h.chunk for h in ctx])
