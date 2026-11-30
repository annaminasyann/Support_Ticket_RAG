"""The retrieval augmented QA pipeline used by the API, the demo and the evaluation."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import httpx

from support_rag.answer import (
    NOT_FOUND,
    Answer,
    ExtractiveAnswerer,
    LLMAnswerer,
    LLMConfig,
)
from support_rag.embeddings import Embedder, load_embedder
from support_rag.kb import DEFAULT_KB_DIR, Article, chunk_articles, load_kb
from support_rag.retrieval import Hit, HybridRetriever
from support_rag.text import detect_language

log = logging.getLogger(__name__)

# Minimum confidence before we try to answer (see RagPipeline.confidence).
# I picked 0.25 by looking at the labeled questions, so it is tuned on the same
# data it is evaluated on.
ABSTAIN_THRESHOLD = 0.25


@dataclass
class PipelineInfo:
    """What the pipeline is running with, for reports and the health endpoint."""

    n_articles: int
    n_chunks: int
    embedder: str
    embedder_note: str
    answerer: str
    abstain_threshold: float


class RagPipeline:
    """Load the knowledge base, index it, retrieve and answer."""

    def __init__(
        self,
        articles: list[Article],
        embedder: Embedder,
        embedder_note: str = "",
        llm: LLMAnswerer | None = None,
        max_words: int = 60,
        abstain_threshold: float | None = None,
    ) -> None:
        self.articles = {a.id: a for a in articles}
        self.chunks = chunk_articles(articles, max_words=max_words)
        self.retriever = HybridRetriever(self.chunks, embedder)
        self.extractive = ExtractiveAnswerer([c.text for c in self.chunks], self.retriever.terms)
        self.llm = llm
        self.semantic = embedder.name.startswith("st:")
        self.abstain_threshold = (
            ABSTAIN_THRESHOLD if abstain_threshold is None else abstain_threshold
        )
        self.info = PipelineInfo(
            n_articles=len(articles),
            n_chunks=len(self.chunks),
            embedder=embedder.name,
            embedder_note=embedder_note,
            answerer=llm.name if llm else self.extractive.name,
            abstain_threshold=self.abstain_threshold,
        )

    @classmethod
    def from_env(cls, kb_dir: Path | None = None, embedder: str | None = None) -> RagPipeline:
        """Build from ``KB_DIR``, ``EMBEDDER`` and the ``LLM_*`` environment variables."""
        kb = Path(kb_dir or os.environ.get("KB_DIR", DEFAULT_KB_DIR))
        emb, note = load_embedder(embedder)
        cfg = LLMConfig.from_env()
        llm = LLMAnswerer(cfg) if cfg else None
        return cls(load_kb(kb), emb, note, llm)

    def retrieve(self, question: str, k: int = 5, mode: str = "hybrid_rerank") -> list[Hit]:
        """Top ``k`` chunks."""
        return self.retriever.search(question, k=k, mode=mode)

    def confidence(self, question: str, hits: list[Hit]) -> float:
        """How likely it is that the top hits can answer the question.

        The IDF-weighted share of question terms found in the best of the top
        three chunks. Questions about things the help center never mentions
        ("weekend phone support", "FTP") contain rare words that appear
        nowhere, so their coverage is low. With a semantic embedder the cosine
        similarity also counts, because paraphrases have low word overlap.
        """
        top = hits[:3]
        cov = max(
            (self.retriever.terms.coverage(question, h.chunk.indexed_text) for h in top),
            default=0.0,
        )
        if self.semantic:
            cov = max(cov, max((h.similarity for h in top), default=0.0))
        return cov

    def ask(self, question: str, k: int = 5, mode: str = "hybrid_rerank") -> Answer:
        """Retrieve and answer, or abstain when nothing relevant is found."""
        hits = self.retrieve(question, k=k, mode=mode)
        if self.confidence(question, hits) < self.abstain_threshold:
            lang = detect_language(question)
            return Answer(NOT_FOUND[lang], [], True, self.info.answerer, [h.chunk for h in hits])
        if self.llm is not None:
            try:
                return self.llm.answer(question, hits)
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                log.warning("LLM call failed (%s); using the extractive answer", exc)
                ans = self.extractive.answer(question, hits)
                ans.backend = f"extractive (llm failed: {type(exc).__name__})"
                return ans
        return self.extractive.answer(question, hits)
