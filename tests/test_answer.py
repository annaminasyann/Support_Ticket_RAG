import json
import sys
import types

import httpx
import numpy as np

import support_rag.embeddings as emb
from support_rag.answer import LLMAnswerer, LLMConfig
from support_rag.embeddings import TfidfEmbedder, load_embedder
from support_rag.pipeline import RagPipeline


def test_extractive_answer_cites_source(pipe):
    ans = pipe.ask("How long does a domain transfer take?")
    assert not ans.abstained
    assert "5 to 7 days" in ans.text
    assert ans.citations == ["KB-013"]
    assert "[KB-013]" in ans.text


def test_abstains_on_unrelated_question_in_its_language(pipe):
    en = pipe.ask("Which football team won the league in 1998?")
    ru = pipe.ask("Есть ли у вас партнёрская программа?")
    assert en.abstained and ru.abstained
    assert "help center" in en.text
    assert "поддержку" in ru.text


def _mock_client(reply: str, seen: dict) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_llm_answerer_calls_openai_compatible_endpoint(pipe):
    seen: dict = {}
    reply = "Transfers take 5 to 7 days [KB-013]. Also see [KB-999]."
    cfg = LLMConfig("http://llm.local/v1", "test-model", api_key="secret")
    llm = LLMAnswerer(cfg, client=_mock_client(reply, seen))
    hits = pipe.retrieve("How long does a domain transfer take?")
    ans = llm.answer("How long does a domain transfer take?", hits)
    assert seen["url"] == "http://llm.local/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "test-model"
    assert "[KB-013]" in seen["body"]["messages"][1]["content"]
    # Citations to articles that were not in the context are dropped.
    assert ans.citations == ["KB-013"]


def test_llm_not_found_becomes_abstention(pipe):
    llm = LLMAnswerer(LLMConfig("http://x", "m"), client=_mock_client("NOT_FOUND", {}))
    ans = llm.answer("Как дела?", pipe.retrieve("Как дела?"))
    assert ans.abstained
    assert "поддержку" in ans.text


def test_pipeline_falls_back_when_llm_fails(articles):
    def boom(request):
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(boom))
    llm = LLMAnswerer(LLMConfig("http://x", "m"), client=client)
    pipe = RagPipeline(articles, TfidfEmbedder(), llm=llm)
    ans = pipe.ask("How long does a domain transfer take?")
    assert ans.backend.startswith("extractive (llm failed")
    assert "KB-013" in ans.citations


def test_llm_config_from_env(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert LLMConfig.from_env() is None
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("LLM_MODEL", "llama3")
    cfg = LLMConfig.from_env()
    assert cfg.base_url == "http://localhost:11434/v1" and cfg.model == "llama3"


def test_embedder_falls_back_to_tfidf(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("cannot reach huggingface.co")

    monkeypatch.setattr(emb, "SentenceTransformerEmbedder", fail)
    e, note = load_embedder("auto")
    assert isinstance(e, TfidfEmbedder)
    assert "huggingface" in note


def test_pipeline_uses_semantic_similarity_when_available(articles, monkeypatch):
    """A fake sentence-transformers model checks the wiring without a download."""

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def encode(self, texts, normalize_embeddings, show_progress_bar):
            rng = np.random.default_rng(0)
            v = rng.normal(size=(len(texts), 8))
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    e, note = emb.load_embedder("st")
    assert e.name.startswith("st:") and note.startswith("loaded")
    pipe = RagPipeline(articles, e)
    assert pipe.semantic
    assert len(pipe.retrieve("refund", mode="dense")) == 5
