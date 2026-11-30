import pytest
from fastapi.testclient import TestClient

from support_rag import api


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("EMBEDDER", "tfidf")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    api.get_pipeline.cache_clear()
    yield TestClient(api.app)
    api.get_pipeline.cache_clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["n_articles"] == 100
    assert body["embedder"] == "tfidf-char-3-5"


def test_ask_returns_answer_and_sources(client):
    r = client.post("/ask", json={"question": "Where is my sitemap?"})
    assert r.status_code == 200
    body = r.json()
    assert "sitemap.xml" in body["answer"]
    assert body["citations"] == ["KB-041"]
    assert len(body["sources"]) == 5


def test_article_lookup_and_errors(client):
    assert client.get("/articles/KB-091").json()["language"] == "hy"
    assert client.get("/articles/KB-500").status_code == 404
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "refund", "mode": "x"}).status_code == 422
