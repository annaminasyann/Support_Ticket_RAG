"""FastAPI service: ``POST /ask`` answers a question with citations.

Run with ``uvicorn support_rag.api:app``. Configuration comes from env vars:
``KB_DIR``, ``EMBEDDER`` (auto, tfidf, st), and ``LLM_BASE_URL``,
``LLM_MODEL``, ``LLM_API_KEY`` for an optional OpenAI-compatible model.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from support_rag.pipeline import RagPipeline
from support_rag.retrieval import MODES

app = FastAPI(title="Support ticket RAG", version="1.0.0")


class AskRequest(BaseModel):
    """Request body for ``POST /ask``."""

    question: str = Field(min_length=3, max_length=500, examples=["How do I get a refund?"])
    mode: str = Field(default="hybrid_rerank", examples=list(MODES))
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    """A retrieved chunk shown to the user."""

    article_id: str
    title: str
    language: str
    text: str
    score: float


class AskResponse(BaseModel):
    """Answer, citations and the chunks it was built from."""

    answer: str
    citations: list[str]
    abstained: bool
    backend: str
    sources: list[Source]


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    """Build the index once per process."""
    return RagPipeline.from_env()


@app.get("/health")
def health() -> dict:
    """Status plus which embedder and answerer are in use."""
    return {"status": "ok", **asdict(get_pipeline().info)}


@app.get("/articles/{article_id}")
def article(article_id: str) -> dict:
    """Full text of one article, so a citation can be opened."""
    art = get_pipeline().articles.get(article_id)
    if art is None:
        raise HTTPException(status_code=404, detail=f"unknown article {article_id}")
    return asdict(art)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Answer a question from the help center."""
    if req.mode not in MODES:
        raise HTTPException(status_code=422, detail=f"mode must be one of {list(MODES)}")
    pipe = get_pipeline()
    hits = pipe.retrieve(req.question, k=req.top_k, mode=req.mode)
    ans = pipe.ask(req.question, k=req.top_k, mode=req.mode)
    sources = [
        Source(
            article_id=h.chunk.article_id,
            title=h.chunk.title,
            language=h.chunk.language,
            text=h.chunk.text,
            score=round(h.score, 4),
        )
        for h in hits
    ]
    return AskResponse(
        answer=ans.text,
        citations=ans.citations,
        abstained=ans.abstained,
        backend=ans.backend,
        sources=sources,
    )
