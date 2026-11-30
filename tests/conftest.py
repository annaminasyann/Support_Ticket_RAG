"""Shared fixtures. The pipeline uses the TF-IDF embedder so tests need no download."""

from __future__ import annotations

import pytest

from support_rag.embeddings import TfidfEmbedder
from support_rag.kb import load_kb
from support_rag.pipeline import RagPipeline


@pytest.fixture(scope="session")
def articles():
    return load_kb()


@pytest.fixture(scope="session")
def pipe(articles):
    return RagPipeline(articles, TfidfEmbedder(), "tests")
