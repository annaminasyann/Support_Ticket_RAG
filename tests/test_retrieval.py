import numpy as np
import pytest

from support_rag.retrieval import MODES, rrf


def test_rrf_prefers_items_ranked_high_in_both():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    fused = rrf([a, b])
    assert fused.argmax() == 1  # ranks (2, 1) beat (1, 3)


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_an_easy_article(pipe, mode):
    hits = pipe.retriever.search_articles("How do I transfer my domain with an EPP code?", 3, mode)
    assert hits[0].chunk.article_id == "KB-013"


def test_search_articles_returns_unique_articles(pipe):
    hits = pipe.retriever.search_articles("backups", k=5, mode="hybrid")
    ids = [h.chunk.article_id for h in hits]
    assert len(ids) == len(set(ids)) == 5


def test_multilingual_queries_hit_same_language_articles(pipe):
    ru = pipe.retriever.search_articles("Как вернуть деньги за подписку?", 1, "hybrid_rerank")
    hy = pipe.retriever.search_articles("Ինչպե՞ս վերականգնել գաղտնաբառը", 1, "hybrid_rerank")
    assert ru[0].chunk.article_id == "KB-093"
    assert hy[0].chunk.article_id == "KB-086"


def test_unknown_mode(pipe):
    with pytest.raises(ValueError):
        pipe.retrieve("x", mode="magic")
