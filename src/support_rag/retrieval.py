"""BM25, dense and hybrid retrieval over chunks, plus an optional reranker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from support_rag.embeddings import Embedder
from support_rag.kb import Chunk
from support_rag.text import tokenize

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its score and the dense similarity to the query."""

    chunk: Chunk
    score: float
    similarity: float


class BM25Index:
    """BM25 over stemmed word tokens of title plus chunk text."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.indexed_text) for c in chunks], k1=1.2, b=0.75)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score for every chunk."""
        tokens = tokenize(query)
        if not tokens:
            return np.zeros(len(self.chunks))
        return np.asarray(self.bm25.get_scores(tokens))


class DenseIndex:
    """Cosine similarity between query and chunk vectors."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder.fit([c.indexed_text for c in chunks])
        self.matrix = self.embedder.encode([c.indexed_text for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity for every chunk (vectors are normalised)."""
        q = self.embedder.encode([query])[0]
        return self.matrix @ q


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of several score arrays over the same items."""
    fused = np.zeros(len(rankings[0]))
    for scores in rankings:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        fused += 1.0 / (k + ranks)
    return fused


class TermWeights:
    """IDF weights of stemmed word tokens, used to measure query coverage."""

    def __init__(self, texts: list[str]) -> None:
        self.vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True).fit(texts)
        self.idf = dict(
            zip(
                self.vectorizer.get_feature_names_out(),
                self.vectorizer.idf_,
                strict=True,
            )
        )
        # A query word that never occurs in the corpus is as informative as the rarest word.
        self.unknown = float(self.vectorizer.idf_.max()) + 1.0

    def coverage(self, query: str, text: str) -> float:
        """IDF-weighted share of the query's terms that occur in ``text``."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        weights = {t: self.idf.get(t, self.unknown) for t in q}
        found = q & set(tokenize(text))
        return sum(weights[t] for t in found) / sum(weights.values())


class LexicalReranker:
    """Rerank candidates by how much of the query they cover.

    Used when no cross-encoder can be loaded. For each candidate it combines
    the share of query terms found in the chunk, the share found in the
    title, and a word-level TF-IDF cosine. It looks at one query and one candidate at
    a time, which is the same interface a cross-encoder would have.
    """

    name = "lexical-coverage"

    def __init__(self, terms: TermWeights) -> None:
        self.terms = terms

    def score(self, query: str, candidates: list[Chunk]) -> np.ndarray:
        """Relevance score for each candidate, higher is better."""
        if not candidates:
            return np.zeros(0)
        vec = self.terms.vectorizer
        q_vec = vec.transform([query])
        cosine = (vec.transform([c.indexed_text for c in candidates]) @ q_vec.T).toarray().ravel()
        out = [
            0.5 * self.terms.coverage(query, c.indexed_text)
            + 0.3 * self.terms.coverage(query, c.title)
            + 0.2 * cos
            for c, cos in zip(candidates, cosine, strict=True)
        ]
        return np.asarray(out)


class HybridRetriever:
    """Runs one of the retrieval modes and returns ranked chunk hits."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        rrf_k: int = 60,
        rerank_depth: int = 20,
    ) -> None:
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embedder)
        self.terms = TermWeights([c.indexed_text for c in chunks])
        self.reranker = LexicalReranker(self.terms)
        self.rrf_k = rrf_k
        self.rerank_depth = rerank_depth

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        """Top ``k`` chunks for ``query`` using ``mode`` (see ``MODES``)."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        sim = self.dense.scores(query)
        if mode == "bm25":
            scores = self.bm25.scores(query)
        elif mode == "dense":
            scores = sim
        else:
            scores = rrf([self.bm25.scores(query), sim], self.rrf_k)
        order = np.argsort(-scores, kind="stable")
        if mode == "hybrid_rerank":
            pool = order[: self.rerank_depth]
            rr = self.reranker.score(query, [self.chunks[i] for i in pool])
            # Keep the fused score as a small tie breaker.
            combined = rr + 0.1 * scores[pool] / max(scores[pool].max(), 1e-9)
            pool_order = np.argsort(-combined, kind="stable")
            rest = order[self.rerank_depth :]
            new_scores = np.full_like(scores, -1.0)  # below every reranked candidate
            new_scores[pool[pool_order]] = combined[pool_order]
            order = np.concatenate([pool[pool_order], rest])
            scores = new_scores
        return [Hit(self.chunks[i], float(scores[i]), float(sim[i])) for i in order[:k]]

    def search_articles(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        """Like :meth:`search` but one hit per article (its best chunk)."""
        seen: set[str] = set()
        out: list[Hit] = []
        for hit in self.search(query, k=len(self.chunks), mode=mode):
            if hit.chunk.article_id in seen:
                continue
            seen.add(hit.chunk.article_id)
            out.append(hit)
            if len(out) == k:
                break
        return out
