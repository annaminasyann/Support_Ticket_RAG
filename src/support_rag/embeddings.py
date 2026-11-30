"""Text embedders for the dense side of retrieval.

The preferred embedder is a multilingual sentence-transformers model. If the
package is not installed or the model cannot be downloaded (for example on a
machine without access to the Hugging Face hub), :func:`load_embedder` falls
back to a character n-gram TF-IDF model that needs no download. The chosen
backend is exposed as ``embedder.name`` and written into every report.
"""

from __future__ import annotations

import logging
import os
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from support_rag.text import normalize

log = logging.getLogger(__name__)

DEFAULT_ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    """Anything that turns texts into L2-normalised vectors."""

    name: str

    def fit(self, texts: list[str]) -> Embedder: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Character n-gram TF-IDF vectors (3 to 5 characters inside word boundaries).

    Character n-grams match different word forms ("пароля", "пароль") and
    work the same way for all three scripts. It is a sparse lexical model,
    not a semantic one, so it cannot match synonyms or cross languages.
    """

    name = "tfidf-char-3-5"

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            preprocessor=normalize,
        )

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        """Learn the vocabulary and IDF weights from the corpus."""
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return dense, L2-normalised vectors."""
        return self.vectorizer.transform(texts).toarray().astype(np.float32)


class SentenceTransformerEmbedder:
    """Wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str = DEFAULT_ST_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)
        self.name = f"st:{model_name.split('/')[-1]}"

    def fit(self, texts: list[str]) -> SentenceTransformerEmbedder:
        """Nothing to fit; the model is pretrained."""
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised sentence embeddings."""
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def load_embedder(preference: str | None = None) -> tuple[Embedder, str]:
    """Pick an embedder and return it with a short note on why.

    ``preference`` (or the ``EMBEDDER`` env var) can be ``auto`` (default),
    ``tfidf`` or ``st``. With ``auto`` the sentence-transformers model is
    tried first and TF-IDF is used if anything goes wrong.
    """
    pref = (preference or os.environ.get("EMBEDDER", "auto")).lower()
    if pref == "tfidf":
        return TfidfEmbedder(), "TF-IDF selected explicitly"
    model_name = os.environ.get("EMBEDDING_MODEL", DEFAULT_ST_MODEL)
    try:
        return SentenceTransformerEmbedder(model_name), f"loaded {model_name}"
    except Exception as exc:  # noqa: BLE001  any failure means: use the fallback
        if pref == "st":
            raise
        reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
        log.warning("sentence-transformers unavailable (%s); using TF-IDF fallback", reason)
        return TfidfEmbedder(), f"fallback to TF-IDF because {reason}"
