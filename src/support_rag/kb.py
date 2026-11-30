"""Loading help center articles and splitting them into chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from support_rag.text import split_sentences

DEFAULT_KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"


@dataclass(frozen=True)
class Article:
    """One help center article."""

    id: str
    title: str
    category: str
    language: str
    body: str
    translation_of: str | None = None


@dataclass(frozen=True)
class Chunk:
    """A piece of an article that is indexed and retrieved."""

    chunk_id: str
    article_id: str
    title: str
    language: str
    text: str

    @property
    def indexed_text(self) -> str:
        """Title plus text. The title often carries the main keywords."""
        return f"{self.title}\n{self.text}"


def parse_article(raw: str) -> Article:
    """Parse a markdown file with a simple ``key: value`` front matter block."""
    if not raw.startswith("---"):
        raise ValueError("article must start with front matter")
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return Article(
        id=meta["id"],
        title=meta["title"],
        category=meta["category"],
        language=meta["language"],
        body=body.strip(),
        translation_of=meta.get("translation_of"),
    )


def load_kb(kb_dir: Path = DEFAULT_KB_DIR) -> list[Article]:
    """Load all ``*.md`` articles in a folder, sorted by id."""
    files = sorted(Path(kb_dir).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no articles found in {kb_dir}")
    return [parse_article(p.read_text(encoding="utf-8")) for p in files]


def chunk_article(article: Article, max_words: int = 60, overlap: int = 1) -> list[Chunk]:
    """Greedy sentence packing into chunks of about ``max_words`` words.

    Consecutive chunks share ``overlap`` sentences so an answer that spans a
    boundary is still found in one piece.
    """
    sentences = split_sentences(article.body)
    chunks: list[list[str]] = []
    current: list[str] = []
    words = 0
    for sent in sentences:
        n = len(sent.split())
        if current and words + n > max_words:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
            words = sum(len(s.split()) for s in current)
        current.append(sent)
        words += n
    if current:
        chunks.append(current)
    return [
        Chunk(
            f"{article.id}#{i}",
            article.id,
            article.title,
            article.language,
            " ".join(c),
        )
        for i, c in enumerate(chunks)
    ]


def chunk_articles(articles: list[Article], max_words: int = 60, overlap: int = 1) -> list[Chunk]:
    """Chunk every article."""
    return [c for a in articles for c in chunk_article(a, max_words, overlap)]
