from collections import Counter

from support_rag.kb import Article, chunk_article, parse_article


def test_knowledge_base_size_and_languages(articles):
    assert 60 <= len(articles) <= 120
    langs = Counter(a.language for a in articles)
    assert langs["en"] > langs["hy"] > 0
    assert langs["ru"] > 0
    ids = [a.id for a in articles]
    assert len(set(ids)) == len(ids)


def test_translations_point_to_existing_articles(articles):
    by_id = {a.id: a for a in articles}
    for a in articles:
        if a.translation_of:
            assert by_id[a.translation_of].language == "en"


def test_parse_article():
    raw = "---\nid: KB-999\ntitle: T\ncategory: c\nlanguage: en\n---\n\nBody text."
    a = parse_article(raw)
    assert (a.id, a.title, a.body, a.translation_of) == ("KB-999", "T", "Body text.", None)


def test_chunks_overlap_by_one_sentence():
    body = " ".join(f"Sentence number {i} has five words." for i in range(12))
    art = Article("KB-1", "t", "c", "en", body)
    chunks = chunk_article(art, max_words=20, overlap=1)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        last = a.text.split(". ")[-1]
        assert b.text.startswith(last.rstrip("."))
    assert all(len(c.text.split()) <= 24 for c in chunks)
