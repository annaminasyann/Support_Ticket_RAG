from support_rag.answer import Answer
from support_rag.evaluate import (
    answer_contains,
    evaluate,
    first_gold_rank,
    groundedness,
    load_questions,
    retrieval_metrics,
    split_claims,
)
from support_rag.kb import Chunk


def test_rank_and_metrics():
    assert first_gold_rank(["a", "b", "c"], ["c"]) == 3
    assert first_gold_rank(["a"], ["z"]) is None
    m = retrieval_metrics([1, 3, None, 2])
    assert m["recall@1"] == 0.25 and m["recall@3"] == 0.75
    assert abs(m["MRR@10"] - (1 + 1 / 3 + 1 / 2) / 4) < 1e-9


def test_split_claims_both_citation_styles():
    claims = split_claims("Refunds take 5 days [KB-003]. Cancel any time. [KB-008] Bye.")
    assert claims == [
        ("Refunds take 5 days", ["KB-003"]),
        ("Cancel any time.", ["KB-008"]),
        ("Bye.", []),
    ]


def test_groundedness_flags_invented_claims():
    text = "Refunds are possible within 14 days."
    ctx = [Chunk("KB-003#0", "KB-003", "Refund policy", "en", text)]
    good = Answer("Refunds are possible within 14 days [KB-003].", ["KB-003"], False, "x", ctx)
    bad = Answer(
        "Refunds are possible within 14 days [KB-003]. We also give free laptops [KB-003].",
        ["KB-003"],
        False,
        "x",
        ctx,
    )
    assert groundedness(good) == 1.0
    assert groundedness(bad) == 0.5


def test_answer_contains_is_case_insensitive():
    assert answer_contains(Answer("Within 14 Days.", [], False, "x"), ["14 days"])


def test_eval_set_is_consistent(articles):
    qs = load_questions()
    ids = {a.id for a in articles}
    assert len(qs) >= 60
    assert sum(not q["answerable"] for q in qs) >= 5
    for q in qs:
        assert set(q["gold"]) <= ids
        assert q["answerable"] == bool(q["gold"])


def test_full_evaluation_runs(pipe):
    qs = load_questions()[:10] + load_questions()[-3:]
    retrieval, summary, per_q, answers = evaluate(pipe, qs)
    assert set(retrieval["mode"]) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    assert 0 <= summary["answer_contains_key_fact"] <= 1
    assert len(answers) == 13
