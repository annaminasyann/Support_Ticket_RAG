"""Evaluate retrieval configurations and answer quality on the labeled set.

Usage::

    python -m support_rag.evaluate --out reports
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from support_rag.answer import CITATION, Answer  # noqa: E402
from support_rag.kb import Chunk  # noqa: E402
from support_rag.pipeline import RagPipeline  # noqa: E402
from support_rag.retrieval import MODES  # noqa: E402
from support_rag.text import normalize, split_sentences, tokenize  # noqa: E402

DEFAULT_QUESTIONS = Path(__file__).resolve().parents[2] / "data" / "eval" / "questions.jsonl"
KS = (1, 3, 5)


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[dict]:
    """Read the JSONL evaluation set."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_gold_rank(ranked_ids: list[str], gold: list[str]) -> int | None:
    """1-based rank of the first gold article, or None if not retrieved."""
    for i, aid in enumerate(ranked_ids, start=1):
        if aid in gold:
            return i
    return None


def retrieval_metrics(ranks: list[int | None]) -> dict[str, float]:
    """recall@k for KS and MRR@10 from a list of first-gold ranks."""
    n = len(ranks)
    out = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in KS}
    out["MRR@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    return out


CLAIM = re.compile(r"(.*?)((?:\s*\[KB-\d{3}\])+)", re.S)


def split_claims(text: str) -> list[tuple[str, list[str]]]:
    """Split an answer into (sentence, cited ids) pairs.

    Citations apply to the text before them, whether they come before the
    full stop ("... 14 days [KB-003].") or after it ("... 14 days. [KB-003]").
    """
    claims: list[tuple[str, list[str]]] = []
    end = 0
    for m in CLAIM.finditer(text):
        cites = CITATION.findall(m.group(2))
        claims += [(s, cites) for s in split_sentences(m.group(1)) if s.strip(" .")]
        end = m.end()
    claims += [(s, []) for s in split_sentences(text[end:]) if s.strip(" .")]
    return claims


def groundedness(answer: Answer, min_support: float = 0.8) -> float:
    """Share of answer sentences whose words appear in the cited context.

    A sentence counts as grounded when at least ``min_support`` of its
    content tokens occur in the chunks of the articles it cites. A sentence
    without a citation is checked against all retrieved chunks. This is a
    cheap lexical check: it catches invented facts and wrong citations, not
    subtle paraphrase errors.
    """
    if answer.abstained or not answer.text:
        return float("nan")
    by_article: dict[str, list[Chunk]] = {}
    for c in answer.contexts:
        by_article.setdefault(c.article_id, []).append(c)
    claims = split_claims(answer.text)
    if not claims:
        return float("nan")
    grounded = 0
    for sent, cited in claims:
        chunks = [c for a in cited for c in by_article.get(a, [])] if cited else answer.contexts
        tokens = set(tokenize(sent))
        ctx = set(tokenize(" ".join(f"{c.title} {c.text}" for c in chunks)))
        if not tokens or len(tokens & ctx) / len(tokens) >= min_support:
            grounded += 1
    return grounded / len(claims)


def answer_contains(answer: Answer, expected: list[str]) -> bool:
    """True if any expected key phrase appears in the answer (case-insensitive)."""
    text = normalize(answer.text)
    return any(normalize(e) in text for e in expected)


def evaluate(pipe: RagPipeline, questions: list[dict], answer_mode: str = "hybrid_rerank"):
    """Return (retrieval table, answer summary, per-question frame)."""
    answerable = [q for q in questions if q["answerable"]]
    rows = []
    per_q = []
    for mode in MODES:
        t0 = time.perf_counter()
        ranks = []
        for q in answerable:
            hits = pipe.retriever.search_articles(q["question"], k=10, mode=mode)
            rank = first_gold_rank([h.chunk.article_id for h in hits], q["gold"])
            ranks.append(rank)
            per_q.append({"qid": q["qid"], "language": q["language"], "mode": mode, "rank": rank})
        ms = 1000 * (time.perf_counter() - t0) / len(answerable)
        rows.append(
            {
                "mode": mode,
                "language": "all",
                **retrieval_metrics(ranks),
                "ms_per_q": ms,
            }
        )
        for lang in ("en", "hy", "ru"):
            lr = [r for r, q in zip(ranks, answerable, strict=True) if q["language"] == lang]
            if lr:
                rows.append({"mode": mode, "language": lang, **retrieval_metrics(lr)})
    retrieval = pd.DataFrame(rows)

    ans_rows = []
    for q in questions:
        ans = pipe.ask(q["question"], mode=answer_mode)
        ans_rows.append(
            {
                "qid": q["qid"],
                "language": q["language"],
                "answerable": q["answerable"],
                "abstained": ans.abstained,
                "answer_hit": answer_contains(ans, q["answer_contains"])
                if q["answerable"]
                else None,
                "citation_hit": bool(set(ans.citations) & set(q["gold"]))
                if q["answerable"]
                else None,
                "groundedness": groundedness(ans),
                "answer": ans.text,
                "citations": ",".join(ans.citations),
            }
        )
    answers = pd.DataFrame(ans_rows)
    a = answers[answers["answerable"]]
    u = answers[~answers["answerable"]]
    summary = {
        "answer_mode": answer_mode,
        "n_answerable": int(len(a)),
        "n_unanswerable": int(len(u)),
        "answer_contains_key_fact": float(a["answer_hit"].mean()),
        "cites_a_gold_article": float(a["citation_hit"].mean()),
        "mean_groundedness": float(answers["groundedness"].mean()),
        "false_abstention_rate": float(a["abstained"].mean()),
        "correct_abstention_rate": float(u["abstained"].mean()) if len(u) else float("nan"),
    }
    return retrieval, summary, pd.DataFrame(per_q), answers


def paired_vs_baseline(per_q: pd.DataFrame, baseline: str = "bm25") -> pd.DataFrame:
    """Per mode: questions where it gets the top-1 article right and the baseline not, and back.

    With fewer than a hundred questions a difference of one or two questions
    is noise, so I report the raw counts next to the averages.
    """
    top1 = per_q.assign(hit=per_q["rank"].eq(1)).pivot(index="qid", columns="mode", values="hit")
    rows = []
    for mode in top1.columns:
        if mode == baseline:
            continue
        rows.append(
            {
                "mode": mode,
                f"wins_vs_{baseline}": int((top1[mode] & ~top1[baseline]).sum()),
                f"losses_vs_{baseline}": int((~top1[mode] & top1[baseline]).sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_retrieval(retrieval: pd.DataFrame, out: Path) -> Path:
    """Grouped bars of recall@k and MRR for each mode (all languages)."""
    df = retrieval[retrieval["language"] == "all"].set_index("mode")
    metrics = [f"recall@{k}" for k in KS] + ["MRR@10"]
    colors = ["#9a9a9a", "#d9822b", "#1f6fb2", "#2e8b57"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.8 / len(df)
    for i, (mode, row) in enumerate(df.iterrows()):
        xs = [j + (i - (len(df) - 1) / 2) * width for j in range(len(metrics))]
        ax.bar(xs, row[metrics], width, label=mode, color=colors[i % len(colors)])
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_ylim(0, 1)
    ax.set_title("Article retrieval on the labeled questions")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _cell(v: object) -> str:
    if isinstance(v, float):
        return "" if v != v else f"{v:.3f}"  # NaN is the only value not equal to itself
    return str(v)


def _table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_cell(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(
    pipe: RagPipeline,
    retrieval: pd.DataFrame,
    summary: dict,
    answers: pd.DataFrame,
    paired: pd.DataFrame,
    out: Path,
) -> None:
    """Markdown report with both tables and a few example answers."""
    info = asdict(pipe.info)
    examples = answers[answers["qid"].isin(["Q013", "Q019", "Q072", "Q081", "Q088", "Q093"])]
    ex_lines = "\n".join(
        f"- **{r.qid}** ({r.language}): {r.answer}" for r in examples.itertuples(index=False)
    )
    text = f"""# Evaluation report

Embedder: `{info["embedder"]}` ({info["embedder_note"]}).
Answerer: `{info["answerer"]}`. Knowledge base: {info["n_articles"]} articles,
{info["n_chunks"]} chunks. Abstention threshold: {info["abstain_threshold"]}.

## Retrieval (article level, answerable questions only)

{_table(retrieval)}

Top-1 wins and losses against BM25, counted per question:

{_table(paired)}

## Answers (mode `{summary["answer_mode"]}`)

{_table(pd.DataFrame([summary]).T.reset_index().set_axis(["metric", "value"], axis=1))}

## Example answers

{ex_lines}

![retrieval](figures/retrieval_comparison.png)
"""
    (out / "eval_results.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Run the evaluation and write reports."""
    p = argparse.ArgumentParser(prog="support_rag.evaluate")
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--embedder", default=None, help="auto, tfidf or st")
    args = p.parse_args(argv)

    pipe = RagPipeline.from_env(embedder=args.embedder)
    questions = load_questions(args.questions)
    retrieval, summary, per_q, answers = evaluate(pipe, questions)

    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    retrieval.to_csv(args.out / "retrieval_metrics.csv", index=False)
    per_q.to_csv(args.out / "retrieval_per_question.csv", index=False)
    answers.to_csv(args.out / "answers.csv", index=False)
    (args.out / "eval_results.json").write_text(
        json.dumps(
            {"pipeline": asdict(pipe.info), "answers": summary},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    plot_retrieval(retrieval, args.out / "figures" / "retrieval_comparison.png")
    paired = paired_vs_baseline(per_q)
    write_report(pipe, retrieval, summary, answers, paired, args.out)

    print(f"embedder: {pipe.info.embedder} ({pipe.info.embedder_note})")
    print(retrieval.to_string(index=False))
    print(paired.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
