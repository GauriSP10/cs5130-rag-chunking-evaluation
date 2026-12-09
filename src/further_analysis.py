"""Follow-up analyses run after the primary retrieval experiment.

1. Bootstrap confidence intervals: how much could each score, and each gap
   between two strategies, move with a different sample of questions?
2. Equal token budget: top-5 gives each strategy a different amount of text,
   so here every strategy gets exactly the same number of tokens instead.

Reads the saved primary results and writes only to
data/results/further_analysis/.

Usage (from the project root): python -m src.further_analysis
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from src.evaluation import contains_gold_evidence, evidence_coverage, reciprocal_rank
from src.indexing import STRATEGIES

QUESTIONS_PATH = Path("data/final_evaluation_questions.jsonl")
RESULTS_PATH = Path("data/results/final_retrieval_results.json")
OUTPUT_DIR = Path("data/results/further_analysis")

# Fixed before looking at any outcome.
RESAMPLES = 10_000
SEED = 42
BUDGETS = [500, 1000, 1500]
METRICS = ["hit_at_1", "hit_at_5", "reciprocal_rank", "coverage_at_5"]


def bootstrap_interval(values, resamples=RESAMPLES, seed=SEED):
    """Return (mean, low, high): a 95% percentile bootstrap interval for the mean."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def confidence_intervals(results):
    """Intervals for each strategy's scores and for each paired difference.

    Differences are paired: both strategies answered the same questions, so we
    resample the per-question gap. An interval that excludes 0 suggests the gap
    is more than sampling noise.
    """
    table = {}
    for r in results:
        table.setdefault(r["strategy"], {})[r["question_id"]] = r
    ids = sorted(next(iter(table.values())))

    scores, differences = [], []
    for metric in METRICS:
        values = {s: np.array([table[s][q][metric] for q in ids], dtype=float) for s in table}
        for strategy, v in values.items():
            mean, low, high = bootstrap_interval(v)
            scores.append({"strategy": strategy, "metric": metric,
                           "mean": mean, "low": low, "high": high})
        for a, b in combinations(values, 2):
            mean, low, high = bootstrap_interval(values[b] - values[a])
            differences.append({"comparison": f"{b} - {a}", "metric": metric,
                                "mean": mean, "low": low, "high": high,
                                "excludes_zero": bool(low > 0 or high < 0)})
    return {"num_questions": len(ids), "resamples": RESAMPLES,
            "scores": scores, "differences": differences}


def fill_budget(ranked_chunks, budget, token_ends):
    """Take chunks in rank order until exactly `budget` tokens are used.

    The last chunk is cut at a token boundary, so every strategy hands over the
    same amount of text. `token_ends(text)` returns each token's end character.
    """
    selected, used = [], 0
    for chunk in ranked_chunks:
        ends = token_ends(chunk["text"])
        room = budget - used
        if room <= 0:
            break
        if len(ends) > room:
            cut = ends[room - 1]
            chunk = {**chunk, "text": chunk["text"][:cut], "end": chunk["start"] + cut}
        selected.append(chunk)
        used += min(len(ends), room)
    return selected


def token_budget_results(questions):
    """Hit rate, MRR and evidence coverage for each strategy at each token budget."""
    # Imported here so the statistics above can be used without loading the models.
    from src.chunking.common import token_offsets
    from src.retrieval import Retriever

    def token_ends(text):
        return token_offsets(text)[1]

    rows = []
    for strategy in STRATEGIES:
        retriever = Retriever(strategy)
        ranked = [retriever.search(q["question"], k=len(retriever.chunks)) for q in questions]
        for budget in BUDGETS:
            hit, rr, coverage = [], [], []
            for question, hits in zip(questions, ranked):
                chosen = fill_budget(hits, budget, token_ends)
                hit.append(any(contains_gold_evidence(c, question) for c in chosen))
                rr.append(reciprocal_rank(chosen, question))
                coverage.append(evidence_coverage(chosen, question, len(chosen)))
            row = {"strategy": strategy, "budget": budget}
            for name, values in [("hit_rate", hit), ("mrr", rr), ("coverage", coverage)]:
                row[name], row[f"{name}_low"], row[f"{name}_high"] = bootstrap_interval(values)
            rows.append(row)
    return rows


def save(data, name):
    """Write one analysis result as JSON."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    questions = [json.loads(line) for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()]
    intervals = confidence_intervals(json.loads(RESULTS_PATH.read_text(encoding="utf-8")))
    save(intervals, "confidence_intervals.json")

    budget_rows = token_budget_results(questions)
    save(budget_rows, "token_budget.json")

    print("95% intervals for differences:")
    for d in intervals["differences"]:
        print(f"  {d['comparison']:<20} {d['metric']:<16} {d['mean']:+.3f} "
              f"[{d['low']:+.3f}, {d['high']:+.3f}]{'  *' if d['excludes_zero'] else ''}")
    print("\nEqual token budget:")
    for r in budget_rows:
        print(f"  {r['budget']:>5} {r['strategy']:<9} hit {r['hit_rate']:.2f}  "
              f"mrr {r['mrr']:.3f}  coverage {r['coverage']:.3f}")
