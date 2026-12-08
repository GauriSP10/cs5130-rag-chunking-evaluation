
import json
import argparse
from pathlib import Path
from statistics import mean

from src.retrieval import Retriever
from src.indexing import STRATEGIES
from src.evaluation import (
    hit_rate_at_k,
    reciprocal_rank,
    evidence_coverage
)

QUESTIONS_PATH = Path("data/evaluation_questions.jsonl")
RESULTS_DIR = Path("data/results")

TOP_K = 5


def load_questions(path=QUESTIONS_PATH):
    """Load evaluation questions from the selected dataset."""

    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def evaluate_strategy(strategy, questions):
    """Evaluate retrieval for one chunking strategy."""

    retriever = Retriever(strategy)
    results = []

    for question in questions:

        hits = retriever.search(
            question["question"], k=TOP_K
        )

        result = {
            "strategy": strategy,
            "question_id": question["question_id"],
            "question": question["question"],
            "hit_at_1": hit_rate_at_k(hits, question, 1),
            "hit_at_3": hit_rate_at_k(hits, question, 3),
            "hit_at_5": hit_rate_at_k(hits, question, 5),
            "reciprocal_rank": reciprocal_rank(hits, question),
            "coverage_at_5": evidence_coverage(hits, question, 5),
            "retrieved_chunks": hits
        }

        results.append(result)

    return results


def summarize_results(results):
    """Calculate average retrieval metrics."""

    return {
        "num_questions": len(results),
        "hit_rate_at_1": mean(r["hit_at_1"] for r in results),
        "hit_rate_at_3": mean(r["hit_at_3"] for r in results),
        "hit_rate_at_5": mean(r["hit_at_5"] for r in results),
        "mrr_at_5": mean(r["reciprocal_rank"] for r in results),
        "mean_coverage_at_5": mean(
            r["coverage_at_5"] for r in results
        )
    }


def save_results(results, filename):
    """Save experiment results as JSON."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename

    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved results to {path}")



if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval strategies"
    )

    parser.add_argument(
        "--dataset",
        choices=["pilot", "final"],
        default="pilot"
    )

    args = parser.parse_args()

    if args.dataset == "final":
        questions_path = Path(
            "data/final_evaluation_questions.jsonl"
        )
    else:
        questions_path = QUESTIONS_PATH

    questions = load_questions(questions_path)

    print(f"Dataset: {args.dataset}")
    print(f"Loaded {len(questions)} evaluation questions")

    all_results = []
    summaries = {}

    for strategy in STRATEGIES:

        print(f"\nEvaluating strategy: {strategy}")

        results = evaluate_strategy(strategy, questions)

        summary = summarize_results(results)

        all_results.extend(results)
        summaries[strategy] = summary

        for metric, value in summary.items():
            print(f"{metric}: {value:.4f}")

    save_results(
        all_results,
        f"{args.dataset}_retrieval_results.json"
    )

    save_results(
        summaries,
        f"{args.dataset}_retrieval_summary.json"
    )

