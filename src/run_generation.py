
import json
import time
from pathlib import Path

from src.generation import generate_answer, MODEL_NAME


RETRIEVAL_PATH = Path(
    "data/results/pilot_retrieval_results.json"
)

QUESTIONS_PATH = Path(
    "data/evaluation_questions.jsonl"
)

OUTPUT_PATH = Path(
    "data/results/pilot_generation_results.json"
)


def load_questions():
    """Load questions indexed by question ID."""

    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    return {
        q["question_id"]: q
        for q in questions
    }


def run_generation():
    """Generate answers for all retrieval results."""

    questions = load_questions()

    with RETRIEVAL_PATH.open(encoding="utf-8") as f:
        retrieval_results = json.load(f)

    results = []

    for record in retrieval_results:

        question = questions[record["question_id"]]

        print(
            f"\nGenerating: {record['strategy']} "
            f"| {record['question_id']}",
            flush=True
        )

        start_time = time.perf_counter()

        answer = generate_answer(
            question["question"],
            record["retrieved_chunks"]
        )

        elapsed = time.perf_counter() - start_time

        result = {
            **record,
            "model": MODEL_NAME,
            "gold_answer": question["gold_answer"],
            "gold_text": question["gold_text"],
            "gold_source": question["source"],
            "generated_answer": answer,
            "generation_seconds": round(elapsed, 3),
            "answer_correct": None,
            "answer_grounded": None
        }

        results.append(result)

        # Save after each generation to preserve progress.
        OUTPUT_PATH.parent.mkdir(
            parents=True, exist_ok=True
        )

        with OUTPUT_PATH.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print("Generated:", answer)
        print("Gold:", question["gold_answer"])
        print(f"Generation time: {elapsed:.2f}s")

    print(f"\nCompleted {len(results)} generations")
    print(f"Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_generation()
