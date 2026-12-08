
import argparse
import json
import time
from pathlib import Path

from src.generation import generate_answer, MODEL_NAME


RESULTS_DIR = Path("data/results")


def load_questions(dataset):

    if dataset == "final":
        path = Path("data/final_evaluation_questions.jsonl")
    else:
        path = Path("data/evaluation_questions.jsonl")

    with path.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    if dataset == "final":
        questions = [
            q for q in questions
            if q["generation_subset"]
        ]

    return {
        q["question_id"]: q
        for q in questions
    }


def run_generation(dataset, resume=False):

    questions = load_questions(dataset)

    retrieval_path = RESULTS_DIR / (
        f"{dataset}_retrieval_results.json"
    )

    output_path = RESULTS_DIR / (
        f"{dataset}_generation_results.json"
    )

    with retrieval_path.open(encoding="utf-8") as f:
        retrieval_results = json.load(f)

    selected_records = [
        record for record in retrieval_results
        if record["question_id"] in questions
    ]

    results = []

    if output_path.exists():
        if not resume:
            raise FileExistsError(
                f"{output_path} already exists. "
                "Use --resume to continue."
            )

        with output_path.open(encoding="utf-8") as f:
            results = json.load(f)

    completed = {
        (r["strategy"], r["question_id"])
        for r in results
    }

    print(f"Dataset: {dataset}")
    print(f"Questions: {len(questions)}")
    print(f"Total generations: {len(selected_records)}")
    print(f"Previously completed: {len(completed)}")

    for record in selected_records:

        key = (
            record["strategy"],
            record["question_id"]
        )

        if key in completed:
            print(f"Skipping completed: {key}")
            continue

        question = questions[record["question_id"]]

        print(
            f"\nGenerating {len(results) + 1}/"
            f"{len(selected_records)}: "
            f"{record['strategy']} | "
            f"{record['question_id']}",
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
            "answer_grounded": None,
            "abstained": (
                answer.strip().lower().rstrip(".")
                == "insufficient evidence"
            )
        }

        results.append(result)
        completed.add(key)

        # Save safely after each completed generation.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        temp_path = output_path.with_suffix(".tmp")

        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        temp_path.replace(output_path)

        print("Generated:", answer)
        print("Gold:", question["gold_answer"])
        print(f"Generation time: {elapsed:.2f}s")

    print(f"\nCompleted {len(results)} generations")
    print(f"Results saved to {output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate RAG answer generation"
    )

    parser.add_argument(
        "--dataset",
        choices=["pilot", "final"],
        default="pilot"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    run_generation(
        dataset=args.dataset,
        resume=args.resume
    )

