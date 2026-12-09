
import json
import time
import hashlib
from pathlib import Path
from collections import Counter

from src.generation import (
    build_prompt,
    generate_answer,
    MODEL_NAME
)


RESULTS_DIR = Path("data/results")

V1_PATH = (
    RESULTS_DIR / "v1/final_generation_results.json"
)

V2_RETRIEVAL_PATH = (
    RESULTS_DIR / "final_retrieval_results.json"
)

OUTPUT_PATH = (
    RESULTS_DIR / "v2/final_generation_results.json"
)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def record_key(record):
    return (
        record["strategy"],
        record["question_id"]
    )


def prompt_hash(prompt):
    return hashlib.sha256(
        prompt.encode("utf-8")
    ).hexdigest()


def save_results(results):
    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    temporary_path.replace(OUTPUT_PATH)


def reconcile_generation():

    old_results = load_json(V1_PATH)
    new_retrieval = load_json(V2_RETRIEVAL_PATH)

    new_lookup = {
        record_key(r): r
        for r in new_retrieval
    }

    assert len(old_results) == 42
    assert len(new_retrieval) == 150
    assert len(new_lookup) == 150
    assert len({
        record_key(r) for r in old_results
    }) == 42

    assert all(
        r["model"] == MODEL_NAME
        for r in old_results
    )

    results = []

    if OUTPUT_PATH.exists():
        results = load_json(OUTPUT_PATH)

    completed = {
        record_key(r): r
        for r in results
    }

    print("V2 GENERATION RECONCILIATION")
    print("=" * 50)

    for old in old_results:

        key = record_key(old)
        new = new_lookup[key]

        assert old["question"] == new["question"]

        old_prompt = build_prompt(
            old["question"],
            old["retrieved_chunks"]
        )

        new_prompt = build_prompt(
            new["question"],
            new["retrieved_chunks"]
        )

        new_hash = prompt_hash(new_prompt)

        if key in completed:
            assert completed[key]["prompt_hash"] == new_hash
            print("Already completed:", key)
            continue

        reused = old_prompt == new_prompt

        if reused:

            answer = old["generated_answer"]
            original_latency = old["generation_seconds"]
            new_latency = None

            print("Reusing:", key, flush=True)

        else:

            print("Regenerating:", key, flush=True)

            start = time.perf_counter()

            answer = generate_answer(
                new["question"],
                new["retrieved_chunks"]
            )

            new_latency = round(
                time.perf_counter() - start, 3
            )

            original_latency = None

            print("Generated:", answer)
            print("Generation time:", new_latency)

        result = {
            **new,
            "experiment_version": "v2",
            "model": MODEL_NAME,
            "gold_answer": old["gold_answer"],
            "gold_text": old["gold_text"],
            "gold_source": old["gold_source"],
            "generated_answer": answer,
            "prompt_hash": new_hash,
            "answer_reused": reused,
            "generation_seconds": (
                original_latency
                if reused else new_latency
            ),
            "original_generation_seconds": (
                original_latency
            ),
            "new_generation_seconds": new_latency,
            "answer_correct": None,
            "answer_grounded": None,
            "abstained": (
                answer.strip().lower().rstrip(".")
                == "insufficient evidence"
            )
        }

        results.append(result)
        completed[key] = result

        save_results(results)

    counts = Counter(
        r["answer_reused"] for r in results
    )

    assert len(results) == 42
    assert len(completed) == 42

    print("\nRECONCILIATION COMPLETE")
    print("=" * 50)
    print("Total answers:", len(results))
    print("Reused answers:", counts[True])
    print("New answers:", counts[False])
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    reconcile_generation()
