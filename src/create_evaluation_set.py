
from pathlib import Path

from src.chunking.common import load_document, write_jsonl


PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = Path("data/evaluation_questions.jsonl")


def find_gold_evidence(source, gold_text):
    """Locate an exact evidence passage in a source document."""
    _, text = load_document(PROCESSED_DIR / source)

    if not gold_text or text.count(gold_text) != 1:
        raise ValueError(
            f"Gold evidence must appear exactly once in {source}"
        )

    gold_start = text.find(gold_text)
    gold_end = gold_start + len(gold_text)

    return gold_start, gold_end


def create_question(question_id, question, source,
                    gold_answer, gold_text):
    """Create a complete evaluation question record."""

    gold_start, gold_end = find_gold_evidence(
        source, gold_text
    )

    return {
        "question_id": question_id,
        "question": question,
        "source": source,
        "gold_answer": gold_answer,
        "gold_text": gold_text,
        "gold_start": gold_start,
        "gold_end": gold_end
    }


if __name__ == "__main__":
    questions = [
        create_question(
            question_id="q001",
            question="What are three benefits of using "
                     "dependency injection in FastAPI?",
            source="dependencies.html",
            gold_answer="Sharing common logic, sharing "
                        "database connections, and enforcing "
                        "security, authentication and role "
                        "requirements.",
            gold_text=(
                "This is very useful when you need to: "
                "Have shared logic (the same code logic again and again). "
                "Share database connections. "
                "Enforce security, authentication, role requirements, etc."
            )
        ),
        create_question(
            question_id="q002",
            question="How does FastAPI convert and validate "
                     "query parameters declared with Python types?",
            source="query_params.html",
            gold_answer="Query parameters are originally strings. "
                        "FastAPI converts them to their declared "
                        "Python types and validates them.",
            gold_text=(
                'As they are part of the URL, they are "naturally" strings. '
                "But when you declare them with Python types "
                "(in the example above, as int ), "
                "they are converted to that type and validated against it."
            )
        ),
        create_question(
            question_id="q003",
            question="What happens if a boolean query parameter "
                     "receives an empty or unrecognized value?",
            source="query_params.html",
            gold_answer="FastAPI returns a 422 validation error.",
            gold_text=(
                "An empty value ( ?short= ) or an unrecognized "
                "value (for example, ?short=maybe ) produces "
                "a 422 validation error."
            )
        )
    ]

    write_jsonl(questions, OUTPUT_PATH)

    print(f"Saved {len(questions)} evaluation questions "
          f"to {OUTPUT_PATH}")
