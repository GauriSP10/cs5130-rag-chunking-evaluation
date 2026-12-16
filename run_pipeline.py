"""Run the whole experiment with one command.

Stages: preprocess -> chunk (three strategies) -> validate gold evidence ->
index -> evaluate retrieval -> further analysis -> (optional) generate answers.

Usage (from anywhere):
    python run_pipeline.py              # rebuild from the stored HTML snapshots
    python run_pipeline.py --generate   # also run answer generation (needs Ollama)
    python run_pipeline.py --download   # first fetch the pages again from the web

Each stage runs as its own module. The pipeline stops at the first failure and
says which stage failed. `--generate` resumes from the saved answers, so answers
that already exist are never regenerated or overwritten.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = ROOT / "data" / "final_evaluation_questions.jsonl"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


class PipelineError(RuntimeError):
    """A problem that stops the pipeline, with a message meant for the user."""


def build_stages(download=False, generate=False):
    """Return the ordered (name, module arguments) stages. None means an in-process check."""
    stages = []
    if download:
        stages.append(("download pages", ["src.ingestion"]))
    stages += [
        ("preprocess", ["src.preprocessing"]),
        ("chunk: fixed-size", ["src.chunking.fixed"]),
        ("chunk: section-aware", ["src.chunking.section"]),
        ("chunk: semantic", ["src.chunking.semantic"]),
        ("validate gold evidence", None),
        ("build indexes", ["src.indexing"]),
        ("evaluate retrieval", ["src.run_evaluation", "--dataset", "final"]),
        ("further analysis", ["src.further_analysis"]),
    ]
    if generate:
        stages.append(("generate answers", ["src.run_generation", "--dataset", "final", "--resume"]))
    return stages


def check_inputs(download=False):
    """Fail early if the files the pipeline starts from are missing."""
    if not QUESTIONS_PATH.is_file():
        raise PipelineError(f"Missing question file: {QUESTIONS_PATH}")
    if not download and not list(RAW_DIR.glob("*.html")):
        raise PipelineError(f"No HTML snapshots in {RAW_DIR}. Run with --download.")


def check_ollama(url=OLLAMA_TAGS_URL, model="qwen2.5:7b"):
    """Fail early if answer generation cannot work."""
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        names = [m.get("name", "") for m in response.json().get("models", [])]
    except (requests.RequestException, ValueError) as error:
        raise PipelineError(f"Ollama is not reachable at {url}. Start it, then retry. ({error})") from error
    if model not in names:
        raise PipelineError(f"Model {model} is not installed. Run: ollama pull {model}")


def find_bad_spans(questions, texts):
    """Return the ids of questions whose gold text is not at the recorded offsets."""
    return [
        q["question_id"] for q in questions
        if texts.get(q["source"], "")[q["gold_start"]:q["gold_end"]] != q["gold_text"]
    ]


def validate_gold_evidence():
    """Stop if the pages no longer match the annotations (for example after --download)."""
    from src.chunking.common import load_document

    lines = QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    texts = {path.name: load_document(path)[1] for path in PROCESSED_DIR.glob("*.html")}
    bad = find_bad_spans(questions, texts)
    if bad:
        raise PipelineError(
            f"{len(bad)} gold spans no longer match the pages (e.g. {', '.join(bad[:3])}). "
            "Restore the stored snapshots with: git restore data/raw data/processed")
    print(f"All {len(questions)} gold spans match the processed pages.")


def run_module(arguments):
    """Run `python -m <module>` from the project root and raise if it fails."""
    result = subprocess.run([sys.executable, "-m", *arguments], cwd=ROOT)
    if result.returncode != 0:
        raise PipelineError(f"`python -m {' '.join(arguments)}` exited with code {result.returncode}.")


def run(download=False, generate=False, runner=run_module, validator=validate_gold_evidence):
    """Run every stage in order. `runner` and `validator` can be replaced in tests."""
    stages = build_stages(download, generate)
    for number, (name, arguments) in enumerate(stages, start=1):
        print(f"\n=== [{number}/{len(stages)}] {name} ===", flush=True)
        try:
            validator() if arguments is None else runner(arguments)
        except PipelineError as error:
            raise PipelineError(f"Stage '{name}' failed: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the chunking experiment end to end.")
    parser.add_argument("--download", action="store_true", help="fetch the FastAPI pages again first")
    parser.add_argument("--generate", action="store_true", help="also generate answers with Ollama")
    args = parser.parse_args(argv)
    try:
        if sys.version_info < (3, 10):
            raise PipelineError("Python 3.10 or newer is required.")
        check_inputs(args.download)
        if args.generate:
            check_ollama()
        run(args.download, args.generate)
    except PipelineError as error:
        print(f"\nPipeline stopped. {error}", file=sys.stderr)
        return 1
    print("\nPipeline finished. Results are in data/results/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
