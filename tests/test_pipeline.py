"""Tests for the pipeline runner, preprocessing, retrieval and answer generation.

No model downloads, network access or Ollama are needed: those calls are replaced.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import requests

import run_pipeline
from src import generation, retrieval, run_generation

ROOT = Path(__file__).resolve().parents[1]
HIT = {"source": "a.html", "text": "Path parameters are typed."}


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_stages_run_in_order_and_optional_stages_are_off_by_default():
    names = [name for name, _ in run_pipeline.build_stages()]
    assert names[0] == "preprocess"
    assert names.index("validate gold evidence") < names.index("build indexes")
    assert "download pages" not in names and "generate answers" not in names
    full = [name for name, _ in run_pipeline.build_stages(download=True, generate=True)]
    assert full[0] == "download pages" and full[-1] == "generate answers"


def test_pipeline_stops_at_first_failing_stage():
    seen = []

    def runner(arguments):
        seen.append(arguments[0])
        if arguments[0] == "src.chunking.section":
            raise run_pipeline.PipelineError("boom")

    with pytest.raises(run_pipeline.PipelineError, match="chunk: section-aware"):
        run_pipeline.run(runner=runner, validator=lambda: None)
    assert seen[-1] == "src.chunking.section"


def test_unreachable_ollama_gives_clear_error(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(run_pipeline.requests, "get", refuse)
    with pytest.raises(run_pipeline.PipelineError, match="not reachable"):
        run_pipeline.check_ollama()


def test_missing_model_gives_clear_error(monkeypatch):
    monkeypatch.setattr(run_pipeline.requests, "get", lambda *a, **k: FakeResponse({"models": []}))
    with pytest.raises(run_pipeline.PipelineError, match="ollama pull"):
        run_pipeline.check_ollama()


def test_bad_gold_spans_are_reported():
    questions = [
        {"question_id": "ok", "source": "a.html", "gold_start": 0, "gold_end": 4, "gold_text": "Path"},
        {"question_id": "moved", "source": "a.html", "gold_start": 1, "gold_end": 5, "gold_text": "Path"},
    ]
    assert run_pipeline.find_bad_spans(questions, {"a.html": "Path parameters"}) == ["moved"]


def test_preprocessing_keeps_article_and_drops_header_links(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir()
    (tmp_path / "data" / "raw" / "a.html").write_text(
        '<nav>menu</nav><article><h1>Title<a class="headerlink">#</a></h1><img src="x"><p>Body</p></article>',
        encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "src" / "preprocessing.py")], cwd=tmp_path, check=True)
    cleaned = (tmp_path / "data" / "processed" / "a.html").read_text(encoding="utf-8")
    assert "Body" in cleaned
    assert "menu" not in cleaned and "headerlink" not in cleaned and "<img" not in cleaned


def test_retriever_ranks_by_similarity(monkeypatch, tmp_path):
    np.save(tmp_path / "fixed.npy", np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]]))
    monkeypatch.setattr(retrieval, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(retrieval, "load_chunks", lambda s: [{"chunk_id": i} for i in "abc"])
    monkeypatch.setattr(retrieval, "embed_query", lambda q: np.array([1.0, 0.0]))
    hits = retrieval.Retriever("fixed").search("q", k=2)
    assert [(h["chunk_id"], h["rank"]) for h in hits] == [("b", 1), ("c", 2)]


def test_generation_sends_evidence_and_fixed_settings(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return FakeResponse({"response": "  an answer \n"})

    monkeypatch.setattr(generation.requests, "post", fake_post)
    assert generation.generate_answer("What is typed?", [HIT]) == "an answer"
    assert HIT["text"] in sent["prompt"] and "Insufficient evidence" in sent["prompt"]
    assert sent["options"]["temperature"] == 0 and sent["options"]["seed"] == 42


def test_generation_refuses_to_overwrite_and_resume_skips_finished(monkeypatch, tmp_path):
    question = {"question_id": "q1", "question": "?", "gold_answer": "a", "gold_text": "t", "source": "a.html"}
    record = {"strategy": "fixed", "question_id": "q1", "retrieved_chunks": [HIT]}
    (tmp_path / "final_retrieval_results.json").write_text(json.dumps([record]), encoding="utf-8")
    monkeypatch.setattr(run_generation, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_generation, "load_questions", lambda dataset: {"q1": question})
    calls = []
    monkeypatch.setattr(run_generation, "generate_answer", lambda q, h: calls.append(q) or "Insufficient evidence.")

    run_generation.run_generation("final")
    saved = json.loads((tmp_path / "final_generation_results.json").read_text(encoding="utf-8"))
    assert saved[0]["abstained"] is True
    with pytest.raises(FileExistsError):
        run_generation.run_generation("final")
    run_generation.run_generation("final", resume=True)
    assert len(calls) == 1
