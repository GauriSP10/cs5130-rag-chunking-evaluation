"""Unit tests for the chunkers and the remaining modules.

Embedding, web and model calls are replaced, and every file is written to a
temporary folder, so nothing in data/ changes. Only the BGE tokenizer is loaded.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import requests

import run_pipeline
from src import (create_evaluation_set, embedding, further_analysis, indexing,
                 reconcile_generation, run_evaluation)
from src.chunking import common, fixed, section, semantic

ROOT = Path(__file__).resolve().parents[1]
BODY = " ".join(["FastAPI validates every declared parameter."] * 20)
ARTICLE = f"<article><h1>Title</h1><p>{BODY}</p><h2>Second</h2><p>{BODY}</p><h2>Third</h2><p>short end</p></article>"


@pytest.fixture
def page(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(ARTICLE, encoding="utf-8")
    soup, text = common.load_document(path)
    return text, common.split_into_blocks(soup, text), common.token_offsets(text)


def fake_embeddings(texts):
    vectors = np.array([[1.0, i % 2] for i in range(len(texts))])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def write_lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")


def test_fixed_windows_overlap_and_reject_bad_settings():
    chunks = fixed.chunk_text(BODY, chunk_size=20, overlap=5)
    assert chunks[1]["start_token"] == chunks[0]["end_token"] - 5
    assert all(BODY[c["start"]:c["end"]] == c["text"] for c in chunks)
    with pytest.raises(ValueError):
        fixed.chunk_text(BODY, chunk_size=10, overlap=10)
    assert fixed.extract_text_from_html("<p>a</p><p>b</p>") == "a b"


def test_section_chunks_follow_headings(page):
    text, blocks, spans = page
    chunks = section.chunk_by_sections(text, blocks, spans, "page.html")
    assert [c["section_path"] for c in chunks] == ["Title", "Title > Second"]  # short third section merged
    assert all(c["text"] == text[c["start"]:c["end"]] for c in chunks)


def test_semantic_chunks_cover_the_page(monkeypatch, page):
    text, blocks, spans = page
    monkeypatch.setattr(semantic, "embed_passages", fake_embeddings)
    chunks = semantic.chunk_semantically(text, blocks, spans, "page.html", percentile=75)
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == len(text)


def test_long_block_is_split_and_oversized_chunk_rejected(page):
    text, blocks, spans = page
    pieces = common.split_oversized_blocks(blocks, text, spans, max_tokens=90)
    assert len(pieces) > len(blocks)
    with pytest.raises(ValueError, match="limit"):
        common.validate_length({"chunk_id": "x", "text": BODY * 8})


def test_chunk_files_and_stats(tmp_path, capsys):
    record = {"source": "a.html", "start_token": 0, "end_token": 7}
    common.write_jsonl([record], tmp_path / "out" / "c.jsonl")
    assert json.loads((tmp_path / "out" / "c.jsonl").read_text(encoding="utf-8")) == record
    common.print_stats("demo", [record])
    assert "demo: 1 chunks" in capsys.readouterr().out


def test_index_saves_one_vector_per_chunk(monkeypatch, tmp_path):
    write_lines(tmp_path / "fixed_chunks.jsonl", [{"text": "a"}, {"text": "b"}])
    monkeypatch.setattr(indexing, "CHUNKS_DIR", tmp_path)
    monkeypatch.setattr(indexing, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(indexing, "embed_passages", fake_embeddings)
    indexing.build_index("fixed")
    assert np.load(tmp_path / "index" / "fixed.npy").shape == (2, 2)


def test_query_is_embedded_with_the_retrieval_prefix(monkeypatch):
    seen = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            seen.extend(texts)
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embedding, "get_model", lambda: FakeModel())
    assert list(embedding.embed_query("why?")) == [1.0, 0.0]
    assert seen == [embedding.QUERY_PREFIX + "why?"]


def test_retrieval_evaluation_summarises_and_saves(monkeypatch, tmp_path):
    hit = {"source": "a.html", "start": 0, "end": 10}
    question = {"question_id": "q1", "question": "?", "source": "a.html", "gold_start": 2, "gold_end": 5}

    class FakeRetriever:
        def __init__(self, strategy):
            pass

        def search(self, query, k):
            return [hit]

    monkeypatch.setattr(run_evaluation, "Retriever", FakeRetriever)
    monkeypatch.setattr(run_evaluation, "RESULTS_DIR", tmp_path)
    summary = run_evaluation.summarize_results(run_evaluation.evaluate_strategy("fixed", [question]))
    assert summary["hit_rate_at_1"] == 1 and summary["mrr_at_5"] == 1
    run_evaluation.save_results(summary, "s.json")
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8")) == summary


def test_gold_evidence_must_appear_exactly_once(monkeypatch, tmp_path):
    (tmp_path / "a.html").write_text("<article><p>alpha beta beta</p></article>", encoding="utf-8")
    monkeypatch.setattr(create_evaluation_set, "PROCESSED_DIR", tmp_path)
    record = create_evaluation_set.create_question("q1", "?", "a.html", "answer", "alpha")
    assert (record["gold_start"], record["gold_end"]) == (0, 5)
    with pytest.raises(ValueError):
        create_evaluation_set.find_gold_evidence("a.html", "beta")


def test_reconciliation_reuses_only_identical_prompts(monkeypatch, tmp_path):
    keys = [(s, f"q{i}") for s in ("fixed", "section", "semantic") for i in range(50)]
    retrieval = [{"strategy": s, "question_id": q, "question": "?",
                  "retrieved_chunks": [{"source": "a", "text": "same"}]} for s, q in keys]
    old = [{**r, "model": reconcile_generation.MODEL_NAME, "generated_answer": "old", "generation_seconds": 1.0,
            "gold_answer": "g", "gold_text": "t", "gold_source": "a"} for r in retrieval[:42]]
    retrieval[0] = {**retrieval[0], "retrieved_chunks": [{"source": "a", "text": "changed"}]}
    for name, data in (("old.json", old), ("new.json", retrieval)):
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(reconcile_generation, "V1_PATH", tmp_path / "old.json")
    monkeypatch.setattr(reconcile_generation, "V2_RETRIEVAL_PATH", tmp_path / "new.json")
    monkeypatch.setattr(reconcile_generation, "OUTPUT_PATH", tmp_path / "v2" / "out.json")
    monkeypatch.setattr(reconcile_generation, "generate_answer", lambda q, h: "Insufficient evidence.")

    reconcile_generation.reconcile_generation()
    out = reconcile_generation.load_json(tmp_path / "v2" / "out.json")
    assert [r["answer_reused"] for r in out].count(False) == 1 and out[0]["abstained"] is True


def test_confidence_intervals_compare_every_pair(monkeypatch, tmp_path):
    rows = [{"strategy": s, "question_id": f"q{i}", **{m: int(s != "fixed") for m in further_analysis.METRICS}}
            for s in ("fixed", "section") for i in range(4)]
    result = further_analysis.confidence_intervals(rows)
    assert result["num_questions"] == 4 and all(d["excludes_zero"] for d in result["differences"])
    monkeypatch.setattr(further_analysis, "OUTPUT_DIR", tmp_path / "further")
    further_analysis.save(result, "ci.json")
    assert (tmp_path / "further" / "ci.json").is_file()


def test_ingestion_saves_every_page(monkeypatch, tmp_path):
    class Page:
        text = "<article>x</article>"

        def raise_for_status(self):
            pass

    (tmp_path / "data" / "raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: Page())
    runpy.run_path(str(ROOT / "src" / "ingestion.py"))
    assert len(list((tmp_path / "data" / "raw").glob("*.html"))) == 7


def test_inspect_document_prints_page_text(monkeypatch, tmp_path, capsys):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "a.html").write_text("<article><p>visible words</p></article>",
                                                            encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect", "a.html"])
    runpy.run_path(str(ROOT / "src" / "inspect_document.py"), run_name="__main__")
    assert "visible words" in capsys.readouterr().out


def test_pipeline_main_reports_success_and_failure(monkeypatch, capsys):
    monkeypatch.setattr(run_pipeline, "run", lambda download, generate: None)
    assert run_pipeline.main([]) == 0

    def fail(download, generate):
        raise run_pipeline.PipelineError("broken stage")

    monkeypatch.setattr(run_pipeline, "run", fail)
    assert run_pipeline.main([]) == 1
    assert "broken stage" in capsys.readouterr().err


def test_gold_validation_passes_on_the_stored_pages():
    run_pipeline.validate_gold_evidence()
