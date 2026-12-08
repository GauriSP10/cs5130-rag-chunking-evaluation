
import pytest

from src.evaluation import (
    contains_gold_evidence,
    hit_rate_at_k,
    reciprocal_rank,
    evidence_coverage
)


@pytest.fixture
def question():
    return {
        "source": "example.html",
        "gold_start": 100,
        "gold_end": 200
    }


def make_chunk(start, end, source="example.html"):
    return {
        "source": source,
        "start": start,
        "end": end
    }


def test_complete_evidence(question):
    chunk = make_chunk(50, 250)
    assert contains_gold_evidence(chunk, question)


def test_exact_boundaries(question):
    chunk = make_chunk(100, 200)
    assert contains_gold_evidence(chunk, question)


def test_partial_evidence(question):
    chunk = make_chunk(100, 150)
    assert not contains_gold_evidence(chunk, question)


def test_wrong_source(question):
    chunk = make_chunk(50, 250, "other.html")
    assert not contains_gold_evidence(chunk, question)


def test_hit_rate(question):
    hits = [
        make_chunk(0, 50),
        make_chunk(50, 250)
    ]

    assert hit_rate_at_k(hits, question, 1) == 0
    assert hit_rate_at_k(hits, question, 2) == 1


def test_reciprocal_rank(question):
    hits = [
        make_chunk(0, 50),
        make_chunk(50, 250)
    ]

    assert reciprocal_rank(hits, question) == 0.5


def test_missing_evidence(question):
    hits = [make_chunk(0, 50)]

    assert hit_rate_at_k(hits, question, 5) == 0
    assert reciprocal_rank(hits, question) == 0.0
    assert evidence_coverage(hits, question, 5) == 0.0


def test_partial_coverage(question):
    hits = [make_chunk(100, 150)]

    assert evidence_coverage(hits, question, 5) == 0.5


def test_combined_coverage(question):
    hits = [
        make_chunk(100, 150),
        make_chunk(150, 200)
    ]

    assert evidence_coverage(hits, question, 5) == 1.0
    assert hit_rate_at_k(hits, question, 5) == 0


def test_overlapping_coverage(question):
    hits = [
        make_chunk(100, 170),
        make_chunk(140, 200)
    ]

    assert evidence_coverage(hits, question, 5) == 1.0


def test_wrong_source_coverage(question):
    hits = [make_chunk(100, 200, "other.html")]

    assert evidence_coverage(hits, question, 5) == 0.0


def test_empty_retrieval(question):
    assert hit_rate_at_k([], question, 5) == 0
    assert reciprocal_rank([], question) == 0.0
    assert evidence_coverage([], question, 5) == 0.0


def test_invalid_gold_span():
    question = {
        "source": "example.html",
        "gold_start": 200,
        "gold_end": 100
    }

    with pytest.raises(ValueError):
        evidence_coverage([], question, 5)
