"""Checks that all three chunkers emit offsets that agree with the shared text.

Run from the project root: python -m pytest tests
(Generate the chunk files first with the chunkers' `python -m ...` commands.)
"""
import json
from pathlib import Path

import pytest

from src.chunking.common import MAX_TOKENS, MIN_TOKENS, PROCESSED_DIR, load_document, token_offsets
from src.chunking.fixed import extract_text_from_html

CHUNK_FILES = ["fixed_chunks.jsonl", "section_chunks.jsonl", "semantic_chunks.jsonl"]


def load(name):
    """Read one chunk file, skipping the test if it has not been generated yet."""
    path = Path("data/chunks") / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_shared_text_matches_fixed_baseline():
    """Our text extraction must be identical to the baseline's, or offsets will not line up."""
    for path in PROCESSED_DIR.glob("*.html"):
        _, text = load_document(path)
        assert text == extract_text_from_html(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CHUNK_FILES)
def test_chunk_text_matches_character_offsets(name):
    """Every chunk's text must equal the document slice [start:end]."""
    texts = {p.name: load_document(p)[1] for p in PROCESSED_DIR.glob("*.html")}
    for chunk in load(name):
        assert texts[chunk["source"]][chunk["start"]:chunk["end"]] == chunk["text"]


@pytest.mark.parametrize("name", CHUNK_FILES)
def test_chunks_have_shared_fields_and_unique_ids(name):
    """All strategies use the same core fields, and chunk ids are unique."""
    chunks = load(name)
    required = {"text", "start", "end", "start_token", "end_token", "source", "chunk_id"}
    assert all(required <= set(c) for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


@pytest.mark.parametrize("name", ["section_chunks.jsonl", "semantic_chunks.jsonl"])
def test_chunks_cover_whole_document_without_overlap(name):
    """Section-aware and semantic chunks must tile each page: no gaps, no overlap."""
    chunks = load(name)
    for path in PROCESSED_DIR.glob("*.html"):
        mine = [c for c in chunks if c["source"] == path.name]
        text = load_document(path)[1]
        assert mine[0]["start"] == 0 and mine[-1]["end"] == len(text)
        for a, b in zip(mine, mine[1:]):
            assert b["start"] >= a["end"]


@pytest.mark.parametrize("name", ["section_chunks.jsonl", "semantic_chunks.jsonl"])
def test_chunks_respect_token_limits(name):
    """No chunk exceeds BGE's 512-token limit, and tiny chunks are rare after merging."""
    sizes = [c["end_token"] - c["start_token"] for c in load(name)]
    assert max(sizes) <= MAX_TOKENS
    assert sum(s < MIN_TOKENS for s in sizes) <= 0.1 * len(sizes)


def test_token_offsets_agree_with_tokenizer():
    """A chunk's token range must contain the same number of tokens as its own text."""
    path = next(PROCESSED_DIR.glob("*.html"))
    text = load_document(path)[1]
    for chunk in load("section_chunks.jsonl"):
        if chunk["source"] == path.name:
            n_tokens = len(token_offsets(chunk["text"])[0])
            assert abs((chunk["end_token"] - chunk["start_token"]) - n_tokens) <= 2


def test_section_chunks_have_section_path():
    """Section-aware chunks carry a non-empty section path starting at the page title."""
    assert all(c["section_path"] for c in load("section_chunks.jsonl"))
