"""Build one embedding index per chunking strategy.

Each index is a (n_chunks, dim) array of unit-length vectors saved next to the
chunk file's order, so row i of the index is line i of the chunk JSONL. With
about 100 chunks per strategy, a plain numpy array is all the index we need.

Usage (from the project root): python -m src.indexing
"""
import json
from pathlib import Path

import numpy as np

from src.embedding import embed_passages

CHUNKS_DIR = Path("data/chunks")
INDEX_DIR = Path("data/index")

# Strategy name -> chunk file. Every strategy uses the same embedding model.
STRATEGIES = {
    "fixed": "fixed_chunks.jsonl",
    "section": "section_chunks.jsonl",
    "semantic": "semantic_chunks.jsonl",
}


def load_chunks(strategy):
    """Load a strategy's chunk records from its JSONL file."""
    path = CHUNKS_DIR / STRATEGIES[strategy]
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_index(strategy):
    """Embed a strategy's chunks and save the vectors to data/index/<strategy>.npy."""
    chunks = load_chunks(strategy)
    vectors = embed_passages([c["text"] for c in chunks])
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / f"{strategy}.npy", vectors)
    print(f"{strategy}: indexed {len(chunks)} chunks, vector size {vectors.shape[1]}")


if __name__ == "__main__":
    for name in STRATEGIES:
        build_index(name)
