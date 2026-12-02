"""Top-k retrieval over a chunking strategy's index.

The embedding model and TOP_K are the same for every strategy, so only the
chunking differs between runs.

Usage (from the project root): python -m src.retrieval "your question here"
"""
import sys

import numpy as np

from src.embedding import embed_query
from src.indexing import INDEX_DIR, STRATEGIES, load_chunks

TOP_K = 5


class Retriever:
    """Searches the index built for one chunking strategy."""

    def __init__(self, strategy):
        self.strategy = strategy
        self.chunks = load_chunks(strategy)
        self.vectors = np.load(INDEX_DIR / f"{strategy}.npy")

    def search(self, query, k=TOP_K):
        """Return the k most similar chunks, best first, each with 'rank' and 'score' added."""
        # Vectors are unit length, so the dot product is the cosine similarity.
        scores = self.vectors @ embed_query(query)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "rank": rank + 1, "score": float(scores[i])}
                for rank, i in enumerate(top)]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How do I declare an optional query parameter?"
    print(f"Q: {question}\n")
    for strategy in STRATEGIES:
        print(f"[{strategy}]")
        for hit in Retriever(strategy).search(question, k=3):
            label = hit.get("section_path", "")
            print(f"  {hit['rank']}. {hit['chunk_id']} score={hit['score']:.3f} "
                  f"tokens={hit['end_token'] - hit['start_token']} {label}")
        print()
