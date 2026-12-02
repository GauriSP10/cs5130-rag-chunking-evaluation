"""Single embedding model shared by the semantic chunker and by retrieval.

Every strategy is embedded with the same model so that differences in
retrieval quality come from chunking, not from the embedder.
"""
import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# BGE models expect this prefix on search queries (not on passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None


def get_model():
    """Load the embedding model once and reuse it on later calls."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_passages(texts):
    """Embed passages (chunks or blocks) as unit-length vectors, shape (n, dim).

    Unit length means a dot product between two vectors is their cosine similarity.
    """
    return np.asarray(
        get_model().encode(texts, normalize_embeddings=True, batch_size=32)
    )


def embed_query(query):
    """Embed one search query (with the BGE query prefix) as a unit-length vector."""
    return embed_passages([QUERY_PREFIX + query])[0]
