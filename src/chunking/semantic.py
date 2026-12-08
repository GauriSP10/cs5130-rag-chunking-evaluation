"""Semantic chunking: boundaries go where adjacent content stops being similar.

Method:
  1. Split each page into blocks (paragraphs, code examples, headings...).
  2. Embed every block with the shared BGE model.
  3. Compute the cosine similarity between each pair of neighbouring blocks.
  4. Start a new chunk where similarity falls below a threshold, set as a
     percentile of that page's own similarities. A lower percentile means
     fewer, larger chunks.
  Headings are NOT used as boundaries here, so this strategy differs from the
  section-aware one. Chunks are kept between MIN_TOKENS and MAX_CONTENT_TOKENS.

Usage (from the project root):
  python -m src.chunking.semantic                    # default percentile
  python -m src.chunking.semantic --percentile 40    # try another threshold
"""
import argparse

import numpy as np

from src.chunking.common import (
    CHUNKS_DIR, MAX_CONTENT_TOKENS, MIN_TOKENS, PROCESSED_DIR, build_chunks, load_document,
    merge_small_groups, print_stats, run_length_in_tokens, split_into_blocks,
    split_oversized_blocks, token_offsets, write_jsonl,
)
from src.embedding import embed_passages

PERCENTILE = 25    # boundary where similarity is in the lowest 25% for the page


def chunk_semantically(text, blocks, spans, source, percentile=PERCENTILE,
                       min_tokens=MIN_TOKENS, max_tokens=MAX_CONTENT_TOKENS):
    """Group neighbouring blocks by embedding similarity and return chunk records.

    A cut is made at a similarity dip only once the chunk has `min_tokens`, and
    always before it would pass `max_tokens`. A short final chunk is merged back.
    """
    blocks = split_oversized_blocks(blocks, text, spans, max_tokens)
    embeddings = embed_passages([b["text"] for b in blocks])
    # similarity[i] = cosine similarity between block i and block i + 1
    similarity = (embeddings[:-1] * embeddings[1:]).sum(axis=1)
    threshold = np.percentile(similarity, percentile)

    groups, current = [], [blocks[0]]
    for i, block in enumerate(blocks[1:]):
        too_long = run_length_in_tokens(spans, current + [block]) > max_tokens
        topic_shift = (similarity[i] < threshold
                       and run_length_in_tokens(spans, current) >= min_tokens)
        if too_long or topic_shift:
            groups.append({"blocks": current})
            current = []
        current.append(block)
    groups.append({"blocks": current})

    return build_chunks(text, spans, merge_small_groups(groups, spans, min_tokens, max_tokens), source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--percentile", type=float, default=PERCENTILE)
    args = parser.parse_args()

    all_chunks = []
    for path in sorted(PROCESSED_DIR.glob("*.html")):
        soup, text = load_document(path)
        blocks = split_into_blocks(soup, text)
        all_chunks += chunk_semantically(text, blocks, token_offsets(text), path.name,
                                         percentile=args.percentile)

    write_jsonl(all_chunks, CHUNKS_DIR / "semantic_chunks.jsonl")
    print_stats(f"semantic (percentile={args.percentile})", all_chunks)
