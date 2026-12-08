"""Helpers shared by the section-aware and semantic chunkers.

The key rule: every chunker works on the SAME text as the fixed-size baseline,
BeautifulSoup(html).get_text(" ", strip=True), and tokenizes it with the same
BGE tokenizer. That keeps character and token offsets comparable across all
three strategies, so gold-evidence spans can be matched against any of them.

Run the chunkers from the project root, e.g. `python -m src.chunking.section`.
"""
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

from bs4 import BeautifulSoup
from transformers import AutoTokenizer

from src.embedding import MODEL_NAME

PROCESSED_DIR = Path("data/processed")
CHUNKS_DIR = Path("data/chunks")

# Size limits shared by the section-aware and semantic chunkers.
MAX_TOKENS = 512   # BGE's input limit, INCLUDING the special tokens it adds
MIN_TOKENS = 64    # smaller chunks are merged into a neighbour

# Only h1-h3 count as section boundaries; h4 and deeper are treated as body text.
HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Room left for chunk text once [CLS] and [SEP] are added (512 - 2 = 510).
MAX_CONTENT_TOKENS = MAX_TOKENS - tokenizer.num_special_tokens_to_add()


def load_document(path):
    """Read one processed HTML file; return (soup, text) where text is the shared chunking text."""
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8"), "html.parser")
    return soup, soup.get_text(" ", strip=True)


def split_into_blocks(soup, text):
    """Split the article into its top-level blocks (heading, paragraph, code, admonition...).

    Each block records where it sits in `text` (start/end character offsets) and
    its heading level (0 for non-headings). Blocks are the smallest units the
    chunkers ever cut between, so code examples are never split in the middle.
    """
    blocks, cursor = [], 0
    for element in soup.find("article").find_all(recursive=False):
        piece = element.get_text(" ", strip=True)
        if not piece:
            continue
        start = text.find(piece, cursor)
        if start == -1:
            raise ValueError(f"Could not locate <{element.name}> block in document text")
        cursor = start + len(piece)
        blocks.append({
            "text": piece,
            "start": start,
            "end": cursor,
            "level": HEADING_LEVELS.get(element.name, 0),
        })
    return blocks


def token_offsets(text):
    """Tokenize `text` once; return (token_starts, token_ends) as character offsets."""
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    return [o[0] for o in offsets], [o[1] for o in offsets]


def char_range_to_tokens(spans, start, end):
    """Convert a character range [start, end) into a token range [start_token, end_token)."""
    token_starts, token_ends = spans
    return bisect_right(token_ends, start), bisect_left(token_starts, end)


def make_chunk(text, spans, blocks, source, index, **extra):
    """Build one chunk record from a run of consecutive blocks.

    Uses the same fields as the fixed-size baseline (text, start, end,
    start_token, end_token, source, chunk_id) plus any `extra` fields.
    """
    start, end = blocks[0]["start"], blocks[-1]["end"]
    start_token, end_token = char_range_to_tokens(spans, start, end)
    return {
        "text": text[start:end],
        "start": start,
        "end": end,
        "start_token": start_token,
        "end_token": end_token,
        "source": source,
        "chunk_id": f"{Path(source).stem}_{index}",
        **extra,
    }


def run_length_in_tokens(spans, blocks):
    """Number of tokens covered by a run of consecutive blocks."""
    start_token, end_token = char_range_to_tokens(spans, blocks[0]["start"], blocks[-1]["end"])
    return end_token - start_token


def split_oversized_blocks(blocks, text, spans, max_tokens=MAX_CONTENT_TOKENS):
    """Cut any block longer than the token limit into smaller pieces.

    This only triggers for a few very long code examples. Without it the
    embedding model would silently truncate those chunks. Pieces are a little
    under the limit to leave room for a heading that may be attached to them.
    """
    piece_size = max_tokens - 64
    result = []
    for block in blocks:
        first, last = char_range_to_tokens(spans, block["start"], block["end"])
        if last - first <= max_tokens:
            result.append(block)
            continue
        token_starts, token_ends = spans
        for s in range(first, last, piece_size):
            e = min(s + piece_size, last)
            start = block["start"] if s == first else token_starts[s]
            end = block["end"] if e == last else token_ends[e - 1]
            result.append({**block, "text": text[start:end], "start": start, "end": end})
    return result


def merge_small_groups(groups, spans, min_tokens=MIN_TOKENS, max_tokens=MAX_CONTENT_TOKENS):
    """Fold groups smaller than `min_tokens` into the group before them.

    Tiny chunks (a lone "Tip" or "Recap") retrieve poorly, so they are merged
    into the previous chunk as long as the result stays under `max_tokens`.
    Each group is a dict with a "blocks" list plus any extra chunk fields.
    """
    merged = []
    for group in groups:
        small = run_length_in_tokens(spans, group["blocks"]) < min_tokens
        if merged and small and run_length_in_tokens(
                spans, merged[-1]["blocks"] + group["blocks"]) <= max_tokens:
            merged[-1]["blocks"] = merged[-1]["blocks"] + group["blocks"]
        else:
            merged.append(group)
    return merged


def build_chunks(text, spans, groups, source):
    """Turn groups of blocks into numbered chunk records (extra group keys become fields)."""
    chunks = [
        make_chunk(text, spans, g["blocks"], source, i,
                   **{k: v for k, v in g.items() if k != "blocks"})
        for i, g in enumerate(groups)
    ]
    for chunk in chunks:
        validate_length(chunk)
    return chunks


def validate_length(chunk):
    """Fail loudly if a chunk, tokenized as the model will see it, is over the limit."""
    length = len(tokenizer(chunk["text"])["input_ids"])  # includes special tokens
    if length > MAX_TOKENS:
        raise ValueError(f"{chunk['chunk_id']} has {length} tokens, limit is {MAX_TOKENS}")


def write_jsonl(chunks, path):
    """Write chunk records to a JSONL file (one JSON object per line)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")


def print_stats(name, chunks):
    """Print chunk counts per document and overall token-size statistics."""
    per_doc = {}
    for c in chunks:
        per_doc.setdefault(c["source"], []).append(c["end_token"] - c["start_token"])
    for source, sizes in sorted(per_doc.items()):
        print(f"  {source}: {len(sizes)} chunks")
    sizes = sorted(s for v in per_doc.values() for s in v)
    print(f"{name}: {len(sizes)} chunks | tokens min {sizes[0]}, "
          f"median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
