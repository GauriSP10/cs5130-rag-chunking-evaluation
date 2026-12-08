"""Section-aware chunking: chunk boundaries follow the page's heading structure.

Rules:
  * A new h1/h2/h3 heading starts a new chunk, so each chunk covers one section.
  * A heading directly followed by another heading (e.g. h2 then h3) stays
    together with the content that follows, so no chunk is a bare title.
  * A section longer than MAX_CONTENT_TOKENS is split between blocks, never inside
    one, so a code example stays together with its explanation. (Only a
    single block longer than MAX_CONTENT_TOKENS is cut, see split_oversized_blocks.)
  * A section shorter than MIN_TOKENS is merged into the chunk before it,
    and then takes that chunk's section path.
  * Each chunk records its `section_path`, e.g. "Query Parameters > Defaults".

Usage (from the project root): python -m src.chunking.section
"""
from src.chunking.common import (
    CHUNKS_DIR, MAX_CONTENT_TOKENS, MIN_TOKENS, PROCESSED_DIR, build_chunks, load_document,
    merge_small_groups, print_stats, run_length_in_tokens, split_into_blocks,
    split_oversized_blocks, token_offsets, write_jsonl,
)


def chunk_by_sections(text, blocks, spans, source,
                      min_tokens=MIN_TOKENS, max_tokens=MAX_CONTENT_TOKENS):
    """Group blocks into section chunks and return them as chunk records."""
    blocks = split_oversized_blocks(blocks, text, spans, max_tokens)
    groups = []
    headings = {}          # heading level -> title of the section we are currently in
    current, path = [], ""  # blocks in the chunk being built, and its section path

    def flush():
        # Close the current chunk and start a new, empty one.
        nonlocal current
        if current:
            groups.append({"blocks": current, "section_path": path})
        current = []

    def has_body():
        return any(b["level"] == 0 for b in current)

    for block in blocks:
        if block["level"]:
            # New section: close the previous chunk unless it is only headings so far.
            if has_body():
                flush()
            headings[block["level"]] = block["text"]
            for level in [l for l in headings if l > block["level"]]:
                del headings[level]
            path = " > ".join(headings[l] for l in sorted(headings))
        elif has_body() and run_length_in_tokens(spans, current + [block]) > max_tokens:
            flush()  # section too long: continue it in a new chunk with the same path
        current.append(block)
    flush()

    return build_chunks(text, spans, merge_small_groups(groups, spans, min_tokens, max_tokens), source)


if __name__ == "__main__":
    all_chunks = []
    for path in sorted(PROCESSED_DIR.glob("*.html")):
        soup, text = load_document(path)
        blocks = split_into_blocks(soup, text)
        all_chunks += chunk_by_sections(text, blocks, token_offsets(text), path.name)

    write_jsonl(all_chunks, CHUNKS_DIR / "section_chunks.jsonl")
    print_stats("section-aware", all_chunks)
