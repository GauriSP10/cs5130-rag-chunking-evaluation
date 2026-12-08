## Dataset / Document Corpus

This project uses a bounded subset of the official FastAPI Tutorial/User Guide as the document corpus.

The corpus consists of seven documentation topics:

1. [Path Parameters](https://fastapi.tiangolo.com/tutorial/path-params/)
2. [Query Parameters](https://fastapi.tiangolo.com/tutorial/query-params/)
3. [Request Body](https://fastapi.tiangolo.com/tutorial/body/)
4. [Dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/)
5. [Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/)
6. [Security - First Steps](https://fastapi.tiangolo.com/tutorial/security/first-steps/)
7. [Testing](https://fastapi.tiangolo.com/tutorial/testing/)

Each page will initially be treated as one source document before applying the different chunking strategies.

To make the experiment reproducible, a fixed snapshot of the source documentation will be stored locally in the repository rather than relying on the live documentation during experiments.

## Chunking, indexing and retrieval

All three chunkers read `data/processed/*.html`, work on the same text
(`BeautifulSoup(html).get_text(" ", strip=True)`) and tokenize with the
`BAAI/bge-small-en-v1.5` tokenizer, so character and token offsets are
comparable across strategies. Each chunk record has `text`, `start`, `end`
(characters), `start_token`, `end_token`, `source` and `chunk_id`;
section-aware chunks also have `section_path`.

| Strategy | Code | Output |
|---|---|---|
| Fixed-size (256 tokens, 32 overlap) | `src/chunking/fixed.py` | `data/chunks/fixed_chunks.jsonl` |
| Section-aware (heading boundaries) | `src/chunking/section.py` | `data/chunks/section_chunks.jsonl` |
| Semantic (embedding-similarity boundaries) | `src/chunking/semantic.py` | `data/chunks/semantic_chunks.jsonl` |

Section-aware and semantic chunks hold at most 510 content tokens (512 with the
model's two special tokens) and chunks under 64 tokens are merged where possible.
Indexing embeds every strategy with the same model and stores the vectors in
`data/index/`; retrieval is exact cosine search over those vectors (top-5).

Run from the project root:

```
python -m src.chunking.section
python -m src.chunking.semantic --percentile 25
python -m src.indexing
python -m src.retrieval "How do I declare an optional query parameter?"
python -m pytest tests
```
