
# Evaluating Chunking Strategies for Evidence-Grounded Question Answering

**Authors:** Gauri Prabhakar and Jackline Munene  
**Course:** CS 5130 — Applied Programming & Data Processing for AI  
**Institution:** Northeastern University  
**Semester:** Fall 2026

## 1. Project Overview

Retrieval-Augmented Generation (RAG) combines information retrieval with large language models to generate answers grounded in external documents.

This project investigates how document chunking strategies affect retrieval quality and downstream answer accuracy in evidence-grounded question answering.

We compare three chunking strategies:

- Fixed-size chunking (baseline)
- Section-aware chunking
- Semantic chunking

All three strategies use the same document corpus, embedding model, retrieval configuration, language model, generation prompt, and evaluation questions.

### Research Question

How do document chunking strategies affect retrieval quality and final-answer accuracy in evidence-grounded question answering?

### Key Findings

- Semantic chunking achieved the highest MRR@5 of 0.7503, approximately 15% higher than the fixed-size baseline.
- Section-aware and semantic chunking achieved a Hit Rate@5 of 90%, compared with 80% for fixed-size chunking.
- Fixed-size chunking achieved the highest observed strict answer accuracy of 92.86%.
- Improved retrieval performance did not consistently translate into improved answer accuracy.
- Generation failures occurred even when the complete annotated supporting evidence was retrieved.

These findings are descriptive results from a bounded technical-documentation benchmark. In a paired bootstrap, every 95% interval for a gap between two strategies includes zero.

**Live app (nothing to install):** https://ragchunkingeval.streamlit.app/

<a href="https://ragchunkingeval.streamlit.app/"><img src="assets/app_qr.png" alt="QR code for the live app" width="160"></a>

## 2. System Architecture

```mermaid
flowchart TD
    A[FastAPI Documentation: 7 HTML Pages]
    B[Document Ingestion]
    C[HTML Preprocessing]
    D[Fixed-size Chunking]
    E[Section-aware Chunking]
    F[Semantic Chunking]
    G[BGE Embedding Model]
    H[Strategy-specific NumPy Vector Indexes]
    Q[Evaluation Question]
    QE[Query Embedding]
    R[Top-5 Cosine Similarity Retrieval]
    P[Evidence-constrained Prompt]
    L[Qwen2.5:7B via Ollama]
    O[Generated Answer]
    REF[Gold Answers and Evidence Spans]
    V[Retrieval and Generation Evaluation]
    DASH[Streamlit Evaluation Dashboard]

    A --> B --> C
    C --> D
    C --> E
    C --> F

    D --> G
    E --> G
    F --> G

    G --> H
    Q --> QE --> R
    H --> R

    Q --> P
    R --> P --> L --> O
    R --> V
    O --> V
    REF --> V
    V --> DASH
```

The three chunking strategies independently process the same canonical document text. Each strategy maintains a separate vector index.

Gold reference answers and evidence annotations are used only for evaluation and are not provided to the generation model.

## 3. Dataset / Document Corpus

This project uses a bounded subset of the official FastAPI Tutorial/User Guide.

The corpus consists of seven documentation topics:

1. [Path Parameters](https://fastapi.tiangolo.com/tutorial/path-params/)
2. [Query Parameters](https://fastapi.tiangolo.com/tutorial/query-params/)
3. [Request Body](https://fastapi.tiangolo.com/tutorial/body/)
4. [Dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/)
5. [Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/)
6. [Security - First Steps](https://fastapi.tiangolo.com/tutorial/security/first-steps/)
7. [Testing](https://fastapi.tiangolo.com/tutorial/testing/)

Fixed HTML snapshots are stored locally in the repository to ensure experiments do not depend on subsequent changes to the live documentation.

### Data Processing

The ingestion module downloads the source documentation into `data/raw/`.

The preprocessing module uses Beautiful Soup to extract the main article content and remove nonessential presentation elements. Processed HTML files are stored in `data/processed/`.

All three chunking strategies use the same canonical visible text:

```python
BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
```

The processed corpus contains 68,395 characters.

## 4. Chunking Strategies

All three chunkers read `data/processed/*.html` and use the tokenizer associated with `BAAI/bge-small-en-v1.5`.

This ensures that character and token offsets remain comparable across strategies.

### 4.1 Fixed-size Chunking

The baseline divides document text into windows of up to 256 content tokens with a 32-token overlap between adjacent chunks.

Boundaries are determined by token position rather than document structure or semantic relationships.

Advantages:

- Simple and computationally inexpensive.
- Predictable chunk sizes.
- Overlap preserves some neighboring context.

Limitations:

- Boundaries may interrupt sentences or code examples.
- Overlapping chunks duplicate some document content.

Implementation: `src/chunking/fixed.py`

### 4.2 Section-aware Chunking

Section-aware chunking uses the HTML document structure to establish chunk boundaries.

The implementation:

- Recognizes h1, h2, and h3 headings as section boundaries.
- Groups consecutive headings with their associated content.
- Splits long sections between content blocks where possible.
- Subdivides individual blocks that exceed the token limit.
- Merges short groups into preceding groups when permitted by the maximum token limit.
- Preserves hierarchical section paths as metadata.

Advantages:

- Preserves logical document structure.
- Retains section hierarchy.
- Groups related explanations and code examples where possible.

Limitations:

- Depends on the quality of document structure.
- Produces variable-sized chunks.
- Section boundaries do not always correspond to semantic boundaries.

Implementation: `src/chunking/section.py`

### 4.3 Semantic Chunking

Semantic chunking identifies topic changes using embedding similarity between adjacent document blocks.

The algorithm:

1. Divide processed HTML into top-level content blocks.
2. Subdivide oversized blocks.
3. Generate BGE embeddings for each block.
4. Calculate cosine similarity between neighboring block embeddings.
5. Calculate the 25th percentile of adjacent similarities for each document.
6. Introduce a boundary when similarity falls below that threshold and the current chunk satisfies the minimum target size.
7. Enforce the maximum content-token limit.
8. Merge short groups where possible and validate the resulting token lengths.

Because the embeddings are normalized, adjacent cosine similarities are calculated using their dot products:

```python
similarity = (
    embeddings[:-1] * embeddings[1:]
).sum(axis=1)

threshold = np.percentile(similarity, percentile)
```

The threshold is document-specific rather than a fixed global similarity value.

Headings are included as content blocks but do not independently determine semantic chunk boundaries.

Advantages:

- Detects changes in content similarity.
- Adapts the similarity threshold to each document.
- Does not depend exclusively on headings.

Limitations:

- Requires additional embedding computation during chunk construction.
- Results depend on the embedding model and percentile configuration.
- Produces variable-sized chunks.

Implementation: `src/chunking/semantic.py`

The final experiment uses the default 25th-percentile threshold. Formal development-set threshold optimization was not completed.

### 4.4 Chunking Configuration

| Property | Fixed-size | Section-aware | Semantic |
|---|---|---|---|
| Boundary selection | Token windows | HTML headings | Adjacent embedding similarity |
| Maximum content tokens | 256 | 510 | 510 |
| Target minimum tokens | N/A | 64 | 64 |
| Token overlap | 32 | None | None |
| Section hierarchy | No | Yes | No |
| Additional block embeddings | No | No | Yes |
| Similarity percentile | N/A | N/A | 25 |
| Total chunks | 89 | 75 | 92 |

Section-aware and semantic chunking reserve two positions for the embedding model's special tokens, resulting in a maximum of 510 content tokens and 512 total input tokens.

The minimum of 64 content tokens is a soft constraint because small chunks cannot always be merged without exceeding the maximum size.

### 4.5 Chunk Metadata

Each chunk record contains:

| Field | Description |
|---|---|
| `chunk_id` | Unique identifier within the strategy |
| `source` | Source document |
| `text` | Canonical chunk text |
| `start` | Starting character offset |
| `end` | Ending character offset, exclusive |
| `start_token` | Starting token offset |
| `end_token` | Ending token offset, exclusive |
| `section_path` | Hierarchical heading path, section-aware only |

Chunk records are stored in JSONL format.

## 5. Embedding, Indexing, and Retrieval

All strategies use the same embedding model:

- Model: `BAAI/bge-small-en-v1.5`
- Embedding dimension: 384
- Maximum input length: 512 tokens
- Normalized embeddings: Yes
- Similarity measure: Cosine similarity
- Retrieval depth: Top 5 chunks

Document embeddings are generated using Sentence Transformers and stored as separate NumPy indexes in `data/index/`.

At retrieval time, the query is embedded using the same model. Cosine similarity is calculated against the indexed chunk vectors, and the five highest-scoring chunks are returned.

Because vectors are normalized, cosine similarity can be calculated using the dot product.

The query embedding uses the BGE retrieval instruction prefix:

```text
Represent this sentence for searching relevant passages:
```

Implementation:

- `src/embedding.py`
- `src/indexing.py`
- `src/retrieval.py`

## 6. Answer Generation

The generation layer uses Qwen2.5:7B served locally through Ollama.

The model receives the question and the top-five retrieved passages, including their source document names.

The prompt instructs the model to:

- Answer using only the provided evidence.
- Avoid using outside knowledge.
- Provide concise and accurate answers.
- Respond with "Insufficient evidence." when the retrieved context does not support an answer.

### Generation Configuration

| Parameter | Value |
|---|---|
| Model | `qwen2.5:7b` |
| Temperature | 0 |
| Seed | 42 |
| Context window | 8192 tokens |
| Maximum generated tokens | 256 |
| Retrieval depth | 5 |
| Inference provider | Local Ollama |

Implementation: `src/generation.py`

## 7. Evaluation Methodology

### 7.1 Evaluation Datasets

Two separate datasets are provided.

| Dataset | Questions | Purpose |
|---|---:|---|
| Pilot | 3 | Validate the end-to-end pipeline |
| Final | 50 | Comparative retrieval evaluation |
| Final generation subset | 14 | Comparative answer-quality evaluation |

The final generation subset includes two questions per source document.

Each evaluation question includes a unique identifier, source document, reference answer, supporting evidence text, and evidence character offsets.

The questions and evidence annotations were constructed with AI assistance. Automated checks verified that annotated evidence matched the corresponding source text and character offsets.

### 7.2 Retrieval Metrics

Retrieval is evaluated using all 50 final questions across three strategies, resulting in 150 evaluations.

**Hit Rate@k**

The proportion of questions for which at least one of the top-k retrieved chunks contains the complete annotated evidence span.

Reported at k = 1, 3, and 5.

**Mean Reciprocal Rank (MRR@5)**

The average reciprocal rank of the first retrieved chunk containing the complete annotated evidence.

Questions without a complete evidence hit in the top five receive a reciprocal rank of zero.

**Evidence Coverage@5**

The proportion of unique annotated evidence characters covered collectively by the top-five retrieved chunks.

Overlapping characters are counted only once.

Unlike Hit Rate, evidence coverage can recognize supporting information distributed across multiple chunks.

The final implementation uses Hit Rate and evidence coverage rather than treating the initially proposed Recall@k as an interchangeable metric.

### 7.3 Generation Metrics

The 14-question generation subset is evaluated across all three strategies, producing 42 answer records.

**Strict Answer Accuracy**

- 1: Contains all essential concepts without material factual errors.
- 0: Incorrect, incomplete, or abstaining answer.

**Evidence Groundedness**

- 1: All substantive claims are supported by the retrieved evidence.
- 0: Contains unsupported or contradictory substantive claims.
- N/A: Abstains without making substantive factual claims.

**Abstention Rate**

The proportion of answers responding with "Insufficient evidence."

Abstentions count as incorrect for strict answer accuracy but are excluded from the groundedness denominator.

**Generation Latency**

Recorded elapsed time for each answer-generation request.

Generation quality annotations are AI-assisted, with targeted inspection of incorrect and borderline cases. They should not be interpreted as independent human annotation of all answers.

## 8. Experimental Results

The following results correspond to the corrected V2 implementation.

### 8.1 Retrieval Performance

50 questions per strategy.

| Metric | Fixed-size | Section-aware | Semantic |
|---|---:|---:|---:|
| Total chunks | 89 | 75 | 92 |
| Hit Rate@1 | 56.00% | 60.00% | **66.00%** |
| Hit Rate@3 | 72.00% | **82.00%** | **82.00%** |
| Hit Rate@5 | 80.00% | **90.00%** | **90.00%** |
| MRR@5 | 0.6523 | 0.7200 | **0.7503** |
| Evidence Coverage@5 | 89.31% | 91.76% | **91.80%** |

Semantic chunking achieved the highest retrieval ranking performance.

Section-aware and semantic chunking both improved Hit Rate@5 by 10 percentage points relative to fixed-size chunking.

### 8.2 Generation Performance

14 questions per strategy.

| Metric | Fixed-size | Section-aware | Semantic |
|---|---:|---:|---:|
| Correct answers | 13/14 | 11/14 | 12/14 |
| Strict answer accuracy | **92.86%** | 78.57% | 85.71% |
| Grounded answers | 13/14 | 12/13 | 12/13 |
| Groundedness | 92.86% | 92.31% | 92.31% |
| Abstention rate | 0.00% | 7.14% | 7.14% |

Across all strategies:

- 36 of 42 answers were scored as fully correct.
- 37 of 40 substantive answers were scored as fully grounded.
- Two answers abstained.

Fixed-size chunking achieved the highest observed answer accuracy despite achieving lower aggregate retrieval performance.

The generation subset is small, and these findings do not establish statistical superiority.

### 8.3 Qualitative Findings

| Question | Strategy | Observation |
|---|---|---|
| f003 | Section-aware | Partial evidence retrieval and incomplete answer |
| f015 | Section-aware | Incorrect code example despite complete retrieval |
| f032 | Semantic | Incomplete answer despite complete evidence coverage |
| f036 | Fixed-size | Contradiction of retrieved evidence |
| f036 | Section-aware / Semantic | Abstention despite complete evidence retrieval |
| f001 | Semantic | Correct core answer supported by an alternative passage |
| f018 | Fixed-size | Correct answer using evidence distributed across chunks |

These examples demonstrate why retrieval and generation performance should be evaluated independently.

## 9. Implementation Validation and Experiment Versioning

The initial V1 experiment identified one semantic chunk exceeding the embedding model's input limit when special tokens were included.

The implementation was subsequently corrected to reserve sufficient space for special tokens and validate the actual tokenized chunk length.

### Token-limit Validation

| Strategy | V1 maximum input tokens | V2 maximum input tokens |
|---|---:|---:|
| Fixed-size | 259 | 259 |
| Section-aware | 511 | 511 |
| Semantic | 514 | 511 |

All 256 V2 chunks satisfy the 512-token input limit.

The updated implementation passed all 29 unit tests that existed at that time.

### Prompt-based Answer Reuse

After correcting the chunking implementation:

1. All vector indexes were rebuilt.
2. All 150 final retrieval evaluations were repeated.
3. Complete generation prompts were compared between V1 and V2.
4. Answers were reused only when the complete prompt remained identical.
5. Changed prompts were regenerated under the same model configuration.

| Strategy | Reused answers | Regenerated answers |
|---|---:|---:|
| Fixed-size | 14 | 0 |
| Section-aware | 12 | 2 |
| Semantic | 11 | 3 |
| Total | 37 | 5 |

Both experimental versions are preserved in the repository.

The reconciliation script records answer reuse, prompt hashes, and historical versus new generation timing.

Recorded latency in the final dataset combines historical measurements and newly measured inference times. It is not an independently controlled V2 latency benchmark.

## 10. Repository Structure

```text
cs5130-rag-chunking-evaluation/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── chunks/
│   │   ├── fixed_chunks.jsonl
│   │   ├── section_chunks.jsonl
│   │   └── semantic_chunks.jsonl
│   ├── index/                    # Generated locally
│   ├── results/
│   │   ├── v1/
│   │   ├── v2/
│   │   ├── pilot_retrieval_results.json
│   │   ├── pilot_retrieval_summary.json
│   │   ├── pilot_generation_results.json
│   │   ├── final_retrieval_results.json
│   │   ├── final_retrieval_summary.json
│   │   └── final_generation_results.json
│   ├── evaluation_questions.jsonl
│   └── final_evaluation_questions.jsonl
├── src/
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── common.py
│   │   ├── fixed.py
│   │   ├── section.py
│   │   └── semantic.py
│   ├── ingestion.py
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── indexing.py
│   ├── retrieval.py
│   ├── create_evaluation_set.py
│   ├── inspect_document.py
│   ├── evaluation.py
│   ├── run_evaluation.py
│   ├── generation.py
│   ├── run_generation.py
│   ├── reconcile_generation.py
│   └── further_analysis.py
├── tests/
│   ├── test_chunking.py
│   ├── test_evaluation.py
│   ├── test_further_analysis.py
│   ├── test_pipeline.py
│   └── test_modules.py
├── .streamlit/
│   └── config.toml
├── app_pages/                    # Dashboard pages
├── assets/
├── run_pipeline.py               # One-command end-to-end run
├── dashboard.py
├── dashboard_data.py
├── requirements.txt
├── requirements-macos.txt
├── requirements-lock.txt
├── requirements-dashboard.txt
├── .gitignore
└── README.md
```

## 11. Installation and Setup

### 11.1 Prerequisites

- Python 3.10 recommended
- Git
- Ollama for local answer generation
- Internet access for the initial embedding and generation model downloads
- Sufficient memory and storage for the local models

The final experiments were executed using Python 3.10.13 on an Intel-based macOS computer.

### 11.2 Clone the Repository

```bash
git clone https://github.com/jmunen/cs5130-rag-chunking-evaluation.git

cd cs5130-rag-chunking-evaluation
```

All subsequent commands should be executed from the project root.

### 11.3 Create a Python Virtual Environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the exact versions last used to run the pipeline and tests (Python 3.12), install `requirements-lock.txt` instead. For Intel-based macOS systems, a pinned environment is also provided:

```bash
python -m pip install -r requirements-macos.txt
```

Use the requirements file appropriate for your platform. The macOS dependency versions reflect the environment used for the experiments and may not be suitable for other systems.

### 11.4 Install Ollama

Download and install Ollama from:

https://ollama.com/

Download the generation model:

```bash
ollama pull qwen2.5:7b
```

Verify installation:

```bash
ollama list
```

Ensure the Ollama service is running before executing generation experiments.

The generation layer uses the local Ollama API:

```text
http://localhost:11434/api/generate
```

No external LLM API key is required.

## 12. Running the Project

### Use the live app

To explore the results without installing anything, open https://ragchunkingeval.streamlit.app/ or scan the QR code at the top of this page. To run the experiment yourself, use the commands below.

### One command

```bash
python run_pipeline.py
```

This rebuilds everything from the stored HTML snapshots: preprocessing, all three chunkers, a check that every gold evidence span still matches its page, the indexes, retrieval evaluation and the further analysis. It stops at the first failing stage and says which one.

- `python run_pipeline.py --generate` also generates answers. It first checks that Ollama is running and the model is installed, and it keeps answers that already exist.
- `python run_pipeline.py --download` fetches the pages again first. If the live pages have changed, the gold span check stops the run; restore the snapshots with `git restore data/raw data/processed`.

The sections below run the same steps one at a time.

### 12.1 View Existing Experimental Results

The completed experimental datasets are included in `data/results/`.

It is not necessary to rerun the experiments, download Ollama, or rebuild the embedding indexes to view the recorded results in the evaluation dashboard.

See Section 13 for dashboard instructions.

### 12.2 Optional: Rebuild the Corpus

The original raw and processed HTML snapshots are already included.

To download fresh documentation and preprocess it:

```bash
python -m src.ingestion
python -m src.preprocessing
```

Warning: Downloading updated documentation may change document content and character offsets. The existing evaluation annotations are tied to the committed snapshots. Use those snapshots when reproducing the published experiments.

### 12.3 Generate Chunks

```bash
python -m src.chunking.fixed

python -m src.chunking.section

python -m src.chunking.semantic --percentile 25
```

Expected final chunk counts:

```text
Fixed-size:    89
Section-aware: 75
Semantic:      92
Total:        256
```

### 12.4 Build Vector Indexes

```bash
python -m src.indexing
```

Expected output:

```text
fixed: indexed 89 chunks, vector size 384
section: indexed 75 chunks, vector size 384
semantic: indexed 92 chunks, vector size 384
```

Vector indexes are generated locally rather than tracked in Git.

Rebuild them whenever chunk contents or chunk boundaries change.

### 12.5 Run an Example Retrieval

```bash
python -m src.retrieval "How do I declare an optional query parameter?"
```

### 12.6 Run Unit Tests

```bash
python -m pytest tests/ -v
```

The current test suite passes:

```text
57 passed
```

The tests cover:

- Canonical document text consistency
- Character and token offsets
- Chunk metadata and identifiers
- Document coverage
- Token-limit validation
- Section hierarchy metadata
- Hit Rate calculations
- Reciprocal rank calculations
- Evidence coverage calculations
- Invalid and empty evidence cases
- Bootstrap intervals and token budget filling
- Pipeline stage order, failure reporting and Ollama checks
- Preprocessing, retrieval ranking and answer generation (model calls replaced)
- The three chunkers, indexing, query embedding, retrieval evaluation, reconciliation and ingestion (model and web calls replaced)

### 12.7 Reproduce Retrieval Evaluation

The following commands write to the main results directory. Back up existing experimental results or use a separate repository clone before reproducing experiments.

Pilot evaluation:

```bash
python -m src.run_evaluation --dataset pilot
```

Final evaluation:

```bash
python -m src.run_evaluation --dataset final
```

The final evaluation runs 50 questions across each strategy and produces 150 retrieval records.

Output files:

```text
data/results/final_retrieval_results.json
data/results/final_retrieval_summary.json
```

### 12.8 Reproduce Answer Generation

Ensure Ollama is running and the Qwen2.5:7B model is available.

Run the pilot generation experiment:

```bash
python -m src.run_generation --dataset pilot
```

Run the final generation experiment:

```bash
python -m src.run_generation --dataset final
```

The generation runner protects existing result files from accidental overwriting. To start a fresh experiment, archive or move the existing corresponding generation result file first.

If an experiment is interrupted, resume it using:

```bash
python -m src.run_generation --dataset final --resume
```

Only resume when the retrieval records, evaluation questions, model, and generation configuration are unchanged.

The final generation experiment produces 42 answer records.

Freshly generated records do not automatically contain correctness and groundedness scores. Answer-quality assessment is a separate evaluation step.

Generation runtime depends on hardware, model-loading state, prompt length, and output length.

### 12.9 Reconcile V1 and V2 Generation Results

The reconciliation script documents the process used to reuse unchanged prompts and regenerate changed prompts.

```bash
python -m src.reconcile_generation
```

The script requires the archived V1 generation results, V2 retrieval results, and the original generation configuration.

It saves its outputs to:

```text
data/results/v2/final_generation_results.json
```

Existing reconciliation records support automatic resumption.

This script is specific to the V1-to-V2 correction and is not required for an ordinary fresh experiment or for viewing the completed results.

## 13. Interactive Evaluation Dashboard

The Streamlit dashboard provides a read-only interface for exploring completed retrieval and generation experiments.

### Dashboard Features

- Pilot and final experiment selection
- Retrieval performance overview
- Comparative Hit Rate, MRR, and evidence coverage charts
- Answer accuracy and groundedness metrics
- Abstention rates
- Recorded generation latency
- Generated answer tables
- Question-level evidence explorer
- Side-by-side chunking strategy comparisons
- Ranked retrieved evidence
- Reference answers and annotated supporting passages
- Experiment configuration
- Result export controls
- Home page with an animated overview and a pipeline walk-through
- Live question search across all three strategies (needs `requirements.txt` as well)
- Further analysis: bootstrap confidence intervals and an equal token budget comparison

The further analysis is produced by `python -m src.further_analysis` and saved in
`data/results/further_analysis/`; it does not change the primary results.

### Dashboard Installation

A separate virtual environment can be used for the dashboard to avoid dependency conflicts with the embedding environment.

If another virtual environment is active, deactivate it first.

macOS / Linux:

```bash
python3 -m venv .dashboard-venv
source .dashboard-venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .dashboard-venv
.dashboard-venv\Scripts\Activate.ps1
```

Install dashboard dependencies:

```bash
python -m pip install streamlit plotly pandas streamlit-lottie
```

### Launch the Dashboard

```bash
python -m streamlit run dashboard.py
```

Open the local URL displayed in the terminal.

Select **Final** under Experiment to explore the corrected V2 results.

The dashboard reads saved JSON files rather than invoking the generation model.

### Dashboard Interpretation

- Retrieval metrics are calculated across 50 questions per strategy.
- Generation accuracy is calculated across 14 questions per strategy.
- Groundedness excludes abstaining answers.
- Recorded latency combines reused historical measurements and newly measured inference times.
- Generation assessments are AI-assisted.

Questions outside the generation subset display retrieval results without generated answers.

## 14. Limitations and Ethical Considerations

### Limitations

- The corpus contains only seven documents from one technical domain.
- The generation subset contains 14 questions per strategy.
- Single-span annotations may omit alternative valid supporting passages.
- The three chunking configurations differ in token size and overlap, so boundary selection is not the only experimental variable.
- Fixed top-5 retrieval gives each strategy a different amount of text. The equal token budget check in the further analysis addresses only this, not the difference in chunk sizes.
- Canonical text extraction flattens some code formatting.
- Chunk size, overlap, and the semantic threshold were not tuned, and no development split was built.
- AI-assisted scoring involves subjective judgments.
- Recorded latency is not an independently controlled V2 timing benchmark.

### Ethical Considerations

Retrieval-augmented generation does not guarantee factual accuracy.

Incorrect generated technical guidance can introduce software defects or security vulnerabilities.

The system addresses these risks by:

- Providing access to the retrieved source evidence.
- Separately evaluating retrieval effectiveness and answer quality.
- Instructing the model to abstain when evidence is insufficient.
- Making incorrect, incomplete, and unsupported responses available for inspection.
- Preserving experimental results and evaluation annotations.

Generated answers should be independently verified before use in consequential applications.

## 15. Future Work

- Expand the corpus to additional technical and nontechnical domains.
- Increase the number of evaluation questions.
- Annotate multiple valid supporting evidence spans per question.
- Compare strategies at matched chunk sizes.
- Tune semantic chunking thresholds using a separate development dataset.
- Preserve code formatting during document preprocessing.
- Perform independent human annotation and inter-rater agreement analysis.
- Benchmark indexing, retrieval, and generation latency under controlled conditions.
- Evaluate additional embedding and generation models.

## 16. Individual Contributions

### Gauri Prabhakar

- Section-aware chunking implementation
- Semantic chunking implementation
- Shared chunking and offset-management utilities
- Embedding generation
- Vector indexing
- Cosine similarity retrieval
- Chunking unit tests
- Embedding token-limit correction and validation
- Alternative chunk dataset generation
- Implementation documentation
- Bootstrap and equal token budget analysis
- Dashboard redesign and deployment

### Jackline Munene

- Repository initialization and corpus selection
- Document ingestion and preprocessing
- Fixed-size baseline chunking
- Evaluation dataset construction
- Gold-evidence extraction utilities
- Retrieval evaluation metrics
- Retrieval and generation experiment runners
- Evidence-constrained LLM generation
- Evaluation unit tests
- Experiment versioning and prompt-based answer reconciliation
- Interactive Streamlit evaluation dashboard
- Quantitative and qualitative experimental analysis

Both authors contributed to project design and implementation integration.

## 17. Technologies and References

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Python](https://www.python.org/)
- [Requests](https://requests.readthedocs.io/)
- [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [Sentence Transformers](https://sbert.net/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [NumPy](https://numpy.org/)
- [PyTorch](https://pytorch.org/)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [Ollama](https://ollama.com/)
- [pytest](https://docs.pytest.org/)
- [Streamlit](https://streamlit.io/)
- [Plotly](https://plotly.com/python/)

---

CS 5130 — Applied Programming & Data Processing for AI  
Northeastern University | Fall 2026
