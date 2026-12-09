"""Experiment configuration, limitations and ethics."""
import pandas as pd
import streamlit as st

from dashboard_data import load_experiment

st.title("Setup and limits")
_, _, _, questions = load_experiment()

st.subheader("Study design")
st.table(pd.DataFrame([
    ("Corpus", "7 FastAPI documentation pages"),
    ("Embedding", "BAAI/bge-small-en-v1.5, 384 dimensions"),
    ("Retrieval", "Exact cosine similarity, top 5"),
    ("Generator", "Qwen 2.5 7B via Ollama"),
    ("Generation settings", "Temperature 0, seed 42, context 8192, output cap 256"),
    ("Fixed-size", "256 tokens, 32 overlap"),
    ("Section-aware and semantic", "At most 510 content tokens (512 with special tokens)"),
    ("Semantic threshold", "25th percentile of neighbour similarity (not tuned)"),
    ("Questions loaded", str(len(questions))),
], columns=["Setting", "Value"]).set_index("Setting"))

st.subheader("Limitations")
st.markdown(
    "- Seven pages from one documentation set, so results may not carry over elsewhere.\n"
    "- Chunk sizes differ between strategies (see the equal token budget analysis).\n"
    "- Answer generation covers a small subset of questions, with AI-assisted scoring.\n"
    "- Evidence is one annotated span; other passages may also support an answer.\n"
    "- The semantic threshold was not tuned."
)
st.subheader("Ethical considerations")
st.markdown("Retrieval does not guarantee a correct answer. Wrong technical advice can introduce "
            "bugs or security problems, so show the retrieved sources and check them.")
