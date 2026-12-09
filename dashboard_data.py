"""Data loading and chart helpers shared by the dashboard pages."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_lottie import st_lottie

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = DATA / "results"

STRATEGIES = ["fixed", "section", "semantic"]
NAMES = {"fixed": "Fixed-size", "section": "Section-aware", "semantic": "Semantic"}
COLORS = {"Fixed-size": "#94a3b8", "Section-aware": "#60a5fa", "Semantic": "#ef4444"}
LABELS = {"fixed": ":gray[Fixed-size]", "section": ":blue[Section-aware]", "semantic": ":red[Semantic]"}
METRICS = {
    "hit_rate_at_1": "Hit Rate@1",
    "hit_rate_at_3": "Hit Rate@3",
    "hit_rate_at_5": "Hit Rate@5",
    "mrr_at_5": "MRR@5",
    "mean_coverage_at_5": "Evidence coverage@5",
}


@st.cache_data(ttl=30)
def read_json(path, default=None):
    """Read a JSON file, returning `default` if it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


@st.cache_data(ttl=30)
def read_jsonl(path):
    """Read a JSONL file into a list of records (empty if it is missing or unreadable)."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError):
        return []


def chunking_animation(height, key):
    """Play the page-splitting animation, if the file is there."""
    animation = read_json(ROOT / "assets" / "chunking_animation.json")
    if animation:
        st_lottie(animation, height=height, key=key)


def dataset():
    """The experiment picked in the sidebar: 'final' or 'pilot'."""
    return st.session_state.get("dataset") or "final"


def load_experiment():
    """Return (summary, retrieval records, generation records, questions by id)."""
    name = dataset()
    question_file = "final_evaluation_questions.jsonl" if name == "final" else "evaluation_questions.jsonl"
    return (
        read_json(RESULTS / f"{name}_retrieval_summary.json", {}),
        read_json(RESULTS / f"{name}_retrieval_results.json", []),
        read_json(RESULTS / f"{name}_generation_results.json", []),
        {q["question_id"]: q for q in read_jsonl(DATA / question_file)},
    )


def summary_table(summary):
    """Turn the retrieval summary into one row per strategy."""
    return pd.DataFrame([{"Strategy": NAMES[s], **summary[s]} for s in STRATEGIES if s in summary])


def style_figure(figure, height=340):
    """Apply the shared chart styling."""
    figure.update_layout(
        template="plotly_dark", height=height, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.14, x=0), legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def bar_chart(frame, x, y, alt, **options):
    """Draw a bar chart coloured by strategy, with a text description for screen readers."""
    figure = px.bar(frame, x=x, y=y, color="Strategy", color_discrete_map=COLORS,
                    category_orders={"Strategy": list(NAMES.values())}, **options)
    st.plotly_chart(style_figure(figure), width="stretch", config={"displayModeBar": False}, alt=alt)


def show_passages(hits):
    """List retrieved chunks, best first, each in a collapsible box."""
    for position, hit in enumerate(hits, 1):
        score = hit.get("score")
        suffix = f" · similarity {score:.3f}" if isinstance(score, (int, float)) else ""
        with st.expander(f"Rank {hit.get('rank', position)} · {hit.get('source', 'unknown')}{suffix}"):
            if hit.get("section_path"):
                st.caption(f"Section: {hit['section_path']}")
            st.caption(f"Chunk {hit.get('chunk_id', '-')} · characters "
                       f"{hit.get('start', '-')} to {hit.get('end', '-')}")
            st.text(hit.get("text", ""))
