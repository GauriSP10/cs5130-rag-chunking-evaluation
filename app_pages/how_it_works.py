"""Pipeline walk-through, and a picture of where each strategy cuts a real page."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_data import (COLORS, DATA, NAMES, STRATEGIES, chunking_animation,
                            read_jsonl, style_figure)

st.title("How it works")
STEPS = [
    ("Collect", "Save seven FastAPI tutorial pages so experiments do not depend on the live site."),
    ("Clean", "Keep the article text, headings and code. Drop navigation and images."),
    ("Chunk", "Cut the same text three ways. This is the only thing that changes."),
    ("Embed", "Turn every chunk into a vector with BAAI/bge-small-en-v1.5."),
    ("Retrieve", "Compare a question with every chunk and keep the 5 closest."),
    ("Evaluate", "Check whether those chunks contain the annotated evidence, then score the answers."),
]
for number, (name, text) in enumerate(STEPS, 1):
    with st.container(border=True):
        st.markdown(f":red[**{number}. {name}**]  \n{text}")

st.subheader("Where does each strategy cut?")
chunking_animation(height=200, key="how_animation")
chunks = {s: read_jsonl(DATA / "chunks" / f"{s}_chunks.jsonl") for s in STRATEGIES}
pages = sorted({c["source"] for c in chunks["fixed"]})
if not pages:
    st.warning("No chunk files found. Run the chunkers first.")
    st.stop()
source = st.selectbox("Documentation page", pages,
                      format_func=lambda p: p.removesuffix(".html").replace("_", " ").title())

figure = go.Figure()
for strategy in STRATEGIES:
    mine = [c for c in chunks[strategy] if c["source"] == source]
    figure.add_bar(
        y=[NAMES[strategy]] * len(mine), x=[c["end"] - c["start"] for c in mine],
        base=[c["start"] for c in mine], orientation="h", name=NAMES[strategy],
        marker=dict(color=COLORS[NAMES[strategy]], line=dict(color="#0B1120", width=2), opacity=0.85),
        customdata=[[c["end_token"] - c["start_token"], c.get("section_path", c["chunk_id"])] for c in mine],
        hovertemplate="%{customdata[1]}<br>%{customdata[0]} tokens<extra></extra>",
    )
figure.update_layout(barmode="overlay", showlegend=False, xaxis_title="Position in the page (characters)")
figure.update_yaxes(autorange="reversed")
st.plotly_chart(style_figure(figure, 260), width="stretch", config={"displayModeBar": False},
                alt="Timeline of chunk boundaries for the selected page under each strategy.")
st.caption("Each block is one chunk. Hover to see its size. Fixed-size blocks overlap slightly.")

sizes = []
for strategy in STRATEGIES:
    tokens = pd.Series([c["end_token"] - c["start_token"] for c in chunks[strategy]])
    sizes.append({"Strategy": NAMES[strategy], "Chunks": len(tokens),
                  "Median tokens": int(tokens.median()), "Largest": int(tokens.max())})
st.subheader("Chunk sizes across all pages")
st.dataframe(pd.DataFrame(sizes), hide_index=True, width="stretch",
             alt="Number and size of chunks for each strategy.")
