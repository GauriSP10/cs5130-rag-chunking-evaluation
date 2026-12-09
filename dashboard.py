"""Experiment dashboard. Run from the project root: python -m streamlit run dashboard.py

This file sets up the sidebar and navigation; each page lives in app_pages/.
"""
from pathlib import Path

import streamlit as st

LOGO = Path(__file__).parent / "assets" / "northeastern_logo.png"
REPO_URL = "https://github.com/jmunen/cs5130-rag-chunking-evaluation"
FASTAPI_URL = "https://fastapi.tiangolo.com/tutorial/"

st.set_page_config(page_title="Chunking strategies for RAG", page_icon=":material/dataset:", layout="wide")

page = st.navigation({
    "Start here": [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("app_pages/how_it_works.py", title="How it works", icon=":material/account_tree:"),
        st.Page("app_pages/try_it.py", title="Try a question", icon=":material/search:"),
    ],
    "Results": [
        st.Page("app_pages/retrieval.py", title="Retrieval", icon=":material/bar_chart:"),
        st.Page("app_pages/further.py", title="Further analysis", icon=":material/science:"),
        st.Page("app_pages/generation.py", title="Answer generation", icon=":material/forum:"),
        st.Page("app_pages/evidence.py", title="Evidence explorer", icon=":material/find_in_page:"),
        st.Page("app_pages/setup.py", title="Setup and limits", icon=":material/tune:"),
    ],
})

if LOGO.exists():
    st.logo(str(LOGO), size="large")

with st.sidebar:
    st.markdown("### Evaluating chunking strategies for evidence-grounded question answering")
    st.markdown("**Team**  \n:small[Gauri Prabhakar & Jackline Munene]")
    st.markdown("**CS 5130**  \nApplied Programming and Data Processing for AI  \nFall 2026")
    st.link_button("GitHub repository", REPO_URL, icon=":material/code:", width="stretch")
    st.link_button("FastAPI docs (our corpus)", FASTAPI_URL, icon=":material/menu_book:", width="stretch")
    st.divider()
    st.segmented_control(
        "Experiment", ["final", "pilot"], default="final", key="dataset",
        format_func=str.title, help="Final: 50 questions. Pilot: a small trial run.",
    )
    st.button("Refresh results", icon=":material/refresh:", width="stretch",
              on_click=st.cache_data.clear)

page.run()
