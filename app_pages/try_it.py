"""Live search: run one question through all three strategies side by side."""
import streamlit as st

from dashboard_data import LABELS, NAMES, STRATEGIES, chunking_animation, show_passages

EXAMPLES = [
    "How do I declare an optional query parameter?",
    "How do I raise an HTTP error with a custom status code?",
    "How can I test a FastAPI application?",
]


@st.cache_resource(show_spinner="Loading the embedding model (first time only)...")
def load_retrievers():
    """Load one retriever per strategy, building any index that does not exist yet."""
    from src.indexing import INDEX_DIR, build_index
    from src.retrieval import Retriever

    retrievers = {}
    for strategy in STRATEGIES:
        if not (INDEX_DIR / f"{strategy}.npy").exists():
            build_index(strategy)
        retrievers[strategy] = Retriever(strategy)
    return retrievers


def use_example():
    """Copy the picked example into the question box."""
    if st.session_state.example:
        st.session_state.question = st.session_state.example


st.title("Try a question")
st.markdown("Ask something about FastAPI and see what each strategy retrieves.")

st.session_state.setdefault("question", EXAMPLES[0])
st.pills("Examples", EXAMPLES, key="example", on_change=use_example)
question = st.text_input("Your question", key="question").strip()

if not question:
    st.info("Type a question to start.")
    st.stop()

loading = st.empty()
with loading.container():
    chunking_animation(height=180, key="search_animation")
try:
    retrievers = load_retrievers()
    loading.empty()
except (ImportError, OSError) as error:
    st.warning(f"Live search needs the project environment (requirements.txt). Details: {error}",
               title="Live search is unavailable")
    st.stop()

for column, strategy in zip(st.columns(3), STRATEGIES):
    with column:
        st.subheader(LABELS[strategy])
        show_passages(retrievers[strategy].search(question, k=3))
st.caption("Similarity shows how close a chunk is to the question. It does not prove the answer is inside.")
