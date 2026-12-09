"""Front page: the question, the animation, the three strategies and the headline numbers."""
import streamlit as st

from dashboard_data import NAMES, RESULTS, STRATEGIES, chunking_animation, read_json

intro, picture = st.columns([3, 2], vertical_alignment="center")
with intro:
    st.title("Does the way we cut documents change what a model can find?")
    st.markdown("We split seven FastAPI tutorial pages three different ways, then check which way "
                "brings back the right evidence for 50 questions.")
    st.markdown("**Where to next**")
    st.page_link("app_pages/how_it_works.py", label="See how it works", icon=":material/account_tree:")
    st.page_link("app_pages/try_it.py", label="Ask your own question", icon=":material/search:")
    st.page_link("app_pages/further.py", label="Check how solid the results are", icon=":material/science:")
with picture:
    chunking_animation(height=240, key="home_animation")
    st.caption("One page cut three ways: fixed-size (grey), section-aware (blue) and semantic (teal).")

st.subheader("The three strategies")
IDEAS = {
    "fixed": ("Cut every 256 tokens, with 32 tokens of overlap.", "The simple baseline."),
    "section": ("Cut where the author put a heading.", "Uses the page's structure."),
    "semantic": ("Cut where the topic changes between neighbouring blocks.", "Uses the meaning of the text."),
}
for column, strategy in zip(st.columns(3), STRATEGIES):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{NAMES[strategy]}**")
        st.write(IDEAS[strategy][0])
        st.caption(IDEAS[strategy][1])

summary = read_json(RESULTS / "final_retrieval_summary.json", {})
if all(s in summary for s in STRATEGIES):
    st.subheader("Right evidence in the top 5 results")
    for column, strategy in zip(st.columns(3), STRATEGIES):
        gain = summary[strategy]["hit_rate_at_5"] - summary["fixed"]["hit_rate_at_5"]
        column.metric(
            NAMES[strategy], f"{summary[strategy]['hit_rate_at_5']:.0%}",
            "baseline" if strategy == "fixed" else f"{gain * 100:+.0f} points",
            delta_color="off" if strategy == "fixed" else "normal",
            delta_arrow="off" if strategy == "fixed" else "auto", border=True,
        )
    st.info("Section-aware and semantic chunking found the evidence more often than fixed-size. "
            "With 50 questions, the gaps are not large enough to rule out chance.",
            title="What we can and cannot say")
