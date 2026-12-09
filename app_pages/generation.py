"""Answer generation results."""
import pandas as pd
import streamlit as st

from dashboard_data import NAMES, bar_chart, dataset, load_experiment

st.title("Answer generation")
_, _, generation, questions = load_experiment()

# The final run generates answers only for a marked subset of questions.
planned = (sum(bool(q.get("generation_subset")) for q in questions.values())
           if dataset() == "final" else len(questions)) * len(NAMES)
if planned:
    st.progress(min(len(generation) / planned, 1.0),
                text=f"{len(generation)} of {planned} planned answers recorded")
if not generation:
    st.info("No generation results yet.")
    st.stop()


def number(frame, key):
    """Column as numbers; missing or unscored values become blank, not zero."""
    return pd.to_numeric(frame.get(key, pd.Series(index=frame.index, dtype=float)), errors="coerce")


answers = pd.DataFrame(generation)
answers["Strategy"] = answers["strategy"].map(NAMES)
answers["Correct"] = number(answers, "answer_correct")
answers["Grounded"] = number(answers, "answer_grounded")
answers["Latency (s)"] = number(answers, "generation_seconds")
answers["Abstained"] = (answers["generated_answer"].fillna("").str.strip().str.lower()
                        .str.rstrip(".") == "insufficient evidence")

with st.container(horizontal=True):
    st.metric("Answers", len(answers), border=True)
    st.metric("Mean latency", f"{answers['Latency (s)'].mean():.1f} s", border=True)
    st.metric("Correctness scored", f"{answers['Correct'].count()}/{len(answers)}", border=True)
    st.metric("Groundedness scored", f"{answers['Grounded'].count()}/{len(answers)}", border=True)

rows = []
for strategy in NAMES.values():
    part = answers[answers.Strategy == strategy]
    if part.empty:
        continue
    rows.append({
        "Strategy": strategy, "Answers": len(part),
        "Strict accuracy": part.Correct.dropna().eq(1).mean(), "Mean correctness": part.Correct.mean(),
        "Groundedness": part.Grounded.mean(), "Abstention rate": part.Abstained.mean(),
        "Mean latency (s)": part["Latency (s)"].mean(),
    })
outcomes = pd.DataFrame(rows)

st.subheader("Outcomes")
st.dataframe(outcomes.set_index("Strategy").style.format({
    "Strict accuracy": "{:.1%}", "Mean correctness": "{:.2f}", "Groundedness": "{:.1%}",
    "Abstention rate": "{:.1%}", "Mean latency (s)": "{:.1f}"}, na_rep="Pending"),
    width="stretch", alt="Answer quality for each strategy.")
st.caption("Scores are AI-assisted and cover a small subset of questions, so one or two answers "
           "can change the ranking. Unscored answers are not counted as zero.")

left, right = st.columns(2)
with left:
    st.subheader("Strict answer accuracy")
    scored = outcomes.dropna(subset=["Strict accuracy"])
    if scored.empty:
        st.info("Waiting for correctness scores.")
    else:
        bar_chart(scored, "Strategy", "Strict accuracy", "Share of fully correct answers.",
                  range_y=[0, 1.05])
with right:
    st.subheader("Mean generation time")
    bar_chart(outcomes, "Strategy", "Mean latency (s)", "Average seconds to generate an answer.")

st.subheader("Every answer")
columns = ["Strategy", "question_id", "generated_answer", "Correct", "Grounded", "Latency (s)"]
st.dataframe(answers[columns], hide_index=True, width="stretch", alt="All generated answers.")
st.download_button("Download answers (CSV)", answers[columns].to_csv(index=False),
                   f"{dataset()}_generation.csv", "text/csv", icon=":material/download:")
