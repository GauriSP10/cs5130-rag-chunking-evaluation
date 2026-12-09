"""Question-by-question comparison of what each strategy retrieved and answered."""
import streamlit as st

from dashboard_data import LABELS, NAMES, STRATEGIES, load_experiment, show_passages

st.title("Evidence explorer")
st.markdown("Pick a question and compare the three strategies side by side.")
_, retrieval, generation, questions = load_experiment()
if not retrieval:
    st.info("No retrieval records are available.")
    st.stop()

records = {(r["question_id"], r["strategy"]): r for r in retrieval}
answers = {(r["question_id"], r["strategy"]): r for r in generation}
texts = {r["question_id"]: r.get("question", "") for r in retrieval}

question_id = st.selectbox("Question", list(texts), format_func=lambda k: f"{k} · {texts[k]}")
question = questions.get(question_id, {})
st.subheader(texts[question_id])
if question:
    st.markdown(f"**Reference answer:** {question.get('gold_answer', '')}")
    with st.expander("Annotated evidence"):
        st.text(question.get("gold_text", ""))


def shown(value):
    """Show a score, or 'pending' when it has not been given."""
    return "pending" if value is None else value


for column, strategy in zip(st.columns(3), STRATEGIES):
    with column:
        st.subheader(LABELS[strategy])
        record = records.get((question_id, strategy))
        if record is None:
            st.info("No retrieval record.")
            continue
        st.metric("Evidence coverage", f"{record['coverage_at_5']:.0%}", border=True)
        st.caption(f"Found in top 5: {'yes' if record['hit_at_5'] else 'no'} · "
                   f"reciprocal rank {record['reciprocal_rank']:.2f}")
        answer = answers.get((question_id, strategy))
        if answer:
            st.markdown("**Generated answer**")
            st.write(answer.get("generated_answer", ""))
            st.caption(f"Correctness: {shown(answer.get('answer_correct'))} · "
                       f"Groundedness: {shown(answer.get('answer_grounded'))}")
        else:
            st.caption("No generated answer for this question.")
        show_passages(record.get("retrieved_chunks", []))
