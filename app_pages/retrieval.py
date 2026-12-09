"""Primary retrieval results."""
import streamlit as st

from dashboard_data import METRICS, bar_chart, dataset, load_experiment, summary_table

st.title("Retrieval performance")
summary, retrieval, _, _ = load_experiment()
if not summary:
    st.info("No retrieval summary is available for this experiment.")
    st.stop()

table = summary_table(summary)
with st.container(horizontal=True):
    st.metric("Best Hit Rate@5", f"{table.hit_rate_at_5.max():.0%}", border=True)
    st.metric("Best MRR@5", f"{table.mrr_at_5.max():.3f}", border=True)
    st.metric("Best evidence coverage", f"{table.mean_coverage_at_5.max():.1%}", border=True)
    st.metric("Retrieval runs", f"{len(retrieval):,}", border=True)

for column, title, keys, description in [
    (0, "Did we find it?", list(METRICS)[:3], "Hit rate at 1, 3 and 5 results for each strategy."),
    (1, "How high, and how much?", list(METRICS)[3:], "Mean reciprocal rank and evidence coverage."),
]:
    if column == 0:
        columns = st.columns(2)
    with columns[column]:
        st.subheader(title)
        long = table.melt(id_vars="Strategy", value_vars=keys, var_name="Metric", value_name="Score")
        long["Metric"] = long["Metric"].map(METRICS)
        bar_chart(long, "Metric", "Score", description, barmode="group", range_y=[0, 1.05])

st.subheader("All numbers")
st.dataframe(table.set_index("Strategy")[list(METRICS)].rename(columns=METRICS).style.format("{:.4f}"),
             width="stretch", alt="Retrieval metrics for each strategy.")
with st.expander("What do these metrics mean?"):
    st.markdown(
        "- **Hit Rate@k**: share of questions where one of the top k chunks holds the whole evidence.\n"
        "- **MRR@5**: rewards finding it higher up (1st = 1, 2nd = 0.5, and so on).\n"
        "- **Evidence coverage@5**: share of the evidence characters covered by the top 5 together."
    )
st.download_button("Download summary (CSV)", table.to_csv(index=False),
                   f"{dataset()}_retrieval_summary.csv", "text/csv", icon=":material/download:")
