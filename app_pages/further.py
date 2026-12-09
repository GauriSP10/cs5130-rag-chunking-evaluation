"""Follow-up analyses: uncertainty, and a comparison with equal amounts of text."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard_data import COLORS, NAMES, RESULTS, read_json, style_figure

st.title("How solid are the results?")
st.caption("Follow-up analyses on the 50 final questions, run after the primary experiment, "
           "which is unchanged.")

folder = RESULTS / "further_analysis"
intervals = read_json(folder / "confidence_intervals.json")
budgets = read_json(folder / "token_budget.json")
if not intervals or not budgets:
    st.info("Run `python -m src.further_analysis` to create these results.")
    st.stop()

LABELS = {"hit_at_1": "Hit@1", "hit_at_5": "Hit@5",
          "reciprocal_rank": "MRR@5", "coverage_at_5": "Evidence coverage@5"}
metric = st.segmented_control("Metric", list(LABELS), default="reciprocal_rank",
                              format_func=LABELS.get, required=True)

st.subheader("Could the gaps be chance?")
st.markdown("Each dot is a score. The line is its 95% bootstrap range: where it could plausibly "
            "land with a different set of questions.")
scores = pd.DataFrame([r for r in intervals["scores"] if r["metric"] == metric])
scores["Strategy"] = scores["strategy"].map(NAMES)
figure = px.scatter(scores, x="mean", y="Strategy", color="Strategy", color_discrete_map=COLORS,
                    error_x=scores["high"] - scores["mean"], error_x_minus=scores["mean"] - scores["low"])
figure.update_traces(marker_size=13)
figure.update_layout(showlegend=False, xaxis_title=LABELS[metric], yaxis_title="")
figure.update_xaxes(range=[0, 1.02])
st.plotly_chart(style_figure(figure, 240), width="stretch", config={"displayModeBar": False},
                alt=f"{LABELS[metric]} with 95% intervals; the intervals overlap.")

rows = []
for d in intervals["differences"]:
    if d["metric"] != metric:
        continue
    better, base = d["comparison"].split(" - ")
    rows.append({"Comparison": f"{NAMES[better]} minus {NAMES[base]}", "Difference": f"{d['mean']:+.3f}",
                 "95% range": f"{d['low']:+.3f} to {d['high']:+.3f}",
                 "Clear difference?": "Yes" if d["excludes_zero"] else "No, range includes 0"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             alt="Paired differences between strategies with 95% intervals.")
clear = sum(d["excludes_zero"] for d in intervals["differences"])
st.info(f"{clear} of {len(intervals['differences'])} pairwise differences (all metrics) are clearly "
        "above or below zero.", title="Reading this")

st.subheader("What if every strategy gets the same amount of text?")
st.markdown("Top 5 hands each strategy a different number of tokens. Here chunks are added in rank "
            "order until exactly the same budget is used, cutting the last one to fit.")
frame = pd.DataFrame(budgets)
frame["Strategy"] = frame["strategy"].map(NAMES)
choice = st.segmented_control("Measure", ["hit_rate", "mrr", "coverage"], default="hit_rate", required=True,
                              format_func={"hit_rate": "Hit rate", "mrr": "MRR",
                                           "coverage": "Evidence coverage"}.get)
figure = px.line(frame, x="budget", y=choice, color="Strategy", color_discrete_map=COLORS, markers=True)
figure.update_traces(line_width=3, marker_size=10)
figure.update_layout(xaxis_title="Token budget", yaxis_title="")
figure.update_xaxes(tickvals=sorted(frame.budget.unique()))
st.plotly_chart(style_figure(figure), width="stretch", config={"displayModeBar": False},
                alt="Scores at equal token budgets for each strategy.")
table = frame.pivot(index="budget", columns="Strategy", values=choice)[list(NAMES.values())]
st.dataframe(table.rename_axis("Token budget").style.format("{:.3f}"), width="stretch",
             alt="Scores at each token budget.")
st.caption("Both newer strategies stay ahead of fixed-size at every budget tested. Which of the two "
           "leads depends on the budget and the measure.")
