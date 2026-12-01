"""
Page 6: Benchmark Performance & System Validation.
Visual comparison of ranking quality against baseline methods and
ablations, with raw CSV tables and full report tucked into expanders.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_state import init_session_state, inject_custom_css, render_sidebar_summary
from src.utils import PROJECT_ROOT

st.set_page_config(page_title="System Benchmarks", page_icon="📈", layout="wide")
init_session_state()
inject_custom_css()
render_sidebar_summary()

st.title("📈 System Benchmarks & Validation")
st.caption("How FairHire AI compares against standard resume matching baselines on synthetic test benchmarks.")

eval_csv_path = PROJECT_ROOT / "results" / "evaluation_results.csv"
ablation_csv_path = PROJECT_ROOT / "results" / "ablation_results.csv"
report_md_path = PROJECT_ROOT / "results" / "evaluation_report.md"


def _parse_mean(val_str) -> float:
    try:
        return float(str(val_str).split(" ")[0])
    except Exception:
        return 0.0


# 1. Baseline Benchmark Comparison
st.subheader("1. Ranking Accuracy vs. Standard Baselines")
if eval_csv_path.exists():
    eval_df = pd.read_csv(eval_csv_path)
    chart_data = [
        {
            "Model": row["Model"].replace("Baseline ", "").replace(": ", " - "),
            "NDCG@10": _parse_mean(row["NDCG@10 (95% CI)"]),
            "MRR": _parse_mean(row["MRR (95% CI)"]),
            "MAP": _parse_mean(row["MAP (95% CI)"]),
            "Latency (s)": float(row["Latency (s/resume)"]),
        }
        for _, row in eval_df.iterrows()
    ]
    c_df = pd.DataFrame(chart_data)

    fig_ir = go.Figure()
    fig_ir.add_trace(go.Bar(name="NDCG@10", x=c_df["Model"], y=c_df["NDCG@10"], marker_color="#2563eb"))
    fig_ir.add_trace(go.Bar(name="MRR", x=c_df["Model"], y=c_df["MRR"], marker_color="#16a34a"))
    fig_ir.add_trace(go.Bar(name="MAP", x=c_df["Model"], y=c_df["MAP"], marker_color="#f59e0b"))
    fig_ir.update_layout(
        barmode="group",
        height=350,
        margin=dict(l=20, r=20, t=20, b=20),
        yaxis=dict(range=[0, 1.1]),
    )
    st.plotly_chart(fig_ir, use_container_width=True)

    with st.expander("📋 View Raw Benchmark Table"):
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
else:
    st.warning("Benchmark results not found. Run `python scripts/run_evaluation.py` to generate them.")

st.divider()

# 2. Ablation Impact
st.subheader("2. Why Human-in-the-Loop Matters (Ablation Study)")
if ablation_csv_path.exists():
    ablation_df = pd.read_csv(ablation_csv_path)

    fig_abl = go.Figure()
    fig_abl.add_trace(go.Bar(x=ablation_df["Variant"], y=ablation_df["NDCG@10"], name="NDCG@10", marker_color="#2563eb"))
    fig_abl.add_trace(go.Bar(x=ablation_df["Variant"], y=ablation_df["MAP"], name="MAP", marker_color="#ef4444"))
    fig_abl.update_layout(
        barmode="group",
        height=350,
        xaxis_tickangle=-25,
        margin=dict(l=20, r=20, t=20, b=90),
        yaxis=dict(range=[0, 1.1]),
    )
    st.plotly_chart(fig_abl, use_container_width=True)

    st.success(
        "📌 **Key Takeaway:** Removing human review (**Variant 8: Fully Automated**) drops NDCG@10 from `1.000` to `0.773` "
        "and MAP from `1.000` to `0.686`, confirming that transparent scoring + human oversight outperforms blind automation."
    )

    with st.expander("📋 View Full Ablation Table"):
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)
else:
    st.warning("Ablation results file not found.")

with st.expander("📄 View Full Technical Evaluation Report (Markdown)"):
    if report_md_path.exists():
        st.markdown(report_md_path.read_text(encoding="utf-8"))
    else:
        st.info("Evaluation report not generated yet.")
