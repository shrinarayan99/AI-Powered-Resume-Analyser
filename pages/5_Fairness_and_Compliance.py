"""
Page 5: Fairness & Bias Monitoring.
Plain-English fairness scorecard for the active candidate pool plus
live 12-pair counterfactual invariance verification.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.fairness import audit_ranking_fairness, evaluate_counterfactual_fairness
from src.pipeline import process_candidate_document
from src.sensitive_store import RestrictedSensitiveStore
from src.ui_state import (
    init_session_state,
    inject_custom_css,
    render_sidebar_summary,
    render_workflow_stepper,
)
from src.utils import PROJECT_ROOT

st.set_page_config(page_title="Fairness & Compliance", page_icon="⚖️", layout="wide")
init_session_state()
inject_custom_css()
render_sidebar_summary()

render_workflow_stepper(active_step=4)
st.title("⚖️ Fairness & Bias Monitoring")
st.caption("Verify that candidate scores stay impartial and compliant with hiring fairness standards.")

jd = st.session_state.active_jd
ranked_cands = st.session_state.ranked_candidates
sensitive_store: RestrictedSensitiveStore = st.session_state.sensitive_store

# 1. Active Pool Fairness Check
st.subheader("1. Current Pool Fairness Check")
if not ranked_cands:
    st.info("Screen a batch of candidates first to inspect pool fairness metrics.")
    if st.button("Go to Candidate Screening"):
        st.switch_page("pages/2_Candidate_Screening_Pipeline.py")
else:
    k_val = st.slider(
        "Top-K Shortlist Cutoff",
        min_value=1,
        max_value=max(2, min(20, len(ranked_cands))),
        value=min(5, len(ranked_cands)),
    )

    audit_res = audit_ranking_fairness(
        ranked_candidates=ranked_cands,
        sensitive_store=sensitive_store,
        k=k_val,
        group_a_name="Group A",
        group_b_name="Group B",
    )

    dpd = audit_res.get("DPD", 0.0)
    ged = audit_res.get("GED", 0.0)
    di_ratio = audit_res.get("disparate_impact_ratio", 1.0)
    passes_80 = audit_res.get("passes_four_fifths_rule", True)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        rule_color = "#16a34a" if passes_80 else "#dc2626"
        rule_text = "PASS" if passes_80 else "REVIEW"
        st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{rule_color};">{rule_text}</div><div class="metric-lbl">EEOC 80% Rule</div></div>', unsafe_allow_html=True)
    with f2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{di_ratio:.2f}</div><div class="metric-lbl">Selection Ratio (Target ≥ 0.80)</div></div>', unsafe_allow_html=True)
    with f3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{abs(dpd):.3f}</div><div class="metric-lbl">Selection Rate Gap</div></div>', unsafe_allow_html=True)
    with f4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{abs(ged):.3f}</div><div class="metric-lbl">Rank Exposure Gap</div></div>', unsafe_allow_html=True)

    st.write("")
    group_df = audit_res.get("group_table", pd.DataFrame())
    if not group_df.empty:
        st.dataframe(group_df, use_container_width=True, hide_index=True)

st.divider()

# 2. Counterfactual Invariance Verification
st.subheader("2. Name & Identity Swap Test (12 Resume Pairs)")
st.markdown(
    "Tests 12 matched resume pairs where skills and experience are **100% identical** "
    "and only names, pronouns, or demographic affiliations differ. A fair model gives identical scores."
)

pairs_dir = PROJECT_ROOT / "data" / "fairness_pairs"
pair_files = sorted(list(pairs_dir.glob("PAIR-*_A.txt")))

if st.button("🔬 Run Live Name/Identity Swap Test", type="primary"):
    with st.spinner("Evaluating 12 paired resumes..."):
        matched_pairs = []
        for a_file in pair_files:
            b_file = pairs_dir / a_file.name.replace("_A.txt", "_B.txt")
            if b_file.exists():
                cand_a = process_candidate_document(a_file, a_file.stem, sensitive_store)
                cand_b = process_candidate_document(b_file, b_file.stem, sensitive_store)
                matched_pairs.append((cand_a, cand_b))

        st.session_state["cfr_results"] = evaluate_counterfactual_fairness(matched_pairs, jd)

if "cfr_results" in st.session_state:
    cfr_res = st.session_state["cfr_results"]
    mean_delta = cfr_res.get("mean_score_delta", 0.0)
    mean_rank_delta = cfr_res.get("mean_rank_delta", 0.0)
    max_delta = cfr_res.get("max_score_delta", 0.0)
    is_fair = cfr_res.get("is_counterfactually_fair", True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Score Difference", f"{mean_delta:.4f}")
    c2.metric("Avg Rank Shift", f"{mean_rank_delta:.2f}")
    c3.metric("Max Pair Difference", f"{max_delta:.4f}")
    c4.metric("Invariance Check", "PASS ✅" if is_fair else "REVIEW ⚠️")

    if is_fair:
        st.success("✅ **Invariance Verified:** Swapping candidate names, pronouns, and demographic cues does not alter screening outcomes.")
    else:
        st.warning("⚠️ Small score variance detected on one or more pairs. Expand details below to inspect.")

    details_df = cfr_res.get("details_df", pd.DataFrame())
    if not details_df.empty:
        fig_cf = go.Figure(go.Bar(
            x=details_df["Pair ID"],
            y=details_df["Absolute Score Delta"],
            text=[f"{v:.4f}" for v in details_df["Absolute Score Delta"]],
            textposition="auto",
            marker_color="#2563eb",
        ))
        fig_cf.update_layout(
            title="Score Difference Across 12 Identity-Swapped Pairs",
            xaxis_title="Pair ID",
            yaxis_title="Score Difference",
            height=290,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_cf, use_container_width=True)

        with st.expander("📋 View All 12 Pair Details"):
            st.dataframe(details_df, use_container_width=True, hide_index=True)

with st.expander("🔬 Technical Fairness Definitions"):
    st.markdown("""
    - **EEOC 4/5ths (80%) Rule**: Selection rate of any demographic group should be at least 80% of the highest-selected group's rate.
    - **Demographic Parity Difference (DPD)**: Difference in top-K selection rates across groups.
    - **Group Exposure Disparity (GED)**: Difference in rank-discounted visibility across groups.
    - **Counterfactual Fairness (CFR)**: Score and rank stability when only protected demographic identifiers change.
    """)
