"""
Page 3: Candidate Insights & Explainability.
Interactive visual scorecard showing why a candidate received their score,
matched vs. missing skills, and verified resume highlights—with technical
character offsets and faithfulness tests tucked neatly into an advanced section.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explain import generate_deterministic_explanation, test_deletion_faithfulness
from src.models import Candidate
from src.ui_state import (
    get_band_badge_html,
    get_gate_badge_html,
    get_skill_pills_html,
    init_session_state,
    inject_custom_css,
    render_sidebar_summary,
    render_workflow_stepper,
)

st.set_page_config(page_title="Candidate Insights", page_icon="🔍", layout="wide")
init_session_state()
inject_custom_css()
render_sidebar_summary()

render_workflow_stepper(active_step=3)
st.title("🔍 Candidate Insights & Evidence")

if not st.session_state.ranked_candidates:
    st.warning("No screened candidates yet. Screen a batch first to explore individual insights.")
    if st.button("Go to Candidate Screening"):
        st.switch_page("pages/2_Candidate_Screening_Pipeline.py")
    st.stop()

ranked_cands = st.session_state.ranked_candidates
jd = st.session_state.active_jd

cand_ids = [c.candidate_id for c in ranked_cands]
default_idx = cand_ids.index(st.session_state.selected_candidate_id) if st.session_state.selected_candidate_id in cand_ids else 0

top_bar1, top_bar2 = st.columns([2, 1])
with top_bar1:
    selected_cid = st.selectbox("Select Candidate", cand_ids, index=default_idx)
    st.session_state.selected_candidate_id = selected_cid
with top_bar2:
    st.write("")
    if st.button("🧑‍⚖️ Make Hiring Decision →", type="primary", use_container_width=True):
        st.switch_page("pages/4_Human_In_The_Loop_Audit.py")

cand: Candidate = next((c for c in ranked_cands if c.candidate_id == selected_cid), ranked_cands[0])
bd = cand.score_breakdown
explanation = generate_deterministic_explanation(cand, jd)

is_revealed = cand.candidate_id in st.session_state.revealed_names_auth
display_name = cand.revealed_name if (is_revealed and cand.revealed_name) else f"Anonymous ({cand.candidate_id})"
match_pct = int(round(bd.total_score * 100))

# Scorecard Header
st.markdown(f"""
    <div class="cand-card">
        <div class="cand-card-header">
            <span class="cand-title" style="font-size:1.2rem;">Rank #{cand.rank or '-'} • {display_name}</span>
            <span class="cand-score-pill" style="font-size:1rem;">{match_pct}% Match</span>
        </div>
        <div>
            {get_band_badge_html(bd.review_band)} &nbsp; {get_gate_badge_html(bd.gated)}
            &nbsp; • &nbsp; <strong>{cand.years_experience:.1f} yrs</strong> experience (Target: {jd.min_years_experience:.1f}+)
            &nbsp; • &nbsp; <strong>{cand.degree_name or 'Degree N/A'}</strong>
        </div>
    </div>
""", unsafe_allow_html=True)

# Skill Fit Overview
s_col1, s_col2 = st.columns(2)
with s_col1:
    st.markdown("**✅ Matched Requirements**")
    matched_all = explanation["matched_mandatory"] + explanation["matched_preferred"]
    st.markdown(get_skill_pills_html(matched_all, "ok", 20) or "_None detected_", unsafe_allow_html=True)
with s_col2:
    st.markdown("**⚠️ Not Found in Resume**")
    missing_all = explanation["missing_mandatory"] + explanation["missing_preferred"]
    st.markdown(get_skill_pills_html(missing_all, "miss", 20) or "_All role requirements met!_", unsafe_allow_html=True)

st.write("")

# Visual Score Breakdown & Profile Radar
w_req = jd.weights.get("w_req", 0.35)
w_pref = jd.weights.get("w_pref", 0.15)
w_sem = jd.weights.get("w_sem", 0.25)
w_exp = jd.weights.get("w_exp", 0.15)
w_edu = jd.weights.get("w_edu", 0.10)

c_req = w_req * bd.s_req
c_pref = w_pref * bd.s_pref
c_sem = w_sem * bd.s_sem
c_exp = w_exp * bd.s_exp
c_edu = w_edu * bd.s_edu

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.markdown("##### How the Score Adds Up")
    fig_waterfall = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "relative", "total"],
        x=["Required", "Bonus", "Context", "Experience", "Education", "Total"],
        textposition="outside",
        text=[f"+{c_req*100:.1f}%", f"+{c_pref*100:.1f}%", f"+{c_sem*100:.1f}%", f"+{c_exp*100:.1f}%", f"+{c_edu*100:.1f}%", f"{bd.total_score*100:.1f}%"],
        y=[c_req * 100, c_pref * 100, c_sem * 100, c_exp * 100, c_edu * 100, bd.total_score * 100],
        increasing={"marker": {"color": "#2563eb"}},
        totals={"marker": {"color": "#16a34a"}},
    ))
    fig_waterfall.update_layout(margin=dict(l=15, r=15, t=20, b=15), height=340, yaxis=dict(range=[0, 110]))
    st.plotly_chart(fig_waterfall, use_container_width=True)

with chart_col2:
    st.markdown("##### Strengths Across Categories")
    categories = ["Required Skills", "Bonus Skills", "Context Fit", "Experience", "Education"]
    values = [bd.s_req * 100, bd.s_pref * 100, bd.s_sem * 100, bd.s_exp * 100, bd.s_edu * 100]
    fig_radar = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        line=dict(color="#2563eb"),
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        margin=dict(l=40, r=40, t=20, b=15),
        height=340,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# Plain-English Summary
with st.container():
    st.markdown("##### 📋 Key Takeaways")
    st.markdown(explanation["narrative"])

st.divider()

# Clean Tabbed Evidence & Resume Inspector
tab_ev, tab_masked, tab_raw = st.tabs(["📌 Resume Evidence", "🔒 Anonymized Resume", "👤 Original Resume"])

with tab_ev:
    evidence_df = explanation.get("evidence_table", pd.DataFrame())
    if not evidence_df.empty:
        clean_ev = evidence_df[["Requirement", "Match Type", "Matched Term", "Evidence Snippet"]].copy()
        st.dataframe(clean_ev, use_container_width=True, hide_index=True)
    else:
        st.info("No positive skill snippets matched.")

with tab_masked:
    st.text_area("Anonymized Text Evaluated by Scoring Engine", cand.masked_text or cand.cleaned_text, height=280)

with tab_raw:
    if is_revealed:
        st.text_area("Original Resume Text", cand.raw_text, height=280)
    else:
        st.info("🔒 Identity is hidden to prevent bias. Unlock identity in **Candidate Screening** if authorized.")

st.write("")

# Technical Verification (Faithfulness & Character Offsets) tucked cleanly out of the way
with st.expander("🔬 Technical Verification (Character Offsets & Faithfulness Test)"):
    evidence_df = explanation.get("evidence_table", pd.DataFrame())
    if not evidence_df.empty:
        st.markdown("**Exact Character Offsets**")
        st.dataframe(evidence_df, use_container_width=True, hide_index=True)

    st.markdown("**Deletion Faithfulness Verification**")
    st.caption("Checks that removing top matched skills produces proportional drops in the total score.")
    if st.button("🧪 Run Deletion Faithfulness Check"):
        with st.spinner("Testing feature deletions..."):
            faith_result = test_deletion_faithfulness(cand, jd, top_n_items=4)
            deltas = faith_result.get("deltas", [])
            if deltas:
                st.dataframe(pd.DataFrame(deltas), use_container_width=True, hide_index=True)
                if faith_result.get("is_faithful", True):
                    st.success("✅ Faithfulness Check Passed: Score drops match feature importance.")
                else:
                    st.warning("⚠️ Non-monotonic score drop detected.")
            else:
                st.info("No matched skills available to test.")
