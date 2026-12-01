"""
FairHire AI — Interactive Resume Screening Dashboard.
Clean, engaging entry point with one-click demo screening, live visual summaries,
and guided workflow navigation. Backend mathematical details remain tucked away.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.audit_log import get_all_audit_logs
from src.ui_state import (
    get_band_badge_html,
    get_gate_badge_html,
    get_skill_pills_html,
    init_session_state,
    inject_custom_css,
    render_sidebar_summary,
    render_workflow_stepper,
    run_demo_screening,
)

st.set_page_config(
    page_title="FairHire AI — Resume Screening",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
inject_custom_css()
render_sidebar_summary()

# Hero Banner
st.markdown("""
    <div class="hero-banner">
        <div class="hero-eyebrow">Fairness-Aware • Explainable • Human-in-the-Loop</div>
        <div class="hero-title">⚖️ FairHire AI Screening Studio</div>
        <p class="hero-sub">
            Screen, rank, and review candidates transparently—with automatic PII protection,
            verifiable resume evidence, and built-in fairness checks.
        </p>
    </div>
""", unsafe_allow_html=True)

render_workflow_stepper(active_step=1 if not st.session_state.ranked_candidates else 2)

active_jd = st.session_state.active_jd
ranked = st.session_state.ranked_candidates

try:
    audit_logs_count = len(get_all_audit_logs())
except Exception:
    audit_logs_count = 0

# Quick Action Bar
qa1, qa2, qa3 = st.columns([1.4, 1.1, 1.1])
with qa1:
    if st.button("🚀 Quick Demo: Screen 15 Sample Resumes", type="primary", use_container_width=True):
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def _on_progress(cur: int, tot: int, msg: str) -> None:
            progress_bar.progress(min(1.0, cur / max(1, tot)))
            status_text.caption(f"Screening [{cur}/{tot}] {msg}")

        with st.spinner("Analyzing resumes and computing transparent scores..."):
            run_demo_screening(max_count=15, progress_callback=_on_progress)
        progress_bar.empty()
        status_text.empty()
        st.rerun()

with qa2:
    if st.button("📝 Customize Job Role & Skills", use_container_width=True):
        st.switch_page("pages/1_Job_Description_Setup.py")

with qa3:
    if st.button("📂 Upload Your Own Resumes", use_container_width=True):
        st.switch_page("pages/2_Candidate_Screening_Pipeline.py")

st.write("")

# Executive KPI Row
strong_count = sum(1 for c in ranked if c.score_breakdown and c.score_breakdown.review_band == "Strong match")
flagged_count = sum(1 for c in ranked if c.score_breakdown and c.score_breakdown.gated)

col1, col2, col3, col4 = st.columns(4)
with col1:
    role_title = active_jd.title if active_jd else "Not Selected"
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="font-size:1.15rem;">{role_title}</div>
            <div class="metric-lbl">Active Target Role</div>
        </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{len(ranked)}</div>
            <div class="metric-lbl">Candidates Screened</div>
        </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color:#16a34a;">{strong_count}</div>
            <div class="metric-lbl">Strong Matches</div>
        </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color:#7c3aed;">{audit_logs_count}</div>
            <div class="metric-lbl">Recruiter Decisions Logged</div>
        </div>
    """, unsafe_allow_html=True)

st.write("")

# Interactive Live Results Section
if ranked:
    st.markdown("### 🏆 Live Screening Snapshot")
    left_col, right_col = st.columns([1.35, 1])

    with left_col:
        st.markdown("##### Top Candidate Matches")
        for cand in ranked[:4]:
            bd = cand.score_breakdown
            pct = int(round(bd.total_score * 100))
            is_rev = cand.candidate_id in st.session_state.revealed_names_auth
            name_lbl = cand.revealed_name if (is_rev and cand.revealed_name) else f"Candidate {cand.candidate_id}"
            pills_html = get_skill_pills_html(cand.skills, variant="neutral", max_items=6)

            st.markdown(f"""
                <div class="cand-card">
                    <div class="cand-card-header">
                        <span class="cand-title">#{cand.rank} • {name_lbl}</span>
                        <span class="cand-score-pill">{pct}% Match</span>
                    </div>
                    <div style="margin-bottom:0.45rem;">
                        {get_band_badge_html(bd.review_band)} &nbsp; {get_gate_badge_html(bd.gated)}
                        &nbsp; <span style="font-size:0.82rem;opacity:0.8;">• {cand.years_experience:.1f} yrs exp • {cand.degree_name or 'Degree N/A'}</span>
                    </div>
                    <div>{pills_html}</div>
                </div>
            """, unsafe_allow_html=True)

            b_c1, b_c2 = st.columns(2)
            with b_c1:
                if st.button(f"🔍 Inspect {cand.candidate_id}", key=f"home_insp_{cand.candidate_id}", use_container_width=True):
                    st.session_state.selected_candidate_id = cand.candidate_id
                    st.switch_page("pages/3_Explainability_Deep_Dive.py")
            with b_c2:
                if st.button(f"🧑‍⚖️ Decide on {cand.candidate_id}", key=f"home_dec_{cand.candidate_id}", use_container_width=True):
                    st.session_state.selected_candidate_id = cand.candidate_id
                    st.switch_page("pages/4_Human_In_The_Loop_Audit.py")

    with right_col:
        st.markdown("##### Candidate Pool Breakdown")
        potential_count = sum(1 for c in ranked if c.score_breakdown and c.score_breakdown.review_band == "Potential match")
        review_count = sum(1 for c in ranked if c.score_breakdown and c.score_breakdown.review_band == "Requires review")

        fig_donut = go.Figure(data=[go.Pie(
            labels=["Strong Match", "Potential Match", "Needs Review"],
            values=[strong_count, potential_count, review_count],
            hole=0.58,
            marker=dict(colors=["#2563eb", "#f59e0b", "#94a3b8"]),
            textinfo="label+value",
        )])
        fig_donut.update_layout(
            margin=dict(l=10, r=10, t=20, b=10),
            height=300,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_donut, use_container_width=True)

        st.info(
            f"**{flagged_count}** of **{len(ranked)}** candidates are missing at least one required skill "
            "and are clearly flagged for human review rather than silently hidden."
        )
        if st.button("📋 View Full Ranked List →", use_container_width=True):
            st.switch_page("pages/2_Candidate_Screening_Pipeline.py")

else:
    st.markdown("### ✨ Get Started in 3 Simple Steps")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        **1. Pick or Customize a Role**  
        Choose a ready-made role (Java, Data Science, DevOps, Frontend) or upload your own job description.
        """)
    with s2:
        st.markdown("""
        **2. Screen Resumes Anonymously**  
        Names, emails, and demographic clues are automatically hidden before scoring to keep reviews fair.
        """)
    with s3:
        st.markdown("""
        **3. Review Evidence & Decide**  
        See exact resume highlights for every score, audit fairness metrics, and record your hiring decisions.
        """)

    st.info("💡 Click **🚀 Quick Demo: Screen 15 Sample Resumes** above to try the system immediately!")

st.write("")

# Backend / Technical Architecture tucked cleanly out of sight
with st.expander("🔬 Technical Overview & Scoring Details (Optional)"):
    t1, t2 = st.tabs(["How Scoring Works", "Privacy & Governance"])
    with t1:
        st.markdown("""
        - **Multi-Factor Weighted Score**: Combines mandatory skills coverage, preferred skills, semantic resume alignment, years of experience, and education level.
        - **Transparent Gate Flagging**: Candidates missing a mandatory requirement are flagged for recruiter verification—never silently discarded.
        - **Deterministic Evidence**: Every matched skill links directly to a verified resume snippet.
        """)
    with t2:
        st.markdown("""
        - **Demographic Quarantine**: Names, contact info, pronouns, and demographic affiliations are masked prior to scoring and isolated in a restricted SQLite audit store.
        - **Human-in-the-Loop Audit**: Recruiter accept/reject/override actions and name-unmasking requests require a written justification logged to SQLite.
        """)
