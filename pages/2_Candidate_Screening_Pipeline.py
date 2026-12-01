"""
Page 2: Candidate Screening & Interactive Leaderboard.
Clean candidate upload/pool screening, interactive visual distribution,
quick candidate preview drawer, and guarded identity unmasking.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.audit_log import log_recruiter_decision
from src.models import RecruiterDecision
from src.pipeline import (
    execute_ranking,
    process_sample_resumes_pool,
    process_uploaded_files_batch,
)
from src.ranking import export_candidates_to_dataframe, filter_candidates
from src.ui_state import (
    get_band_badge_html,
    get_gate_badge_html,
    get_skill_pills_html,
    init_session_state,
    inject_custom_css,
    render_sidebar_summary,
    render_workflow_stepper,
)
from src.utils import PROJECT_ROOT

st.set_page_config(page_title="Candidate Screening", page_icon="⚙️", layout="wide")
init_session_state()
inject_custom_css()
render_sidebar_summary()

render_workflow_stepper(active_step=2)
st.title("⚙️ Candidate Screening & Ranking")

if not st.session_state.active_jd:
    st.error("No active job role found. Please configure a role first.")
    if st.button("Go to Role Setup"):
        st.switch_page("pages/1_Job_Description_Setup.py")
    st.stop()

jd = st.session_state.active_jd
sensitive_store = st.session_state.sensitive_store
bands_cfg = st.session_state.config.get("bands", {})
strong_thresh = float(bands_cfg.get("strong_match_threshold", 0.75))
potential_thresh = float(bands_cfg.get("potential_match_threshold", 0.50))

# Compact Active Role Bar
st.info(
    f"🎯 **Active Role:** {jd.title} • **{len(jd.mandatory_requirements)}** Must-Have Skills • "
    f"**{len(jd.preferred_requirements)}** Bonus Skills • **{jd.min_years_experience:.1f}+ yrs** Experience"
)

if st.session_state.ranked_candidates and st.session_state.get("scored_job_id") not in (None, jd.job_id):
    st.warning("Your active role changed since the last run. Click **Run Screening** below to re-score candidates.")

# Resume Input Selection
st.subheader("1. Choose Resumes to Screen")
s_col1, s_col2 = st.columns([1.2, 1.8])

with s_col1:
    cand_source = st.radio(
        "Resume Source",
        ["Sample Resume Pool (44 Resumes)", "Upload Resumes (PDF, DOCX, TXT)"],
        index=0,
    )

uploaded_files = []
max_sample_count = 20
with s_col2:
    if cand_source == "Sample Resume Pool (44 Resumes)":
        max_sample_count = st.slider("Number of Resumes to Screen", min_value=5, max_value=44, value=20, step=5)
    else:
        uploaded_files = st.file_uploader(
            "Upload Candidate Resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )

if st.button("🚀 Run Screening & Rank Candidates", type="primary", use_container_width=True):
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def update_progress(current: int, total: int, msg: str):
        progress_bar.progress(min(1.0, float(current) / float(max(1, total))))
        status_text.caption(f"[{current}/{total}] {msg}")

    with st.spinner("Anonymizing PII and evaluating candidate fit..."):
        if cand_source == "Sample Resume Pool (44 Resumes)":
            candidates = process_sample_resumes_pool(
                sensitive_store=sensitive_store,
                progress_callback=update_progress,
                max_count=max_sample_count,
            )
        else:
            if not uploaded_files:
                st.warning("Please upload at least one PDF, DOCX, or TXT resume.")
                st.stop()
            uploads_dir = PROJECT_ROOT / "data" / "uploads"
            candidates = process_uploaded_files_batch(
                uploaded_files=uploaded_files,
                uploads_dir=uploads_dir,
                sensitive_store=sensitive_store,
                progress_callback=update_progress,
            )

        status_text.caption("Computing match scores and ranking...")
        ranked_valid, failed = execute_ranking(
            candidates=candidates,
            jd=jd,
            strong_band_threshold=strong_thresh,
            potential_band_threshold=potential_thresh,
        )
        st.session_state.candidates_pool = candidates
        st.session_state.ranked_candidates = ranked_valid
        st.session_state.failed_candidates = failed
        st.session_state.scored_job_id = jd.job_id
        if ranked_valid:
            st.session_state.selected_candidate_id = ranked_valid[0].candidate_id

        progress_bar.empty()
        status_text.empty()
        st.success(f"Ranked **{len(ranked_valid)}** candidate(s) successfully!")

st.divider()

ranked_candidates = st.session_state.ranked_candidates
failed_candidates = st.session_state.get("failed_candidates", [])

if not ranked_candidates:
    st.info("Click **🚀 Run Screening & Rank Candidates** above to evaluate candidates.")
    st.stop()

# KPI Summary Row
st.subheader("2. Ranked Candidates")
m1, m2, m3, m4, m5 = st.columns(5)
strong_count = sum(1 for c in ranked_candidates if c.score_breakdown.review_band == "Strong match")
potential_count = sum(1 for c in ranked_candidates if c.score_breakdown.review_band == "Potential match")
review_count = sum(1 for c in ranked_candidates if c.score_breakdown.review_band == "Requires review")
gated_count = sum(1 for c in ranked_candidates if c.score_breakdown.gated)

with m1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(ranked_candidates)}</div><div class="metric-lbl">Screened</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#2563eb;">{strong_count}</div><div class="metric-lbl">Strong Match</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#d97706;">{potential_count}</div><div class="metric-lbl">Potential Match</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#64748b;">{review_count}</div><div class="metric-lbl">Needs Review</div></div>', unsafe_allow_html=True)
with m5:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#dc2626;">{gated_count}</div><div class="metric-lbl">Missing Must-Have</div></div>', unsafe_allow_html=True)

st.write("")

# Filters
fc1, fc2, fc3, fc4 = st.columns([1.6, 1.3, 1.3, 1.8])
with fc1:
    band_filter = st.multiselect(
        "Match Tier",
        ["Strong match", "Potential match", "Requires review"],
        default=["Strong match", "Potential match", "Requires review"],
    )
with fc2:
    hide_gated = st.checkbox("Only All Must-Haves Met", value=False)
with fc3:
    min_score_pct = st.slider("Min Match %", 0, 100, 0, 5)
with fc4:
    skill_search = st.text_input("Search by Skill", placeholder="e.g. Docker, Python, SQL")

filtered_cands = filter_candidates(
    candidates=ranked_candidates,
    selected_bands=band_filter,
    hide_flagged=hide_gated,
    min_score=min_score_pct / 100.0,
)
if skill_search.strip():
    term = skill_search.strip().lower()
    filtered_cands = [
        c for c in filtered_cands
        if any(term in s.lower() for s in c.skills) or (c.masked_text and term in c.masked_text.lower())
    ]

# Interactive Visual + Ranked Table
if filtered_cands:
    chart_df = pd.DataFrame([
        {
            "Candidate": c.candidate_id,
            "Match %": round(c.score_breakdown.total_score * 100, 1),
            "Experience (Yrs)": round(c.years_experience, 1),
            "Tier": c.score_breakdown.review_band,
        }
        for c in filtered_cands[:15]
    ])
    with st.expander("📊 Visual Score Comparison (Top 15 Filtered)", expanded=True):
        fig_bar = px.bar(
            chart_df,
            x="Candidate",
            y="Match %",
            color="Tier",
            color_discrete_map={
                "Strong match": "#2563eb",
                "Potential match": "#f59e0b",
                "Requires review": "#94a3b8",
            },
            hover_data=["Experience (Yrs)"],
            height=280,
        )
        fig_bar.update_layout(margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 105]))
        st.plotly_chart(fig_bar, use_container_width=True)

    table_rows = []
    for c in filtered_cands:
        bd = c.score_breakdown
        is_revealed = c.candidate_id in st.session_state.revealed_names_auth
        display_name = c.revealed_name if (is_revealed and c.revealed_name) else f"Anonymous ({c.candidate_id})"
        table_rows.append({
            "Rank": c.rank,
            "Candidate": display_name,
            "ID": c.candidate_id,
            "Match %": round(bd.total_score * 100, 1),
            "Tier": bd.review_band,
            "Must-Haves": "Missing Items" if bd.gated else "All Met",
            "Missing Skills": ", ".join(bd.missing_mandatory) if bd.missing_mandatory else "—",
            "Experience": f"{c.years_experience:.1f} yrs",
            "Education": c.degree_name or "N/A",
            "Key Skills": ", ".join(c.skills[:5]),
        })

    results_df = pd.DataFrame(table_rows)
    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Match %": st.column_config.ProgressColumn("Match %", min_value=0, max_value=100, format="%.1f%%"),
        },
    )

    # Quick Candidate Spotlight & Action Bar
    st.write("")
    st.subheader("3. Quick Candidate Preview & Next Step")
    sel_col1, sel_col2 = st.columns([1.4, 2])
    filtered_ids = [c.candidate_id for c in filtered_cands]
    default_sel_idx = (
        filtered_ids.index(st.session_state.selected_candidate_id)
        if st.session_state.selected_candidate_id in filtered_ids
        else 0
    )
    with sel_col1:
        selected_cid = st.selectbox("Pick Candidate to Preview", filtered_ids, index=default_sel_idx)
        st.session_state.selected_candidate_id = selected_cid
        sel_cand = next(c for c in filtered_cands if c.candidate_id == selected_cid)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("🔍 Deep Dive →", type="primary", use_container_width=True):
                st.switch_page("pages/3_Explainability_Deep_Dive.py")
        with b2:
            if st.button("🧑‍⚖️ Decide →", use_container_width=True):
                st.switch_page("pages/4_Human_In_The_Loop_Audit.py")

        export_df = export_candidates_to_dataframe(
            filtered_cands,
            reveal_names=bool(st.session_state.revealed_names_auth),
        )
        st.download_button(
            "📥 Export Filtered List (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"ranked_candidates_{jd.job_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with sel_col2:
        bd = sel_cand.score_breakdown
        pct = int(round(bd.total_score * 100))
        matched_names = [r.requirement.name for r in bd.match_results if r.match_score > 0]
        missing_names = [r.requirement.name for r in bd.match_results if r.match_score == 0]
        st.markdown(f"""
            <div class="cand-card">
                <div class="cand-card-header">
                    <span class="cand-title">#{sel_cand.rank} • {sel_cand.candidate_id}</span>
                    <span class="cand-score-pill">{pct}% Overall Fit</span>
                </div>
                <div style="margin-bottom:0.5rem;">
                    {get_band_badge_html(bd.review_band)} &nbsp; {get_gate_badge_html(bd.gated)}
                </div>
                <div style="font-size:0.86rem;margin-bottom:0.4rem;"><strong>Matched Requirements:</strong> {get_skill_pills_html(matched_names, 'ok', 8) or 'None'}</div>
                <div style="font-size:0.86rem;"><strong>Missing Requirements:</strong> {get_skill_pills_html(missing_names, 'miss', 8) or 'None'}</div>
            </div>
        """, unsafe_allow_html=True)
else:
    st.info("No candidates match your current filter settings.")

st.write("")

# Optional Drawers hidden neatly away
with st.expander("👤 Authorized Identity Unmasking (Requires Reason)"):
    st.caption("Names stay hidden by default to prevent bias. Revealing a name logs an audit entry.")
    r1, r2 = st.columns([1, 2])
    with r1:
        target_unmask_id = st.selectbox("Candidate ID", [c.candidate_id for c in ranked_candidates], key="unmask_sel")
    with r2:
        unmask_reason = st.text_input("Business Reason to Reveal Name", placeholder="e.g., Shortlisted for technical interview")
    if st.button("🔓 Reveal Name"):
        if not unmask_reason.strip():
            st.error("Please enter a short justification reason before revealing identity.")
        else:
            log_recruiter_decision(
                decision=RecruiterDecision(
                    candidate_id=target_unmask_id,
                    job_id=jd.job_id,
                    action="REVEAL_NAME",
                    reason=unmask_reason.strip(),
                )
            )
            st.session_state.revealed_names_auth.add(target_unmask_id)
            st.success(f"Identity for {target_unmask_id} unlocked and logged.")
            st.rerun()

if failed_candidates:
    with st.expander(f"⚠️ {len(failed_candidates)} Unreadable File(s) Excluded"):
        for fc in failed_candidates:
            st.write(f"- **{fc.filename}** (`{fc.candidate_id}`): {fc.parse_error}")
