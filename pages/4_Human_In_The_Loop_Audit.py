"""
Page 4: Hiring Decisions & Audit Trail.
Human-in-the-Loop decision cockpit with mandatory recruiter reasons,
live decision summary counters, searchable audit log, and hidden admin retention controls.
"""

from datetime import datetime, timezone
import pandas as pd
import streamlit as st

from src.audit_log import (
    export_audit_log_csv,
    get_all_audit_logs,
    log_recruiter_decision,
    purge_data_older_than,
)
from src.db import get_db_connection
from src.models import RecruiterDecision
from src.ui_state import (
    get_band_badge_html,
    get_gate_badge_html,
    init_session_state,
    inject_custom_css,
    render_sidebar_summary,
    render_workflow_stepper,
)
from src.utils import PROJECT_ROOT

st.set_page_config(page_title="Hiring Decisions & Audit", page_icon="🧑‍⚖️", layout="wide")
init_session_state()
inject_custom_css()
render_sidebar_summary()

render_workflow_stepper(active_step=4)
st.title("🧑‍⚖️ Hiring Decisions & Audit Trail")
st.caption("Record shortlist, rank-override, or decline decisions with transparent written reasons.")

jd = st.session_state.active_jd
ranked_cands = st.session_state.ranked_candidates

# 1. Decision Cockpit
st.subheader("1. Record a Hiring Decision")

if not ranked_cands:
    st.info("Screen candidates first to record hiring decisions.")
    if st.button("Go to Candidate Screening"):
        st.switch_page("pages/2_Candidate_Screening_Pipeline.py")
else:
    cand_ids = [c.candidate_id for c in ranked_cands]
    default_idx = cand_ids.index(st.session_state.selected_candidate_id) if st.session_state.selected_candidate_id in cand_ids else 0

    sel_cid = st.selectbox(
        "Choose Candidate",
        cand_ids,
        index=default_idx,
        format_func=lambda cid: next(
            (f"#{c.rank} • {c.candidate_id} ({int(round(c.score_breakdown.total_score*100))}% — {c.score_breakdown.review_band})"
             for c in ranked_cands if c.candidate_id == cid and c.score_breakdown),
            cid,
        ),
    )
    st.session_state.selected_candidate_id = sel_cid
    cand = next((c for c in ranked_cands if c.candidate_id == sel_cid), None)

    if cand and cand.score_breakdown:
        bd = cand.score_breakdown
        pct = int(round(bd.total_score * 100))

        st.markdown(f"""
            <div class="cand-card">
                <div class="cand-card-header">
                    <span class="cand-title">Rank #{cand.rank} • {cand.candidate_id}</span>
                    <span class="cand-score-pill">{pct}% Match</span>
                </div>
                <div>
                    {get_band_badge_html(bd.review_band)} &nbsp; {get_gate_badge_html(bd.gated)}
                    &nbsp; • &nbsp; {cand.years_experience:.1f} yrs exp &nbsp; • &nbsp; {cand.degree_name or 'N/A'}
                </div>
            </div>
        """, unsafe_allow_html=True)

        action_label_map = {
            "✅ Shortlist (ACCEPT)": "ACCEPT",
            "🔄 Adjust Rank (MODIFY)": "MODIFY",
            "❌ Decline (REJECT)": "REJECT",
        }
        chosen_label = st.radio(
            "Select Action",
            list(action_label_map.keys()),
            horizontal=True,
        )
        action = action_label_map[chosen_label]

        with st.form("recruiter_action_form", clear_on_submit=True):
            new_rank_val = None
            if action == "MODIFY":
                new_rank_val = st.number_input(
                    "New Rank Position",
                    min_value=1,
                    max_value=len(ranked_cands),
                    value=int(cand.rank or 1),
                    step=1,
                )

            reason = st.text_area(
                "Decision Reason (Required)",
                placeholder="Briefly explain why this candidate is being shortlisted, adjusted, or declined...",
                height=95,
            )
            notes = st.text_input("Optional Interview / Recruiter Notes", placeholder="e.g., Strong system design background")

            submit_action = st.form_submit_button("💾 Save Decision", type="primary", use_container_width=True)
            if submit_action:
                if not reason.strip():
                    st.error("Please enter a short written reason before saving your decision.")
                else:
                    prev_r = cand.rank
                    try:
                        row_id = log_recruiter_decision(
                            decision=RecruiterDecision(
                                candidate_id=cand.candidate_id,
                                job_id=jd.job_id if jd else "JOB-DEFAULT",
                                action=action,
                                reason=reason.strip(),
                                recruiter_notes=notes.strip() if notes else None,
                                previous_rank=prev_r,
                                new_rank=int(new_rank_val) if new_rank_val else prev_r,
                            )
                        )
                        if action == "MODIFY" and new_rank_val:
                            cand.rank = int(new_rank_val)
                        st.success(f"✅ Decision saved (Audit Entry #{row_id}).")
                    except Exception as err:
                        st.error(f"Could not save decision: {err}")

st.divider()

# 2. Decision History & Summary
st.subheader("2. Decision History")
all_logs = get_all_audit_logs()

if not all_logs:
    st.info("No recruiter decisions recorded yet.")
else:
    accept_cnt = sum(1 for l in all_logs if l["action"] == "ACCEPT")
    modify_cnt = sum(1 for l in all_logs if l["action"] == "MODIFY")
    reject_cnt = sum(1 for l in all_logs if l["action"] == "REJECT")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(all_logs)}</div><div class="metric-lbl">Total Logged</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#16a34a;">{accept_cnt}</div><div class="metric-lbl">Shortlisted</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#d97706;">{modify_cnt}</div><div class="metric-lbl">Rank Adjusted</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#dc2626;">{reject_cnt}</div><div class="metric-lbl">Declined</div></div>', unsafe_allow_html=True)

    st.write("")
    f1, f2 = st.columns(2)
    with f1:
        action_filter = st.multiselect(
            "Filter Action",
            ["ACCEPT", "REJECT", "MODIFY", "REVEAL_NAME"],
            default=["ACCEPT", "REJECT", "MODIFY", "REVEAL_NAME"],
        )
    with f2:
        cand_filter = st.text_input("Search Candidate ID", placeholder="e.g. CAND-001")

    filtered_logs = [l for l in all_logs if l["action"] in action_filter]
    if cand_filter.strip():
        filtered_logs = [l for l in filtered_logs if cand_filter.strip().upper() in l["candidate_id"].upper()]

    if filtered_logs:
        logs_df = pd.DataFrame(filtered_logs)
        cols_present = [c for c in ["id", "timestamp", "candidate_id", "action", "reason", "recruiter_notes", "previous_rank", "new_rank"] if c in logs_df.columns]
        st.dataframe(logs_df[cols_present], use_container_width=True, hide_index=True)

        st.download_button(
            "📥 Export Audit History (CSV)",
            data=export_audit_log_csv(),
            file_name=f"audit_log_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No audit entries match your filter.")

st.write("")

# 3. Admin & Privacy Retention hidden cleanly in expander
with st.expander("⚙️ Admin & Data Retention Settings"):
    st.caption("GDPR / CCPA compliance tools for clearing old uploaded files or temporary candidate records.")
    retention_days = st.slider("Retention Window (Days)", min_value=0, max_value=90, value=30)
    purge_uploads = st.checkbox("Remove uploaded resume files older than window", value=True)
    purge_db_records = st.checkbox("Remove candidate database records older than window", value=False)

    if st.button("🗑️ Run Retention Cleanup"):
        uploads_dir = str(PROJECT_ROOT / "data" / "uploads")
        if retention_days == 0:
            deleted_files = 0
            if purge_uploads and (PROJECT_ROOT / "data" / "uploads").exists():
                for f in (PROJECT_ROOT / "data" / "uploads").glob("*.*"):
                    try:
                        f.unlink()
                        deleted_files += 1
                    except Exception:
                        pass
            deleted_db = 0
            if purge_db_records:
                conn = get_db_connection()
                try:
                    with conn:
                        cur = conn.cursor()
                        cur.execute("DELETE FROM candidates")
                        deleted_db = cur.rowcount
                finally:
                    conn.close()
            st.success(f"Cleanup complete: removed {deleted_files} upload(s) and {deleted_db} candidate record(s).")
        else:
            files_del, db_del = purge_data_older_than(
                days=retention_days,
                uploads_dir=uploads_dir if purge_uploads else str(PROJECT_ROOT / "data" / "_nonexistent_"),
                purge_candidates=purge_db_records,
            )
            st.success(f"Cleanup complete: removed {files_del} file(s) and {db_del} expired DB record(s).")
