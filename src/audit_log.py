"""
Audit Logging and Human-in-the-Loop Governance.
Enforces the mandatory requirement that every recruiter action (ACCEPT, REJECT, MODIFY, REVEAL_NAME)
MUST provide a non-empty textual justification. Records all actions with timestamps
in SQLite and supports CSV exports and GDPR/CCPA data retention purging.
"""

from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.db import get_db_connection
from src.models import RecruiterDecision
from src.utils import logger, PROJECT_ROOT


def log_recruiter_decision(
    decision: RecruiterDecision,
    db_path: Optional[str] = None,
) -> int:
    """
    Record a recruiter decision in the audit log.
    Strictly validates that a reason is provided.
    Returns inserted row ID.
    """
    if not decision.reason or not decision.reason.strip():
        raise ValueError("Audit log requirement failed: Recruiter action REQUIRES a non-empty justification reason.")

    valid_actions = ["ACCEPT", "REJECT", "MODIFY", "REVEAL_NAME"]
    if decision.action.upper() not in valid_actions:
        raise ValueError(f"Invalid action '{decision.action}'. Permitted: {valid_actions}")

    conn = get_db_connection(db_path)
    try:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO audit_log
                (timestamp, job_id, candidate_id, action, reason, recruiter_notes, previous_rank, new_rank)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now_str,
                decision.job_id,
                decision.candidate_id,
                decision.action.upper(),
                decision.reason.strip(),
                decision.recruiter_notes or "",
                decision.previous_rank,
                decision.new_rank,
            ))
            row_id = cur.lastrowid
            logger.info(f"Recorded recruiter decision ID {row_id} for candidate {decision.candidate_id}: {decision.action}")
            return row_id
    finally:
        conn.close()


def get_all_audit_logs(
    job_id: Optional[str] = None,
    candidate_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve audit logs with optional filtering, ordered by timestamp descending."""
    conn = get_db_connection(db_path)
    try:
        query = "SELECT id, timestamp, job_id, candidate_id, action, reason, recruiter_notes, previous_rank, new_rank FROM audit_log"
        params = []
        conditions = []

        if job_id:
            conditions.append("job_id = ?")
            params.append(job_id)
        if candidate_id:
            conditions.append("candidate_id = ?")
            params.append(candidate_id)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY id DESC"

        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()

        logs = []
        for r in rows:
            logs.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "job_id": r["job_id"],
                "candidate_id": r["candidate_id"],
                "action": r["action"],
                "reason": r["reason"],
                "recruiter_notes": r["recruiter_notes"],
                "previous_rank": r["previous_rank"],
                "new_rank": r["new_rank"],
            })
        return logs
    finally:
        conn.close()


def export_audit_log_to_dataframe(db_path: Optional[str] = None) -> pd.DataFrame:
    """Export complete audit log as a pandas DataFrame for UI rendering and CSV export."""
    logs = get_all_audit_logs(db_path=db_path)
    if not logs:
        return pd.DataFrame(columns=[
            "ID", "Timestamp (UTC)", "Job ID", "Candidate ID", "Action",
            "Reason", "Recruiter Notes", "Previous Rank", "New Rank"
        ])

    return pd.DataFrame([
        {
            "ID": l["id"],
            "Timestamp (UTC)": l["timestamp"],
            "Job ID": l["job_id"],
            "Candidate ID": l["candidate_id"],
            "Action": l["action"],
            "Reason": l["reason"],
            "Recruiter Notes": l["recruiter_notes"],
            "Previous Rank": l["previous_rank"] if l["previous_rank"] is not None else "-",
            "New Rank": l["new_rank"] if l["new_rank"] is not None else "-",
        }
        for l in logs
    ])


def export_audit_log_csv(db_path: Optional[str] = None) -> bytes:
    """Export complete audit log as UTF-8 CSV bytes."""
    df = export_audit_log_to_dataframe(db_path=db_path)
    return df.to_csv(index=False).encode("utf-8")


def purge_data_older_than(
    days: int,
    uploads_dir: Optional[str] = None,
    db_path: Optional[str] = None,
    purge_candidates: bool = False,
) -> Tuple[int, int]:
    """
    GDPR/CCPA compliance utility: Purges uploaded files and audit records
    older than the specified retention period.
    Returns (files_deleted_count, db_records_deleted_count).
    """
    cutoff_time = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    cutoff_str = cutoff_time.strftime("%Y-%m-%d %H:%M:%S")

    # 1. Purge physical files in uploads directory
    uploads_path = Path(uploads_dir or (PROJECT_ROOT / "data" / "uploads"))
    files_deleted = 0
    if uploads_path.exists():
        for file in uploads_path.iterdir():
            if file.is_file():
                file_mtime = datetime.fromtimestamp(file.stat().st_mtime)
                if file_mtime < cutoff_time:
                    try:
                        file.unlink()
                        files_deleted += 1
                    except Exception as e:
                        logger.error(f"Failed to delete file {file}: {e}")

    # 2. Purge audit records (and optionally candidate records)
    conn = get_db_connection(db_path)
    records_deleted = 0
    try:
        with conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM audit_log WHERE timestamp < ?", (cutoff_str,))
            records_deleted += cur.rowcount
            if purge_candidates:
                cur.execute("DELETE FROM candidates WHERE created_at < ?", (cutoff_str,))
                records_deleted += cur.rowcount
            logger.info(f"Purged {records_deleted} DB records older than {cutoff_str}.")
    finally:
        conn.close()

    return files_deleted, records_deleted
