"""
Unit tests for Human-in-the-Loop Governance and Recruiter Audit Logging.
Verifies that all recruiter actions (ACCEPT, REJECT, MODIFY) require non-empty justifications,
that actions are persisted in SQLite with timestamps, and retrieval/filtering work correctly.
"""

import pytest
from src.audit_log import get_all_audit_logs, log_recruiter_decision
from src.db import init_database
from src.models import RecruiterDecision


def test_audit_log_requires_non_empty_reason(tmp_path):
    """Enforce policy: Recruiter action cannot be logged without justification."""
    test_db = str(tmp_path / "test_audit.db")
    init_database(test_db)

    # Empty reason should raise ValueError
    dec_empty = RecruiterDecision(
        candidate_id="CAND-001",
        job_id="JOB-001",
        action="ACCEPT",
        reason="",
    )
    with pytest.raises(ValueError, match="justification reason"):
        log_recruiter_decision(dec_empty, db_path=test_db)

    # Whitespace reason should also raise ValueError
    dec_space = RecruiterDecision(
        candidate_id="CAND-001",
        job_id="JOB-001",
        action="REJECT",
        reason="   ",
    )
    with pytest.raises(ValueError, match="justification reason"):
        log_recruiter_decision(dec_space, db_path=test_db)


def test_audit_log_records_valid_decision(tmp_path):
    """Verify successful insertion and retrieval of justified recruiter decisions."""
    test_db = str(tmp_path / "test_audit2.db")
    init_database(test_db)

    dec_valid = RecruiterDecision(
        candidate_id="CAND-002",
        job_id="JOB-001",
        action="MODIFY",
        reason="Demonstrated exceptional systems architecture skills during phone screen.",
        previous_rank=5,
        new_rank=1,
    )

    row_id = log_recruiter_decision(dec_valid, db_path=test_db)
    assert row_id > 0

    logs = get_all_audit_logs(candidate_id="CAND-002", db_path=test_db)
    assert len(logs) == 1
    assert logs[0]["action"] == "MODIFY"
    assert logs[0]["previous_rank"] == 5
    assert logs[0]["new_rank"] == 1
    assert "systems architecture" in logs[0]["reason"]
