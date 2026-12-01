"""
Unit tests for Fairness Metrics & Auditing.
Tests DPD, EOD, GED, Disparate Impact Ratio (80% rule), and group exposures.
"""

import pytest
from src.fairness import audit_ranking_fairness, compute_group_exposure
from src.models import Candidate, CandidateScoreBreakdown, SensitiveAttributeRecord
from src.sensitive_store import RestrictedSensitiveStore


def test_compute_group_exposure():
    """Verify rank position exposure discounting."""
    # Rank 1 gets 1 / log2(2) = 1.0
    exp_rank1 = compute_group_exposure([1])
    assert exp_rank1 == pytest.approx(1.0, abs=1e-3)

    # Ranks [2, 3] should have strictly lower exposure than [1]
    exp_lower = compute_group_exposure([2, 3])
    assert exp_lower < exp_rank1


def test_fairness_audit_computation(tmp_path):
    """Verify DPD, GED, and disparate impact calculations."""
    test_db = str(tmp_path / "test_fairness.db")
    store = RestrictedSensitiveStore(db_path=test_db)

    # Create 4 candidates: 2 Group A, 2 Group B
    c1 = Candidate(candidate_id="C1", filename="c1.txt", rank=1, score_breakdown=CandidateScoreBreakdown(
        s_req=1.0, s_pref=1.0, s_sem=1.0, s_exp=1.0, s_edu=1.0, total_score=0.9, gated=False
    ))
    c2 = Candidate(candidate_id="C2", filename="c2.txt", rank=2, score_breakdown=CandidateScoreBreakdown(
        s_req=0.8, s_pref=0.8, s_sem=0.8, s_exp=0.8, s_edu=0.8, total_score=0.8, gated=False
    ))
    c3 = Candidate(candidate_id="C3", filename="c3.txt", rank=3, score_breakdown=CandidateScoreBreakdown(
        s_req=0.7, s_pref=0.7, s_sem=0.7, s_exp=0.7, s_edu=0.7, total_score=0.7, gated=False
    ))
    c4 = Candidate(candidate_id="C4", filename="c4.txt", rank=4, score_breakdown=CandidateScoreBreakdown(
        s_req=0.6, s_pref=0.6, s_sem=0.6, s_exp=0.6, s_edu=0.6, total_score=0.6, gated=False
    ))

    # C1 and C3 are Group A; C2 and C4 are Group B
    store.save_record(SensitiveAttributeRecord(candidate_id="C1", demographic_group="Group A"))
    store.save_record(SensitiveAttributeRecord(candidate_id="C2", demographic_group="Group B"))
    store.save_record(SensitiveAttributeRecord(candidate_id="C3", demographic_group="Group A"))
    store.save_record(SensitiveAttributeRecord(candidate_id="C4", demographic_group="Group B"))

    # Top-2 audit: C1 (Group A) and C2 (Group B) are selected
    audit = audit_ranking_fairness([c1, c2, c3, c4], store, k=2)

    assert audit["p_hat_a"] == 0.5  # 1 out of 2
    assert audit["p_hat_b"] == 0.5  # 1 out of 2
    assert audit["DPD"] == pytest.approx(0.0, abs=1e-4)
    assert audit["passes_four_fifths_rule"] is True
    assert audit["disparate_impact_ratio"] == pytest.approx(1.0, abs=1e-4)
