"""
Unit tests for Multi-Factor Scoring, Review Bands, and Ranking.
Tests component score calculations, weight normalization, mandatory gating flags,
review band thresholds, and rank ordering.
"""

import pytest
from src.models import Candidate, CandidateMatchResult, EvidenceSnippet, JobDescription, Requirement
from src.ranking import filter_candidates, rank_candidates
from src.scoring import (
    compute_s_edu,
    compute_s_exp,
    compute_s_pref,
    compute_s_req,
    normalize_weights,
    score_candidate,
)


def test_normalize_weights():
    """Verify weight normalization sums to 1.0 and handles unbalanced inputs."""
    unbalanced = {"w_req": 2.0, "w_pref": 1.0, "w_sem": 1.0, "w_exp": 0.5, "w_edu": 0.5}
    normed = normalize_weights(unbalanced)
    assert sum(normed.values()) == pytest.approx(1.0, abs=1e-5)
    assert normed["w_req"] > normed["w_pref"]


def test_compute_s_exp():
    """Verify experience ratio clamping."""
    assert compute_s_exp(5.0, 4.0) == 1.0
    assert compute_s_exp(2.0, 4.0) == 0.5
    assert compute_s_exp(0.0, 4.0) == 0.0
    assert compute_s_exp(5.0, 0.0) == 1.0


def test_compute_s_edu():
    """Verify education level ratio."""
    assert compute_s_edu(3.0, 3.0) == 1.0  # Bachelor meets Bachelor
    assert compute_s_edu(4.0, 3.0) == 1.0  # Master exceeds Bachelor
    assert compute_s_edu(2.0, 4.0) == 0.5  # Associate vs Master


def test_mandatory_gating_flag():
    """Verify missing mandatory item sets gated=True."""
    jd = JobDescription(
        job_id="JOB-GATE",
        title="Software Engineer",
        raw_text="",
        mandatory_requirements=[
            Requirement(name="Python", is_mandatory=True),
            Requirement(name="Kubernetes", is_mandatory=True),
        ],
        preferred_requirements=[],
        min_years_experience=2.0,
        target_degree_level=3.0,
    )

    # Candidate has Python, but missing Kubernetes
    cand = Candidate(
        candidate_id="CAND-GATE-1",
        filename="c1.txt",
        skills=["Python"],
        years_experience=3.0,
        degree_level=3.0,
    )

    bd = score_candidate(cand, jd)
    assert bd.gated is True
    assert "Kubernetes" in bd.missing_mandatory


def test_ranking_and_filtering():
    """Verify candidates are sorted descending by score and filterable."""
    jd = JobDescription(
        job_id="JOB-RANK",
        title="Developer",
        raw_text="",
        mandatory_requirements=[Requirement(name="Python", is_mandatory=True)],
        preferred_requirements=[Requirement(name="Docker", is_mandatory=False)],
        min_years_experience=2.0,
        target_degree_level=3.0,
    )

    cand_strong = Candidate(
        candidate_id="CAND-STRONG",
        filename="strong.txt",
        skills=["Python", "Docker"],
        years_experience=4.0,
        degree_level=3.0,
    )

    cand_weak = Candidate(
        candidate_id="CAND-WEAK",
        filename="weak.txt",
        skills=[],
        years_experience=0.5,
        degree_level=1.0,
    )

    ranked, failed = rank_candidates([cand_weak, cand_strong], jd)
    assert len(ranked) == 2
    assert ranked[0].candidate_id == "CAND-STRONG"
    assert ranked[0].rank == 1
    assert ranked[1].candidate_id == "CAND-WEAK"
    assert ranked[1].rank == 2

    # Test filtering
    filtered = filter_candidates(ranked, selected_bands=["Strong match", "Potential match"])
    assert any(c.candidate_id == "CAND-STRONG" for c in filtered)
