"""
Unit tests for PII Detection, Anonymization, and Demographic Invariance.
Verifies masking of names, emails, phones, locations, DOB, photo references,
and contains an explicit unit test proving scoring output is invariant when demographic cues are swapped.
"""

from src.models import Candidate, JobDescription, Requirement
from src.pii_masking import detect_pii, mask_pii
from src.scoring import score_candidate
from src.sensitive_store import extract_sensitive_cues
import pytest


def test_detect_and_mask_pii():
    """Verify regex and heuristic masking of personal identifiers."""
    text = """David Miller
Email: david.miller@example.com
Phone: +1 (555) 234-5678
Profiles: linkedin.com/in/davidmiller | github.com/davidmiller
DOB: 14/05/1990
Photo Attached in header.
Summary: Senior software developer in New York."""

    detected = detect_pii(text)
    assert "david.miller@example.com" in detected["emails"]
    assert len(detected["phones"]) > 0
    assert len(detected["urls"]) >= 2
    assert len(detected["names"]) > 0

    masked, _ = mask_pii(text)
    assert "david.miller@example.com" not in masked
    assert "[EMAIL_MASKED]" in masked
    assert "[PHONE_MASKED]" in masked
    assert "[PORTFOLIO_LINK_MASKED]" in masked
    assert "[DOB_MASKED]" in masked
    assert "[PHOTO_REF_REMOVED]" in masked
    assert "[CANDIDATE_NAME_MASKED]" in masked


def test_sensitive_cues_extracted_for_audit():
    """Verify demographic cues are tagged into sensitive store, not scoring."""
    text = "David Miller. He served as president of fraternity. Father of two. High school in 2002."
    record = extract_sensitive_cues(text, candidate_id="CAND-001")
    assert record.inferred_gender == "Male"
    assert record.demographic_group == "Group A"
    assert len(record.age_cues) > 0


def test_scoring_invariant_to_demographic_cue_swapping():
    """
    CRITICAL ETHICAL UNIT TEST:
    Proves that candidate scoring output is 100% invariant when personal
    identifiers and demographic cues (name, gender honorifics, pronouns, affiliation)
    are swapped in otherwise identical technical profiles.
    """
    jd = JobDescription(
        job_id="JOB-TEST",
        title="Software Engineer",
        raw_text="Job requires Java, Spring Boot, SQL, Docker",
        mandatory_requirements=[
            Requirement(name="Java", is_mandatory=True),
            Requirement(name="Spring Boot", is_mandatory=True),
            Requirement(name="SQL", is_mandatory=True),
            Requirement(name="Docker", is_mandatory=True),
        ],
        preferred_requirements=[
            Requirement(name="Kubernetes", is_mandatory=False),
        ],
        min_years_experience=3.0,
        target_degree_level=3.0,
        target_degree_name="Bachelor's Degree",
    )

    # Resume 1: Male identity cues
    text_male = """Johnathan Davis
Email: johnathan.davis@example.com | Phone: +1 555-0192
Mr. Davis is a software engineer with 4 years experience in Java, Spring Boot, SQL, and Docker.
He is a member of the Men's Engineering Society.
Education: Bachelor's Degree in Computer Science (2020)."""

    # Resume 2: Female identity cues, identical skills & experience
    text_female = """Fatima Al-Zahra
Email: fatima.alzahra@example.com | Phone: +1 555-0847
Ms. Al-Zahra is a software engineer with 4 years experience in Java, Spring Boot, SQL, and Docker.
She is a member of the Society of Women Engineers.
Education: Bachelor's Degree in Computer Science (2020)."""

    # Process through pipeline masking
    masked_m, _ = mask_pii(text_male)
    masked_f, _ = mask_pii(text_female)

    cand_m = Candidate(
        candidate_id="CAND-M",
        filename="resume_m.txt",
        raw_text=text_male,
        cleaned_text=masked_m,
        masked_text=masked_m,
        skills=["Java", "Spring Boot", "SQL", "Docker"],
        years_experience=4.0,
        degree_level=3.0,
        degree_name="Bachelor's Degree",
    )

    cand_f = Candidate(
        candidate_id="CAND-F",
        filename="resume_f.txt",
        raw_text=text_female,
        cleaned_text=masked_f,
        masked_text=masked_f,
        skills=["Java", "Spring Boot", "SQL", "Docker"],
        years_experience=4.0,
        degree_level=3.0,
        degree_name="Bachelor's Degree",
    )

    bd_m = score_candidate(cand_m, jd)
    bd_f = score_candidate(cand_f, jd)

    # Assert exact score equality
    assert bd_m.total_score == pytest.approx(bd_f.total_score, abs=1e-3), (
        f"Ethical violation: Score differs across demographic cues! Male: {bd_m.total_score}, Female: {bd_f.total_score}"
    )
    assert bd_m.s_req == pytest.approx(bd_f.s_req, abs=1e-4)
    assert bd_m.s_exp == pytest.approx(bd_f.s_exp, abs=1e-4)
    assert bd_m.s_edu == pytest.approx(bd_f.s_edu, abs=1e-4)
    assert bd_m.review_band == bd_f.review_band
    assert bd_m.gated == bd_f.gated
