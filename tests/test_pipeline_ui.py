"""
Unit tests for Pipeline Integration and UI State Management.
Tests initialization of default session state, sample resume processing,
and database persistence.
"""

import pytest
from src.db import get_all_jobs, init_database, save_job
from src.jd_parser import parse_job_description
from src.pipeline import (
    execute_ranking,
    get_default_sensitive_store,
    process_candidate_document,
    process_sample_resumes_pool,
)
from src.utils import PROJECT_ROOT


def test_process_candidate_pipeline(tmp_path):
    """Verify end-to-end processing of a sample candidate document."""
    test_db = str(tmp_path / "test_pipe.db")
    sensitive_store = get_default_sensitive_store(db_path=test_db)

    sample_resume = PROJECT_ROOT / "data" / "sample_resumes" / "CAND-001.txt"
    assert sample_resume.exists()

    cand = process_candidate_document(sample_resume, "CAND-001", sensitive_store)

    assert cand.parse_failed is False
    assert len(cand.cleaned_text) > 50
    assert len(cand.masked_text) > 50
    assert len(cand.skills) > 0
    assert cand.years_experience > 0
    assert cand.sensitive_record is not None


def test_ranking_pipeline_execution(tmp_path):
    """Verify screening and ranking against a parsed job description."""
    test_db = str(tmp_path / "test_rank.db")
    sensitive_store = get_default_sensitive_store(db_path=test_db)

    jd_text = """Job Title: Java Backend Developer
Mandatory Requirements:
- Java
- Spring Boot
- SQL
Preferred Requirements:
- Docker
Experience: 3 years. Education: Bachelor's Degree."""

    jd = parse_job_description(jd_text, job_id="JOB-PIPE-TEST")
    save_job(jd, db_path=test_db)

    # Process 2 sample resumes
    sample_pool = process_sample_resumes_pool(sensitive_store, max_count=2)
    assert len(sample_pool) == 2

    ranked, failed = execute_ranking(sample_pool, jd, db_path=test_db)
    assert len(ranked) == 2
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2
    assert ranked[0].score_breakdown is not None
    assert ranked[0].score_breakdown.total_score >= ranked[1].score_breakdown.total_score
