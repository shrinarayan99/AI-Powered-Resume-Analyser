"""
Unit tests for File Ingestion and Text Extraction.
Tests PDF, DOCX, TXT parsers, file size limits, short-text rejection,
and corrupt/missing document handling.
"""

from pathlib import Path
import pytest
from src.ingestion import (
    extract_text_from_docx,
    extract_text_from_pdf,
    extract_text_from_txt,
    ingest_file,
    MIN_TEXT_CHARS,
    MIN_WORD_COUNT,
)

SAMPLE_RESUMES_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_resumes"


def test_extract_text_from_txt(tmp_path):
    """Verify TXT file reading."""
    test_file = tmp_path / "resume.txt"
    content = "Aarav Sharma\nSenior Java Developer with 5 years experience in Spring Boot."
    test_file.write_text(content, encoding="utf-8")

    text, err = extract_text_from_txt(str(test_file))
    assert err is None
    assert "Aarav Sharma" in text
    assert "Spring Boot" in text


def test_extract_text_from_pdf():
    """Verify real PDF extraction with PyMuPDF."""
    pdf_files = list(SAMPLE_RESUMES_DIR.glob("*.pdf"))
    assert len(pdf_files) > 0, "No sample PDF files found in data/sample_resumes"
    
    text, err = extract_text_from_pdf(str(pdf_files[0]))
    assert err is None
    assert len(text) > 100
    assert any(keyword in text.upper() for keyword in ["EXPERIENCE", "SKILLS", "EXPERTISE", "EMPLOYMENT", "EDUCATION"])


def test_extract_text_from_docx():
    """Verify real DOCX extraction with python-docx."""
    docx_files = list(SAMPLE_RESUMES_DIR.glob("*.docx"))
    assert len(docx_files) > 0, "No sample DOCX files found in data/sample_resumes"

    text, err = extract_text_from_docx(str(docx_files[0]))
    assert err is None
    assert len(text) > 100
    assert any(keyword in text.upper() for keyword in ["EXPERIENCE", "SKILLS", "EXPERTISE", "EMPLOYMENT", "EDUCATION"])


def test_ingest_missing_file():
    """Verify non-existent file produces parse_failed."""
    cand = ingest_file("non_existent_file.pdf", candidate_id="CAND-999")
    assert cand.parse_failed is True
    assert "File not found" in cand.parse_error


def test_ingest_empty_file(tmp_path):
    """Verify 0-byte file produces parse_failed."""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")

    cand = ingest_file(str(empty_file), candidate_id="CAND-000")
    assert cand.parse_failed is True
    assert "empty" in cand.parse_error.lower()


def test_ingest_short_text_rejection(tmp_path):
    """Verify too-short/corrupt text produces parse_failed."""
    short_file = tmp_path / "short.txt"
    short_file.write_text("John Doe. Software Developer.", encoding="utf-8")

    cand = ingest_file(str(short_file), candidate_id="CAND-001")
    assert cand.parse_failed is True
    assert "Extracted content too short" in cand.parse_error


def test_ingest_unsupported_format(tmp_path):
    """Verify unsupported file extension produces parse_failed."""
    bad_file = tmp_path / "resume.xyz"
    bad_file.write_text("Some text that is long enough to bypass character limit " * 10, encoding="utf-8")

    cand = ingest_file(str(bad_file), candidate_id="CAND-002")
    assert cand.parse_failed is True
    assert "Unsupported file extension" in cand.parse_error
