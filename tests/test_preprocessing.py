"""
Unit tests for Text Preprocessing and Section Segmentation.
Tests unicode normalization, header/footer removal, whitespace cleanup,
bullet point standardization, and section splitting.
"""

from src.preprocessing import (
    clean_whitespace,
    normalize_bullets,
    normalize_unicode,
    preprocess_text,
    remove_headers_footers,
    segment_sections,
)


def test_normalize_unicode():
    """Verify smart quotes and special dashes are standardized."""
    raw = "He said \u201chello\u201d and \u2018welcome\u2019 \u2014 test\u00a0spacing."
    clean = normalize_unicode(raw)
    assert '"hello"' in clean
    assert "'welcome'" in clean
    assert "-" in clean
    assert "\u00a0" not in clean


def test_normalize_bullets():
    """Verify stylized bullets are normalized to standard dashes."""
    raw = "Skills:\n• Python\n● Java\n▪ Docker\n► Kubernetes"
    clean = normalize_bullets(raw)
    assert "- Python" in clean
    assert "- Java" in clean
    assert "- Docker" in clean
    assert "- Kubernetes" in clean


def test_clean_whitespace():
    """Verify multiple spaces and excessive blank lines are condensed."""
    raw = "Line 1    with    spaces\n\n\n\n\nLine 2"
    clean = clean_whitespace(raw)
    assert "Line 1 with spaces" in clean
    assert "\n\n\n" not in clean


def test_remove_headers_footers():
    """Verify page numbers and confidentiality notices are stripped."""
    raw = "John Doe\nPage 1 of 3\nConfidential - All rights reserved\nExperience with Python."
    clean = remove_headers_footers(raw)
    assert "Page 1 of 3" not in clean
    assert "Confidential" not in clean
    assert "John Doe" in clean
    assert "Experience with Python." in clean


def test_segment_sections():
    """Verify section header detection and text splitting."""
    raw = """John Doe
SKILLS
Python, Java, Docker, SQL

PROFESSIONAL EXPERIENCE
Senior Engineer at TechCorp
Jan 2021 - Present

ACADEMIC QUALIFICATIONS
Bachelor of Technology in Computer Science
"""
    sections = segment_sections(raw)
    assert "skills" in sections
    assert "Python" in sections["skills"]
    assert "TechCorp" in sections["experience"]
    assert "Bachelor of Technology" in sections["education"]
