"""
Unit tests for Skill Extraction and Alias Normalization.
Tests canonical taxonomy mapping, alias resolution ('k8s' -> 'Kubernetes', 'JS' -> 'JavaScript'),
source-span character offsets, context snippet generation, and ambiguous token handling.
"""

from src.skill_extraction import extract_skills_from_text
from src.utils import load_skills_taxonomy


def test_taxonomy_loading():
    """Verify taxonomy contains at least 250 skills."""
    taxonomy = load_skills_taxonomy()
    assert len(taxonomy) >= 250
    categories = set(s["category"] for s in taxonomy)
    assert "languages" in categories
    assert "web" in categories
    assert "databases" in categories
    assert "cloud" in categories
    assert "ml_ai" in categories
    assert "devops" in categories
    assert "soft_skills" in categories
    assert "tools" in categories


def test_alias_normalization():
    """Verify common tech abbreviations normalize to canonical skills."""
    text = "Proficient in JS, k8s orchestration, postgres database, and py scripting."
    skills, spans = extract_skills_from_text(text)

    assert "JavaScript" in skills  # Normalized from 'JS'
    assert "Kubernetes" in skills  # Normalized from 'k8s'
    assert "PostgreSQL" in skills  # Normalized from 'postgres'
    assert "Python" in skills      # Normalized from 'py'


def test_source_span_and_snippet_tracking():
    """Verify character offsets point accurately to the matched term in text."""
    text = "Developing microservices in Docker and Spring Boot for high throughput."
    skills, spans = extract_skills_from_text(text)

    docker_spans = [s for s in spans if s["skill"] == "Docker"]
    assert len(docker_spans) > 0
    d_span = docker_spans[0]
    start, end = d_span["start"], d_span["end"]
    assert text[start:end] == "Docker"
    assert "microservices" in d_span["snippet"]
    assert "Spring Boot" in d_span["snippet"]


def test_ambiguous_short_token_boundary():
    """Verify single-letter skills like 'C' are not matched falsely in words like 'Cat' or 'Class'."""
    text_false = "Cat walks across the room and creates a class of problems."
    skills_false, _ = extract_skills_from_text(text_false)
    assert "C" not in skills_false

    text_true = "Proficient in C programming and C++ development."
    skills_true, _ = extract_skills_from_text(text_true)
    assert "C" in skills_true
    assert "C++" in skills_true
