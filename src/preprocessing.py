"""
Text preprocessing and cleaning pipeline.
Normalizes unicode, standardizes bullets, strips recurring headers/footers,
and splits text into logical resume sections.
"""

import re
import unicodedata
from typing import Dict, List, Tuple


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters, curly quotes, en/em dashes, and special whitespace."""
    if not text:
        return ""
    # Normalize to NFKC
    norm = unicodedata.normalize("NFKC", text)
    # Replace stylized quotes and dashes
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u200b": "",
    }
    for old, new in replacements.items():
        norm = norm.replace(old, new)
    return norm


def normalize_bullets(text: str) -> str:
    """Standardize bullet characters into standard dash bullets."""
    if not text:
        return ""
    bullet_chars = r"[•●○▪■►*–—]"
    return re.sub(rf"(?:^|\n)\s*{bullet_chars}\s*", r"\n- ", text)


def clean_whitespace(text: str) -> str:
    """Condense excessive vertical and horizontal whitespace."""
    if not text:
        return ""
    # Replace multiple spaces with a single space (preserve newlines)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Remove consecutive empty lines (allow at most 1 empty line between paragraphs)
    cleaned_lines: List[str] = []
    prev_empty = False
    for line in lines:
        if not line:
            if not prev_empty:
                cleaned_lines.append("")
                prev_empty = True
        else:
            cleaned_lines.append(line)
            prev_empty = False
    return "\n".join(cleaned_lines).strip()


def remove_headers_footers(text: str) -> str:
    """Strip common page numbering, repeated document headers, and confidentiality notices."""
    if not text:
        return ""
    patterns = [
        r"(?i)^page\s+\d+\s+of\s+\d+\s*$",
        r"(?i)^page\s+\d+\s*$",
        r"(?i)^\d+\s*\|\s*page\s*$",
        r"(?i)confidential\s+-\s+all\s+rights\s+reserved",
        r"(?i)curriculum\s+vitae",
        r"(?i)resume\s*$",
    ]
    lines = text.splitlines()
    filtered = []
    for line in lines:
        stripped = line.strip()
        if any(re.match(pat, stripped) for pat in patterns):
            continue
        filtered.append(line)
    return "\n".join(filtered)


def preprocess_text(text: str) -> str:
    """Execute complete cleaning sequence."""
    if not text:
        return ""
    t = normalize_unicode(text)
    t = remove_headers_footers(t)
    t = normalize_bullets(t)
    t = clean_whitespace(t)
    return t


def segment_sections(text: str) -> Dict[str, str]:
    """
    Split resume text into standard thematic sections:
    summary, skills, experience, education, projects, certifications, general.
    """
    sections: Dict[str, str] = {
        "summary": "",
        "skills": "",
        "experience": "",
        "education": "",
        "projects": "",
        "certifications": "",
        "other": "",
    }
    
    header_patterns = {
        "skills": r"(?i)^(?:technical\s+)?skills(?:\s+and\s+competencies)?(?::)?$",
        "experience": r"(?i)^(?:work\s+|professional\s+)?experience|employment\s+history(?::)?$",
        "education": r"(?i)^education(?:al\s+background)?|academic\s+qualifications(?::)?$",
        "projects": r"(?i)^(?:key\s+|notable\s+)?projects(?::)?$",
        "certifications": r"(?i)^certifications?(?:\s+and\s+licenses)?(?::)?$",
        "summary": r"(?i)^(?:professional\s+)?summary|profile|about\s+me(?::)?$",
    }

    current_section = "other"
    section_lines: Dict[str, List[str]] = {k: [] for k in sections}

    for line in text.splitlines():
        line_clean = line.strip()
        matched_section = None
        for sec_name, pattern in header_patterns.items():
            if re.match(pattern, line_clean):
                matched_section = sec_name
                break
        
        if matched_section:
            current_section = matched_section
        else:
            section_lines[current_section].append(line)

    for sec, lines in section_lines.items():
        sections[sec] = "\n".join(lines).strip()

    return sections
