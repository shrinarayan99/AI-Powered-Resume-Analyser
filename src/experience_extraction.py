"""
Experience Extraction Module.
Extracts job roles, employment durations, calculated total years of experience,
and links extracted technical skills to specific professional positions.
"""

import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from src.utils import logger

CURRENT_YEAR = 2026

COMMON_ROLE_PATTERNS = [
    r"\b(?:senior|junior|lead|principal|associate|staff)?\s*(?:software|backend|frontend|full[- ]stack|devops|data|ml|machine\s+learning|cloud|system|site\s+reliability|qa|test)\s+(?:engineer|developer|architect|specialist|analyst|intern)\b",
    r"\b(?:data\s+scientist|data\s+analyst|business\s+analyst|product\s+manager|project\s+manager|scrum\s+master)\b",
    r"\b(?:tech\s+lead|engineering\s+manager|director\s+of\s+engineering|cto)\b",
]

# Patterns like "Jan 2020 - Dec 2022", "2019 - Present", "03/2018 to 05/2021"
DATE_RANGE_REGEX = re.compile(
    r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|\d{4})\s*(?:-|–|—|to)\s*((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|\d{4}|present|current|ongoing)\b",
    re.IGNORECASE
)

# Pattern like "5+ years of experience", "3 years of experience in Python"
EXPLICIT_YEARS_REGEX = re.compile(
    r"\b(\d{1,2}(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+relevant)?\s+experience\b",
    re.IGNORECASE
)


def _parse_year(date_str: str) -> Optional[float]:
    """Extract approximate numeric year from date string."""
    clean = date_str.strip().lower()
    if clean in ["present", "current", "ongoing"]:
        return float(CURRENT_YEAR)
    match = re.search(r"\b(19\d{2}|20\d{2})\b", clean)
    if match:
        year = float(match.group(1))
        # Check if month is present
        month_match = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", clean)
        if month_match:
            month_idx = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"].index(month_match.group(1)[:3])
            return year + (month_idx / 12.0)
        return year
    return None


def extract_experience(text: str, skills_list: Optional[List[str]] = None) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Extract total years of experience and individual role details.
    Returns:
      (total_years: float, roles: List[Dict])
    """
    if not text:
        return 0.0, []

    roles: List[Dict[str, Any]] = []
    lines = text.splitlines()

    # 1. Look for explicit statement first
    explicit_match = EXPLICIT_YEARS_REGEX.search(text)
    explicit_years = float(explicit_match.group(1)) if explicit_match else 0.0

    # 2. Extract date ranges and role titles
    intervals: List[Tuple[float, float]] = []

    for i, line in enumerate(lines):
        line_clean = line.strip()
        date_match = DATE_RANGE_REGEX.search(line_clean)
        
        # Check if this line or the adjacent line contains a job role
        matched_role = None
        for r_pat in COMMON_ROLE_PATTERNS:
            r_match = re.search(r_pat, line_clean, re.IGNORECASE)
            if r_match:
                matched_role = r_match.group(0).title()
                break

        if not matched_role and i > 0:
            # Check previous line
            prev_line = lines[i - 1].strip()
            for r_pat in COMMON_ROLE_PATTERNS:
                r_match = re.search(r_pat, prev_line, re.IGNORECASE)
                if r_match:
                    matched_role = r_match.group(0).title()
                    break

        if date_match:
            start_yr = _parse_year(date_match.group(1))
            end_yr = _parse_year(date_match.group(2))
            if start_yr and end_yr and end_yr >= start_yr:
                duration = round(end_yr - start_yr, 1)
                intervals.append((start_yr, end_yr))

                # Gather context lines following this role for skill linking
                context_block = "\n".join(lines[i:i + 6])
                linked_skills = []
                if skills_list:
                    for skill in skills_list:
                        if re.search(rf"\b{re.escape(skill)}\b", context_block, re.IGNORECASE):
                            linked_skills.append(skill)

                roles.append({
                    "role_title": matched_role or "Software Professional",
                    "date_range": date_match.group(0),
                    "start_year": start_yr,
                    "end_year": end_yr,
                    "duration_years": duration,
                    "linked_skills": linked_skills,
                })

    # Merge overlapping intervals to calculate non-double-counted total years
    if intervals:
        intervals.sort(key=lambda x: x[0])
        merged = [intervals[0]]
        for start, end in intervals[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))

        calculated_years = round(sum(end - start for start, end in merged), 1)
    else:
        calculated_years = 0.0

    # Total years: max of explicit statement and calculated intervals
    total_years = max(explicit_years, calculated_years)
    total_years = min(total_years, 40.0)  # Sanity clamp

    return total_years, roles
