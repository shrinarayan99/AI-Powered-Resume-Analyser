"""
Education Extraction Module.
Detects degree level, major/field, institution, and completion status.
Maps degrees to a standardized numeric hierarchy for the mathematical scoring component S_edu:
  1: High School / Secondary
  2: Associate Degree / Diploma
  3: Bachelor's (B.Tech, B.E., B.S., B.Sc., B.C.A., etc.)
  4: Master's (M.Tech, M.E., M.S., M.Sc., M.C.A., M.B.A., etc.)
  5: Doctorate / Ph.D.
"""

import re
from typing import Dict, Optional, Tuple


DEGREE_LEVELS = [
    # Level 5: Ph.D. / Doctorate
    (5, r"\b(?:ph\.?d\.?|doctor\s+of\s+philosophy|doctorate|post-doc)\b", "Ph.D."),
    # Level 4: Master's
    (4, r"\b(?:m\.?tech|m\.?e\.?|master\s+of\s+technology|m\.?s\.?|master\s+of\s+science|m\.?c\.?a\.?|m\.?b\.?a\.?|master['’]s)\b", "Master's Degree"),
    # Level 3: Bachelor's
    (3, r"\b(?:b\.?tech|b\.?e\.?|bachelor\s+of\s+technology|bachelor\s+of\s+engineering|b\.?s\.?|b\.?sc\.?|bachelor\s+of\s+science|b\.?c\.?a\.?|bachelor['’]s)\b", "Bachelor's Degree"),
    # Level 2: Diploma / Associate
    (2, r"\b(?:associate\s+degree|diploma|associate\s+of\s+science|associate\s+of\s+arts)\b", "Associate / Diploma"),
    # Level 1: High School
    (1, r"\b(?:high\s+school|secondary\s+school|senior\s+secondary|12th\s+grade|10th\s+grade)\b", "High School"),
]

FIELDS_PATTERNS = [
    (r"\bcomputer\s+science\s+(?:and\s+engineering)?\b", "Computer Science"),
    (r"\binformation\s+technology\b", "Information Technology"),
    (r"\bdata\s+science(?:\s+and\s+ai)?\b", "Data Science"),
    (r"\belectrical\s+and\s+(?:electronics|communication)\s+engineering\b", "Electrical & Electronics"),
    (r"\bsoftware\s+engineering\b", "Software Engineering"),
    (r"\bartificial\s+intelligence(?:\s+and\s+machine\s+learning)?\b", "Artificial Intelligence"),
    (r"\bmathematics\s+and\s+computing\b", "Mathematics & Computing"),
    (r"\bmechanical\s+engineering\b", "Mechanical Engineering"),
    (r"\bbusiness\s+administration\b", "Business Administration"),
]


def extract_education(text: str) -> Tuple[float, str, str, str]:
    """
    Parse education details from text.
    Returns:
      (degree_level: float, degree_name: str, field_of_study: str, completion_status: str)
    """
    if not text:
        return 0.0, "None", "Unknown", "Not specified"

    text_lower = text.lower()
    highest_level = 0.0
    degree_name = "Not found in resume"

    for level, pattern, name in DEGREE_LEVELS:
        if re.search(pattern, text_lower):
            if level > highest_level:
                highest_level = float(level)
                degree_name = name

    # Detect field of study
    field_of_study = "General / Unspecified"
    for pattern, field_name in FIELDS_PATTERNS:
        if re.search(pattern, text_lower):
            field_of_study = field_name
            break

    # Detect completion status
    status = "Completed"
    if re.search(r"\b(?:pursuing|in\s+progress|expected\s+(?:graduation|completion)?\s*(?:in\s*)?202[4-9]|candidate)\b", text_lower):
        status = "In Progress"

    return highest_level, degree_name, field_of_study, status
