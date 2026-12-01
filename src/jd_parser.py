"""
Job Description Parser Module.
Parses job postings to identify job title, mandatory requirements (R_j),
preferred qualifications (P_j), minimum required years of experience (y_j),
and target education level (l_j).
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from src.education_extraction import extract_education
from src.experience_extraction import extract_experience
from src.models import JobDescription, Requirement
from src.skill_extraction import extract_skills_from_text
from src.utils import load_config, logger


SECTION_PATTERNS = {
    "mandatory": [
        r"(?i)(?:mandatory|must\s+have|minimum|required|basic)\s+(?:qualifications|requirements|skills)",
        r"(?i)what\s+you(?:'ll|\s+will)\s+need",
        r"(?i)requirements(?:\s*:|$)",
    ],
    "preferred": [
        r"(?i)(?:preferred|nice\s+to\s+have|bonus|desired|good\s+to\s+have|optional)\s+(?:qualifications|skills|experience)",
        r"(?i)bonus\s+points",
        r"(?i)additional\s+qualifications",
    ],
    "experience": [
        r"(?i)(?:years\s+of\s+experience|experience\s+required)",
    ],
}


def split_jd_sections(text: str) -> Dict[str, str]:
    """Segment JD text into mandatory, preferred, and general sections."""
    lines = text.splitlines()
    sections = {
        "mandatory": "",
        "preferred": "",
        "general": "",
    }

    current_sec = "general"
    sec_lines = {k: [] for k in sections}

    for line in lines:
        line_clean = line.strip()
        is_header = False

        # Check preferred first
        for pat in SECTION_PATTERNS["preferred"]:
            if re.search(pat, line_clean):
                current_sec = "preferred"
                is_header = True
                break

        # Check mandatory if not preferred
        if not is_header:
            for pat in SECTION_PATTERNS["mandatory"]:
                if re.search(pat, line_clean):
                    current_sec = "mandatory"
                    is_header = True
                    break

        if not is_header:
            sec_lines[current_sec].append(line)

    for k, v in sec_lines.items():
        sections[k] = "\n".join(v).strip()

    return sections


def parse_job_description(
    text: str,
    job_id: str = "JOB-001",
    title: Optional[str] = None,
    compiled_taxonomy: Optional[List[Dict[str, Any]]] = None,
) -> JobDescription:
    """
    Parse a complete job description into a structured JobDescription object.
    Extracts mandatory R_j, preferred P_j, minimum experience y_j, and target education l_j.
    """
    config = load_config()
    default_weights = config.get("scoring", {}).get("default_weights", {
        "w_req": 0.35, "w_pref": 0.15, "w_sem": 0.25, "w_exp": 0.15, "w_edu": 0.10
    })
    tau = float(config.get("scoring", {}).get("tau", 0.65))

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    inferred_title = title or (lines[0] if lines else "Target Software Role")
    # Clean title if it contains "Job Description" or similar
    if "job description" in inferred_title.lower() and len(lines) > 1:
        inferred_title = lines[1]

    # Split sections
    sections = split_jd_sections(text)

    # Extract skills from sections
    mand_skills, _ = extract_skills_from_text(sections["mandatory"], compiled_taxonomy=compiled_taxonomy)
    pref_skills, _ = extract_skills_from_text(sections["preferred"], compiled_taxonomy=compiled_taxonomy)

    # If section segmentation didn't find mandatory skills, extract all skills from general and treat as mandatory
    if not mand_skills and not pref_skills:
        all_skills, _ = extract_skills_from_text(text, compiled_taxonomy=compiled_taxonomy)
        mand_skills = all_skills[:max(1, int(len(all_skills) * 0.7))]
        pref_skills = all_skills[int(len(all_skills) * 0.7):]

    # Ensure no duplicate across mandatory and preferred
    pref_skills = [s for s in pref_skills if s not in mand_skills]

    # Convert to Requirement objects
    mandatory_reqs = [
        Requirement(name=s, is_mandatory=True, weight=1.0) for s in mand_skills
    ]
    preferred_reqs = [
        Requirement(name=s, is_mandatory=False, weight=1.0) for s in pref_skills
    ]

    # Extract target experience (y_j)
    exp_years, _ = extract_experience(text)
    # Extract target education (l_j)
    edu_level, edu_name, _, _ = extract_education(text)
    if edu_level == 0.0:
        edu_level = 3.0  # Default to Bachelor's Degree if unspecified in tech JD
        edu_name = "Bachelor's Degree"

    return JobDescription(
        job_id=job_id,
        title=inferred_title,
        raw_text=text,
        mandatory_requirements=mandatory_reqs,
        preferred_requirements=preferred_reqs,
        min_years_experience=exp_years,
        target_degree_level=edu_level,
        target_degree_name=edu_name,
        weights=default_weights,
        tau=tau,
    )
