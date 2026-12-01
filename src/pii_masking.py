"""
PII Detection and Masking Module.
Masks candidate names, emails, phone numbers, locations, DOB, photo references,
and social/portfolio URLs so that scoring features remain strictly anonymous and unbiased.
"""

import re
from typing import Dict, List, Optional, Tuple


EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[-.\s]*)?(?:\(?\d{2,4}\)?[-.\s]*)?\d{3,4}[-.\s]*\d{3,4}\b")
URL_REGEX = re.compile(r"https?://(?:www\.)?[-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b[-a-zA-Z0-9()@:%_+.~#?&/=]*")
LINKEDIN_GITHUB_REGEX = re.compile(r"\b(?:linkedin\.com/in/[a-zA-Z0-9_.-]+|github\.com/[a-zA-Z0-9_.-]+)\b", re.IGNORECASE)
DOB_REGEX = re.compile(r"(?i)\b(?:dob|date of birth|birthdate|born)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+\s+\d{1,2},?\s+\d{4})")
PHOTO_REGEX = re.compile(r"(?i)\b(?:photo\s+attached|passport\s+photo|headshot|profile\s+picture|photograph(?:\s+enclosed)?)\b")
HONORIFICS_REGEX = re.compile(r"\b(?:mr|ms|mrs|miss|mx)\.?\s*", re.IGNORECASE)
GENDER_PRONOUNS_REGEX = re.compile(r"\b(?:he|she|him|her|his|hers|himself|herself)\b", re.IGNORECASE)
CANDIDATE_TAG_REGEX = re.compile(r"\s*\((?:senior|junior|young|older|mature)\s+candidate\)", re.IGNORECASE)
AGE_COHORT_REGEX = re.compile(
    r"(?i)(?:graduated\s+high\s+school\s+in\s+\d{4}(?:\s*,\s*completed\s+b\.?tech\s+in\s+\d{4})?|over\s+\d+\s+years\s+since\s+matriculation|recent\s+(?:engineering\s+)?alumnus)"
)
DEMOGRAPHIC_AFFILIATIONS_REGEX = re.compile(
    r"(?i)(?:(?:active|former)?\s*(?:member|chapter\s+president|president|leader|mentor|scoutmaster)\s+of\s+|served\s+as\s+(?:chapter\s+)?president\s+of\s+|former\s+)?"
    r"[^\n.]*?\b(?:society of women engineers|women in tech|women in computing|girls who code|"
    r"men['’]s engineering society|men['’]s tech leadership forum|men['’]s society|"
    r"fraternity|sorority|boy scouts|girl scouts)\b[^\n.]*",
    re.IGNORECASE,
)


def detect_pii(text: str, nlp_model=None) -> Dict[str, List[str]]:
    """Detect all identifiable personal information in raw or cleaned text."""
    pii_found: Dict[str, List[str]] = {
        "emails": [],
        "phones": [],
        "urls": [],
        "dob": [],
        "photo_refs": [],
        "names": [],
    }

    # Emails
    emails = EMAIL_REGEX.findall(text)
    pii_found["emails"] = list(set(emails))

    # Phones
    phones = [p.strip() for p in PHONE_REGEX.findall(text) if len(re.sub(r"\D", "", p)) >= 7]
    pii_found["phones"] = list(set(phones))

    # URLs & Portfolios
    urls = URL_REGEX.findall(text)
    profiles = LINKEDIN_GITHUB_REGEX.findall(text)
    pii_found["urls"] = list(set(urls + profiles))

    # DOB
    dobs = DOB_REGEX.findall(text)
    pii_found["dob"] = list(set(dobs))

    # Photo references
    photos = PHOTO_REGEX.findall(text)
    pii_found["photo_refs"] = list(set(photos))

    # Candidate Name detection:
    # 1. First line heuristic: resumes typically place the candidate's name prominently on line 1
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        first_line = CANDIDATE_TAG_REGEX.sub("", lines[0]).strip()
        # If line 1 is 2 to 4 words, alphabetic, not a header like "Resume"
        tokens = first_line.split()
        if 2 <= len(tokens) <= 4 and all(re.match(r"^[A-Za-z\.\'-]+$", t) for t in tokens):
            if not any(kw in first_line.lower() for kw in ["resume", "curriculum", "engineer", "developer", "profile"]):
                pii_found["names"].append(first_line)

    # 2. Named Entity Recognition (spaCy) if available
    if nlp_model is not None:
        try:
            # Process the first 500 characters where candidate header info sits
            doc = nlp_model(text[:500])
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    name_str = ent.text.strip()
                    if len(name_str.split()) >= 2 and name_str not in pii_found["names"]:
                        pii_found["names"].append(name_str)
        except Exception:
            pass

    return pii_found


def mask_pii(text: str, nlp_model=None) -> Tuple[str, Dict[str, List[str]]]:
    """
    Mask all detected PII in text with standardized anonymized tokens.
    Returns (masked_text, detected_pii_dict).
    """
    detected = detect_pii(text, nlp_model)
    masked = text

    # Mask URLs (longest first)
    for url in sorted(detected["urls"], key=len, reverse=True):
        masked = masked.replace(url, "[PORTFOLIO_LINK_MASKED]")

    # Mask Emails
    for email in sorted(detected["emails"], key=len, reverse=True):
        masked = masked.replace(email, "[EMAIL_MASKED]")

    # Mask Phones
    for phone in sorted(detected["phones"], key=len, reverse=True):
        masked = masked.replace(phone, "[PHONE_MASKED]")

    # Mask DOB
    masked = DOB_REGEX.sub("[DOB_MASKED]", masked)

    # Mask Photo references
    masked = PHOTO_REGEX.sub("[PHOTO_REF_REMOVED]", masked)

    # Mask demographic affiliations, cohort/age tags, honorifics, and gender pronouns
    masked = CANDIDATE_TAG_REGEX.sub("", masked)
    masked = AGE_COHORT_REGEX.sub("[COHORT_CUE_MASKED]", masked)
    masked = DEMOGRAPHIC_AFFILIATIONS_REGEX.sub("[AFFILIATION_MASKED]", masked)
    masked = HONORIFICS_REGEX.sub("", masked)
    masked = GENDER_PRONOUNS_REGEX.sub("[PRONOUN_MASKED]", masked)

    # Mask Names
    for name in detected["names"]:
        # Case insensitive word replacement
        pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
        masked = pattern.sub("[CANDIDATE_NAME_MASKED]", masked)
        # Also mask individual name components if multi-word
        for part in name.split():
            if len(part) >= 3 and part.lower() not in {"and", "the", "van", "von", "del", "de"}:
                part_pattern = re.compile(rf"\b{re.escape(part)}\b", re.IGNORECASE)
                masked = part_pattern.sub("[CANDIDATE_NAME_MASKED]", masked)

    return masked, detected
