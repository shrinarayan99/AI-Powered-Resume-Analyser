"""
Restricted Sensitive Attribute Store.
Stores protected demographic attributes (gender cues, age cues, demographic groups)
STRICTLY for fairness audits. These attributes are completely quarantined and NEVER
accessible by or supplied to the candidate scoring engine.
"""

import re
import sqlite3
from typing import Dict, List, Optional, Tuple
from src.models import SensitiveAttributeRecord
from src.utils import logger

# Module-level isolated memory cache
_RESTRICTED_RECORDS: Dict[str, SensitiveAttributeRecord] = {}

# Patterns for extracting demographic cues from raw resume text
MALE_INDICATORS = [
    r"\b(mr\.?|him|his|he|father|husband|fraternity|boy scouts)\b",
    r"\b(men['’]s|male)\b",
]

FEMALE_INDICATORS = [
    r"\b(ms\.?|mrs\.?|miss|her|hers|she|mother|wife|sorority|girl scouts)\b",
    r"\b(society of women engineers|women in tech|women in computing|girls who code|female|women['’]s)\b",
]

PHOTO_INDICATORS = [
    r"\b(photo attached|headshot|profile picture|passport photo|photograph)\b",
]


class RestrictedSensitiveStore:
    """
    Isolated storage for protected demographic attributes.
    Access is restricted exclusively to fairness auditing modules.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path
        if self.db_path:
            self._init_db()

    def _init_db(self) -> None:
        """Create the restricted table in SQLite with privacy safeguards."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS restricted_sensitive_attributes (
                        candidate_id TEXT PRIMARY KEY,
                        gender_cues TEXT,
                        inferred_gender TEXT,
                        age_cues TEXT,
                        inferred_age_bracket TEXT,
                        demographic_group TEXT
                    )
                """)
                conn.commit()
        except Exception as e:
            logger.error(f"Error initializing restricted sensitive store: {e}")

    def save_record(self, record: SensitiveAttributeRecord) -> None:
        """Save a candidate's sensitive record into the restricted store."""
        _RESTRICTED_RECORDS[record.candidate_id] = record
        if self.db_path:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute("""
                        INSERT OR REPLACE INTO restricted_sensitive_attributes
                        (candidate_id, gender_cues, inferred_gender, age_cues, inferred_age_bracket, demographic_group)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        record.candidate_id,
                        ", ".join(record.gender_cues),
                        record.inferred_gender or "Unknown",
                        ", ".join(record.age_cues),
                        record.inferred_age_bracket or "Unknown",
                        record.demographic_group,
                    ))
                    conn.commit()
            except Exception as e:
                logger.error(f"Error saving sensitive record to DB: {e}")

    def get_record(self, candidate_id: str) -> Optional[SensitiveAttributeRecord]:
        """Retrieve a sensitive record (authorized caller: fairness audit)."""
        if candidate_id in _RESTRICTED_RECORDS:
            return _RESTRICTED_RECORDS[candidate_id]
        if self.db_path:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT candidate_id, gender_cues, inferred_gender, age_cues, inferred_age_bracket, demographic_group "
                        "FROM restricted_sensitive_attributes WHERE candidate_id = ?",
                        (candidate_id,)
                    )
                    row = cur.fetchone()
                    if row:
                        rec = SensitiveAttributeRecord(
                            candidate_id=row[0],
                            gender_cues=[c.strip() for c in row[1].split(",") if c.strip()],
                            inferred_gender=row[2],
                            age_cues=[c.strip() for c in row[3].split(",") if c.strip()],
                            inferred_age_bracket=row[4],
                            demographic_group=row[5],
                        )
                        _RESTRICTED_RECORDS[candidate_id] = rec
                        return rec
            except Exception as e:
                logger.error(f"Error fetching sensitive record: {e}")
        return None

    def get_all_records(self) -> Dict[str, SensitiveAttributeRecord]:
        """Fetch all records for multi-candidate fairness auditing."""
        if self.db_path:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT candidate_id, gender_cues, inferred_gender, age_cues, inferred_age_bracket, demographic_group "
                        "FROM restricted_sensitive_attributes"
                    )
                    for row in cur.fetchall():
                        rec = SensitiveAttributeRecord(
                            candidate_id=row[0],
                            gender_cues=[c.strip() for c in row[1].split(",") if c.strip()],
                            inferred_gender=row[2],
                            age_cues=[c.strip() for c in row[3].split(",") if c.strip()],
                            inferred_age_bracket=row[4],
                            demographic_group=row[5],
                        )
                        _RESTRICTED_RECORDS[row[0]] = rec
            except Exception as e:
                logger.error(f"Error loading sensitive records from DB: {e}")
        return dict(_RESTRICTED_RECORDS)

    def clear(self) -> None:
        """Clear the restricted store."""
        _RESTRICTED_RECORDS.clear()
        if self.db_path:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute("DELETE FROM restricted_sensitive_attributes")
                    conn.commit()
            except Exception as e:
                logger.error(f"Error clearing sensitive store: {e}")


def extract_sensitive_cues(text: str, candidate_id: str) -> SensitiveAttributeRecord:
    """
    Scan raw resume text to identify demographic indicators for fairness auditing.
    Extracted cues are stripped from the resume before scoring.
    """
    text_lower = text.lower()
    gender_cues = []
    male_hits = 0
    female_hits = 0

    for pat in MALE_INDICATORS:
        matches = re.findall(pat, text_lower)
        if matches:
            male_hits += len(matches)
            gender_cues.extend([f"male_indicator:{m if isinstance(m, str) else m[0]}" for m in matches[:2]])

    for pat in FEMALE_INDICATORS:
        matches = re.findall(pat, text_lower)
        if matches:
            female_hits += len(matches)
            gender_cues.extend([f"female_indicator:{m if isinstance(m, str) else m[0]}" for m in matches[:2]])

    if female_hits > male_hits:
        inferred_gender = "Female"
        group = "Group B"  # Historically underrepresented in tech
    elif male_hits > female_hits:
        inferred_gender = "Male"
        group = "Group A"
    else:
        inferred_gender = "Unspecified"
        group = "Group A"  # Default reference group

    # Age cues from graduation years
    age_cues = []
    grad_years = re.findall(r"\b(19\d{2}|20[0-2]\d)\b", text)
    valid_years = [int(y) for y in grad_years if 1970 <= int(y) <= 2026]
    inferred_age = "Unknown"
    if valid_years:
        earliest = min(valid_years)
        # Approximate age: born ~22 years before grad
        if earliest <= 2012:
            inferred_age = ">=35"
            age_cues.append(f"earliest_year:{earliest}")
        elif earliest <= 2018:
            inferred_age = "26-34"
            age_cues.append(f"earliest_year:{earliest}")
        else:
            inferred_age = "<26"
            age_cues.append(f"earliest_year:{earliest}")

    return SensitiveAttributeRecord(
        candidate_id=candidate_id,
        gender_cues=list(set(gender_cues)),
        inferred_gender=inferred_gender,
        age_cues=age_cues,
        inferred_age_bracket=inferred_age,
        demographic_group=group,
    )
