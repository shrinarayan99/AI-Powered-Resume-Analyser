"""
SQLite Database Schema and Connection Management.
Manages persistent storage for:
  - jobs: Parsed job descriptions
  - candidates: Processed candidate resumes and scores
  - audit_log: Recruiter decisions, overrides, actions, reasons, and timestamps
  - restricted_sensitive_attributes: Quarantined demographic data for fairness audits
"""

import os
import sqlite3
from pathlib import Path
from typing import Optional
from src.utils import logger, PROJECT_ROOT


DEFAULT_DB_PATH = str(PROJECT_ROOT / "data" / "resume_screening.db")


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Obtain a SQLite connection with row-factory and foreign-key support."""
    path = db_path or DEFAULT_DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database(db_path: Optional[str] = None) -> None:
    """Initialize all database tables with appropriate schemas and indexes."""
    conn = get_db_connection(db_path)
    try:
        with conn:
            # 1. Audit log table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    job_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    action TEXT NOT NULL,       -- 'ACCEPT', 'REJECT', 'MODIFY', 'REVEAL_NAME'
                    reason TEXT NOT NULL,       -- Required recruiter justification
                    recruiter_notes TEXT,
                    previous_rank INTEGER,
                    new_rank INTEGER
                )
            """)

            # 2. Jobs table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    raw_text TEXT,
                    min_years_experience REAL,
                    target_degree_level REAL,
                    weights_json TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 3. Candidates table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS candidates (
                    candidate_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    masked_text TEXT,
                    skills_json TEXT,
                    years_experience REAL,
                    degree_level REAL,
                    degree_name TEXT,
                    total_score REAL,
                    gated INTEGER,
                    review_band TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 4. Restricted sensitive attributes table (audit only)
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
        logger.info("Database initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing SQLite database: {e}")
    finally:
        conn.close()


def save_job(jd, db_path: Optional[str] = None) -> None:
    """Save or update a parsed job description in SQLite."""
    import json
    conn = get_db_connection(db_path)
    try:
        with conn:
            conn.execute("""
                INSERT OR REPLACE INTO jobs
                (job_id, title, raw_text, min_years_experience, target_degree_level, weights_json)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                jd.job_id,
                jd.title,
                jd.raw_text,
                jd.min_years_experience,
                jd.target_degree_level,
                json.dumps(jd.weights) if hasattr(jd, "weights") else "{}",
            ))
    finally:
        conn.close()


def get_job(job_id: str, db_path: Optional[str] = None) -> Optional[dict]:
    """Retrieve a job by ID from SQLite."""
    conn = get_db_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_all_jobs(db_path: Optional[str] = None) -> list:
    """Retrieve all jobs ordered by creation date."""
    conn = get_db_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM jobs ORDER BY created_at DESC")
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def save_candidate_record(candidate, db_path: Optional[str] = None) -> None:
    """Save or update a candidate in SQLite."""
    import json
    conn = get_db_connection(db_path)
    try:
        bd = candidate.score_breakdown
        with conn:
            conn.execute("""
                INSERT OR REPLACE INTO candidates
                (candidate_id, filename, masked_text, skills_json, years_experience, degree_level, degree_name, total_score, gated, review_band)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                candidate.candidate_id,
                candidate.filename,
                candidate.masked_text,
                json.dumps(candidate.skills),
                candidate.years_experience,
                candidate.degree_level,
                candidate.degree_name,
                bd.total_score if bd else 0.0,
                1 if (bd and bd.gated) else 0,
                bd.review_band if bd else "Requires review",
            ))
    finally:
        conn.close()


def save_candidates_batch(candidates: list, db_path: Optional[str] = None) -> None:
    """Batch insert or update candidates in SQLite."""
    for cand in candidates:
        if not cand.parse_failed:
            save_candidate_record(cand, db_path)


def get_all_candidates_from_db(db_path: Optional[str] = None) -> list:
    """Retrieve all stored candidates."""
    conn = get_db_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM candidates ORDER BY total_score DESC")
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

