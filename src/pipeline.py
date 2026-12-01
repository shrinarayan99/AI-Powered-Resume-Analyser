"""
Unified Screening Pipeline.
Connects ingestion, preprocessing, demographic quarantine, PII masking,
feature extraction (skills, education, experience), scoring, and ranking.
Provides thread-safe interfaces and progress callbacks for Streamlit UI.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union
import uuid

from src.db import init_database, save_candidates_batch, save_job
from src.education_extraction import extract_education
from src.embeddings import get_embedder
from src.experience_extraction import extract_experience
from src.ingestion import ingest_file
from src.jd_parser import parse_job_description
from src.models import Candidate, JobDescription
from src.pii_masking import mask_pii
from src.preprocessing import preprocess_text
from src.ranking import rank_candidates
from src.sensitive_store import RestrictedSensitiveStore, extract_sensitive_cues
from src.skill_extraction import extract_skills_from_text
from src.utils import PROJECT_ROOT, logger


def get_default_sensitive_store(db_path: Optional[str] = None) -> RestrictedSensitiveStore:
    """Return an initialized RestrictedSensitiveStore."""
    path = db_path or str(PROJECT_ROOT / "data" / "resume_screening.db")
    init_database(path)
    return RestrictedSensitiveStore(db_path=path)


def process_candidate_document(
    file_path: Union[str, Path],
    candidate_id: str,
    sensitive_store: RestrictedSensitiveStore,
) -> Candidate:
    """
    Execute full pipeline on a single document:
    1. Ingestion (PDF / DOCX / TXT)
    2. Text Preprocessing & Unicode Normalization
    3. Demographic Cue Extraction & Quarantine to Sensitive Store
    4. PII Detection & Anonymization
    5. Taxonomy-based Skill Extraction
    6. Education Level Extraction
    7. Experience & Role Extraction
    """
    path = Path(file_path)
    cand = ingest_file(str(path), candidate_id=candidate_id)
    if cand.parse_failed:
        return cand

    # 1. Preprocess & Normalize
    cand.cleaned_text = preprocess_text(cand.raw_text)

    # 2. Extract and quarantine sensitive demographic cues (NEVER passed to scoring)
    sec_record = extract_sensitive_cues(cand.raw_text, candidate_id)
    cand.sensitive_record = sec_record
    sensitive_store.save_record(sec_record)

    # 3. PII Masking & De-biasing
    masked_text, pii_detected = mask_pii(cand.cleaned_text)
    cand.masked_text = masked_text
    cand.detected_pii = pii_detected
    if pii_detected.get("names"):
        cand.revealed_name = pii_detected["names"][0]

    # 4. Extract Skills from masked text
    skills, spans = extract_skills_from_text(cand.masked_text)
    cand.skills = skills
    cand.skills_with_spans = spans

    # 5. Extract Education
    deg_lvl, deg_name, field, _ = extract_education(cand.masked_text)
    cand.degree_level = deg_lvl
    cand.degree_name = deg_name
    cand.education_field = field

    # 6. Extract Years of Experience and Roles
    years, roles = extract_experience(cand.masked_text, skills)
    cand.years_experience = years
    cand.roles = roles

    return cand


def process_sample_resumes_pool(
    sensitive_store: RestrictedSensitiveStore,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    max_count: Optional[int] = None,
) -> List[Candidate]:
    """
    Load and process candidates from data/sample_resumes/.
    Prefers .pdf/.docx files if present, falls back to .txt.
    """
    resumes_dir = PROJECT_ROOT / "data" / "sample_resumes"
    if not resumes_dir.exists():
        logger.warning(f"Resumes directory not found: {resumes_dir}")
        return []

    # Map candidate IDs to their preferred file
    cand_files: Dict[str, Path] = {}
    for f in resumes_dir.glob("CAND-*.*"):
        cid = f.stem
        # Prefer pdf, then docx, then txt
        if cid not in cand_files:
            cand_files[cid] = f
        else:
            existing_ext = cand_files[cid].suffix.lower()
            new_ext = f.suffix.lower()
            if new_ext == ".pdf" or (new_ext == ".docx" and existing_ext == ".txt"):
                cand_files[cid] = f

    sorted_ids = sorted(cand_files.keys())
    if max_count:
        sorted_ids = sorted_ids[:max_count]

    candidates: List[Candidate] = []
    total = len(sorted_ids)

    for idx, cid in enumerate(sorted_ids, start=1):
        fpath = cand_files[cid]
        if progress_callback:
            progress_callback(idx, total, f"Processing {cid} ({fpath.name})...")

        cand = process_candidate_document(fpath, cid, sensitive_store)
        candidates.append(cand)

    return candidates


def process_uploaded_files_batch(
    uploaded_files: list,
    uploads_dir: Path,
    sensitive_store: RestrictedSensitiveStore,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> List[Candidate]:
    """
    Save Streamlit uploaded files to disk and process them through the pipeline.
    """
    uploads_dir.mkdir(parents=True, exist_ok=True)
    candidates: List[Candidate] = []
    total = len(uploaded_files)

    for idx, uf in enumerate(uploaded_files, start=1):
        cand_id = f"UPL-{idx:03d}-{uuid.uuid4().hex[:4].upper()}"
        dest_path = uploads_dir / uf.name

        with open(dest_path, "wb") as f:
            f.write(uf.getbuffer())

        if progress_callback:
            progress_callback(idx, total, f"Processing {uf.name}...")

        cand = process_candidate_document(dest_path, cand_id, sensitive_store)
        candidates.append(cand)

    return candidates


def execute_ranking(
    candidates: List[Candidate],
    jd: JobDescription,
    strong_band_threshold: float = 0.75,
    potential_band_threshold: float = 0.50,
    db_path: Optional[str] = None,
) -> Tuple[List[Candidate], List[Candidate]]:
    """
    Score, gate, and rank candidates against the specified JD.
    Persists valid candidate scores to the database.
    """
    ranked_valid, failed = rank_candidates(
        candidates=candidates,
        jd=jd,
        strong_band_threshold=strong_band_threshold,
        potential_band_threshold=potential_band_threshold,
    )

    # Persist to SQLite
    try:
        save_candidates_batch(ranked_valid, db_path=db_path)
    except Exception as e:
        logger.warning(f"Could not persist candidates to DB: {e}")

    return ranked_valid, failed
