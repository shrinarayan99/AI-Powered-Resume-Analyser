"""
Candidate Ranking and Review Band Module.
Ranks candidates strictly by transparent multi-factor score: pi_j = argsort(-Score).
Flagged candidates (missing mandatory requirements) are never silently removed;
they are assigned a prominent GATE FLAG badge with the missing items.
Separate list maintained for unparseable documents.
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd

from src.models import Candidate, JobDescription
from src.scoring import score_candidate
from src.utils import logger


def rank_candidates(
    candidates: List[Candidate],
    jd: JobDescription,
    strong_band_threshold: float = 0.75,
    potential_band_threshold: float = 0.50,
) -> Tuple[List[Candidate], List[Candidate]]:
    """
    Score and rank a list of candidates against a job description.
    Returns:
      (ranked_valid_candidates, parse_failed_candidates)
    Valid candidates are sorted in descending order of total score.
    """
    valid_candidates: List[Candidate] = []
    failed_candidates: List[Candidate] = []

    for cand in candidates:
        if cand.parse_failed:
            failed_candidates.append(cand)
        else:
            score_candidate(
                candidate=cand,
                jd=jd,
                strong_band_threshold=strong_band_threshold,
                potential_band_threshold=potential_band_threshold,
            )
            valid_candidates.append(cand)

    # Sort descending by total score
    valid_candidates.sort(
        key=lambda c: c.score_breakdown.total_score if c.score_breakdown else 0.0,
        reverse=True,
    )

    # Assign 1-based ranks
    for rank_idx, cand in enumerate(valid_candidates, start=1):
        cand.rank = rank_idx

    return valid_candidates, failed_candidates


def filter_candidates(
    candidates: List[Candidate],
    selected_bands: Optional[List[str]] = None,
    hide_flagged: bool = False,
    min_score: float = 0.0,
) -> List[Candidate]:
    """Filter ranked candidates based on recruiter UI selections."""
    filtered = []
    for cand in candidates:
        if not cand.score_breakdown:
            continue

        bd = cand.score_breakdown
        if bd.total_score < min_score:
            continue

        if hide_flagged and bd.gated:
            continue

        if selected_bands and bd.review_band not in selected_bands:
            continue

        filtered.append(cand)
    return filtered


def export_candidates_to_dataframe(
    candidates: List[Candidate],
    reveal_names: bool = False,
) -> pd.DataFrame:
    """Generate tabular representation for UI tables and CSV downloads."""
    rows = []
    for c in candidates:
        bd = c.score_breakdown
        name_display = c.revealed_name if (reveal_names and c.revealed_name) else f"Anonymized ({c.candidate_id})"
        rows.append({
            "Rank": c.rank or "-",
            "Candidate ID": c.candidate_id,
            "Name": name_display,
            "Filename": c.filename,
            "Total Score": round(bd.total_score, 4) if bd else 0.0,
            "Review Band": bd.review_band if bd else "Requires review",
            "Gate Flag": "FLAGGED (Missing Mandatory)" if (bd and bd.gated) else "CLEAR",
            "Missing Mandatory": "; ".join(bd.missing_mandatory) if (bd and bd.missing_mandatory) else "None",
            "S_req (Mandatory)": bd.s_req if bd else 0.0,
            "S_pref (Preferred)": bd.s_pref if bd else 0.0,
            "S_sem (Semantic)": bd.s_sem if bd else 0.0,
            "S_exp (Experience)": bd.s_exp if bd else 0.0,
            "S_edu (Education)": bd.s_edu if bd else 0.0,
            "Extracted Skills Count": len(c.skills),
            "Experience (Years)": c.years_experience,
            "Degree": c.degree_name,
        })
    return pd.DataFrame(rows)
