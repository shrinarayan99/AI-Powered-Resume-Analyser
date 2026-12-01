"""
Multi-Factor Transparent Scoring Engine.
Implements the exact mathematical formulation:
  S_req  = sum_{k in R_j} w_k * m(k,r) / sum_{k in R_j} w_k
  S_pref = sum_{k in P_j} w_k * m(k,r) / sum_{k in P_j} w_k
  S_sem  = (1/|Q_j|) * sum_k max_i cos(q_k, u_i), rescaled to [0,1]
  S_exp  = min(1, y_r / y_j)
  S_edu  = 1 if l_r >= l_j else l_r / l_j
  Score(r,j) = w1*S_req + w2*S_pref + w3*S_sem + w4*S_exp + w5*S_edu

Includes gate flag g(r,j) = 1 if any mandatory requirement has m < tau.
Candidates with g(r,j) = 1 are FLAGGED with missing items and never silently removed.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.embeddings import EmbeddingEngine, compute_similarity_matrix, get_embedder
from src.matching import match_all_requirements
from src.models import (
    Candidate,
    CandidateMatchResult,
    CandidateScoreBreakdown,
    EvidenceSnippet,
    JobDescription,
    Requirement,
)
from src.utils import chunk_text, logger


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """
    Ensure scoring weights w_i >= 0 and sum(w_i) == 1.0.
    Auto-normalizes proportionally if sum differs from 1.0.
    """
    keys = ["w_req", "w_pref", "w_sem", "w_exp", "w_edu"]
    raw = {k: max(0.0, float(weights.get(k, 0.2))) for k in keys}
    total = sum(raw.values())
    if total <= 0:
        return {k: 0.2 for k in keys}
    return {k: raw[k] / total for k in keys}


def compute_s_req(results: List[CandidateMatchResult]) -> Tuple[float, List[str]]:
    """
    S_req = sum_{k in R_j} w_k * m(k,r) / sum_{k in R_j} w_k
    Also identifies all missing mandatory items where m(k,r) < tau (i.e. m == 0).
    """
    if not results:
        return 1.0, []

    total_weight = sum(res.requirement.weight for res in results)
    if total_weight <= 0:
        return 1.0, []

    weighted_match = sum(res.requirement.weight * res.match_score for res in results)
    s_req = float(np.clip(weighted_match / total_weight, 0.0, 1.0))

    missing_mandatory = [
        res.requirement.name for res in results if res.match_score <= 0.001
    ]
    return s_req, missing_mandatory


def compute_s_pref(results: List[CandidateMatchResult]) -> float:
    """
    S_pref = sum_{k in P_j} w_k * m(k,r) / sum_{k in P_j} w_k
    """
    if not results:
        return 1.0  # Full credit if job specifies no preferred requirements

    total_weight = sum(res.requirement.weight for res in results)
    if total_weight <= 0:
        return 1.0

    weighted_match = sum(res.requirement.weight * res.match_score for res in results)
    return float(np.clip(weighted_match / total_weight, 0.0, 1.0))


def compute_s_sem(
    requirements: List[Requirement],
    candidate: Candidate,
    embedder: EmbeddingEngine,
) -> float:
    """
    S_sem = (1/|Q_j|) * sum_k max_i cos(q_k, u_i), rescaled to [0,1]
    Measures holistic contextual semantic coverage of all requirement queries across resume chunks.
    """
    if not requirements:
        return 1.0

    if not candidate.chunks:
        candidate.chunks = chunk_text(candidate.masked_text or candidate.cleaned_text or candidate.raw_text)

    if not candidate.chunks:
        return 0.0

    req_texts = [f"Experience with {r.name} ({r.category})" for r in requirements]
    q_vecs = embedder.encode(req_texts)
    u_vecs = embedder.encode(candidate.chunks)

    sim_matrix = compute_similarity_matrix(q_vecs, u_vecs)  # shape (|Q_j|, |U|)
    if sim_matrix.size == 0:
        return 0.0

    max_sims_per_q = np.max(sim_matrix, axis=1)  # max_i cos(q_k, u_i)
    # Rescale cosine similarity from [-1, 1] to [0, 1]: (cos + 1)/2 or clip positive
    # Cosine on MiniLM is mostly in [0, 1]; clipping max(0, sim) is standard:
    clipped_sims = np.clip(max_sims_per_q, 0.0, 1.0)
    s_sem = float(np.mean(clipped_sims))
    return float(np.clip(s_sem, 0.0, 1.0))


def compute_s_exp(years_resume: float, years_job: float) -> float:
    """
    S_exp = min(1, y_r / y_j)
    """
    if years_job <= 0:
        return 1.0
    return float(np.clip(years_resume / years_job, 0.0, 1.0))


def compute_s_edu(level_resume: float, level_job: float) -> float:
    """
    S_edu = 1 if l_r >= l_j else l_r / l_j
    """
    if level_job <= 0:
        return 1.0
    if level_resume >= level_job:
        return 1.0
    return float(np.clip(level_resume / level_job, 0.0, 1.0))


def score_candidate(
    candidate: Candidate,
    jd: JobDescription,
    embedder: Optional[EmbeddingEngine] = None,
    strong_band_threshold: float = 0.75,
    potential_band_threshold: float = 0.50,
) -> CandidateScoreBreakdown:
    """
    Execute full multi-factor scoring on a candidate against a job description.
    Returns complete breakdown with components, contributions, gate flag, and review band.
    """
    if candidate.parse_failed:
        return CandidateScoreBreakdown(
            s_req=0.0,
            s_pref=0.0,
            s_sem=0.0,
            s_exp=0.0,
            s_edu=0.0,
            total_score=0.0,
            gated=True,
            missing_mandatory=["Parse Failure: Unreadable or Corrupt Document"],
            review_band="Requires review",
        )

    if embedder is None:
        embedder = get_embedder()

    # 1. Match mandatory requirements R_j
    mand_results = match_all_requirements(
        requirements=jd.mandatory_requirements,
        candidate=candidate,
        embedder=embedder,
        tau=jd.tau,
    )
    s_req, missing_mandatory = compute_s_req(mand_results)

    # Gate condition: g(r,j) = 1 if any mandatory requirement has m < tau
    gated = len(missing_mandatory) > 0

    # 2. Match preferred requirements P_j
    pref_results = match_all_requirements(
        requirements=jd.preferred_requirements,
        candidate=candidate,
        embedder=embedder,
        tau=jd.tau,
    )
    s_pref = compute_s_pref(pref_results)

    # 3. Holistic semantic score S_sem
    all_reqs = jd.mandatory_requirements + jd.preferred_requirements
    s_sem = compute_s_sem(all_reqs, candidate, embedder)

    # 4. Experience score S_exp
    s_exp = compute_s_exp(candidate.years_experience, jd.min_years_experience)

    # 5. Education score S_edu
    s_edu = compute_s_edu(candidate.degree_level, jd.target_degree_level)

    # Normalize weights
    norm_w = normalize_weights(jd.weights)

    # Overall multi-factor score:
    # Score(r,j) = w1*S_req + w2*S_pref + w3*S_sem + w4*S_exp + w5*S_edu
    total_score = (
        norm_w["w_req"] * s_req
        + norm_w["w_pref"] * s_pref
        + norm_w["w_sem"] * s_sem
        + norm_w["w_exp"] * s_exp
        + norm_w["w_edu"] * s_edu
    )
    total_score = float(np.clip(total_score, 0.0, 1.0))

    # Component contributions: c_i = w_i * S_i
    contributions = {
        "Mandatory Skills (S_req)": round(norm_w["w_req"] * s_req, 4),
        "Preferred Skills (S_pref)": round(norm_w["w_pref"] * s_pref, 4),
        "Semantic Coverage (S_sem)": round(norm_w["w_sem"] * s_sem, 4),
        "Experience Match (S_exp)": round(norm_w["w_exp"] * s_exp, 4),
        "Education Match (S_edu)": round(norm_w["w_edu"] * s_edu, 4),
    }

    # Review band assignment
    if total_score >= strong_band_threshold and not gated:
        band = "Strong match"
    elif total_score >= potential_band_threshold:
        band = "Potential match"
    else:
        band = "Requires review"

    all_matches = mand_results + pref_results
    evidence_snippets = [
        res.evidence for res in all_matches if res.evidence is not None
    ]

    breakdown = CandidateScoreBreakdown(
        s_req=round(s_req, 4),
        s_pref=round(s_pref, 4),
        s_sem=round(s_sem, 4),
        s_exp=round(s_exp, 4),
        s_edu=round(s_edu, 4),
        total_score=round(total_score, 4),
        gated=gated,
        missing_mandatory=missing_mandatory,
        review_band=band,
        component_contributions=contributions,
        match_results=all_matches,
        evidence_snippets=evidence_snippets,
    )

    candidate.score_breakdown = breakdown
    return breakdown
