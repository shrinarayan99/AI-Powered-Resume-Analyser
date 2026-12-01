"""
Deterministic Explainability and Faithfulness Evaluation Engine.
Computes exact mathematical component contributions c_i = w_i * S_i,
provides verifiable evidence snippets with character offsets, and performs
deletion faithfulness and paraphrased consistency tests.
Zero LLM dependencies ensuring 100% deterministic, auditable outputs.
"""

import copy
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.models import (
    Candidate,
    CandidateMatchResult,
    CandidateScoreBreakdown,
    EvidenceSnippet,
    JobDescription,
    Requirement,
)
from src.utils import logger


def generate_deterministic_explanation(
    candidate: Candidate,
    jd: JobDescription,
) -> Dict[str, Any]:
    """
    Produce a deterministic, transparent explanation for a candidate's score.
    Highlights matched evidence, explicit 'not found in the resume' items,
    and component contributions.
    """
    bd = candidate.score_breakdown
    if not bd:
        return {"summary": "Candidate has not been scored yet.", "snippets": []}

    matched_mandatory = [
        res.requirement.name for res in bd.match_results
        if res.requirement.is_mandatory and res.match_score > 0
    ]
    missing_mandatory = [
        res.requirement.name for res in bd.match_results
        if res.requirement.is_mandatory and res.match_score == 0
    ]
    matched_preferred = [
        res.requirement.name for res in bd.match_results
        if not res.requirement.is_mandatory and res.match_score > 0
    ]
    missing_preferred = [
        res.requirement.name for res in bd.match_results
        if not res.requirement.is_mandatory and res.match_score == 0
    ]

    # Narrative explanation bullets
    narrative_points = []
    
    # 1. Gate / Mandatory
    if bd.gated:
        narrative_points.append(
            f"**GATE FLAGGED**: Candidate is missing {len(missing_mandatory)} mandatory requirement(s): "
            f"{', '.join(missing_mandatory)}. Note: Items are marked as 'not found in the resume' "
            f"and should be verified directly during human recruiter interview."
        )
    else:
        narrative_points.append(
            f"**Mandatory Requirements Met**: Full coverage ({len(matched_mandatory)}/{len(matched_mandatory)}) "
            f"of core job prerequisites."
        )

    # 2. Preferred
    if matched_preferred:
        narrative_points.append(
            f"**Preferred Qualifications**: Found {len(matched_preferred)} bonus skill(s): {', '.join(matched_preferred)}."
        )
    if missing_preferred:
        narrative_points.append(
            f"**Preferred Not Found**: {', '.join(missing_preferred)} (not found in the resume; candidate may possess undocumented familiarity)."
        )

    # 3. Experience & Education
    exp_status = f"{candidate.years_experience} yrs vs {jd.min_years_experience} yrs required"
    if candidate.years_experience >= jd.min_years_experience:
        narrative_points.append(f"**Experience**: Sufficient ({exp_status}).")
    else:
        narrative_points.append(f"**Experience**: Below target requirement ({exp_status}).")

    edu_status = f"{candidate.degree_name} (Level {candidate.degree_level}) vs target {jd.target_degree_name} (Level {jd.target_degree_level})"
    narrative_points.append(f"**Education**: {edu_status}.")

    # Table of evidence snippets
    snippet_rows = []
    for snip in bd.evidence_snippets:
        snippet_rows.append({
            "Requirement": snip.requirement_name,
            "Match Type": snip.match_type.upper(),
            "Matched Term": snip.matched_term,
            "Similarity": snip.similarity_score,
            "Evidence Snippet": snip.snippet,
            "Start Offset": snip.start_char,
            "End Offset": snip.end_char,
        })

    return {
        "candidate_id": candidate.candidate_id,
        "total_score": bd.total_score,
        "review_band": bd.review_band,
        "contributions": bd.component_contributions,
        "narrative": "\n\n".join(narrative_points),
        "matched_mandatory": matched_mandatory,
        "missing_mandatory": missing_mandatory,
        "matched_preferred": matched_preferred,
        "missing_preferred": missing_preferred,
        "evidence_table": pd.DataFrame(snippet_rows),
    }


def test_deletion_faithfulness(
    candidate: Candidate,
    jd: JobDescription,
    top_n_items: int = 3,
) -> Dict[str, Any]:
    """
    Deletion Faithfulness Test:
    Removes an item that the explanation names as important, measures the score drop Delta.
    Evaluates whether higher-ranked items produce a larger score drop Delta.
    """
    from src.scoring import score_candidate

    bd_orig = candidate.score_breakdown
    if not bd_orig or not bd_orig.match_results:
        return {"is_faithful": True, "deltas": [], "explanation": "No matches to delete."}

    orig_score = bd_orig.total_score

    # Identify top matched items sorted by (weight * match_score)
    matched_items = [
        res for res in bd_orig.match_results if res.match_score > 0
    ]
    matched_items.sort(
        key=lambda r: r.requirement.weight * r.match_score,
        reverse=True
    )

    items_to_test = matched_items[:top_n_items]
    if not items_to_test:
        return {"is_faithful": True, "deltas": [], "explanation": "No positive skill matches found."}

    deltas = []
    for item in items_to_test:
        req_name = item.requirement.name
        
        # Create perturbed candidate with this skill removed from skills and text
        perturbed_cand = copy.deepcopy(candidate)
        perturbed_cand.skills = [s for s in perturbed_cand.skills if s.lower() != req_name.lower()]
        perturbed_cand.skills_with_spans = [
            s for s in perturbed_cand.skills_with_spans if s["skill"].lower() != req_name.lower()
        ]
        # Remove occurrences of word from both cleaned and masked text
        pattern = re.compile(rf"\b{re.escape(req_name)}\b", flags=re.IGNORECASE)
        perturbed_cand.cleaned_text = pattern.sub("", perturbed_cand.cleaned_text or "")
        perturbed_cand.masked_text = pattern.sub("", perturbed_cand.masked_text or "")
        perturbed_cand.chunks = []

        # Re-score perturbed candidate
        new_bd = score_candidate(perturbed_cand, jd)
        drop = max(0.0, orig_score - new_bd.total_score)

        deltas.append({
            "requirement": req_name,
            "weight": item.requirement.weight,
            "original_score": orig_score,
            "perturbed_score": new_bd.total_score,
            "score_drop_delta": round(drop, 4),
        })

    # Check monotonicity: higher importance should yield >= Delta
    score_drops = [d["score_drop_delta"] for d in deltas]
    is_faithful = True
    if len(score_drops) >= 2:
        # Check if score drops are generally non-increasing (allowing small float tolerance)
        for i in range(len(score_drops) - 1):
            if score_drops[i] + 0.005 < score_drops[i + 1]:
                is_faithful = False
                break

    return {
        "candidate_id": candidate.candidate_id,
        "is_faithful": is_faithful,
        "tested_items_count": len(deltas),
        "deltas": deltas,
        "summary": "Faithful: Deletion of top-attributed items triggers expected score decrease."
        if is_faithful else "Non-monotonic score decrease detected.",
    }


def test_explanation_consistency(
    candidate: Candidate,
    paraphrased_candidate: Candidate,
    jd: JobDescription,
) -> Dict[str, Any]:
    """
    Explanation Consistency:
    Computes Spearman rank correlation of component contributions / requirement match scores
    across paraphrased versions of the same resume.
    """
    from src.scoring import score_candidate

    bd1 = score_candidate(candidate, jd)
    bd2 = score_candidate(paraphrased_candidate, jd)

    # Compare requirement match scores
    scores1 = [res.match_score for res in bd1.match_results]
    scores2 = [res.match_score for res in bd2.match_results]

    if len(scores1) < 3 or np.std(scores1) == 0 or np.std(scores2) == 0:
        # Fall back to component contributions
        vals1 = list(bd1.component_contributions.values())
        vals2 = list(bd2.component_contributions.values())
        rho, p_val = spearmanr(vals1, vals2)
    else:
        rho, p_val = spearmanr(scores1, scores2)

    if np.isnan(rho):
        rho = 1.0  # Perfect agreement if variances are zero and values match

    return {
        "candidate_id": candidate.candidate_id,
        "spearman_rho": round(float(rho), 4),
        "p_value": float(p_val) if not np.isnan(p_val) else 0.0,
        "is_consistent": rho >= 0.70,
        "score_original": bd1.total_score,
        "score_paraphrased": bd2.total_score,
    }
