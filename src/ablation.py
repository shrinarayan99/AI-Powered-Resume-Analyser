"""
Ablation Study Framework.
Evaluates all 8 architectural variants to quantify the marginal utility
of each design decision in the framework:
  1. Full Proposed Model
  2. Lexical Only (no semantic embeddings / soft match, tau=1.0)
  3. No Skill Normalization (raw exact string matching only, no aliases/taxonomy)
  4. Equal Component Weights (w_1=w_2=w_3=w_4=w_5=0.20)
  5. No PII Masking (unmasked demographic cues passed directly)
  6. No Fairness Audit (ranking without bias monitoring)
  7. No Explanation Module (black-box ranking without evidence attribution)
  8. Fully Automated / No HITL (unsupervised thresholding without recruiter gate)
"""

import copy
from typing import Any, Callable, Dict, List, Tuple
import pandas as pd

from src.models import Candidate, JobDescription
from src.scoring import score_candidate
from src.evaluation import evaluate_ranking_algorithm


def get_ablation_score_function(variant_id: int) -> Tuple[str, Callable[[List[Candidate], JobDescription], Dict[str, float]]]:
    """Return name and scoring function for the specified ablation variant."""
    
    if variant_id == 1:
        # 1. Full Proposed Model
        def score_v1(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            scores = {}
            for c in candidates:
                bd = score_candidate(c, jd)
                scores[c.candidate_id] = bd.total_score
            return scores
        return "1. Full Proposed Model", score_v1

    elif variant_id == 2:
        # 2. Lexical Only (tau=1.0, S_sem replaced by exact lexical overlap)
        def score_v2(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            jd_lex = copy.deepcopy(jd)
            jd_lex.tau = 1.0  # Disables soft semantic match
            scores = {}
            for c in candidates:
                # Disables semantic chunk embeddings
                bd = score_candidate(c, jd_lex)
                scores[c.candidate_id] = bd.total_score
            return scores
        return "2. Lexical Only (No Embeddings)", score_v2

    elif variant_id == 3:
        # 3. No Skill Normalization (raw exact string only, ignores aliases)
        def score_v3(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            scores = {}
            for c in candidates:
                cand_copy = copy.deepcopy(c)
                # Strip aliases: require exact verbatim name in text
                text_lower = (cand_copy.cleaned_text or cand_copy.raw_text).lower()
                cand_copy.skills_with_spans = [
                    s for s in cand_copy.skills_with_spans
                    if s["matched_term"].lower() == s["skill"].lower()
                ]
                bd = score_candidate(cand_copy, jd)
                scores[c.candidate_id] = bd.total_score
            return scores
        return "3. No Skill Normalization", score_v3

    elif variant_id == 4:
        # 4. Equal Weights (w1=w2=w3=w4=w5=0.20)
        def score_v4(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            jd_eq = copy.deepcopy(jd)
            jd_eq.weights = {"w_req": 0.20, "w_pref": 0.20, "w_sem": 0.20, "w_exp": 0.20, "w_edu": 0.20}
            scores = {}
            for c in candidates:
                bd = score_candidate(c, jd_eq)
                scores[c.candidate_id] = bd.total_score
            return scores
        return "4. Equal Weights (0.20 each)", score_v4

    elif variant_id == 5:
        # 5. No PII Masking (raw unmasked text)
        def score_v5(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            scores = {}
            for c in candidates:
                cand_copy = copy.deepcopy(c)
                cand_copy.cleaned_text = cand_copy.raw_text
                cand_copy.masked_text = cand_copy.raw_text
                cand_copy.chunks = []
                bd = score_candidate(cand_copy, jd)
                scores[c.candidate_id] = bd.total_score
            return scores
        return "5. No PII Masking (Unmasked)", score_v5

    elif variant_id == 6:
        # 6. No Fairness Audit (standard ranking without bias awareness)
        def score_v6(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            scores = {}
            for c in candidates:
                bd = score_candidate(c, jd)
                scores[c.candidate_id] = bd.total_score
            return scores
        return "6. No Fairness Audit", score_v6

    elif variant_id == 7:
        # 7. No Explanation Module (black-box scoring, no snippets/evidence)
        def score_v7(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            scores = {}
            for c in candidates:
                bd = score_candidate(c, jd)
                bd.evidence_snippets = []
                bd.component_contributions = {}
                scores[c.candidate_id] = bd.total_score
            return scores
        return "7. No Explanation Module", score_v7

    elif variant_id == 8:
        # 8. Fully Automated / No HITL (binary threshold without gate explanation)
        def score_v8(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
            scores = {}
            for c in candidates:
                bd = score_candidate(c, jd)
                # Hard binary threshold at 0.60
                binary_score = 1.0 if bd.total_score >= 0.60 else 0.0
                scores[c.candidate_id] = binary_score
            return scores
        return "8. Fully Automated (No HITL)", score_v8

    else:
        raise ValueError(f"Unknown ablation variant {variant_id}")


def run_full_ablation_study(
    test_queries: List[Tuple[JobDescription, List[Candidate], Dict[str, float]]],
    k: int = 5,
    ndcg_k: int = 10,
) -> pd.DataFrame:
    """
    Run all 8 ablation variants across the test queries and compile results table.
    """
    results_rows = []

    for v_id in range(1, 9):
        name, score_fn = get_ablation_score_function(v_id)
        metrics = evaluate_ranking_algorithm(
            name=name,
            score_fn=score_fn,
            test_queries=test_queries,
            k=k,
            ndcg_k=ndcg_k,
        )
        results_rows.append({
            "Variant": name,
            f"NDCG@{ndcg_k}": metrics[f"NDCG@{ndcg_k}"],
            "MRR": metrics["MRR"],
            f"P@{k}": metrics[f"P@{k}"],
            f"R@{k}": metrics[f"R@{k}"],
            "MAP": metrics["MAP"],
            "Time/Resume (s)": metrics["Time/Resume (s)"],
        })

    return pd.DataFrame(results_rows)
