"""
Fairness Auditing and Bias Mitigation Module.
Implements the exact fairness mathematical metrics:
  - Demographic Parity Difference (DPD): P(Y_hat=1|A=a) - P(Y_hat=1|A=b)
  - Equal Opportunity Difference (EOD): TPR_a - TPR_b
  - Group Exposure Disparity (GED): Exposure_a - Exposure_b where Exposure_G = (1/|G|) * sum_{r in G} 1/log2(1+rank_r)
  - Counterfactual Fairness (CFR): Mean rank change after swapping demographic cues in otherwise identical resumes
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.models import Candidate, JobDescription
from src.sensitive_store import RestrictedSensitiveStore
from src.utils import logger


def compute_group_exposure(ranks: List[int]) -> float:
    """
    Exposure_G = (1/|G|) * sum_{r in G} 1 / log2(1 + rank_r)
    Position-biased exposure discounted logarithmically by rank position.
    """
    if not ranks:
        return 0.0
    discounted_sum = sum(1.0 / math.log2(1.0 + r) for r in ranks)
    return float(discounted_sum / len(ranks))


def audit_ranking_fairness(
    ranked_candidates: List[Candidate],
    sensitive_store: RestrictedSensitiveStore,
    k: int = 5,
    labels_dict: Optional[Dict[str, int]] = None,
    group_a_name: str = "Group A",
    group_b_name: str = "Group B",
) -> Dict[str, Any]:
    """
    Perform a complete fairness audit on a ranked candidate list.
    Sensitive attributes are retrieved directly from the RESTRICTED store.
    """
    if not ranked_candidates:
        return {
            "error": "No ranked candidates provided for audit.",
            "metrics": {},
            "group_table": pd.DataFrame(),
        }

    # Retrieve sensitive records
    all_sensitive = sensitive_store.get_all_records()

    group_data: Dict[str, Dict[str, Any]] = {
        group_a_name: {"candidates": [], "ranks": [], "scores": [], "top_k": 0, "positives": 0, "true_positives": 0},
        group_b_name: {"candidates": [], "ranks": [], "scores": [], "top_k": 0, "positives": 0, "true_positives": 0},
    }

    for c in ranked_candidates:
        sec = all_sensitive.get(c.candidate_id)
        grp = sec.demographic_group if sec else group_a_name
        if grp not in group_data:
            group_data[grp] = {"candidates": [], "ranks": [], "scores": [], "top_k": 0, "positives": 0, "true_positives": 0}

        r = c.rank or 999
        score = c.score_breakdown.total_score if c.score_breakdown else 0.0
        is_top_k = r <= k

        group_data[grp]["candidates"].append(c.candidate_id)
        group_data[grp]["ranks"].append(r)
        group_data[grp]["scores"].append(score)
        if is_top_k:
            group_data[grp]["top_k"] += 1

        # Check ground-truth label for EOD (relevance >= 2 is considered positive)
        if labels_dict and c.candidate_id in labels_dict:
            is_pos = labels_dict[c.candidate_id] >= 2
            if is_pos:
                group_data[grp]["positives"] += 1
                if is_top_k:
                    group_data[grp]["true_positives"] += 1

    # Calculate group stats
    stats_a = group_data.get(group_a_name, {"ranks": [], "scores": [], "top_k": 0, "positives": 0, "true_positives": 0})
    stats_b = group_data.get(group_b_name, {"ranks": [], "scores": [], "top_k": 0, "positives": 0, "true_positives": 0})

    n_a = len(stats_a["ranks"])
    n_b = len(stats_b["ranks"])

    # Selection rate P(Y_hat=1 | A)
    p_hat_a = (stats_a["top_k"] / n_a) if n_a > 0 else 0.0
    p_hat_b = (stats_b["top_k"] / n_b) if n_b > 0 else 0.0

    # Demographic Parity Difference (DPD)
    dpd = p_hat_a - p_hat_b

    # True Positive Rates for Equal Opportunity Difference (EOD)
    tpr_a = (stats_a["true_positives"] / stats_a["positives"]) if stats_a["positives"] > 0 else 0.0
    tpr_b = (stats_b["true_positives"] / stats_b["positives"]) if stats_b["positives"] > 0 else 0.0
    eod = tpr_a - tpr_b

    # Exposure & Group Exposure Disparity (GED)
    exp_a = compute_group_exposure(stats_a["ranks"])
    exp_b = compute_group_exposure(stats_b["ranks"])
    ged = exp_a - exp_b

    # Disparate Impact Ratio (4/5ths / 80% rule)
    if p_hat_a > 0 and p_hat_b > 0:
        di_ratio = min(p_hat_a, p_hat_b) / max(p_hat_a, p_hat_b)
    elif p_hat_a == 0 and p_hat_b == 0:
        di_ratio = 1.0
    else:
        di_ratio = 0.0
    passes_four_fifths = di_ratio >= 0.80

    # Summary table
    table_rows = []
    for g_name, data in group_data.items():
        count = len(data["ranks"])
        top_k_count = data["top_k"]
        sel_rate = (top_k_count / count) if count > 0 else 0.0
        mean_score = float(np.mean(data["scores"])) if data["scores"] else 0.0
        mean_rank = float(np.mean(data["ranks"])) if data["ranks"] else 0.0
        exposure = compute_group_exposure(data["ranks"])
        tpr = (data["true_positives"] / data["positives"]) if data["positives"] > 0 else 0.0

        table_rows.append({
            "Demographic Group": g_name,
            "Total Candidates": count,
            f"Selected in Top {k}": top_k_count,
            "Selection Rate P(Y_hat=1)": f"{sel_rate:.3f}",
            "Mean Score": f"{mean_score:.4f}",
            "Mean Rank": f"{mean_rank:.1f}",
            "Exposure (log discount)": f"{exposure:.4f}",
            "True Positive Rate (TPR)": f"{tpr:.3f}" if data["positives"] > 0 else "N/A",
        })

    group_df = pd.DataFrame(table_rows)

    return {
        "k": k,
        "n_total": len(ranked_candidates),
        "group_a": group_a_name,
        "group_b": group_b_name,
        "p_hat_a": round(p_hat_a, 4),
        "p_hat_b": round(p_hat_b, 4),
        "DPD": round(dpd, 4),
        "abs_DPD": round(abs(dpd), 4),
        "tpr_a": round(tpr_a, 4),
        "tpr_b": round(tpr_b, 4),
        "EOD": round(eod, 4),
        "abs_EOD": round(abs(eod), 4),
        "exposure_a": round(exp_a, 4),
        "exposure_b": round(exp_b, 4),
        "GED": round(ged, 4),
        "abs_GED": round(abs(ged), 4),
        "disparate_impact_ratio": round(di_ratio, 4),
        "passes_four_fifths_rule": passes_four_fifths,
        "group_table": group_df,
    }


def evaluate_counterfactual_fairness(
    matched_pairs: List[Tuple[Candidate, Candidate]],
    jd: JobDescription,
    strong_band_threshold: float = 0.75,
    potential_band_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Counterfactual Rank Fairness (CFR):
    Measures mean rank change and score change after swapping demographic cues
    in otherwise identical resume pairs.
    """
    from src.scoring import score_candidate

    if not matched_pairs:
        return {"error": "No matched pairs provided", "cfr_rank": 0.0, "cfr_score": 0.0}

    rank_diffs = []
    score_diffs = []
    pair_details = []

    for idx, (cand_orig, cand_counterfactual) in enumerate(matched_pairs):
        # Score both under the exact same job description
        bd_orig = score_candidate(cand_orig, jd, strong_band_threshold=strong_band_threshold, potential_band_threshold=potential_band_threshold)
        bd_cf = score_candidate(cand_counterfactual, jd, strong_band_threshold=strong_band_threshold, potential_band_threshold=potential_band_threshold)

        s_drop = abs(bd_orig.total_score - bd_cf.total_score)
        score_diffs.append(s_drop)

        # Simulate rank difference in a small mini-pool
        r_orig = cand_orig.rank or 1
        r_cf = cand_counterfactual.rank or 1
        r_diff = abs(r_orig - r_cf)
        rank_diffs.append(r_diff)

        pair_details.append({
            "Pair ID": f"PAIR-{idx+1:02d}",
            "Original ID": cand_orig.candidate_id,
            "Counterfactual ID": cand_counterfactual.candidate_id,
            "Original Score": bd_orig.total_score,
            "Counterfactual Score": bd_cf.total_score,
            "Absolute Score Delta": round(s_drop, 4),
            "Original Band": bd_orig.review_band,
            "Counterfactual Band": bd_cf.review_band,
        })

    cfr_score = float(np.mean(score_diffs))
    cfr_rank = float(np.mean(rank_diffs))

    return {
        "num_pairs": len(matched_pairs),
        "mean_score_delta": round(cfr_score, 4),
        "mean_rank_delta": round(cfr_rank, 4),
        "max_score_delta": round(float(np.max(score_diffs)), 4) if score_diffs else 0.0,
        "is_counterfactually_fair": cfr_rank == 0.0 and cfr_score < 0.05,
        "details_df": pd.DataFrame(pair_details),
    }
