"""
Information Retrieval Evaluation and Statistical Significance Suite.
Computes standard ranking metrics:
  - NDCG@K
  - Mean Reciprocal Rank (MRR)
  - Precision@K (P@K)
  - Recall@K (R@K)
  - Mean Average Precision (MAP)
  - Execution runtime (seconds per resume)
Includes 95% Bootstrap Confidence Intervals and paired significance tests (Wilcoxon / t-test).
"""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from src.models import Candidate, JobDescription
from src.utils import logger


def dcg_at_k(relevances: List[float], k: int) -> float:
    """Discounted Cumulative Gain at rank position k."""
    relevances = relevances[:k]
    if not relevances:
        return 0.0
    return sum(
        (2.0 ** rel - 1.0) / math.log2(i + 2)
        for i, rel in enumerate(relevances)
    )


def ndcg_at_k(ranked_relevances: List[float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at rank position k."""
    actual_dcg = dcg_at_k(ranked_relevances, k)
    ideal_relevances = sorted(ranked_relevances, reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k)
    if ideal_dcg <= 0.0:
        return 0.0
    return float(np.clip(actual_dcg / ideal_dcg, 0.0, 1.0))


def precision_at_k(ranked_relevances: List[float], k: int, threshold: float = 2.0) -> float:
    """Precision at rank K: fraction of top K that have graded relevance >= threshold."""
    top_k = ranked_relevances[:k]
    if not top_k:
        return 0.0
    relevant_count = sum(1 for r in top_k if r >= threshold)
    return float(relevant_count / len(top_k))


def recall_at_k(ranked_relevances: List[float], k: int, threshold: float = 2.0) -> float:
    """Recall at rank K: fraction of all relevant items captured in top K."""
    total_relevant = sum(1 for r in ranked_relevances if r >= threshold)
    if total_relevant <= 0:
        return 1.0
    top_k = ranked_relevances[:k]
    captured = sum(1 for r in top_k if r >= threshold)
    return float(captured / total_relevant)


def reciprocal_rank(ranked_relevances: List[float], threshold: float = 2.0) -> float:
    """Reciprocal rank of the first relevant candidate."""
    for idx, rel in enumerate(ranked_relevances, start=1):
        if rel >= threshold:
            return 1.0 / idx
    return 0.0


def average_precision(ranked_relevances: List[float], threshold: float = 2.0) -> float:
    """Average Precision (AP) for a single query."""
    total_relevant = sum(1 for r in ranked_relevances if r >= threshold)
    if total_relevant <= 0:
        return 1.0

    hit_count = 0
    precision_sum = 0.0

    for idx, rel in enumerate(ranked_relevances, start=1):
        if rel >= threshold:
            hit_count += 1
            precision_sum += (hit_count / idx)

    return float(precision_sum / total_relevant)


def compute_bootstrap_ci(
    values: List[float],
    n_bootstraps: int = 500,
    confidence_level: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Compute non-parametric bootstrap mean and 95% confidence interval [lower, upper].
    """
    if not values:
        return 0.0, 0.0, 0.0

    arr = np.array(values)
    mean_val = float(np.mean(arr))
    if len(arr) < 2:
        return mean_val, mean_val, mean_val

    boot_means = []
    n = len(arr)
    rng = np.random.default_rng(42)

    for _ in range(n_bootstraps):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means.append(float(np.mean(sample)))

    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))

    return mean_val, lower, upper


def evaluate_ranking_algorithm(
    name: str,
    score_fn: Callable[[List[Candidate], JobDescription], Dict[str, float]],
    test_queries: List[Tuple[JobDescription, List[Candidate], Dict[str, float]]],
    k: int = 5,
    ndcg_k: int = 10,
) -> Dict[str, Any]:
    """
    Evaluate a ranking method across multiple test queries (job descriptions).
    Measures NDCG, MRR, P@K, R@K, MAP, runtime latency, and bootstrap statistics.
    """
    ndcgs = []
    mrrs = []
    p_ats = []
    r_ats = []
    maps = []
    latencies = []

    for jd, candidates, labels in test_queries:
        t0 = time.perf_counter()
        scores = score_fn(candidates, jd)
        t1 = time.perf_counter()
        
        elapsed = t1 - t0
        latency_per_resume = elapsed / max(1, len(candidates))
        latencies.append(latency_per_resume)

        # Sort candidates by descending score
        sorted_cands = sorted(
            candidates,
            key=lambda c: scores.get(c.candidate_id, 0.0),
            reverse=True
        )

        ranked_relevances = [
            float(labels.get(c.candidate_id, 0.0)) for c in sorted_cands
        ]

        ndcgs.append(ndcg_at_k(ranked_relevances, ndcg_k))
        mrrs.append(reciprocal_rank(ranked_relevances))
        p_ats.append(precision_at_k(ranked_relevances, k))
        r_ats.append(recall_at_k(ranked_relevances, k))
        maps.append(average_precision(ranked_relevances))

    ndcg_mean, ndcg_low, ndcg_high = compute_bootstrap_ci(ndcgs)
    mrr_mean, mrr_low, mrr_high = compute_bootstrap_ci(mrrs)
    p_mean, p_low, p_high = compute_bootstrap_ci(p_ats)
    r_mean, r_low, r_high = compute_bootstrap_ci(r_ats)
    map_mean, map_low, map_high = compute_bootstrap_ci(maps)
    lat_mean = float(np.mean(latencies)) if latencies else 0.0

    return {
        "model_name": name,
        f"NDCG@{ndcg_k}": round(ndcg_mean, 4),
        f"NDCG@{ndcg_k}_ci": f"{ndcg_mean:.3f} [{ndcg_low:.3f}, {ndcg_high:.3f}]",
        "MRR": round(mrr_mean, 4),
        "MRR_ci": f"{mrr_mean:.3f} [{mrr_low:.3f}, {mrr_high:.3f}]",
        f"P@{k}": round(p_mean, 4),
        f"P@{k}_ci": f"{p_mean:.3f} [{p_low:.3f}, {p_high:.3f}]",
        f"R@{k}": round(r_mean, 4),
        f"R@{k}_ci": f"{r_mean:.3f} [{r_low:.3f}, {r_high:.3f}]",
        "MAP": round(map_mean, 4),
        "MAP_ci": f"{map_mean:.3f} [{map_low:.3f}, {map_high:.3f}]",
        "Time/Resume (s)": round(lat_mean, 4),
        "raw_ndcg": ndcgs,
    }


def compute_statistical_significance(
    proposed_ndcgs: List[float],
    baseline_ndcgs: List[float],
) -> Dict[str, Any]:
    """Perform paired t-test and Wilcoxon signed-rank test comparing Proposed vs Baseline."""
    if len(proposed_ndcgs) < 2 or len(baseline_ndcgs) < 2:
        return {"p_value_ttest": 1.0, "p_value_wilcoxon": 1.0, "is_significant": False}

    diffs = np.array(proposed_ndcgs) - np.array(baseline_ndcgs)
    
    # Paired t-test
    try:
        t_stat, p_val_ttest = stats.ttest_rel(proposed_ndcgs, baseline_ndcgs)
    except Exception:
        p_val_ttest = 1.0

    # Wilcoxon signed-rank test
    try:
        if np.all(diffs == 0):
            p_val_wilcoxon = 1.0
        else:
            w_stat, p_val_wilcoxon = stats.wilcoxon(diffs)
    except Exception:
        p_val_wilcoxon = 1.0

    return {
        "p_value_ttest": round(float(p_val_ttest), 4),
        "p_value_wilcoxon": round(float(p_val_wilcoxon), 4),
        "is_significant": p_val_ttest < 0.05 or p_val_wilcoxon < 0.05,
    }
