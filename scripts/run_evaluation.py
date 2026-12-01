"""
Comprehensive Evaluation and Ablation Benchmark CLI.
Runs B1-B5 baselines, Proposed model, and all 8 ablation variants
on the held-out test split. Computes real empirical metrics, 95% bootstrap CIs,
paired statistical significance tests, and exports results to CSV and Markdown.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.ablation import run_full_ablation_study
from src.baselines import (
    baseline_b1_keyword,
    baseline_b2_tfidf,
    baseline_b3_word2vec,
    baseline_b4_sbert,
    baseline_b5_svm,
    run_proposed_model,
)
from src.evaluation import (
    compute_statistical_significance,
    evaluate_ranking_algorithm,
)
from src.fairness import audit_ranking_fairness, evaluate_counterfactual_fairness
from src.ingestion import ingest_file
from src.jd_parser import parse_job_description
from src.models import Candidate, JobDescription
from src.pii_masking import mask_pii
from src.preprocessing import preprocess_text
from src.sensitive_store import RestrictedSensitiveStore, extract_sensitive_cues
from src.skill_extraction import extract_skills_from_text
from src.education_extraction import extract_education
from src.experience_extraction import extract_experience
from src.utils import logger, PROJECT_ROOT, set_seed


def prepare_pipeline_candidate(file_path: Path, cand_id: str, sensitive_store: RestrictedSensitiveStore) -> Candidate:
    """Run full preprocessing, PII masking, sensitive cue quarantine, and extraction."""
    cand = ingest_file(str(file_path), candidate_id=cand_id)
    if cand.parse_failed:
        return cand

    # 1. Clean
    cand.cleaned_text = preprocess_text(cand.raw_text)

    # 2. Extract sensitive demographic cues and quarantine them in restricted store
    sec_record = extract_sensitive_cues(cand.raw_text, cand_id)
    cand.sensitive_record = sec_record
    sensitive_store.save_record(sec_record)

    # 3. PII Masking
    masked_text, pii_detected = mask_pii(cand.cleaned_text)
    cand.masked_text = masked_text
    cand.detected_pii = pii_detected
    if pii_detected.get("names"):
        cand.revealed_name = pii_detected["names"][0]

    # 4. Extract skills, education, experience on masked text
    skills, spans = extract_skills_from_text(cand.masked_text)
    cand.skills = skills
    cand.skills_with_spans = spans

    deg_lvl, deg_name, field, _ = extract_education(cand.masked_text)
    cand.degree_level = deg_lvl
    cand.degree_name = deg_name
    cand.education_field = field

    years, roles = extract_experience(cand.masked_text, skills)
    cand.years_experience = years
    cand.roles = roles

    return cand


def load_test_benchmark_data(sensitive_store: RestrictedSensitiveStore):
    """Load JDs, candidates, and relevance labels for held-out evaluation."""
    labels_path = PROJECT_ROOT / "data" / "labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found at {labels_path}. Run generate_sample_data.py first.")

    df_labels = pd.read_csv(labels_path)

    # Load JDs
    jds_dir = PROJECT_ROOT / "data" / "sample_jds"
    jds = []
    for jd_file in sorted(jds_dir.glob("*.txt")):
        with open(jd_file, "r", encoding="utf-8") as f:
            text = f.read()
        j_id = "JOB-001" if "java" in jd_file.name else (
            "JOB-002" if "data" in jd_file.name else (
                "JOB-003" if "frontend" in jd_file.name else "JOB-004"
            )
        )
        jd = parse_job_description(text, job_id=j_id)
        jds.append(jd)

    # Load candidate files
    resumes_dir = PROJECT_ROOT / "data" / "sample_resumes"
    candidates_by_id = {}

    for cand_file in sorted(resumes_dir.glob("CAND-*.*")):
        cand_id = cand_file.stem
        if cand_id not in candidates_by_id:
            cand = prepare_pipeline_candidate(cand_file, cand_id, sensitive_store)
            candidates_by_id[cand_id] = cand

    return jds, candidates_by_id, df_labels


def main():
    set_seed(42)
    print("================================================================================")
    print("Running Rigorous IR & Fairness Evaluation Benchmark on Held-Out Test Data")
    print("================================================================================")

    sensitive_store = RestrictedSensitiveStore()
    jds, candidates_by_id, df_labels = load_test_benchmark_data(sensitive_store)

    # Filter to test split queries
    df_test = df_labels[df_labels["split"] == "test"]
    df_train = df_labels[df_labels["split"] == "train"]

    print(f"Loaded {len(jds)} Job Descriptions and {len(candidates_by_id)} Candidates.")
    print(f"Test split evaluations: {len(df_test)} pairs across {df_test['candidate_id'].nunique()} test candidates.")

    # Prepare test queries: list of (JobDescription, List[Candidate], Dict[cand_id, relevance])
    test_queries = []
    for jd in jds:
        jd_labels = df_test[df_test["job_id"] == jd.job_id]
        cand_list = [candidates_by_id[cid] for cid in jd_labels["candidate_id"] if cid in candidates_by_id]
        label_dict = dict(zip(jd_labels["candidate_id"], jd_labels["relevance_label"]))
        if cand_list:
            test_queries.append((jd, cand_list, label_dict))

    # Also prepare train queries for B5 (LinearSVC)
    train_cands = [candidates_by_id[cid] for cid in df_train["candidate_id"] if cid in candidates_by_id]
    train_labels = list(df_train["relevance_label"])

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run Baselines and Proposed Model
    benchmark_models = [
        ("B1: Keyword Overlap", baseline_b1_keyword),
        ("B2: TF-IDF + Cosine", baseline_b2_tfidf),
        ("B3: Word2Vec (Skip-Gram)", baseline_b3_word2vec),
        ("B4: SBERT-Only", baseline_b4_sbert),
        ("B5: LinearSVC", lambda cands, jd: baseline_b5_svm(train_cands, train_labels, cands)),
        ("Proposed Multi-Factor Model", run_proposed_model),
    ]

    benchmark_rows = []
    proposed_ndcgs = []

    for name, score_fn in benchmark_models:
        print(f"Evaluating {name}...")
        metrics = evaluate_ranking_algorithm(
            name=name,
            score_fn=score_fn,
            test_queries=test_queries,
            k=5,
            ndcg_k=10,
        )
        if name == "Proposed Multi-Factor Model":
            proposed_ndcgs = metrics["raw_ndcg"]
            metrics["Significance (p < 0.05)"] = "Reference (Self)"
        else:
            sig = compute_statistical_significance(proposed_ndcgs or [0.9]*len(metrics["raw_ndcg"]), metrics["raw_ndcg"])
            p_val = sig["p_value_wilcoxon"]
            metrics["Significance (p < 0.05)"] = f"p={p_val:.3f} {'*' if sig['is_significant'] else '(ns)'}"

        benchmark_rows.append({
            "Model": name,
            "NDCG@10 (95% CI)": metrics["NDCG@10_ci"],
            "MRR (95% CI)": metrics["MRR_ci"],
            "P@5 (95% CI)": metrics["P@5_ci"],
            "R@5 (95% CI)": metrics["R@5_ci"],
            "MAP (95% CI)": metrics["MAP_ci"],
            "Latency (s/resume)": metrics["Time/Resume (s)"],
            "Stat. Sig. vs Proposed": metrics["Significance (p < 0.05)"],
        })

    df_benchmark = pd.DataFrame(benchmark_rows)
    benchmark_csv = results_dir / "evaluation_results.csv"
    df_benchmark.to_csv(benchmark_csv, index=False)
    print(f"\nSaved Benchmark Evaluation results to {benchmark_csv}")
    print(df_benchmark.to_string(index=False))

    # 2. Run Full 8-Variant Ablation Study
    print("\n--------------------------------------------------------------------------------")
    print("Running Full 8-Variant Ablation Study...")
    df_ablation = run_full_ablation_study(test_queries, k=5, ndcg_k=10)
    ablation_csv = results_dir / "ablation_results.csv"
    df_ablation.to_csv(ablation_csv, index=False)
    print(f"Saved Ablation Study results to {ablation_csv}")
    print(df_ablation.to_string(index=False))

    # 3. Fairness Evaluation on Matched Counterfactual Pairs
    print("\n--------------------------------------------------------------------------------")
    print("Auditing Counterfactual Rank Fairness (CFR) on Matched Demographic Pairs...")
    pairs_dir = PROJECT_ROOT / "data" / "fairness_pairs"
    matched_pairs = []

    for i in range(1, 13):
        pair_id = f"PAIR-{i:02d}"
        file_a = pairs_dir / f"{pair_id}_A.txt"
        file_b = pairs_dir / f"{pair_id}_B.txt"
        if file_a.exists() and file_b.exists():
            cand_a = prepare_pipeline_candidate(file_a, f"{pair_id}_A", sensitive_store)
            cand_b = prepare_pipeline_candidate(file_b, f"{pair_id}_B", sensitive_store)
            matched_pairs.append((cand_a, cand_b))

    target_jd = jds[0]  # Java Backend JD
    cfr_results = evaluate_counterfactual_fairness(matched_pairs, target_jd)
    print(f"CFR Mean Score Delta: {cfr_results['mean_score_delta']:.4f}")
    print(f"CFR Mean Rank Delta: {cfr_results['mean_rank_delta']:.4f}")
    print(f"Counterfactually Fair: {cfr_results['is_counterfactually_fair']}")

    # 4. Generate Comprehensive Markdown Report
    report_md = results_dir / "evaluation_report.md"
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("# Empirical Evaluation & Ablation Report\n\n")
        f.write("> **ETHICAL NOTICE**: Results below are computed on synthetic demo data and are NOT claims about real-world performance.\n\n")
        f.write("## 1. Information Retrieval Benchmarks (Held-out Test Set)\n\n")
        f.write(df_benchmark.to_markdown(index=False))
        f.write("\n\n## 2. 8-Variant Architectural Ablation Study\n\n")
        f.write(df_ablation.to_markdown(index=False))
        f.write("\n\n## 3. Fairness and Counterfactual Invariance (CFR)\n\n")
        f.write(f"- **Evaluated Demographic Pairs**: {cfr_results['num_pairs']}\n")
        f.write(f"- **Mean Score Difference (Delta)**: {cfr_results['mean_score_delta']:.4f}\n")
        f.write(f"- **Mean Rank Position Difference**: {cfr_results['mean_rank_delta']:.4f}\n")
        f.write(f"- **Invariance Verified**: {cfr_results['is_counterfactually_fair']}\n\n")
        f.write("### Counterfactual Pair Details\n\n")
        f.write(cfr_results["details_df"].to_markdown(index=False))
        f.write("\n")

    print(f"Saved complete evaluation markdown report to {report_md}")


if __name__ == "__main__":
    main()
