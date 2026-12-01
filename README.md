# Advanced Resume Screening with AI
### *A Fairness-Aware, Explainable, Human-in-the-Loop Framework*

**Institution**: Galgotias University — School of Computing Science and Engineering  
**Degree / Program**: B.Tech Computer Science & Engineering (7th Semester Major Project)  
**Version**: 1.0.0

---

## 📌 Executive Summary

Traditional algorithmic screening tools often act as "black boxes" that perpetuate historical biases, lack auditable justifications, and silently reject qualified candidates. 

This project implements an **end-to-end, production-grade AI resume screening framework** built around four uncompromising architectural principles:
1. **Verifiable Multi-Factor Mathematical Scoring**: Transparent linear combination of mandatory skills, preferred qualifications, semantic alignment, experience ratios, and education levels, coupled with explicit mandatory gate flagging.
2. **Cryptographic-Style Demographic Quarantine & Bias Mitigation**: Complete isolation of personal identifying information (PII) and demographic cues into a restricted store strictly inaccessible to the scoring model, guaranteeing Counterfactual Invariance (CFR).
3. **Deterministic Explainability & Faithfulness**: Verifiable character-offset evidence snippets with zero LLM hallucination risk, validated by empirical feature deletion tests.
4. **Human-in-the-Loop Governance & Immutable Audit Logging**: Strict policy enforcement requiring non-empty recruiter justifications for any accept, reject, rank modification, or name reveal action, recorded in a persistent SQLite audit log.

---

## 🧮 Mathematical Formulation

### 1. Multi-Factor Scoring
$$\text{Score}(r, j) = w_{req} S_{req} + w_{pref} S_{pref} + w_{sem} S_{sem} + w_{exp} S_{exp} + w_{edu} S_{edu}$$

- **Mandatory Requirements ($S_{req}$)**:
  $$S_{req} = \frac{\sum_{k \in R_j} w_k \cdot m(k, r)}{\sum_{k \in R_j} w_k}$$
  where $m(k, r) = 1$ if $k \in S_r$, else $\max_i \cos(q_k, u_i)$ if $\ge \tau$, else $0$.
- **Gate Flag Badge ($g(r,j)$)**:
  $$g(r,j) = \begin{cases} 1 & \text{if } \exists k \in R_j : m(k,r) < \tau \\ 0 & \text{otherwise} \end{cases}$$
  *Candidates with $g(r,j) = 1$ are assigned a visible **GATE FLAGGED** badge and never silently purged.*
- **Preferred Qualifications ($S_{pref}$)**:
  $$S_{pref} = \frac{\sum_{k \in P_j} w_k \cdot m(k, r)}{\sum_{k \in P_j} w_k}$$
- **Semantic Chunk Alignment ($S_{sem}$)**:
  $$S_{sem} = \frac{1}{|Q_j|} \sum_{k} \max_i \cos(q_k, u_i)$$
- **Experience Ratio ($S_{exp}$)**:
  $$S_{exp} = \min\left(1, \frac{y_r}{y_j}\right)$$
- **Education Ratio ($S_{edu}$)**:
  $$S_{edu} = \begin{cases} 1.0 & \text{if } l_r \ge l_j \\ \frac{l_r}{l_j} & \text{otherwise} \end{cases}$$

### 2. Fairness & Compliance Metrics
- **Demographic Parity Difference (DPD)**: $P(\hat{Y}=1 \mid A) - P(\hat{Y}=1 \mid B)$
- **Equal Opportunity Difference (EOD)**: $\text{TPR}_A - \text{TPR}_B$
- **Group Exposure Disparity (GED)**: $\text{Exposure}_A - \text{Exposure}_B$ where $\text{Exposure}_G = \frac{1}{|G|} \sum_{r \in G} \frac{1}{\log_2(1 + \text{rank}_r)}$
- **EEOC 4/5ths (80%) Rule / Disparate Impact**: $\frac{\min(P_A, P_B)}{\max(P_A, P_B)} \ge 0.80$
- **Counterfactual Rank Invariance (CFR)**: $\Delta = |Score(r_A, j) - Score(r_B, j)| \approx 0.0000$ across demographic pairs.

---

## 🏗️ System Architecture

```
[Resume Files: PDF, DOCX, TXT]
              │
              ▼
   ┌──────────────────────┐
   │ Document Ingestion   │ ── PyMuPDF / python-docx / OCR fallback
   └──────────────────────┘
              │
              ▼
   ┌──────────────────────┐
   │ Text Preprocessing   │ ── Unicode cleanup, header/footer strip
   └──────────────────────┘
              │
      ┌───────┴──────────────────────────────┐
      │                                      │
      ▼                                      ▼
┌───────────────────────────┐      ┌───────────────────────────┐
│ PII Masking & De-biasing  │      │ Restricted Demographic    │
│ (Names, emails, phones,   │      │ Quarantine Store (SQLite) │
│ pronouns, affiliations)   │      │ (Strictly for audits)     │
└───────────────────────────┘      └───────────────────────────┘
      │                                      │
      ▼                                      │
┌───────────────────────────┐                │
│ Feature Extraction        │                │
│ (Skills taxonomy, degree, │                │
│ years of experience)      │                │
└───────────────────────────┘                │
      │                                      │
      ▼                                      │
┌───────────────────────────┐                │
│ Multi-Factor Scoring      │                │
│ (S_req, S_pref, S_sem,    │                │
│ S_exp, S_edu + Gating)    │                │
└───────────────────────────┘                │
      │                                      │
      ▼                                      │
┌───────────────────────────┐                │
│ Interactive UI Dashboard  │ ◄──────────────┘
│ • Job Description Setup   │   (Fairness audits & EEOC checks)
│ • Screening Pipeline      │
│ • Deterministic XAI       │
│ • HITL Recruiter Audits   │
│ • Benchmark Evaluations   │
└───────────────────────────┘
```

---

## 📁 Repository Structure

```
cool-franklin/
├── app.py                             # Main Streamlit dashboard & overview
├── pages/
│   ├── 1_Job_Description_Setup.py     # Role configuration & weight tuner
│   ├── 2_Candidate_Screening_Pipeline.py # Batch resume ingestion & ranking
│   ├── 3_Explainability_Deep_Dive.py  # Waterfall contributions & evidence table
│   ├── 4_Human_In_The_Loop_Audit.py   # Recruiter decisions & immutable audit log
│   ├── 5_Fairness_and_Compliance.py   # Parity, 80% rule, & 12-pair CFR audit
│   └── 6_Benchmark_Evaluation_Ablations.py # IR baselines & 8-variant ablation
├── src/
│   ├── ablation.py                    # 8-variant architectural ablation engine
│   ├── audit_log.py                   # Recruiter decision logging & justification enforcement
│   ├── baselines.py                   # B1 (Keyword), B2 (TF-IDF), B3 (Word2Vec), B4 (SBERT), B5 (SVM)
│   ├── db.py                          # SQLite tables: jobs, candidates, audit_log, sensitive_records
│   ├── education_extraction.py        # Degree level mapping (PhD=5, Master=4, Bachelor=3, etc.)
│   ├── embeddings.py                  # SentenceTransformer MiniLM with TF-IDF fallback
│   ├── evaluation.py                  # NDCG@10, MRR, P@5, R@5, MAP with 95% bootstrap CIs
│   ├── experience_extraction.py       # Professional tenure & role extraction
│   ├── explain.py                     # Deterministic explanations & deletion faithfulness tests
│   ├── fairness.py                    # DPD, EOD, GED, disparate impact & counterfactual evaluator
│   ├── ingestion.py                   # Multi-format document parser (PDF, DOCX, TXT)
│   ├── jd_parser.py                   # Job posting parser for prerequisites & qualifications
│   ├── matching.py                    # Exact taxonomy, alias, and soft-semantic matcher
│   ├── models.py                      # Data classes: Candidate, JobDescription, Requirement, etc.
│   ├── pii_masking.py                 # Anonymization of PII, pronouns, and affiliations
│   ├── pipeline.py                    # Unified batch screening pipeline runner
│   ├── preprocessing.py               # Text cleaning, bullet normalization, segmentation
│   ├── ranking.py                     # Candidate ranking, review bands, and CSV export
│   ├── scoring.py                     # 5-factor mathematical score calculator & gate flagging
│   ├── sensitive_store.py             # Quarantined store for protected demographic cues
│   ├── skill_extraction.py            # Taxonomy matcher with alias & soft semantic resolution
│   ├── ui_state.py                    # Streamlit session state initialization & custom CSS
│   └── utils.py                       # Logging, config loader, and chunking helpers
├── data/
│   ├── fairness_pairs/                # 12 counterfactual demographic resume pairs
│   ├── sample_jds/                    # 4 sample roles (Java, Data Science, DevOps, Frontend)
│   ├── sample_resumes/                # 44 sample multi-format candidate resumes
│   ├── labels.csv                     # Relevance judgments for benchmark validation
│   └── skills_taxonomy.json           # 800+ skill taxonomy with synonyms & categories
├── results/
│   ├── evaluation_results.csv         # Comparative IR baseline benchmark data
│   ├── ablation_results.csv           # 8-variant architectural ablation data
│   └── evaluation_report.md           # Full empirical evaluation report
├── tests/                             # Pytest test suites (100% passing)
├── config.yaml                        # Default system parameters & thresholds
└── requirements.txt                   # Production Python dependencies
```

---

## 🚀 How to Run the Application

### 1. Prerequisites
Ensure Python 3.10+ is installed on your system.

### 2. Activate Virtual Environment
On Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```
On Linux / macOS:
```bash
source .venv/bin/activate
```

### 3. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

### 4. Run the Unit Test Suite
```powershell
pytest
```
To run specific test modules:
```powershell
pytest tests/test_scoring_ranking.py tests/test_audit_governance.py tests/test_fairness_metrics.py
```

### 5. Run the Empirical Benchmark Evaluation CLI
```powershell
python scripts/run_evaluation.py
```
This recalculates IR baseline metrics, bootstrap confidence intervals, paired permutation significance tests, and exports fresh Markdown & CSV reports to `results/`.

---

## 🧑‍💻 User Workflow Guide

1. **Job Description Setup (`pages/1_Job_Description_Setup.py`)**:
   - Choose a pre-loaded role (e.g. *Senior Java Backend Engineer*) or paste/upload a custom JD.
   - Adjust mandatory vs. preferred requirements, minimum experience, and target degree.
   - Tune scoring weights ($w_{req}, w_{pref}, w_{sem}, w_{exp}, w_{edu}$) with automatic sum-to-1.0 validation.
   - Click **Save and Set as Active Role**.

2. **Candidate Screening Pipeline (`pages/2_Candidate_Screening_Pipeline.py`)**:
   - Select candidate source: screen the pre-loaded 44-resume benchmark pool or upload custom PDF/DOCX/TXT resumes.
   - Click **Run Screening Pipeline** to execute ingestion, anonymization, and scoring.
   - Review the ranked table with review bands and gate badges.
   - Use the **Authorized Candidate Identity Unmasking** tool to reveal a candidate's name (requires mandatory recruiter justification).

3. **Explainability Deep Dive (`pages/3_Explainability_Deep_Dive.py`)**:
   - Inspect any selected candidate.
   - View the interactive **Plotly Waterfall Chart** showing exact mathematical score contributions.
   - Inspect the **Requirement-by-Requirement Evidence Table** with exact character offsets.
   - Run the **Deletion Faithfulness Test** to verify that removing key features drops score proportionally.

4. **Human-in-the-Loop Audit (`pages/4_Human_In_The_Loop_Audit.py`)**:
   - Record recruiter decisions (**ACCEPT**, **REJECT**, **MODIFY**).
   - Enter mandatory justification reasons (enforced by system validation).
   - View and export the immutable SQLite historical audit trail.
   - Execute GDPR/CCPA data retention compliance purges.

5. **Fairness & Compliance (`pages/5_Fairness_and_Compliance.py`)**:
   - Audit the active pool for Demographic Parity (DPD), Group Exposure (GED), and EEOC 4/5ths (80%) Rule compliance.
   - Click **Run Live Counterfactual Invariance Audit** across the 12 demographic resume pairs.

6. **Benchmark Evaluation & Ablations (`pages/6_Benchmark_Evaluation_Ablations.py`)**:
   - Review quantitative IR benchmarks against B1-B5 baselines.
   - Analyze the 8-variant architectural ablation study to see why Human-in-the-Loop governance prevents ranking degradation.
