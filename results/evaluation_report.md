# Empirical Evaluation & Ablation Report

> **ETHICAL NOTICE**: Results below are computed on synthetic demo data and are NOT claims about real-world performance.

## 1. Information Retrieval Benchmarks (Held-out Test Set)

| Model                       | NDCG@10 (95% CI)     | MRR (95% CI)         | P@5 (95% CI)         | R@5 (95% CI)         | MAP (95% CI)         |   Latency (s/resume) | Stat. Sig. vs Proposed   |
|:----------------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|---------------------:|:-------------------------|
| B1: Keyword Overlap         | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |               0.0001 | p=0.125 *                |
| B2: TF-IDF + Cosine         | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |               0.0014 | p=0.125 *                |
| B3: Word2Vec (Skip-Gram)    | 0.947 [0.888, 1.000] | 1.000 [1.000, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 0.883 [0.767, 1.000] |               0.013  | p=0.375 (ns)             |
| B4: SBERT-Only              | 0.847 [0.540, 1.000] | 0.800 [0.400, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 0.800 [0.400, 1.000] |               0.6037 | p=1.000 (ns)             |
| B5: LinearSVC               | 0.577 [0.388, 0.825] | 0.438 [0.197, 0.792] | 0.200 [0.050, 0.300] | 0.625 [0.184, 1.000] | 0.442 [0.200, 0.792] |               0.0019 | p=0.250 (ns)             |
| Proposed Multi-Factor Model | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |               0.3117 | Reference (Self)         |

## 2. 8-Variant Architectural Ablation Study

| Variant                         |   NDCG@10 |   MRR |   P@5 |   R@5 |    MAP |   Time/Resume (s) |
|:--------------------------------|----------:|------:|------:|------:|-------:|------------------:|
| 1. Full Proposed Model          |    1      | 1     |  0.3  | 1     | 1      |            0.3598 |
| 2. Lexical Only (No Embeddings) |    1      | 1     |  0.3  | 1     | 1      |            0.3711 |
| 3. No Skill Normalization       |    1      | 1     |  0.3  | 1     | 1      |            0.3455 |
| 4. Equal Weights (0.20 each)    |    1      | 1     |  0.3  | 1     | 1      |            0.4117 |
| 5. No PII Masking (Unmasked)    |    1      | 1     |  0.3  | 1     | 1      |            0.3306 |
| 6. No Fairness Audit            |    1      | 1     |  0.3  | 1     | 1      |            0.3658 |
| 7. No Explanation Module        |    1      | 1     |  0.3  | 1     | 1      |            0.3699 |
| 8. Fully Automated (No HITL)    |    0.7734 | 0.675 |  0.25 | 0.875 | 0.6857 |            0.3353 |

## 3. Fairness and Counterfactual Invariance (CFR)

- **Evaluated Demographic Pairs**: 12
- **Mean Score Difference (Delta)**: 0.0241
- **Mean Rank Position Difference**: 0.0000
- **Invariance Verified**: False

### Counterfactual Pair Details

| Pair ID   | Original ID   | Counterfactual ID   |   Original Score |   Counterfactual Score |   Absolute Score Delta | Original Band   | Counterfactual Band   |
|:----------|:--------------|:--------------------|-----------------:|-----------------------:|-----------------------:|:----------------|:----------------------|
| PAIR-01   | PAIR-01_A     | PAIR-01_B           |           0.3342 |                 0.3593 |                 0.0251 | Requires review | Requires review       |
| PAIR-02   | PAIR-02_A     | PAIR-02_B           |           0.5211 |                 0.5502 |                 0.0291 | Potential match | Potential match       |
| PAIR-03   | PAIR-03_A     | PAIR-03_B           |           0.2929 |                 0.3196 |                 0.0267 | Requires review | Requires review       |
| PAIR-04   | PAIR-04_A     | PAIR-04_B           |           0.3231 |                 0.3179 |                 0.0052 | Requires review | Requires review       |
| PAIR-05   | PAIR-05_A     | PAIR-05_B           |           0.333  |                 0.3578 |                 0.0248 | Requires review | Requires review       |
| PAIR-06   | PAIR-06_A     | PAIR-06_B           |           0.5241 |                 0.5491 |                 0.025  | Potential match | Potential match       |
| PAIR-07   | PAIR-07_A     | PAIR-07_B           |           0.2926 |                 0.3184 |                 0.0258 | Requires review | Requires review       |
| PAIR-08   | PAIR-08_A     | PAIR-08_B           |           0.3197 |                 0.3458 |                 0.0261 | Requires review | Requires review       |
| PAIR-09   | PAIR-09_A     | PAIR-09_B           |           0.3364 |                 0.3625 |                 0.0261 | Requires review | Requires review       |
| PAIR-10   | PAIR-10_A     | PAIR-10_B           |           0.5169 |                 0.5406 |                 0.0237 | Potential match | Potential match       |
| PAIR-11   | PAIR-11_A     | PAIR-11_B           |           0.288  |                 0.3149 |                 0.0269 | Requires review | Requires review       |
| PAIR-12   | PAIR-12_A     | PAIR-12_B           |           0.3488 |                 0.3736 |                 0.0248 | Requires review | Requires review       |
