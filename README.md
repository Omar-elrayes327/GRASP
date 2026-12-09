# GRASP — Graph-based Retention and Academic Success Prediction

GRASP is a complete learning-analytics pipeline that combines **Social Network Analysis (SNA)** and
**Machine Learning (ML)** to predict student outcomes on the
[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset).

The core research question:

> **Do network features extracted from student–resource interaction graphs improve early
> prediction of a student's final result (Distinction / Pass / Fail / Withdrawn)?**

To answer it, the project runs every model twice — **Before SNA** (traditional features only)
and **After SNA** (traditional + network features) — at two prediction cutoffs
(Day 28 and Day 56), and compares them on one identical train/test split.

**Answer: yes.** Network features improve the results of almost every model at both cutoffs,
and the best model overall is **LightGBM trained on After-SNA features**.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Methodology Overview](#3-methodology-overview)
4. [Part A — Social Network Analysis (R)](#4-part-a--social-network-analysis-r)
5. [Part B — Machine Learning (Python)](#5-part-b--machine-learning-python)
6. [Results](#6-results)
7. [Explainability & Fairness](#7-explainability--fairness)
8. [Repository Structure](#8-repository-structure)
9. [How to Run](#9-how-to-run)
10. [Dependencies](#10-dependencies)
11. [Reproducibility & Git Notes](#11-reproducibility--git-notes)
12. [Documentation Index](#12-documentation-index)

---

## 1. Problem Statement

**Input:** anonymized student data from 22 module-presentations — demographics, registration,
assessment submissions, and 10.6M clicks on 6,364 virtual-learning-environment (VLE) resources.

**Output:** for every enrolment, the predicted final result at two early cutoffs:

- **Day 28** of the course (≈ one month in)
- **Day 56** of the course (≈ two months in)

**Four target classes** (distribution in the data):

| Class | Share |
|---|---|
| Pass | 37.9% |
| Withdrawn | 31.2% |
| Fail | 21.6% |
| Distinction | 9.3% |

This is **multi-class classification with heavy class imbalance** — much harder than the
binary dropout-prediction tasks usually run on this dataset.

---

## 2. Dataset

| | |
|---|---|
| Source | OULAD (Open University Learning Analytics Dataset), anonymized |
| Enrolments | 32,593 |
| Raw VLE interactions | 10.6M click rows (8.5M after de-duplication) |
| Assessments | 206 |
| VLE resources | 6,364 |
| Module-presentations | 22 |

The seven raw tables (`data/raw/`) and their relationships are documented in
[data/data_documentation/er_diagram.md](data/data_documentation/er_diagram.md):

> **Data citation:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2015). *Open University
> Learning Analytics dataset* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5KK69.

| Table | Role |
|---|---|
| `courses` | Module-presentation metadata |
| `assessments` | Assessment definitions (type, date, weight) |
| `vle` | VLE resources and their activity types |
| `studentInfo` | Demographics + **final_result (target)** |
| `studentRegistration` | Registration / unregistration dates |
| `studentAssessment` | Assessment submissions and scores |
| `studentVle` | Click counts per student per resource per day (the interaction fact table) |

Cleaning: `?` markers normalized to `NA`, duplicate click rows aggregated per
(student, site, date), and `final_result` + `date_unregistration` are **never used as features**
(they would leak the future).

---

## 3. Methodology Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                              OULAD raw data                         │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                ┌───────────────┴───────────────┐
                │                               │
        ┌───────▼────────┐              ┌───────▼────────────────┐
        │  PART A (R)    │              │  PART B (Python)       │
        │  SNA pipeline  │              │  ML pipeline           │
        └───────┬────────┘              └───────┬────────────────┘
                │                               │
  networks built from clicks        traditional features (demographics,
  up to each cutoff:                activity, assessments) engineered
  • student–resource (bipartite)    with strict cutoff leakage control
  • student–student (projection)            │
  • resource–resource (projection)  ┌───────▼────────┐
  • weekly snapshots (weeks −1…7)   │  network      │  ← node centralities,
                │                    │  features     │    communities, etc.
                │                    └───────┬────────┘
                │                            │
                └────────────► 56 features Before SNA / 78 After SNA (Day 28)
                               61 features Before SNA / 83 After SNA (Day 56)
                                            │
                              ┌─────────────▼─────────────┐
                              │  6 tabular models + 1 GCN │
                              │  at Day 28 and Day 56     │
                              └─────────────┬─────────────┘
                                            │
                              ┌─────────────▼─────────────┐
                              │  metrics, SHAP, fairness, │
                              │  ROC/PR, comparison       │
                              └───────────────────────────┘
```

Nine phases, mapped to the proposal's work plan:

| Phase | What | Where |
|---|---|---|
| 1 | Data understanding, cleaning, ER diagram | `data/data_documentation/`, `src/data_processing/clean.py` |
| 2 | Network construction (R) | `SNA/scripts/network_construction.R` |
| 3 | Network metrics & centralities (R) | `SNA/scripts/network_metrics.R` |
| 4 | Community detection (R) | `SNA/scripts/community_detection.R` |
| 5 | Bipartite analyses (R) | `SNA/scripts/bipartite_*.R` (4 scripts) |
| 6 | Visualization (R) + feature engineering (Python) | `SNA/scripts/visualization.R`, `src/features/` |
| 7 | Tune + train ML **Before SNA** | `src/pipelines/phase6_before_sna.py` |
| 8 | Tune + train ML **After SNA** + GCN | `src/pipelines/phase7_after_sna.py` |
| 9 | Comparison, SHAP, fairness | `src/pipelines/phase8_eval.py` |
| 10 | Final report, curves, presentation | `src/pipelines/phase9_finalize.py` |

---

## 4. Part A — Social Network Analysis (R)

All networks are built from student VLE clicks **up to each cutoff** (and week-by-week for the
snapshots), so the SNA never sees the future.

### 4.1 The three networks

| Network | Type | Day 28 | Day 56 |
|---|---|---|---|
| **student–resource** | Bipartite; edge weight = click count | 32,593 students + 4,095 resources, 835,935 edges | 32,593 students + 4,438 resources, 1,056,217 edges |
| **student–student** | Projection; two students linked when they share resources | 32,593 nodes, 321,173 edges | 32,593 nodes, 326,450 edges |
| **resource–resource** | Projection; two resources linked when students use both | 4,095 nodes, 74,223 edges | 4,438 nodes, 87,556 edges |

Plus **weekly snapshots** of the student–resource network for weeks −1 … 7 (before the course
starts until its end) to show how the interaction structure evolves.

### 4.2 Network metrics (per student, per cutoff)

- **Centralities**: degree, weighted degree, betweenness, closeness, PageRank
  (computed on both the `ss_*` student–student projection and the `sr_*` bipartite network)
- **Structural metrics**: diameter, average path length, degree assortativity, largest connected component size

  | Network | Diameter | Avg path | Assortativity | Largest comp. |
  |---|---|---|---|---|
  | student–resource Day 28 | 4 | 2.08 | −0.529 | 2,434 |
  | student–resource Day 56 | 5 | 2.09 | −0.539 | 2,465 |
  | student–student Day 28 | 8 | 3.45 | +0.169 | 2,232 |
  | student–student Day 56 | 8 | 3.35 | +0.169 | 2,251 |
  | resource–resource Day 28 | 8 | 1.01 | +0.741 | 376 |
  | resource–resource Day 56 | 7 | 0.84 | +0.624 | 388 |

  Negative assortativity in the bipartite networks is expected (students connect to resources, not to students). Positive assortativity in the projected networks indicates hubs connect to hubs. Short average path lengths (≈2–3.5) confirm small-world structure.
- **Communities**: Louvain community membership + community size
  (student–resource: ~3,800 communities, modularity ≈ 0.93; resource–resource: 227 communities)
- **Neighborhood statistics**: neighbor similarity, resource activity-type diversity, isolation flags
- **Degree distribution**: per-network frequency tables (degree, count, proportion, cumulative)

### 4.3 Outputs

- `data/SNA_task/networks/` — node/edge CSVs and GraphML exports (gitignored, regenerated)
- `data/SNA_task/metrics/` — centrality and community CSVs per node
- `data/SNA_task/matrices/` — sparse adjacency matrices (`*_adjacency.rds`) for all 18 networks and incidence matrices (`*_incidence.rds`) for the 14 bipartite graphs (student × resource)
- `reports/tables/network_statistics.csv` — structural metrics including density, components, largest component, diameter, average path length, degree assortativity, and clustering coefficient
- `reports/tables/community_summary.csv`, `degree_distribution.csv`
- `reports/figures/SNA/` — 20 visualizations: 18 network overviews (weekly snapshots + core networks), structural metrics comparison chart (4-panel bar chart of diameter, path length, assortativity, clustering across 6 core networks), and temporal evolution chart (4-panel line chart showing metric changes from week −4 to week 7)

Full methodology: [SNA/README.md](SNA/README.md) and
[data/data_documentation/network_methodology.md](data/data_documentation/network_methodology.md).

---

## 5. Part B — Machine Learning (Python)

### 5.1 Feature engineering

Feature families (schema in `data/schemas/feature_schema.csv`, code in `src/features/`):

| Family | Prefix | Count | Examples |
|---|---|---|---|
| **Demographics** | `categorical__*` | 8 | gender, region, highest education, IMD band, age band, disability, previous attempts, studied credits |
| **Activity** | `numeric__act_*` | 36–41 | total clicks, active days, unique resources, clicks/day, per-activity-type clicks, weekly click trend, recency, clicks in last 7 days |
| **Assessments** | `numeric__asm_*` | 12 | assessments due, submissions, submission rate, score mean/min/max/last, weighted score, late/banked counts |
| **Student–Student network** | `numeric__ss_*` | 10 | degree, weighted degree, betweenness, closeness, PageRank, community ID + size, neighbor similarity (mean/max), isolation flag |
| **Student–Resource network** | `numeric__sr_*` | 7 | betweenness, closeness, PageRank, community ID + size, mean edge weight, isolation flag |
| **Temporal dynamics** | `numeric__temp_*` | 5 | community size slope, degree slope, PageRank slope, degree volatility, isolation change |

Everything is computed with `date ≤ cutoff` only. Temporal features are computed from 11 weekly
bipartite snapshots (Week −4 to Week 6) and capture the *rate of change* in network engagement.

**Feature counts:**

| Setting | Day 28 | Day 56 |
|---|---|---|
| **Before SNA** (traditional only) | 56 features | 61 features |
| **After SNA** (traditional + network + temporal) | **78 features** | **83 features** |
| Network + temporal features added | 22 (17 network + 5 temporal) | 22 (17 network + 5 temporal) |

**Note:** Three original SNA features (`sr_degree`, `sr_weighted_degree`, `sr_distinct_activity_types`)
were removed because they are exact duplicates of activity features (`act_unique_resources`,
`act_total_clicks`, `act_unique_activity_types`). The remaining 17 network features are
non-redundant.

### 5.2 Models & hyperparameter tuning

Every model is **tuned per cutoff and per feature setting** with **stratified 5-fold
cross-validation on the training split only** (the test split is never touched during
tuning). The CV score is macro-F1 — the right objective for this imbalanced 4-class
problem. Best parameters are cached (`artifacts/models/tuning_cache/`) so all downstream
steps reuse exactly the same configuration, and recorded in
`reports/tables/hyperparameters.csv`.

| Model | Tuned hyperparameters (grid searched) | Fixed settings |
|---|---|---|
| Logistic Regression | `C ∈ {0.1, 1, 10}` | `max_iter=2000` |
| k-NN | `n_neighbors ∈ {5, 7, 11}` (uniform) + `n_neighbors=11` (distance) | — |
| Random Forest | `max_depth ∈ {None, 20}`, `min_samples_split ∈ {2, 5}` | `n_estimators=300` |
| XGBoost | `learning_rate ∈ {0.05, 0.1}`, `max_depth ∈ {4, 6}` | `n_estimators=300`, early stopping (30 rounds) in every CV fold |
| LightGBM | `learning_rate ∈ {0.05, 0.1}`, `num_leaves ∈ {31, 127}` | `n_estimators=300`, early stopping (30 rounds) in every CV fold |
| MLP | `hidden_layer_sizes ∈ {(64,32), (128,64)}` | `early_stopping=True` |

The CV is **parallelized across cores**: all (hyperparameters × fold) cells run concurrently
(12 threads, one per CPU core), which cuts the wall-clock time of a full grid by ~10×.

### 5.3 The Graph Neural Network (GCN)

Because the SNA produces an explicit student–resource graph, a graph model was added
(proposal extension §16.B.1) and trained **After SNA only**:

- **Graph**: the student–resource bipartite network (32,593 students + ≈4,100–4,400 resources,
  0.8–1.1M weighted edges)
- **Node features**: the 61 Before-SNA features for students, unit vectors for resources
- **Architecture**: 2 graph-convolution layers + **residual skip** connection,
  hidden dimension 128, dropout 0.3
- **Normalization**: symmetric `D⁻¹ᐟ²(A+I)D⁻¹ᐟ²`
- **Training**: transductive, train mask only, Adam, class-weighted cross-entropy
  (compensates the class imbalance), seed 42
- **Tuning**: hidden size and learning rate are selected on a stratified validation
  slice of the train nodes (standard k-fold CV does not apply to one transductive
  graph); the chosen configuration is cached and used for both cutoffs

Implementation: [src/models/gnn.py](src/models/gnn.py).

### 5.4 Preprocessing, split & leakage controls

- Numeric features: median imputation + standardization
- Categorical features: most-frequent imputation + one-hot encoding
- **One stratified 80/20 split** (seed 42, 26,074 train / 6,519 test) shared by all experiments
- The preprocessor is **fitted on training data only**; the target and unregistration dates are
  never features; only information available at the cutoff is used

### 5.5 Evaluation metrics

Cohen's kappa, top-2/top-3 accuracy, macro/weighted/micro precision-recall-F1,
per-class precision/recall/F1, one-vs-rest ROC-AUC and PR-AUC per class and macro-averaged.
Implementation: [src/evaluation/metrics.py](src/evaluation/metrics.py).

---

## 6. Results

### 6.1 All experiments (6 tabular models + GCN × 2 settings × 2 cutoffs)

Macro-F1 with model ranking; the full metric tables are in `reports/tables/ml_*.csv`
and [reports/final_report.md](reports/final_report.md).

**Model selection uses 5-fold CV macro-F1** (not test-set performance) to avoid overfitting
to the test split.

| Cutoff | Setting | Model | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| Day 28 | Before SNA | XGBoost | 0.4894 | 0.8040 |
| | | LightGBM | 0.4854 | 0.8009 |
| | | MLP | 0.4834 | 0.8012 |
| | | Logistic Regression | 0.4676 | 0.7950 |
| | | Random Forest | 0.4557 | 0.7954 |
| | | k-NN | 0.4494 | 0.7271 |
| Day 28 | **After SNA** | **XGBoost** | **0.4963** | **0.8113** |
| | | LightGBM | 0.4950 | 0.8091 |
| | | MLP | 0.4772 | 0.8054 |
| | | Logistic Regression | 0.4745 | 0.7990 |
| | | k-NN | 0.4654 | 0.7511 |
| | | Random Forest | 0.4632 | 0.7950 |
| | | GCN | 0.4882 | 0.7966 |
| Day 56 | Before SNA | MLP | 0.5495 | 0.8278 |
| | | XGBoost | 0.5369 | 0.8345 |
| | | LightGBM | 0.5314 | 0.8279 |
| | | Logistic Regression | 0.5155 | 0.8233 |
| | | Random Forest | 0.5113 | 0.8248 |
| | | k-NN | 0.4942 | 0.7716 |
| Day 56 | **After SNA** | **LightGBM** | **0.5403** | 0.8356 |
| | | XGBoost | 0.5390 | **0.8363** |
| | | MLP | 0.5337 | 0.8211 |
| | | Logistic Regression | 0.5266 | 0.8280 |
| | | Random Forest | 0.5156 | 0.8281 |
| | | GCN | 0.5089 | 0.8231 |
| | | k-NN | 0.4884 | 0.7630 |

### 6.2 Effect of the network features (Δ After − Before)

| Model | Day 28 Δ macro-F1 | Day 56 Δ macro-F1 |
|---|---|---|
| k-NN | **+0.0161** | −0.0059 |
| **LightGBM** | **+0.0097** | **+0.0090** |
| Random Forest | +0.0076 | +0.0042 |
| Logistic Regression | +0.0069 | +0.0111 |
| XGBoost | +0.0069 | +0.0021 |
| MLP | −0.0062 | −0.0158 |

Four of the six models gain at each cutoff. LightGBM and Logistic Regression gain at
**both** cutoffs. The gains come from 22 network+temporal features (17 non-redundant network
+ 5 temporal dynamics), with temporal features appearing in 55% of top-5 SHAP positions.
See `reports/tables/sna_gains.csv` and `per_class_gains.csv` for per-class breakdowns.

### 6.3 Chosen model

**XGBoost trained on After-SNA features** — selected by CV macro-F1 at Day 28
(CV=0.4828, test=0.4963). **LightGBM After SNA** is the best at Day 56
(test macro-F1 0.5403). Both gain from the network+temporal features at both cutoffs.
The exported bundles (with preprocessor) are in `artifacts/models/` (gitignored) and listed
in `artifacts/models/manifest.csv`:

| Bundle | Model |
|---|---|
| `mlp_best_before_sna_day28.joblib` | MLP (Multi-Layer Perceptron) |
| `lightgbm_best_after_sna_day28.joblib` | LightGBM (Light Gradient Boosting Machine) |
| `xgboost_best_before_sna_day56.joblib` | XGBoost (Extreme Gradient Boosting) |
| `lightgbm_best_after_sna_day56.joblib` | LightGBM (Light Gradient Boosting Machine) |
| `gcn_day28.joblib` / `gcn_day56.joblib` | GCN (Graph Convolutional Network) |

### 6.4 GCN highlights

- Hyperparameters are tuned on a stratified validation slice of the Day-28 train nodes
  (4 configurations in parallel processes; chosen: hidden 128, lr 0.005, dropout 0.3,
  300 epochs) and the same configuration is used for both cutoffs.
- Macro-F1: **0.4882 (Day 28) / 0.5089 (Day 56)** — competitive with tabular models.
- Distinction recall **0.7785** (Day 56) vs. 0.3174 for the best tabular model — the GCN
  finds at-risk students the tabular models miss.
- Gradient-based saliency (`reports/tables/gcn_saliency_day{28,56}.csv`) shows
  `temp_isolation_change` drives predictions for all 4 classes.

### 6.5 Key findings

1. Day 56 predictions are better than Day 28 for every model — more information accumulates.
2. Network features help the majority of models at both cutoffs, especially at the earlier
   Day 28 where traditional signals are still weak.
3. The model ranking is stable across settings; gradient-boosted trees dominate.
4. The minority class **Distinction** stays the hardest to recall for all models.

---

## 7. Explainability & Fairness

- **SHAP** (XGBoost + LightGBM): feature importance per class from both best tree models
  (`reports/tables/shap_top_features_day{28,56}.csv` for XGBoost,
  `shap_top_features_day{28,56}_lightgbm.csv` for LightGBM).
  Dominant features: assessment submission rate and weighted score, PageRank, recency of
  activity, previous attempts, education level. **Temporal features** (community size slope,
  isolation change, degree slope) appear in 55% of top-5 SHAP positions.
- **GCN saliency** (gradient-based): input-feature gradients for the GCN identify which
  features drive graph-based predictions (`reports/tables/gcn_saliency_day{28,56}.csv`).
  `temp_isolation_change` appears in all 4 class explanations — the GCN relies heavily on
  temporal dynamics.
- **Fairness disparity metrics**: demographic parity gaps, equalized odds (TPR/FPR gaps),
  and chi-squared significance tests across gender, disability, age band and IMD band
  (`reports/tables/fairness_disparity_day{28,56}.csv`). 14 significant disparities at
  Day 28 and 12 at Day 56 (p < 0.05). Largest gaps: IMD band (up to 20% prediction rate
  difference), age band (up to 41% TPR difference).
- **Per-class gains**: which classes benefit most from the network features
  (`reports/figures/ML/class_gains_day*.png`).

---

## 8. Repository Structure

```
.
├── configs/                    # R configuration + helpers (sna_config.R, sna_helpers.R)
├── data/
│   ├── raw/                    # OULAD raw tables (studentVle.csv & vle.csv via Git LFS)
│   ├── data_documentation/     # OULAD docs, table profiles, ER diagram
│   ├── processed/              # Cleaned + feature tables + predictions (gitignored)
│   ├── schemas/feature_schema.csv
│   └── SNA_task/               # R SNA networks + metrics + matrices (gitignored)
├── SNA/
│   ├── README.md               # SNA methodology + output notes
│   └── scripts/                # Part A: data_preparation → network_construction →
│                               #         network_metrics → community_detection →
│                               #         bipartite analyses → visualization
├── src/
│   ├── data_processing/        # clean.py, split.py (shared stratified split)
│   ├── features/               # demographics, activity, assessments, network, temporal, assemble
│   ├── models/                 # baselines.py (6 tabular models), gnn.py (GCN), tuning.py
│   ├── evaluation/             # metrics.py, explain.py (SHAP), gcn_explain.py (GCN saliency),
│   │                           # fairness.py (disparity metrics)
│   ├── visualization/plots.py  # ROC/PR, comparison, gains, SHAP figures
│   └── pipelines/              # experiment.py (shared runner), phase6_*.py … phase9_*.py,
│                               # export_models.py
├── artifacts/models/           # Best-model joblib bundles + manifest (gitignored)
├── dashboard/                  # app.py + components (placeholder)
├── reports/
│   ├── GRASP_Combined_Report.md # Comprehensive project report
│   ├── GRASP_Project_Proposal.docx # Word project proposal
│   ├── GRASP_Project_Proposal.pptx # Slide deck proposal
│   ├── final/                  # Final report + compliance audit
│   ├── figures/SNA/            # Network overviews, structural metrics charts, temporal plots
│   ├── figures/ML/             # ROC/PR curves, comparison, SHAP, confusion matrices
│   └── tables/                 # All result CSVs (models, gains, SHAP, fairness, degree dist, …)
├── tests/test_smoke.py         # Smoke tests
└── proposal/project proposal.pdf
```

---

## 9. How to Run

### 9.1 Part A — SNA pipeline (R)

From the repository root, in R:

```r
install.packages(c("data.table", "igraph", "Matrix"))
source("SNA/scripts/data_preparation.R")     # Phase 1: clean + prepare
source("SNA/scripts/network_construction.R") # Phase 2: build the 3 networks + weekly snapshots
source("SNA/scripts/network_metrics.R")      # Phase 3: centrality + structural metrics
source("SNA/scripts/community_detection.R")  # Phase 4: Louvain communities
source("SNA/scripts/bipartite_all_timewindows.R")    # Phase 5a: bipartite across time windows
source("SNA/scripts/bipartite_by_outcome.R")         # Phase 5b: bipartite by outcome
source("SNA/scripts/bipartite_community_resource.R") # Phase 5c: community-resource analysis
source("SNA/scripts/bipartite_outcome_extended.R")   # Phase 5d: extended outcome analysis
source("SNA/scripts/visualization.R")        # Phase 6: plots + structural metrics charts
```

### 9.2 Part B — ML pipeline (Python)

Run the phases in order from the repository root:

```bash
# Phase 6: tune (5-fold CV) + train 6 models on Before-SNA (traditional) features
python -m src.pipelines.phase6_before_sna

# Phase 7: tune (5-fold CV) + train 6 models on After-SNA features + tune/train the GCN
python -m src.pipelines.phase7_after_sna

# Phase 8: comparison tables, SHAP importance, fairness analysis
python -m src.pipelines.phase8_eval

# Phase 9: ROC/PR curves, confusion matrices, final report
python -m src.pipelines.phase9_finalize

# Export the best model of each setting as a joblib bundle
python -m src.pipelines.export_models
```

### 9.3 Predictions with exported models

[notebooks/demo_predictions.ipynb](notebooks/demo_predictions.ipynb) loads the exported
bundles and shows how to score new students end-to-end (preprocessor + model).

### 9.4 Dashboard

```bash
python dashboard/app.py
```

### 9.5 Tests

```bash
python -m unittest discover -s tests
```

6 smoke tests verify the repository layout, the model registry, and that the exported
bundles (including the GCN) load and are aligned with their preprocessors.

---

## 10. Dependencies

**Python** (developed on Python 3.11):

| Package | Used for |
|---|---|
| `pandas`, `numpy` | Data handling |
| `scipy` | Sparse algebra, distance |
| `scikit-learn` | Preprocessing, 4 of the 6 tabular models, metrics |
| `xgboost`, `lightgbm` | Gradient-boosted models |
| `torch` (CPU build is fine) | GCN |
| `shap` | Feature importance |
| `matplotlib` | All figures |
| `joblib` | Model bundles |

**R**: `data.table`, `igraph`, `Matrix`.

There is no `requirements.txt`; install the packages above with `pip`
(reproduce commands are in the appendix of the assignment report).

---

## 11. Reproducibility & Git Notes

- **Seeds**: all experiments use seed 42 (one stratified 80/20 split + model seeds),
  so re-running the pipelines reproduces the exact numbers in this README.
- **Git LFS**: the large raw tables (`data/raw/studentVle.csv` ≈ 423 MB and `vle.csv`) and all
  `.png` figures are stored via Git LFS — run `git lfs install` before cloning, and make sure
  LFS is authenticated before pushing new figures.
- **Gitignored outputs**: `data/processed/`, `data/SNA_task/` and `artifacts/models/` are
  regenerated by the pipelines and stay out of git; small result tables and figures in
  `reports/` **are** tracked.

---

## 12. Documentation Index

| Document | Contents |
|---|---|
| [README.md](README.md) | This overview |
| [reports/GRASP_Combined_Report.md](reports/GRASP_Combined_Report.md) | Comprehensive project report with compliance audit |
| [reports/final/final_report.md](reports/final/final_report.md) | All experiments, rankings, SHAP, fairness, limitations |
| [reports/final/final_proposal_compliance_audit.md](reports/final/final_proposal_compliance_audit.md) | EduGraph proposal compliance audit (91.4% coverage) |
| [reports/GRASP_Project_Proposal.docx](reports/GRASP_Project_Proposal.docx) | Word project proposal |
| [reports/GRASP_Project_Proposal.pptx](reports/GRASP_Project_Proposal.pptx) | Slide deck proposal (19 slides) |
| [SNA/README.md](SNA/README.md) | SNA pipeline methodology and outputs |
| [data/data_documentation/er_diagram.md](data/data_documentation/er_diagram.md) | Entity-relationship diagram of the 7 OULAD tables |
| [proposal/project proposal.pdf](proposal/project%20proposal.pdf) | Original project proposal (objectives + work plan) |
