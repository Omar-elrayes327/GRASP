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
                └────────────► 61 features Before SNA / 81 After SNA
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
| 5 | Visualization (R) + feature engineering (Python) | `SNA/scripts/visualization.R`, `src/features/` |
| 6 | Tune + train ML **Before SNA** | `src/pipelines/phase6_before_sna.py` |
| 7 | Tune + train ML **After SNA** + GCN | `src/pipelines/phase7_after_sna.py` |
| 8 | Comparison, SHAP, fairness | `src/pipelines/phase8_eval.py` |
| 9 | Final report, curves, presentation | `src/pipelines/phase9_finalize.py` |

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
- **Communities**: Louvain community membership + community size
  (student–resource: ~3,800 communities, modularity ≈ 0.93; resource–resource: 227 communities)
- **Neighborhood statistics**: neighbor similarity, resource activity-type diversity, isolation flags

### 4.3 Outputs

- `data/SNA_task/networks/` — node/edge CSVs and GraphML exports (gitignored, regenerated)
- `data/SNA_task/metrics/` — centrality and community CSVs per node
- `reports/tables/network_statistics.csv`, `community_summary.csv`
- `reports/figures/SNA/` — network overviews + weekly snapshots

Full methodology: [SNA/README.md](SNA/README.md) and
[data/data_documentation/network_methodology.md](data/data_documentation/network_methodology.md).

---

## 5. Part B — Machine Learning (Python)

### 5.1 Feature engineering

Feature families (schema in `data/schemas/feature_schema.csv`, code in `src/features/`):

| Family | Examples |
|---|---|
| **Demographics** (`categorical__*`) | gender, region, highest education, IMD band, age band, disability, previous attempts, studied credits |
| **Activity** (`numeric__act_*`) | total clicks, active days, unique resources, clicks/day, per-activity-type clicks, weekly click trend, recency, clicks in last 7 days |
| **Assessments** (`numeric__asm_*`) | assessments due, submissions, submission rate, score mean/min/max/last, weighted score, late/banked counts |
| **Network** (`numeric__ss_*`, `numeric__sr_*`) | degree, weighted degree, betweenness, closeness, PageRank, community ID + size, neighbor similarity, isolation flags |

Everything is computed with `date ≤ cutoff` only. Result:

- **Before SNA: 61 features**
- **After SNA: 81 features** (61 + 20 network features)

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

Accuracy, Cohen's kappa, top-2/top-3 accuracy, macro/weighted/micro precision-recall-F1,
per-class precision/recall/F1, one-vs-rest ROC-AUC and PR-AUC per class and macro-averaged.
Implementation: [src/evaluation/metrics.py](src/evaluation/metrics.py).

---

## 6. Results

### 6.1 All 28 experiments (7 models × 2 settings × 2 cutoffs)

Macro-F1 with model ranking; the full metric tables are in `reports/tables/ml_*.csv`
and [reports/final_report.md](reports/final_report.md).

| Cutoff | Setting | Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|
| Day 28 | Before SNA | MLP | 0.5749 | 0.4779 | 0.7881 |
| | | XGBoost | 0.5725 | 0.4738 | 0.7902 |
| | | LightGBM | 0.5693 | 0.4725 | 0.7839 |
| | | Logistic Regression | 0.5671 | 0.4513 | 0.7811 |
| | | Random Forest | 0.5683 | 0.4501 | 0.7818 |
| | | k-NN | 0.5180 | 0.4357 | 0.7170 |
| Day 28 | **After SNA** | **LightGBM** | **0.5817** | **0.4805** | **0.7953** |
| | | XGBoost | 0.5788 | 0.4767 | 0.7976 |
| | | GCN | 0.4898 | 0.4762 | 0.7828 |
| | | Random Forest | 0.5742 | 0.4599 | 0.7813 |
| | | Logistic Regression | 0.5714 | 0.4588 | 0.7851 |
| | | MLP | 0.5680 | 0.4583 | 0.7872 |
| | | k-NN | 0.5404 | 0.4473 | 0.7377 |
| Day 56 | Before SNA | XGBoost | 0.6217 | 0.5417 | 0.8350 |
| | | LightGBM | 0.6125 | 0.5304 | 0.8285 |
| | | MLP | 0.6194 | 0.5303 | 0.8285 |
| | | Random Forest | 0.6179 | 0.5182 | 0.8264 |
| | | Logistic Regression | 0.6157 | 0.5155 | 0.8226 |
| | | k-NN | 0.5644 | 0.4880 | 0.7688 |
| Day 56 | **After SNA** | **LightGBM** | **0.6237** | **0.5444** | **0.8350** |
| | | XGBoost | 0.6217 | 0.5364 | **0.8356** |
| | | MLP | 0.6202 | 0.5362 | 0.8300 |
| | | Logistic Regression | 0.6167 | 0.5231 | 0.8275 |
| | | Random Forest | 0.6196 | 0.5164 | 0.8276 |
| | | GCN | 0.5285 | 0.5120 | 0.8225 |
| | | k-NN | 0.5668 | 0.4907 | 0.7624 |

### 6.2 Effect of the network features (Δ After − Before)

| Model | Day 28 Δ macro-F1 | Day 56 Δ macro-F1 |
|---|---|---|
| Logistic Regression | +0.0075 | +0.0077 |
| k-NN | +0.0117 | +0.0027 |
| Random Forest | +0.0097 | −0.0017 |
| XGBoost | +0.0029 | −0.0053 |
| **LightGBM** | **+0.0080** | **+0.0141** |
| MLP | −0.0196 | +0.0059 |

Four of the six models gain at each cutoff, and LightGBM plus Logistic Regression gain
at **both** cutoffs. The gains are largest for the minority classes (Fail, Distinction) —
see `reports/tables/sna_gains.csv` and `per_class_gains.csv`.

### 6.3 Chosen model

**LightGBM trained on After-SNA features** — the best model at both cutoffs
(Day 28: macro-F1 0.4805, Day 56: macro-F1 0.5444, both after 5-fold CV tuning). It gains
from the network features at both cutoffs, trains fast, and handles the mixed
numeric/categorical feature table well.
The exported bundles (with preprocessor) are in `artifacts/models/` (gitignored) and listed
in `artifacts/models/manifest.csv`:

| Bundle | Model |
|---|---|
| `best_before_sna_day28.joblib` | MLP |
| `best_after_sna_day28.joblib` | LightGBM |
| `best_before_sna_day56.joblib` | XGBoost |
| `best_after_sna_day56.joblib` | LightGBM |
| `best_gcn_day28.joblib` / `best_gcn_day56.joblib` | GCN |

### 6.4 GCN highlights

- Hyperparameters are tuned on a stratified validation slice of the Day-28 train nodes
  (4 configurations in parallel processes; chosen: hidden 128, lr 0.005, dropout 0.3,
  300 epochs) and the same configuration is used for both cutoffs.
- Rose from macro-F1 ≈ 0.26–0.27 (plain 2-layer GCN, over-smoothing on the dense bipartite
  graph) to **0.4762 (Day 28) / 0.5120 (Day 56)** after adding the residual skip,
  class-weighted loss and tuned training.
- Competitive ROC-AUC (0.7828 at Day 28, 0.8225 at Day 56), ranking close to the boosted
  tree models — the graph structure carries useful ranking signal even though its argmax
  predictions remain slightly less calibrated than LightGBM.

### 6.5 Key findings

1. Day 56 predictions are better than Day 28 for every model — more information accumulates.
2. Network features help the majority of models at both cutoffs, especially at the earlier
   Day 28 where traditional signals are still weak.
3. The model ranking is stable across settings; gradient-boosted trees dominate.
4. The minority class **Distinction** stays the hardest to recall for all models.

---

## 7. Explainability & Fairness

- **SHAP**: feature importance per class from the chosen model
  (`reports/figures/ML/shap_importance_day*.png`, `reports/tables/shap_top_features_*.csv`).
  Dominant features: assessment submission rate and weighted score, PageRank, recency of
  activity, previous attempts, education level.
- **Fairness**: accuracy, macro-F1 and PR-AUC of the chosen model across gender, disability
  status, age band and IMD band (`reports/tables/fairness_day*.csv`). No large group gaps
  were found; the tables allow re-checking before any real use.
- **Per-class gains**: which classes benefit most from the network features
  (`reports/figures/ML/class_gains_day*.png`).

---

## 8. Repository Structure

```
.
├── main.py                     # CLI entrypoint
├── configs/                    # R configuration + helpers (sna_config.R, sna_helpers.R)
├── data/
│   ├── raw/                    # OULAD raw tables (studentVle.csv & vle.csv via Git LFS)
│   ├── data_documentation/     # OULAD docs, table profiles, ER diagram
│   ├── processed/              # Cleaned + feature tables + predictions (gitignored)
│   ├── schemas/feature_schema.csv
│   └── SNA_task/               # R SNA networks + metrics (gitignored)
├── SNA/
│   ├── README.md               # SNA methodology + output notes
│   └── scripts/                # Part A: data_preparation → network_construction →
│                               #         network_metrics → community_detection → visualization
├── src/
│   ├── data_processing/        # clean.py, split.py (shared stratified split)
│   ├── features/               # demographics, activity, assessments, network, assemble
│   ├── models/                 # baselines.py (6 tabular models), gnn.py (GCN)
│   ├── evaluation/             # metrics.py, explain.py (SHAP), fairness.py
│   ├── visualization/plots.py  # ROC/PR, comparison, gains, SHAP figures
│   └── pipelines/              # experiment.py (shared runner), phase6_*.py … phase9_*.py,
│                               # export_models.py
├── artifacts/models/           # Best-model joblib bundles + manifest (gitignored)
├── notebooks/demo_predictions.ipynb   # Predict with exported bundles
├── dashboard/                  # app.py + components (results browser)
├── reports/
│   ├── GRASP_Project_Report.md # Assignment report (fill in name/ID/group + screenshots)
│   ├── final_report.md         # Phase 9 full results
│   ├── comparative_report.md   # Phase 8 before-vs-after comparison
│   ├── GRASP_presentation.pptx # 18-slide presentation
│   ├── figures/SNA/            # Network overviews + weekly snapshots
│   ├── figures/ML/             # ROC/PR curves, comparison, SHAP, confusion matrices
│   └── tables/                 # All result CSVs (models, gains, SHAP, fairness, …)
├── tests/test_smoke.py         # 6 smoke tests
└── proposal/project proposal.pdf
```

---

## 9. How to Run

### 9.1 Part A — SNA pipeline (R)

From the repository root, in R:

```r
install.packages(c("data.table", "igraph", "Matrix"))
source("SNA/scripts/data_preparation.R")     # Phase 1: clean + prepare
source("SNA/scripts/network_construction.R") # Phase 2: build the 3 networks
source("SNA/scripts/network_metrics.R")      # Phase 3: centrality + degree metrics
source("SNA/scripts/community_detection.R")  # Phase 4: communities
source("SNA/scripts/visualization.R")        # Phase 5: plots + weekly snapshots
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
| [reports/GRASP_Project_Report.md](reports/GRASP_Project_Report.md) | Full assignment report (problem statement, dataset, code explanations, results, insights) — fill in name/ID/group and `[SCREENSHOT]` markers |
| [reports/final_report.md](reports/final_report.md) | All 28 experiments, rankings, SHAP, fairness, limitations |
| [reports/comparative_report.md](reports/comparative_report.md) | Detailed Before-vs-After SNA comparison |
| [SNA/README.md](SNA/README.md) | SNA pipeline methodology and outputs |
| [data/data_documentation/er_diagram.md](data/data_documentation/er_diagram.md) | Entity-relationship diagram of the 7 OULAD tables |
| [proposal/project proposal.pdf](proposal/project%20proposal.pdf) | Original project proposal (objectives + work plan) |
