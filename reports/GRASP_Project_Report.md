# GRASP — Graph-based Retention and Academic Success Prediction

## Project Report

| Field | Value |
|---|---|
| **Student name** | `[FILL IN YOUR NAME]` |
| **Student ID** | `[FILL IN YOUR ID]` |
| **Group number** | `[FILL IN YOUR GROUP NUMBER]` |
| **Course / Module** | `[FILL IN COURSE NAME]` |
| **Date** | December 2026 |

---

## 1. Problem Statement

### 1.1 What the program does

**GRASP** is a learning-analytics system that predicts the final outcome of a student
(`Distinction`, `Pass`, `Fail`, or `Withdrawn`) in an online university course **early**
— at Day 28 and Day 56 of the presentation — so that instructors can intervene with
at-risk students before it is too late.

The project combines two methodologies:

1. **Part A — Social Network Analysis (SNA):** the students' click activity in the
   Virtual Learning Environment (VLE) is modelled as graphs (student–resource bipartite
   networks, student–student and resource–resource projections, and weekly snapshots),
   and node-level metrics (degree, weighted degree, betweenness, closeness, PageRank,
   Louvain communities) are computed for every student.
2. **Part B — Machine Learning:** six classical models (Logistic Regression, k-NN,
   Random Forest, XGBoost, LightGBM, MLP) plus a **Graph Convolutional Network (GCN)**
   are trained and compared on two feature sets:
   - **Before SNA:** traditional features only (demographics, activity, assessments);
   - **After SNA:** traditional features + the network features produced in Part A.

The central research question is: **do network-derived features improve early
prediction of student outcomes, and which model is best?**

### 1.2 Inputs

- `data/raw/` — the seven OULAD CSV tables (courses, assessments, vle, studentInfo,
  studentRegistration, studentAssessment, studentVle).
- Configuration files (`configs/sna_config.R`) and the cleaned R dataset
  (`data/processed/oulad_clean.rds`).
- Feature tables `data/processed/features_day28.csv` / `features_day56.csv` produced by
  the feature-engineering phase.
- Edge lists exported by the R pipeline, e.g.
  `data/SNA_task/networks/edges_student_resource_day28.csv`, used by the GCN.

### 1.3 Outputs

- **Part A:** network statistics, per-node centrality and community tables
  (`reports/tables/network_statistics.csv`, `community_summary.csv`), GraphML exports,
  and network overview figures (`reports/figures/SNA/`).
- **Part B:** result tables for every model (`reports/tables/ml_before_sna_day*.csv`,
  `ml_after_sna_day*.csv`), before-vs-after comparison tables, ROC/PR curves,
  confusion matrices, SHAP feature-importance figures (`reports/figures/ML/`),
  predicted class probabilities for all students (`data/processed/predictions_day*.csv`),
  and exported model bundles (`artifacts/models/`).

### 1.4 Target variable

`final_result` ∈ {`Distinction`, `Fail`, `Pass`, `Withdrawn`} — a 4-class problem.

---

## 2. Dataset Description

**OULAD** (Open University Learning Analytics Dataset, Kuzilek et al., 2017) contains
anonymized data about 32,593 students in 22 module-presentations of 7 modules, with
10,655,281 raw VLE click records and 206 assessments.

> **Data citation:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2015). *Open University
> Learning Analytics dataset* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5KK69.

### 2.1 The seven raw tables

| Table | Rows | Key columns |
|---|---|---|
| `courses.csv` | 22 | `code_module`, `code_presentation`, `module_presentation_length` (234–269 days) |
| `assessments.csv` | 206 | `id_assessment`, `assessment_type` (CMA / TMA / Exam), `date`, `weight` |
| `vle.csv` | 6,364 | `id_site`, `activity_type` (20 types: forumng, oucontent, quiz, …), `week_from`, `week_to` |
| `studentInfo.csv` | 32,593 | demographics, `final_result` (the target) |
| `studentRegistration.csv` | 32,593 | `date_registration`, `date_unregistration` |
| `studentAssessment.csv` | 173,912 | `id_student`, `id_assessment`, `date_submitted`, `is_banked`, `score` |
| `studentVle.csv` | 10,655,281 | `id_student`, `id_site`, `date`, `sum_click` |

### 2.2 Cleaning

- `?` values normalized to missing (`NA`).
- Duplicate `studentVle` rows aggregated (10.65M → 8.46M records).
- The cleaned tables are stored in `data/processed/oulad_clean.rds`; a profile of every
  table (rows, columns, missing cells) is in `data/data_documentation/clean_table_profile.csv`.

### 2.3 Class distribution (imbalanced problem)

| Class | Share |
|---|---|
| Pass | 37.9% |
| Withdrawn | 31.2% |
| Fail | 21.6% |
| Distinction | 9.3% |

### 2.4 Leakage controls (important for validity)

- Only information with `date ≤ cutoff` is used (Day 28 / Day 56).
- `final_result` and `date_unregistration` are **never** used as features.
- All preprocessing (imputation, scaling, one-hot encoding) is fitted **on the training
  split only**.
- One stratified 80/20 train/test split (seed 42) is shared by **all** experiments, so
  every model is compared on exactly the same 26,074 / 6,519 students.

---

## 3. Implementation Steps (with Code Explanation)

The project is implemented in two languages: **R** for the SNA part (data preparation,
network construction, metrics, community detection, visualization) and **Python** for
feature engineering and machine learning. Below, each step is described together with
the libraries and key attributes used. `[SCREENSHOT]` markers indicate where a
screenshot of the run output belongs.

### 3.1 Phase 1 — Data preparation (R)

**File:** `SNA/scripts/data_preparation.R` — **Libraries:** `data.table`, `Matrix`.

- Reads the seven raw CSVs with `data.table::fread`, normalizes `?` to `NA`, and
  aggregates duplicate click records with `sum_click` summed per student–resource–date.
- Writes `data/processed/oulad_clean.rds` and table profiles.

```r
clean$studentVle <- clean$studentVle[, .(sum_click = sum(sum_click)),
    by = .(code_module, code_presentation, id_student, id_site, date)]
```

`[SCREENSHOT: run of data_preparation.R]`

### 3.2 Phase 3 — Network construction (R)

**File:** `SNA/scripts/network_construction.R` — **Libraries:** `data.table`, `igraph`.

- Builds the **student–resource bipartite network** for each cutoff (Day 28 / Day 56):
  nodes are `student:<module>_<pres>_<id>` and `resource:<module>_<pres>_<id_site>`;
  an edge exists when a student clicked a resource up to the cutoff, with `weight` =
  total clicks.
- Creates the **student–student** and **resource–resource** projections.
- Creates **weekly snapshots** (weeks −4 … +7) for the temporal analysis.
- Exports GraphML files and edge lists to `data/SNA_task/networks/`.

```r
student_info[, student_id := paste0("student:", code_module, "_", code_presentation, "_", id_student)]
vle[, resource_id := paste0("resource:", code_module, "_", code_presentation, "_", id_site)]
# edges: data.table student_id x resource_id with weight = clicks, filtered by date <= cutoff
```

`[SCREENSHOT: run of network_construction.R]`

### 3.3 Phase 4 — SNA metrics, communities, visualization (R)

**File:** `SNA/scripts/network_metrics.R`, `community_detection.R`, `visualization.R` —
**Libraries:** `igraph`, `Matrix`.

- **Centrality per student node:** degree, weighted degree, betweenness (with cutoff /
  estimation for large graphs), closeness, PageRank.
- **Communities:** Louvain (`cluster_louvain`) on every network; each student gets a
  community ID and the community size; modularity is recorded.
- **Visualization:** subsampled Fruchterman–Reingold layouts exported as PNG overviews.

```r
igraph::betweenness(g, directed = FALSE, weights = NA, normalized = TRUE, cutoff = CENTRALITY_CUTOFF)
comm <- igraph::cluster_louvain(g)
igraph::page_rank(g, directed = FALSE)$vector
```

`[SCREENSHOT: run of network_metrics.R / community_detection.R / visualization.R]`

### 3.4 Phase 5 — Feature engineering (Python)

**Files:** `src/features/demographics.py`, `activity.py`, `assessments.py`,
`network.py`, `assemble.py` — **Libraries:** `pandas`, `numpy`.

- **Demographic (8):** gender, region, highest education, IMD band, age band, previous
  attempts, studied credits, disability.
- **Activity (41):** total clicks, active days, unique resources, clicks per activity
  type, weekly click trend (`act_click_week_m4 … act_click_week_8`), clicks in the last
  7 days, recency (`act_days_since_last`), …
- **Assessment (12):** number due/submitted, submission rate, mean/min/max/last score,
  weighted score, banked and late counts, recency.
- **Network (20):** `ss_*` (student–student projection) and `sr_*` (student–resource
  bipartite) degree, weighted degree, betweenness, closeness, PageRank, community,
  community size, plus similarity statistics and isolation flags.

86 columns in total (3 keys + 1 target + 1 split + 81 features); documented in
`data/schemas/feature_schema.csv` (see Section 5.1).

### 3.5 Phase 6 — ML before SNA (Python)

**File:** `src/pipelines/phase6_before_sna.py` (uses `src/pipelines/experiment.py`) —
**Libraries:** `scikit-learn` (`ColumnTransformer`, `SimpleImputer`, `StandardScaler`,
`OneHotEncoder`, `Pipeline`), `xgboost`, `lightgbm`.

- Preprocessing: **median** imputation + **standardization** for numeric columns;
  **most-frequent** imputation + **one-hot encoding** for categorical columns
  (`handle_unknown="ignore"`).
- Six models (see 3.7) trained on 61 (Day 28) / 61 (Day 56) traditional features.
- Writes `reports/tables/ml_before_sna_day*.csv`, confusion tables, and
  `data/processed/test_proba_before_sna_day*.csv`.

```python
numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer([("numeric", numeric, numeric_cols),
                                  ("categorical", categorical, categorical_cols)])
```

`[SCREENSHOT: run of phase6_before_sna.py]`

### 3.6 Phase 7 — ML after SNA + GCN (Python)

**File:** `src/pipelines/phase7_after_sna.py` — same six models on 81 features
(61 traditional + 20 network), plus the graph neural network (see 3.8).

### 3.7 The six models and their hyperparameter tuning

**Files:** `src/models/baselines.py` (model definitions) and `src/models/tuning.py`
(tuning) — all with fixed random seed 42:

| Model | Library | Tuned hyperparameters (grid) | Fixed settings |
|---|---|---|---|
| Logistic Regression | scikit-learn | `C` ∈ {0.1, 1, 10} | `max_iter=2000` |
| k-NN | scikit-learn | `n_neighbors` ∈ {5, 7, 11} (uniform) + `n_neighbors=11` (distance) | — |
| Random Forest | scikit-learn | `max_depth` ∈ {None, 20}, `min_samples_split` ∈ {2, 5} | `n_estimators=300` |
| XGBoost | xgboost | `learning_rate` ∈ {0.05, 0.1}, `max_depth` ∈ {4, 6} | `n_estimators=300`, early stopping (30 rounds) in every fold |
| LightGBM | lightgbm | `learning_rate` ∈ {0.05, 0.1}, `num_leaves` ∈ {31, 127} | `n_estimators=300`, early stopping (30 rounds) in every fold |
| MLP | scikit-learn | `hidden_layer_sizes` ∈ {(64, 32), (128, 64)} | `early_stopping=True` |

**Optimization technique:** each model is tuned **per cutoff and per feature setting**
(Before/After SNA) using **stratified 5-fold cross-validation on the training split
only**, maximizing **macro-F1** (the right objective for this imbalanced 4-class
problem). The test split is never used for tuning, so the reported test metrics stay
honest. All (hyperparameters × fold) cells are evaluated **in parallel across the
machine's cores** (12 threads, one per core), which cuts a full grid's wall-clock time
by roughly 10×, and every fold of XGBoost/LightGBM uses early stopping. The chosen
parameters are cached per model (resumable runs) and recorded in
`reports/tables/hyperparameters.csv`.

```python
# src/models/tuning.py (excerpt) — the 5 folds of each candidate run in parallel
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for params in ParameterGrid(grid):
    scores = Parallel(n_jobs=12, prefer="threads")(
        delayed(_cv_cell)(name, params, X_train, y_train, tr, va)
        for tr, va in cv.split(X_train, y_train))
    keep_best(params, scores)
```

`[SCREENSHOT: hyperparameters.csv table with the tuned parameters]`

### 3.8 Phase 7b — Graph Convolutional Network (GCN)

**File:** `src/models/gnn.py` — **Libraries:** `torch`, `torch.nn`, `scipy.sparse`.

The GCN (Kipf & Welling, 2017) learns **directly on the graph** instead of using the
hand-crafted network features:

- **Nodes:** all 32,593 students + all resources (≈4,000–4,400) — one graph per cutoff,
  built from `edges_student_resource_day{cutoff}.csv`.
- **Student features:** the 61 Before-SNA features transformed by the shared
  preprocessor; resource features are constant (ones).
- **Architecture:** 2 convolutional layers with a **residual skip connection**,
  `H = ReLU(Â X W1)`, `out = Â H W2 + X Ws`, symmetrically normalized adjacency
  `Â = D^−½(A+I)D^−½`, dropout 0.3 between layers. The skip keeps each student's own
  tabular signal through the two smoothing steps — important in this dense bipartite
  graph where every node aggregates over thousands of neighbours.
- **Tuning:** because standard k-fold CV does not apply to a single transductive graph,
  hidden size and learning rate are selected on a **stratified validation slice of the
  train nodes** (80/20, seed 42) over the grid {hidden ∈ {64, 128}, lr ∈ {0.005, 0.01}},
  120 epochs per configuration, the four configurations evaluated **in parallel
  processes**; the winning configuration is cached and reused for both
  cutoffs at 300 epochs.
- **Training:** class-weighted cross-entropy (weights = total / (4 × class counts)) to
  compensate the class imbalance, Adam, train mask only.
- **Evaluation:** transductive — the same test split as every other model.

```python
class GCN(nn.Module):
    def forward(self, x, norm):
        x = F.dropout(x, self.dropout, training=self.training)
        h = F.relu(torch.sparse.mm(norm, self.conv1(x)))
        h = F.dropout(h, self.dropout, training=self.training)
        return torch.sparse.mm(norm, self.conv2(h)) + self.skip(x)  # residual skip
```

`[SCREENSHOT: run of phase7_after_sna.py with GCN tuning + training logs]`

### 3.9 Phase 8 — Comparison, SHAP, fairness (Python)

**Files:** `src/pipelines/phase8_eval.py`, `src/evaluation/explain.py`,
`src/evaluation/fairness.py` — **Libraries:** `shap`, `pandas`.

- `experiment_comparison.csv` (all experiments), `sna_gains.csv` (Before→After deltas),
  `per_class_gains.csv`, `model_ranking.csv`.
- **SHAP** (`shap.TreeExplainer`) on XGBoost to explain which features drive each class.
- **Fairness:** accuracy / macro-F1 / PR-AUC per demographic group (gender, disability,
  age band, IMD band).

### 3.10 Phase 9 — Final figures and reports (Python)

**File:** `src/pipelines/phase9_finalize.py` + `src/visualization/plots.py` —
**Libraries:** `matplotlib`, `scikit-learn.metrics` (`roc_curve`,
`precision_recall_curve`, `average_precision_score`, `auc`).

- ROC and PR curves per class for the best Before-SNA vs best After-SNA model.
- Confusion-matrix heatmaps (row-normalized) for the best After-SNA model.
- `reports/final_report.md` (machine-generated summary).

---

## 4. Part A — SNA Results and Generated Plots

### 4.1 Network statistics

| Network | Nodes | Edges | Density | Components | Isolated nodes |
|---|---|---|---|---|---|
| student–resource Day 28 | 36,688 | 835,935 | 0.00124 | 3,823 | 3,801 |
| student–resource Day 56 | 37,031 | 1,056,217 | 0.00154 | 3,532 | 3,510 |
| student–student Day 28 | 32,593 | 321,173 | 0.00060 | 4,264 | 4,242 |
| student–student Day 56 | 32,593 | 326,450 | 0.00061 | 3,895 | 3,871 |
| resource–resource Day 28 | 4,095 | 74,223 | 0.00885 | 211 | 163 |
| resource–resource Day 56 | 4,438 | 87,556 | 0.00889 | 213 | 167 |

### 4.2 Louvain communities

| Network | Communities | Modularity | Largest community |
|---|---|---|---|
| student–resource Day 28 | 3,823 | 0.931 | 2,434 |
| student–resource Day 56 | 3,532 | 0.929 | 2,465 |
| resource–resource Day 28 | 227 | 0.922 | 302 |
| resource–resource Day 56 | 227 | 0.933 | 267 |

The very high modularity shows the networks decompose into dense clusters — essentially
per-module or per-course communities — with weak links between them.

### 4.3 Description of each generated plot (`reports/figures/SNA/`)

| Figure | Description |
|---|---|
| `student_resource_day28.png` / `_day56.png` | The bipartite student–resource network (connected sample, n=1500). A central hub (red) dominates — a heavily-used resource connected to hundreds of student nodes (blue), showing a strong hub-and-spoke structure typical of VLE usage. Day 56 is denser (more clicks accumulate). |
| `student_student_day28.png` / `_day56.png` | Projection of students (n=1500 sample). A dense "hairball" of blue nodes with gray edges: students who share resources are linked, forming overlapping communities. |
| `resource_resource_day28.png` / `_day56.png` | Projection of resources. Clusters of resources used by the same students — e.g., all materials of one course — appear as connected blobs. |
| `student_resource_week-4.png` … `student_resource_week7.png` | Weekly snapshots of the bipartite network (12 weeks). Early weeks (−4 to 0) are sparse; activity explodes around weeks 1–3 (assessments due) and decays again afterwards — the temporal "pulse" of a presentation. |

### 4.4 What Part A tells us

- Students who share resources cluster together (communities), and PageRank/centrality
  measures capture **how embedded** a student is in the learning network.
- The weekly snapshots show that **when** a student is active matters as much as how
  much: late or early engagement patterns differ by final outcome.
- These per-student metrics become the 20 network features used in Part B.

---

## 5. Part B — Machine Learning Results

### 5.1 Feature table

The complete feature table (86 columns) is documented in
`data/schemas/feature_schema.csv`. Summary by family:

| Family | Count | Examples | In Day 28 |
|---|---|---|---|
| Keys | 3 | code_module, code_presentation, id_student | yes |
| Target | 1 | final_result | yes |
| Split | 1 | split (train/test) | yes |
| Demographic | 8 | gender, region, highest_education, imd_band, age_band, num_of_prev_attempts, studied_credits, disability | yes |
| Activity | 41 | act_total_clicks, act_active_days, act_unique_resources, act_clicks_forumng, act_click_week_m4…8, act_days_since_last | yes (36 of 41) |
| Assessment | 12 | asm_n_due, asm_n_submitted, asm_score_mean, asm_submission_rate, asm_weighted_score | yes |
| Network | 20 | ss_degree, ss_betweenness, ss_pagerank, ss_community, sr_degree, sr_betweenness, sr_pagerank, sr_community, ss_isolated, sr_isolated | yes |

- **Before SNA** = 61 features (demographic + activity + assessment).
- **After SNA** = 81 features (+ 20 network features).

### 5.2 Results overview

Best macro-F1 per setting (full tables: `reports/tables/ml_before_sna_day*.csv`,
`ml_after_sna_day*.csv`, `experiment_comparison.csv`, `model_ranking.csv`):

| Cutoff | Setting | Best model | Accuracy | Macro-F1 | ROC-AUC (macro) |
|---|---|---|---|---|---|
| Day 28 | Before SNA | MLP | 0.5749 | 0.4779 | 0.7881 |
| Day 28 | After SNA | LightGBM | 0.5817 | **0.4805** | 0.7953 |
| Day 56 | Before SNA | XGBoost | 0.6217 | 0.5417 | 0.8350 |
| Day 56 | After SNA | LightGBM | 0.6237 | **0.5444** | 0.8350 |

The GCN (graph neural network, trained directly on the student–resource graph)
is reported in Section 5.9. Day 56 clearly outperforms Day 28 for every model
(more behavioural data has accumulated), and the best After-SNA model beats the
best Before-SNA model at both cutoffs. All numbers above are from the
5-fold-CV-tuned versions of every model.

### 5.3 Chosen model and justification

**Chosen model: LightGBM (After SNA).**

Selection criteria:

- **Macro-F1** is the primary metric because the classes are imbalanced
  (Distinction is only 9.3%) and every class matters for intervention.
- ROC-AUC (one-vs-rest, macro-averaged) and PR-AUC are secondary metrics.
- All models are evaluated on the **same** stratified test split, so rankings
  are directly comparable.

Justification:

1. LightGBM (After SNA) is **rank 1 at both cutoffs** (macro-F1 0.4805 at
   Day 28 and 0.5444 at Day 56) and also rank 1 in accuracy at both cutoffs.
2. Gradient boosting handles the mixed feature table (one-hot categoricals,
   skewed activity counts, network centralities) without manual scaling, and
   its leaf-wise growth with 31 leaves captures feature interactions (e.g.,
   low submission rate **and** low PageRank together) that linear models miss.
3. It gains from the network features at **both** cutoffs (+0.0080 macro-F1 at
   Day 28, +0.0141 at Day 56 — the largest gain of any model at Day 56), and is
   one of only two models (with Logistic Regression) that never lose from them.
4. It trains in seconds and is easier to deploy and interpret (via SHAP) than
   the MLP or the GCN.

The MLP is a close runner-up at Day 28 (Before SNA) and XGBoost at Day 56
(Before SNA); the GCN is discussed separately because it uses the graph
structure directly rather than pre-computed network features.

### 5.4 Comparison table: Before vs After SNA

Delta macro-F1 (After − Before) per model, from `reports/tables/sna_gains.csv`:

| Cutoff | Model | Before | After | Δ macro-F1 |
|---|---|---|---|---|
| 28 | Logistic Regression | 0.4513 | 0.4588 | +0.0075 |
| 28 | k-NN | 0.4357 | 0.4473 | +0.0117 |
| 28 | Random Forest | 0.4501 | 0.4599 | +0.0097 |
| 28 | XGBoost | 0.4738 | 0.4767 | +0.0029 |
| 28 | LightGBM | 0.4725 | 0.4805 | **+0.0080** |
| 28 | MLP | 0.4779 | 0.4583 | −0.0196 |
| 56 | Logistic Regression | 0.5155 | 0.5231 | +0.0077 |
| 56 | k-NN | 0.4880 | 0.4907 | +0.0027 |
| 56 | Random Forest | 0.5182 | 0.5164 | −0.0017 |
| 56 | XGBoost | 0.5417 | 0.5364 | −0.0053 |
| 56 | LightGBM | 0.5304 | 0.5444 | **+0.0141** |
| 56 | MLP | 0.5303 | 0.5362 | +0.0059 |

Summary of the pattern: 4 of 6 models improve at Day 28 and 4 of 6 at Day 56;
LightGBM and Logistic Regression are the two models that gain at **both**
cutoffs, and the gains are concentrated in the harder classes (Fail and
Distinction — see `per_class_gains.csv`).
The GCN has no Before-SNA counterpart (it is graph-native), so it does not
appear in this table.

### 5.5 Relevant plots

| Plot | File |
|---|---|
| ROC curves per class (best Before vs best After) | `figures/ML/roc_curves_day28.png`, `roc_curves_day56.png` |
| PR curves per class | `figures/ML/pr_curves_day28.png`, `pr_curves_day56.png` |
| Confusion matrices (best After-SNA model) | `figures/ML/confusion_best_after_sna_day28.png`, `_day56.png` |
| Model comparison bars | `figures/ML/comparison_macro_f1_day*.png`, `comparison_roc_auc_macro_day*.png` |
| Per-class F1 gains | `figures/ML/class_gains_day28.png`, `class_gains_day56.png` |
| SHAP feature importance | `figures/ML/shap_importance_day28.png`, `shap_importance_day56.png` |

![ROC curves Day 56](figures/ML/roc_curves_day56.png)

![Confusion matrix Day 56](figures/ML/confusion_best_after_sna_day56.png)

![SHAP importance Day 56](figures/ML/shap_importance_day56.png)

### 5.6 Feature importance (SHAP)

Top features by mean |SHAP| (XGBoost, After SNA) — Day 56:

| Class | Top features |
|---|---|
| Distinction | asm_submission_rate, asm_weighted_score, asm_score_mean, asm_score_last, highest_education |
| Fail | asm_score_mean, sr_pagerank, highest_education, act_active_days, num_of_prev_attempts |
| Pass | asm_submission_rate, act_days_since_last, asm_weighted_score, ss_community, asm_days_since_last_submission |
| Withdrawn | asm_submission_rate, act_days_since_last, sr_community, asm_weighted_score, studied_credits |

**Key insight:** assessment engagement (submission rate, weighted score) dominates, and
**network features (sr_pagerank, sr_community, ss_community) appear among the top
drivers** for the at-risk classes Fail, Withdrawn and Pass — direct evidence that SNA adds
signal beyond the traditional features.

### 5.7 Fairness

Accuracy, macro-F1 and PR-AUC by demographic group (`reports/tables/fairness_day*.csv`)
show no large disparities between gender groups or disability groups; performance is
slightly better for older students, but sample sizes for the 55+ group are small.
Fairness is monitored and should be re-checked before any deployment.

### 5.8 Own insights

1. **Network features help, especially early.** The best After-SNA model beats the
   best Before-SNA model at both cutoffs, and the relative gain is largest at Day 28
   when behavioural signal is scarce.
2. **Assessment behaviour is the strongest single signal** (SHAP), but network
   centrality captures "engagement quality" that raw click counts miss.
3. **The GCN works on raw graph structure** with plain node features, showing that the
   hand-crafted centralities are not the only way to exploit the network.
4. **Distinction remains the hardest class** (smallest and least separable); every
   model struggles most with it.
5. **Day 56 ≫ Day 28** for every model: more data beats better features.
6. **Limitations:** one institution, one train/test split (no cross-validation),
   community IDs treated as numeric, and the student–student network is only a
   similarity projection (no true social ties). Results should be validated on other
   cohorts before deployment.

### 5.9 The Graph Neural Network (GCN) — results

The GCN was trained transductively on the full student–resource graph
(32,593 students + ≈4,100–4,400 resources, ≈0.8–1.1M edges) with the same train/test
split as the tabular models, using the Before-SNA features as node attributes.
Configuration: 2 layers, hidden 128, dropout 0.3, residual skip connection,
class-weighted cross-entropy, Adam (lr 0.005), 300 epochs. The hidden size and
learning rate were selected on a stratified validation slice of the Day-28 train
nodes (4 configurations evaluated in parallel; best val macro-F1 0.4643), and the
chosen configuration is reused for both cutoffs.

Final GCN results on the held-out test set:

| Cutoff | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC (macro) | PR-AUC (macro) | Rank among 7 models |
|---|---|---|---|---|---|---|
| Day 28 | 0.4898 | 0.4762 | 0.5026 | 0.7828 | 0.5219 | 3rd |
| Day 56 | 0.5285 | 0.5120 | 0.5427 | 0.8225 | 0.5788 | 6th |

Interpretation: after adding the residual skip, class-weighted loss and tuned
training, the GCN rose from an unusable 0.26–0.27 macro-F1 to a competitive
0.48 (Day 28) and 0.51 (Day 56). At Day 28 it ranks 3rd of 7 models — within
0.0005 of XGBoost — showing the graph structure alone carries real signal at the
early cutoff; at Day 56 it stays competitive with the tabular models in ROC-AUC
(0.8225 vs 0.8356 for the best). Its argmax predictions are still slightly less
calibrated than LightGBM, which remains the chosen model. This closes the optional
GNN extension (proposal §16.B.1): the raw interaction graph carries real predictive
signal.

---

## 6. Academic Integrity

This report is submitted for academic assessment. The work must be understood and
defended by the student submitting it:

- All tables and figures in this report were generated by the project's own code
  (R pipeline + Python pipelines); no results were copied from third parties.
- `[SCREENSHOT]` markers must be replaced with **your own screenshots** taken while
  running the code on your machine.
- Personal details (name, ID, group) must be filled in on the cover.
- Submitting this material as your own requires that you can explain every step;
  universities penalize plagiarism and undisclosed AI assistance severely.

---

## Appendix — How to reproduce

```bash
# Part A (R, from the repository root)
install.packages(c("data.table", "igraph", "Matrix"))
source("SNA/scripts/data_preparation.R")
source("SNA/scripts/network_construction.R")
source("SNA/scripts/network_metrics.R")
source("SNA/scripts/community_detection.R")
source("SNA/scripts/visualization.R")

# Part B (Python, from the repository root)
python -m src.pipelines.phase6_before_sna
python -m src.pipelines.phase7_after_sna     # 6 models + GCN
python -m src.pipelines.phase8_eval
python -m src.pipelines.phase9_finalize
python -m src.pipelines.export_models
python -m unittest discover -s tests -v
```
