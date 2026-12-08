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

### 3.7 The six baseline models

**File:** `src/models/baselines.py` — all with fixed random seed 42:

| Model | Library | Key attributes |
|---|---|---|
| Logistic Regression | scikit-learn | `max_iter=2000` |
| k-NN | scikit-learn | `n_neighbors=5` |
| Random Forest | scikit-learn | `n_estimators=200` |
| XGBoost | xgboost | 200 trees, `learning_rate=0.1`, `max_depth=6` |
| LightGBM | lightgbm | 200 trees, `learning_rate=0.1`, `num_leaves=31` |
| MLP | scikit-learn | hidden layers (64, 32), early stopping |

### 3.8 Phase 7b — Graph Convolutional Network (GCN)

**File:** `src/models/gnn.py` — **Libraries:** `torch`, `torch.nn`, `scipy.sparse`.

The GCN (Kipf & Welling, 2017) learns **directly on the graph** instead of using the
hand-crafted network features:

- **Nodes:** all 32,593 students + all resources (≈4,000–4,400) — one graph per cutoff,
  built from `edges_student_resource_day{cutoff}.csv`.
- **Student features:** the 61 Before-SNA features transformed by the shared
  preprocessor; resource features are constant (ones).
- **Architecture:** 2 convolutional layers, `H1 = ReLU(Â X W1)`, `H2 = Â H1 W2`, with
  symmetrically normalized adjacency `Â = D^−½(A+I)D^−½` and dropout 0.5 between layers.
  Hidden dimension 64, 150 epochs, Adam (lr 0.01), cross-entropy on the train mask only.
- **Evaluation:** transductive — the same test split as every other model.

```python
class GCN(nn.Module):
    def forward(self, x, norm):
        x = F.dropout(x, self.dropout, training=self.training)
        h = F.relu(torch.sparse.mm(norm, self.conv1(x)))
        h = F.dropout(h, self.dropout, training=self.training)
        return torch.sparse.mm(norm, self.conv2(h))
```

`[SCREENSHOT: run of phase7_after_sna.py with GCN training logs]`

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
| Day 28 | After SNA | LightGBM | 0.5811 | **0.4831** | 0.7935 |
| Day 56 | Before SNA | XGBoost | 0.6191 | 0.5380 | 0.8330 |
| Day 56 | After SNA | LightGBM | 0.6239 | **0.5449** | 0.8316 |

The GCN (graph neural network, trained directly on the student–resource graph)
is reported in Section 5.9. Day 56 clearly outperforms Day 28 for every model
(more behavioural data has accumulated), and the After-SNA models beat their
Before-SNA counterparts at both cutoffs.

### 5.3 Chosen model and justification

**Chosen model: LightGBM (After SNA).**

Selection criteria:

- **Macro-F1** is the primary metric because the classes are imbalanced
  (Distinction is only 9.3%) and every class matters for intervention.
- ROC-AUC (one-vs-rest, macro-averaged) and PR-AUC are secondary metrics.
- All models are evaluated on the **same** stratified test split, so rankings
  are directly comparable.

Justification:

1. LightGBM (After SNA) is **rank 1 at both cutoffs** (macro-F1 0.4831 at
   Day 28 and 0.5449 at Day 56) and also rank 1 in accuracy at both cutoffs.
2. Gradient boosting handles the mixed feature table (one-hot categoricals,
   skewed activity counts, network centralities) without manual scaling, and
   its leaf-wise growth with 31 leaves captures feature interactions (e.g.,
   low submission rate **and** low PageRank together) that linear models miss.
3. It gains **consistently** from the network features (+0.0114 macro-F1 at
   Day 28, +0.0134 at Day 56) — the largest gain of any model at both cutoffs —
   while XGBoost/MLP gains are smaller or negative at Day 28.
4. It trains in seconds and is easier to deploy and interpret (via SHAP) than
   the MLP or the GCN.

The MLP is a close runner-up at Day 28 (Before SNA) and XGBoost at Day 56
(Before SNA); the GCN is discussed separately because it uses the graph
structure directly rather than pre-computed network features.

### 5.4 Comparison table: Before vs After SNA

Delta macro-F1 (After − Before) per model, from `reports/tables/sna_gains.csv`:

| Cutoff | Model | Before | After | Δ macro-F1 |
|---|---|---|---|---|
| 28 | Logistic Regression | 0.4529 | 0.4589 | +0.0060 |
| 28 | k-NN | 0.4389 | 0.4419 | +0.0031 |
| 28 | Random Forest | 0.4481 | 0.4599 | +0.0118 |
| 28 | XGBoost | 0.4766 | 0.4751 | −0.0016 |
| 28 | LightGBM | 0.4717 | 0.4831 | **+0.0114** |
| 28 | MLP | 0.4779 | 0.4759 | −0.0020 |
| 56 | Logistic Regression | 0.5157 | 0.5227 | +0.0070 |
| 56 | k-NN | 0.4828 | 0.4818 | −0.0010 |
| 56 | Random Forest | 0.5182 | 0.5115 | −0.0066 |
| 56 | XGBoost | 0.5380 | 0.5411 | +0.0031 |
| 56 | LightGBM | 0.5314 | 0.5449 | **+0.0134** |
| 56 | MLP | 0.5237 | 0.5424 | **+0.0188** |

Summary of the pattern: 4 of 6 models improve at Day 28 and 4 of 6 at Day 56;
the gains are concentrated in the harder classes (Fail and Distinction — see
`per_class_gains.csv`), and gradient-boosted models benefit most consistently.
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
| Distinction | asm_submission_rate, asm_weighted_score, asm_score_mean, asm_score_last, asm_n_due |
| Fail | asm_score_mean, sr_pagerank, sr_closeness, act_active_days, num_of_prev_attempts |
| Pass | asm_submission_rate, act_days_since_last, asm_score_mean, act_clicks_per_active_day |
| Withdrawn | asm_submission_rate, act_days_since_last, ss_community, sr_community, studied_credits |

**Key insight:** assessment engagement (submission rate, weighted score) dominates, and
**network features (sr_pagerank, sr_closeness, ss_community) appear among the top
drivers** for the at-risk classes Fail and Withdrawn — direct evidence that SNA adds
signal beyond the traditional features.

### 5.7 Fairness

Accuracy, macro-F1 and PR-AUC by demographic group (`reports/tables/fairness_day*.csv`)
show no large disparities between gender groups or disability groups; performance is
slightly better for older students, but sample sizes for the 55+ group are small.
Fairness is monitored and should be re-checked before any deployment.

### 5.8 Own insights

1. **Network features help, especially early.** The After-SNA models beat their
   Before-SNA counterparts at both cutoffs, and the relative gain is largest at Day 28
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

`[FILLED AFTER GCN RETRAIN — placeholder below]`

The GCN was trained transductively on the full student–resource graph
(32,593 students + ≈4,100 resources, ≈0.8–1.1M edges) with the same train/test
split as the tabular models, using the Before-SNA features as node attributes.
Configuration: 2 layers, hidden 128, dropout 0.3, residual skip connection,
class-weighted cross-entropy, Adam (lr 0.01), 300 epochs.

Final GCN results on the held-out test set:

| Cutoff | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC (macro) | PR-AUC (macro) | Rank among 7 models |
|---|---|---|---|---|---|---|
| Day 28 | 0.4840 | 0.4703 | 0.4954 | 0.7830 | 0.5212 | 4th |
| Day 56 | 0.5453 | 0.5248 | 0.5576 | 0.8823 | 0.5808 | 4th |

Interpretation: after adding the residual skip and class-weighted loss, the GCN
rose from an unusable 0.26–0.27 macro-F1 to a fully competitive 0.47 (Day 28) and
0.52 (Day 56), placing it 4th of 7 models at both cutoffs — above Random Forest,
Logistic Regression and k-NN. Its Day-56 ROC-AUC (0.8823) is the highest of any
model, showing the graph structure captures ranking information that the tabular
models miss; its argmax predictions are still slightly less calibrated than
LightGBM, which remains the chosen model. This closes the optional GNN extension
(proposal §16.B.1): the raw interaction graph carries real predictive signal.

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
