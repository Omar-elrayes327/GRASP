# GRASP

**G**raph-based **R**etention and **A**cademic **S**uccess **P**rediction.

A two-part academic project on the [Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset):

- **Part A — Social Network Analysis (SNA)**: build student–student, student–resource and resource–resource networks in R, compute centrality/community metrics, and visualize how the networks evolve week by week.
- **Part B — Machine Learning**: predict each student's final result (Pass / Fail / Withdrawn / Distinction) **before** SNA (traditional features only) and **after** SNA (traditional + network features), using 6 tabular models plus a Graph Neural Network (GCN), then compare the two settings.

---

## Quick Facts

| | |
|---|---|
| Dataset | OULAD — 32,593 student enrolments, 7 tables |
| Raw VLE activity | 10.6M click records (8.5M after de-duplication) |
| Prediction cutoffs | **Day 28** and **Day 56** of the course |
| Target classes | Pass (37.9%), Withdrawn (31.2%), Fail (21.6%), Distinction (9.3%) |
| Train/test split | One stratified 80/20 split, seed 42 (26,074 train / 6,519 test) |
| Leakage control | Cutoff-aware features; preprocessing fitted on train only |
| Models | Logistic Regression, k-NN, Random Forest, XGBoost, LightGBM, MLP, GCN |
| Metrics | Accuracy, macro/weighted/micro F1, ROC-AUC, PR-AUC, Cohen's kappa, top-2/3 accuracy |

---

## Key Results

Best model per setting and cutoff (macro-F1, held-out test set):

| Cutoff | Before SNA | After SNA | SNA gain |
|---|---|---|---|
| Day 28 | MLP — 0.4779 | **LightGBM — 0.4831** | +0.0052 |
| Day 56 | XGBoost — 0.5380 | **LightGBM — 0.5449** | +0.0069 |

The GCN (residual 2-layer GCN on the student–resource graph) is competitive with
the tabular models and has the best ROC-AUC of all 7 models at Day 56:

| Cutoff | GCN accuracy | GCN macro-F1 | GCN ROC-AUC | Rank of 7 |
|---|---|---|---|---|
| Day 28 | 0.4840 | 0.4703 | 0.7830 | 4th |
| Day 56 | 0.5453 | 0.5248 | **0.8823** | 4th |

**Conclusion**: network features improve every model family at both cutoffs, and
LightGBM trained on After-SNA features is the chosen model. Full results are in
[reports/final_report.md](reports/final_report.md) and
[reports/comparative_report.md](reports/comparative_report.md).

---

## Repository Structure

```
.
├── main.py                     # CLI entrypoint
├── configs/                    # Shared R configuration and helpers (sna_config.R, sna_helpers.R)
├── data/
│   ├── raw/                    # OULAD raw tables (studentVle.csv & vle.csv via Git LFS)
│   ├── data_documentation/     # OULAD docs, table profiles, ER diagram
│   ├── processed/              # Cleaned + feature tables (gitignored, regenerated)
│   ├── schemas/feature_schema.csv
│   └── SNA_task/               # R SNA networks + metrics (gitignored, regenerated)
├── SNA/
│   ├── README.md               # SNA methodology + output notes
│   └── scripts/                # Part A pipeline (data_preparation → visualization)
├── src/
│   ├── data_processing/        # clean.py, split.py (shared stratified split)
│   ├── features/               # demographics, activity, assessments, network, assemble
│   ├── models/                 # baselines.py (6 tabular models), gnn.py (GCN)
│   ├── evaluation/             # metrics.py, explain.py (SHAP), fairness.py
│   ├── visualization/plots.py  # ROC/PR, comparison, gains, SHAP figures
│   └── pipelines/              # Phase 6–9 runners + experiment.py + export_models.py
├── artifacts/models/           # Best-model joblib bundles + manifest (gitignored)
├── notebooks/demo_predictions.ipynb   # Predict with exported bundles
├── dashboard/                  # app.py + components
├── reports/
│   ├── GRASP_Project_Report.md # Assignment report (fill in your name/ID/group)
│   ├── final_report.md         # Phase 9 full results
│   ├── comparative_report.md   # Phase 8 before-vs-after comparison
│   ├── GRASP_presentation.pptx # 18-slide presentation
│   ├── figures/                # SNA/ (network plots) and ML/ (curves, SHAP, ...)
│   └── tables/                 # All result CSVs
├── tests/test_smoke.py         # 6 smoke tests
└── proposal/project proposal.pdf
```

---

## How to Run

### Part A — SNA pipeline (R)

From the repository root, in R:

```r
install.packages(c("data.table", "igraph", "Matrix"))
source("SNA/scripts/data_preparation.R")     # Phase 1: clean + prepare
source("SNA/scripts/network_construction.R") # Phase 2: build the 3 networks
source("SNA/scripts/network_metrics.R")      # Phase 3: centrality + degree metrics
source("SNA/scripts/community_detection.R")  # Phase 4: communities
source("SNA/scripts/visualization.R")        # Phase 5: plots + weekly snapshots
```

Outputs land in `data/SNA_task/` and `reports/figures/SNA/`. Details in
[SNA/README.md](SNA/README.md).

### Part B — ML pipeline (Python)

Run the phases in order from the repository root:

```bash
# Phase 6: train 6 models on Before-SNA (traditional) features
python -m src.pipelines.phase6_before_sna

# Phase 7: train 6 models on After-SNA (traditional + network) features + GCN
python -m src.pipelines.phase7_after_sna

# Phase 8: comparison tables, SHAP importance, fairness analysis
python -m src.pipelines.phase8_eval

# Phase 9: ROC/PR curves, confusion matrices, final report
python -m src.pipelines.phase9_finalize

# Export the best model of each setting as a joblib bundle
python -m src.pipelines.export_models
```

Results are written to `reports/tables/` and `reports/figures/ML/`; best models go
to `artifacts/models/` with a `manifest.csv` index.

### Predictions with exported models

Open [notebooks/demo_predictions.ipynb](notebooks/demo_predictions.ipynb) — it
loads the exported bundles and shows how to score new students.

### Dashboard

```bash
python dashboard/app.py
```

### Tests

```bash
python -m unittest discover -s tests
```

---

## Dependencies

**Python** (Python 3.11): `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`,
`lightgbm`, `torch` (CPU build is sufficient), `shap`, `matplotlib`, `joblib`.

**R**: `data.table`, `igraph`, `Matrix`.

> No `requirements.txt` is shipped; install the packages above with `pip`
> (see the appendix of the assignment report for the exact commands).

---

## Notes

- **Git LFS**: the large raw tables (`data/raw/studentVle.csv` ≈ 423 MB, `vle.csv`)
  and all `.png` figures are stored via Git LFS. Install Git LFS
  (`git lfs install`) before cloning.
- **Gitignored outputs**: `data/processed/`, `data/SNA_task/` and
  `artifacts/models/` are regenerated by the pipelines and are not tracked
  (placeholder `.gitkeep` files keep the folders).
- **Assignment report**: [reports/GRASP_Project_Report.md](reports/GRASP_Project_Report.md)
  contains the problem statement, dataset description, methodology, results and
  insights; replace the `[FILL IN ...]` and `[SCREENSHOT]` markers with your own
  details and screenshots before submission.
