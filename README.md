# GRASP

Graph-based Retention and Academic Success Prediction.

## Repository Structure

```
.
├── README.md
├── main.py                                # CLI entrypoint
├── configs/                               # Shared R SNA configuration and helpers
│   ├── sna_config.R
│   └── sna_helpers.R
├── data/
│   ├── raw/                               # OULAD raw tables (assessments, studentInfo, studentVle, ...)
│   ├── data_documentation/                # OULAD documentation + table profiles
│   ├── processed/                         # Cleaned data, feature tables, probabilities (gitignored)
│   │   ├── features_day28.csv / features_day56.csv
│   │   ├── test_proba_traditional_day*.csv / test_proba_network_day*.csv
│   │   └── predictions_day28.csv / predictions_day56.csv
│   ├── schemas/
│   │   └── feature_schema.csv             # Feature families and per-cutoff availability
│   └── SNA_task/                          # R SNA graph and metric outputs (gitignored)
├── SNA/
│   ├── README.md                          # SNA methodology and output notes
│   └── scripts/                           # R SNA pipeline
│       ├── data_preparation.R
│       ├── network_construction.R
│       ├── network_metrics.R
│       ├── community_detection.R
│       └── visualization.R
├── src/
│   ├── data_processing/
│   │   ├── clean.py                       # OULAD cleaning and shared helpers
│   │   └── split.py                       # Shared stratified train/test split
│   ├── features/                          # Phase 5 feature engineering
│   │   ├── demographics.py
│   │   ├── activity.py
│   │   ├── assessments.py
│   │   ├── network.py                     # Network features per student
│   │   └── assemble.py                    # Assembles the feature tables
│   ├── models/
│   │   └── baselines.py                   # The six baseline models
│   ├── evaluation/
│   │   ├── metrics.py                     # Full metric suite
│   │   ├── explain.py                     # SHAP importance
│   │   └── fairness.py                    # Demographic group fairness
│   ├── visualization/
│   │   └── plots.py                       # ROC/PR, comparison, gains, SHAP plots
│   └── pipelines/
│       ├── experiment.py                  # Shared Phase 6/7 runner
│       ├── ml_baseline.py                 # Phase 6: Before SNA
│       ├── ml_network.py                  # Phase 7: After SNA
│       ├── phase8_eval.py                 # Phase 8: comparison, SHAP, fairness
│       ├── phase9_finalize.py             # Phase 9: ROC/PR curves + final report
│       └── export_models.py               # Export best-model bundles
├── artifacts/
│   └── models/                            # Best-model joblib bundles (gitignored)
│       ├── best_traditional_day28.joblib  # MLP
│       ├── best_network_day28.joblib      # LightGBM
│       ├── best_traditional_day56.joblib  # XGBoost
│       ├── best_network_day56.joblib      # LightGBM
│       └── manifest.csv
├── notebooks/
│   └── demo_predictions.ipynb             # Predict with the exported bundles
├── dashboard/
│   ├── app.py
│   └── components/
├── reports/
│   ├── comparative_report.md              # Phase 8: Before vs After SNA
│   ├── final_report.md                    # Phase 9: full project report
│   ├── GRASP_presentation.pptx            # Phase 9: 18-slide presentation
│   ├── figures/
│   │   ├── SNA/                           # Network overviews and weekly snapshots
│   │   └── ML/                            # Phase 8/9 ML figures
│   │       ├── shap_importance_day28.png / shap_importance_day56.png
│   │       ├── comparison_macro_f1_day28.png / comparison_macro_f1_day56.png
│   │       ├── comparison_roc_auc_macro_day28.png / comparison_roc_auc_macro_day56.png
│   │       ├── class_gains_day28.png / class_gains_day56.png
│   │       ├── roc_curves_day28.png / roc_curves_day56.png
│   │       └── pr_curves_day28.png / pr_curves_day56.png
│   └── tables/                            # All experiment result tables
│       ├── ml_baseline_day28.csv / ml_baseline_day56.csv
│       ├── ml_network_day28.csv / ml_network_day56.csv
│       ├── experiment_comparison.csv
│       ├── sna_gains.csv
│       ├── per_class_gains.csv
│       ├── model_ranking.csv
│       ├── confusion_traditional_day28.csv / confusion_traditional_day56.csv
│       ├── confusion_network_day28.csv / confusion_network_day56.csv
│       ├── shap_top_features_day28.csv / shap_top_features_day56.csv
│       ├── fairness_day28.csv / fairness_day56.csv
│       ├── network_statistics.csv
│       └── community_summary.csv
├── tests/
│   └── test_smoke.py                      # Run: python -m unittest discover -s tests
└── proposal/
    └── project proposal.pdf
```

## R SNA Pipeline

Run from the repository root:

```r
install.packages(c("data.table", "igraph", "Matrix"))
source("SNA/scripts/data_preparation.R")
source("SNA/scripts/network_construction.R")
source("SNA/scripts/network_metrics.R")
source("SNA/scripts/community_detection.R")
source("SNA/scripts/visualization.R")
```

See [SNA/README.md](SNA/README.md) for detailed outputs and methodology notes.
