# GRASP machine learning

[GRASP_ML_Final.ipynb](GRASP_ML_Final.ipynb) compares six models on Day 28 and Day 56 features, before and after adding SNA features. The binary target is `1` for Fail or Withdrawn and `0` for Pass or Distinction.

## Run the notebook

From the project root, use Python 3.14 and install the packages in [requirements.txt](../requirements.txt). Choose a new directory for the results.

```powershell
python -m pip install -r requirements.txt
python main.py --train-ml .\ml-output
```

The command stages `data/processed/features_day28.csv` and `data/processed/features_day56.csv` in a temporary workspace. If assessment scores are missing, it rebuilds those columns from `data/raw/assessments.csv` and `data/raw/studentAssessment.csv`. The weekly network summaries include data beyond Day 28, so the runner omits them for that cutoff. For Day 56, it prefixes them with `sr_` so the notebook includes them only After SNA. The notebook runs in that workspace, where its CSV writes are isolated from the original data. Python callers can use `main.train_ml(Path("ml-output"))`.

Under the output directory, `artifacts/models/risk/` contains the LightGBM bundles and their manifest, `reports/tables/risk/` contains the comparison tables, and `data/processed/` contains the risk split and predictions. For inference, pass the prepared feature rows through `main.notebook_features(rows, bundle['cutoff'])`. Select the bundle's `feature_cols`, apply its `preprocessor.transform`, and call `model.predict_proba` on the result. Use the probability for `model.classes_` equal to `1`.

## Verify the run

```powershell
$env:GRASP_ML_OUTPUT = (Resolve-Path .\ml-output).Path
python -m unittest discover -s tests -v
```

Set `GRASP_ML_OUTPUT` to a fresh run to check model loading, inference, and the student-level split. Without it, the smoke tests check the project layout, notebook, model factory, and input preparation.

## Legacy ML files

The notebook imports `src/models/baselines.py`, `src/evaluation/metrics.py`, `src/features/demographics.py`, and `src/data_processing/clean.py`. Keep their dependencies and `src/features/assessments.py`, which prepares the assessment scores for the runner.

The [final report](../reports/final/final_report.md) documents the earlier four-class experiments, including GCN, SHAP, and fairness results. The dashboard currently has a placeholder entry point.
