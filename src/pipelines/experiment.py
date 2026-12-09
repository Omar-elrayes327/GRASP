"""Shared runner for the Phase 6 (Before SNA) and Phase 7 (After SNA) experiments.

For each cutoff and feature mode it:
- fits preprocessing on the training split only,
- tunes each model's hyperparameters with stratified 5-fold CV on the training
  split only (results cached; see src/models/tuning.py),
- trains the six models with their tuned parameters,
- evaluates the full metric suite on the test split,
- writes results/confusion tables to reports/tables/,
- writes test-set probabilities (data/processed/test_proba_*) and
  full-data predicted class probabilities for the best model
  (data/processed/predictions_day*).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_processing.clean import KEY_COLS, project_root
from src.data_processing.split import SPLIT_COL
from src.evaluation.metrics import confusion_table, evaluate
from src.features.demographics import CATEGORICAL_COLS
from src.models.tuning import tune_models

CUTOFFS = (28, 56)
CLASSES = ["Distinction", "Fail", "Pass", "Withdrawn"]
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "knn": "k-NN",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "gcn": "GCN (Graph Neural Network)",
}
MODEL_NAMES_INV = {display: internal for internal, display in MODEL_NAMES.items()}
KEY_AND_TARGET = set(KEY_COLS) | {"final_result", SPLIT_COL}
NETWORK_PREFIXES = ("ss_", "sr_")
TEMPORAL_PREFIX = "temp_"
MODE_FILE_NAMES = {"traditional": "ml_before_sna", "network": "ml_after_sna"}
CONFUSION_FILE_NAMES = {"traditional": "confusion_before_sna", "network": "confusion_after_sna"}
PROBA_FILE_NAMES = {"traditional": "test_proba_before_sna", "network": "test_proba_after_sna"}


def select_feature_columns(features: pd.DataFrame, mode: str) -> list[str]:
    cols = [c for c in features.columns if c not in KEY_AND_TARGET]
    if mode == "traditional":
        cols = [c for c in cols if not c.startswith(NETWORK_PREFIXES)]
    return cols


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, numeric_cols),
        ("categorical", categorical, categorical_cols),
    ])


def prepare_experiment(root: Path, cutoff: int, mode: str) -> dict:
    """Load features, split, and fit preprocessing on the training split only."""
    features = pd.read_csv(root / "data" / "processed" / f"features_day{cutoff}.csv")
    train_mask = features[SPLIT_COL] == "train"
    train = features.loc[train_mask].reset_index(drop=True)
    test = features.loc[~train_mask].reset_index(drop=True)

    feature_cols = select_feature_columns(features, mode)
    categorical_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    y_train = pd.Categorical(train["final_result"], categories=CLASSES).codes
    y_test = pd.Categorical(test["final_result"], categories=CLASSES).codes

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    preprocessor.fit(train[feature_cols])
    X_train = preprocessor.transform(train[feature_cols])
    X_test = preprocessor.transform(test[feature_cols])
    return {
        "features": features,
        "train": train,
        "test": test,
        "feature_cols": feature_cols,
        "preprocessor": preprocessor,
        "feature_names": list(preprocessor.get_feature_names_out()),
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def run_experiment(root: Path, cutoff: int, mode: str) -> pd.DataFrame:
    prepared = prepare_experiment(root, cutoff, mode)
    train, test = prepared["train"], prepared["test"]
    X_train, X_test = prepared["X_train"], prepared["X_test"]
    y_train, y_test = prepared["y_train"], prepared["y_test"]
    feature_cols = prepared["feature_cols"]
    y_test_labels = test["final_result"].to_numpy()
    print(f"  [{mode}] preprocessor fitted on train only: {X_train.shape[1]} features")
    models = tune_models(root, cutoff, mode, X_train, y_train)

    import json
    cache_path = root / "artifacts" / "models" / "tuning_cache" / f"tuned_{mode}_day{cutoff}.json"
    cv_scores = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        cv_scores = {MODEL_NAMES[k]: v["cv_mean"] for k, v in cache.items() if k in MODEL_NAMES}

    rows, confusions = [], []
    test_proba_cols = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        y_pred_labels = np.asarray(CLASSES)[y_pred]
        metrics = evaluate(y_test_labels, y_pred_labels, y_proba, CLASSES)
        row = {"model": MODEL_NAMES[name], **metrics}
        if MODEL_NAMES[name] in cv_scores:
            row["cv_macro_f1"] = cv_scores[MODEL_NAMES[name]]
        rows.append(row)
        conf = confusion_table(y_test_labels, y_pred_labels, CLASSES)
        conf.insert(0, "model", MODEL_NAMES[name])
        confusions.append(conf)
        for i, cls in enumerate(CLASSES):
            test_proba_cols[f"{name}__{cls}"] = y_proba[:, i]
        print(f"  [{mode}] {name:20s} acc={metrics['accuracy']:.4f} "
              f"macro_f1={metrics['macro_f1']:.4f}")

    results = pd.DataFrame(rows)
    file_name = MODE_FILE_NAMES[mode]
    results.to_csv(root / "reports" / "tables" / f"{file_name}_day{cutoff}.csv", index=False)
    pd.concat(confusions, ignore_index=True).to_csv(
        root / "reports" / "tables" / f"{CONFUSION_FILE_NAMES[mode]}_day{cutoff}.csv",
        index=False,
    )

    proba_table = test[KEY_COLS + ["final_result"]].copy()
    for col, values in test_proba_cols.items():
        proba_table[col] = values
    proba_table.to_csv(
        root / "data" / "processed" / f"{PROBA_FILE_NAMES[mode]}_day{cutoff}.csv",
        index=False,
    )

    if cv_scores:
        best_name = max(cv_scores, key=cv_scores.get)
        print(f"  [{mode}] best model by CV macro-F1: {best_name} "
              f"(CV={cv_scores[best_name]:.4f})")
    else:
        best_name = results.loc[results["macro_f1"].idxmax(), "model"]
        print(f"  [{mode}] best model by test macro-F1 (fallback): {best_name}")
    best_model = models[MODEL_NAMES_INV[best_name]]
    features = prepared["features"]
    preprocessor = prepared["preprocessor"]
    X_full = preprocessor.transform(features[feature_cols])
    full_proba = best_model.predict_proba(X_full)
    predictions = features[KEY_COLS + [SPLIT_COL, "final_result"]].copy()
    predictions["model"] = best_name
    for i, cls in enumerate(CLASSES):
        predictions[f"prob_{cls}"] = full_proba[:, i]
    predictions["predicted"] = np.asarray(CLASSES)[best_model.predict(X_full)]
    predictions.to_csv(
        root / "data" / "processed" / f"predictions_day{cutoff}.csv", index=False
    )
    print(f"  [{mode}] full predictions saved")
    return results
