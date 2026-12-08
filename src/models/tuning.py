"""Hyperparameter tuning for the six tabular models (Phases 6-7).

Each model is tuned per (cutoff, feature mode) with **stratified 5-fold
cross-validation on the training split only** (the test split is never used
for tuning), maximizing macro-F1, which fits the imbalanced 4-class problem.
XGBoost and LightGBM use early stopping inside every CV fold to keep the
search tractable. Best parameters are cached per model under
``artifacts/models/tuning_cache/`` (tuning is resumable: already-tuned models
are skipped on re-run), and the chosen parameters are recorded in
``reports/tables/hyperparameters.csv``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import early_stopping as lgb_early_stopping
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split

from src.data_processing.split import SEED
from src.models.baselines import build_models

N_SPLITS = 5
CV_SEED = SEED
EARLY_STOPPING_ROUNDS = 30
FINAL_VAL_FRACTION = 0.1
N_JOBS = 12  # one CV cell per core; each cell trains single-threaded

GRIDS: dict[str, list[dict]] = {
    "logistic_regression": [
        {"C": [0.1]}, {"C": [1.0]}, {"C": [10.0]},
    ],
    "knn": [
        {"n_neighbors": [n], "weights": ["uniform"]} for n in (5, 7, 11)
    ] + [
        {"n_neighbors": [11], "weights": ["distance"]},
    ],
    "random_forest": [
        {"max_depth": [d], "min_samples_split": [s]}
        for d in (None, 20) for s in (2, 5)
    ],
    "xgboost": [
        {"n_estimators": [300], "learning_rate": [lr], "max_depth": [d]}
        for lr in (0.05, 0.1) for d in (4, 6)
    ],
    "lightgbm": [
        {"n_estimators": [300], "learning_rate": [lr], "num_leaves": [lv]}
        for lr in (0.05, 0.1) for lv in (31, 127)
    ],
    "mlp": [
        {"hidden_layer_sizes": [(64, 32)]},
        {"hidden_layer_sizes": [(128, 64)]},
    ],
}

FEATURE_SET_NAMES = {"traditional": "Before SNA", "network": "After SNA"}


def _cache_path(root: Path, cutoff: int, mode: str) -> Path:
    return root / "artifacts" / "models" / "tuning_cache" / f"tuned_{mode}_day{cutoff}.json"


def _build_from_params(name: str, params: dict, seed: int = SEED):
    model = build_models(seed)[name]
    model.set_params(**params)
    return model


def _fit_fold(name: str, model, X_tr, y_tr, X_va=None, y_va=None):
    """Fit one model on a training slice; boosted models early-stop on the slice's
    validation part (the models keep their best iteration for prediction)."""
    if X_va is not None and name == "xgboost":
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    elif X_va is not None and name == "lightgbm":
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb_early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
    else:
        model.fit(X_tr, y_tr)
    return model


def _cv_cell(name: str, params: dict, X_train, y_train,
             train_idx, val_idx) -> float:
    """One (hyperparameters, fold) cell: fit single-threaded, score the fold."""
    model = _build_from_params(name, params)
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=1)
    model = _fit_fold(name, model, X_train[train_idx], y_train[train_idx],
                      X_train[val_idx], y_train[val_idx])
    return float(f1_score(y_train[val_idx], model.predict(X_train[val_idx]),
                          average="macro"))


def _tune_one_model(name: str, grid: list[dict], X_train, y_train) -> dict:
    """Grid-search one model with stratified k-fold CV; all (params, fold) cells
    are evaluated in parallel across cores; returns the best entry."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=CV_SEED)
    splits = list(cv.split(X_train, y_train))
    best = None
    combos = list(ParameterGrid(grid))
    for i, params in enumerate(combos, start=1):
        scores = Parallel(n_jobs=N_JOBS, prefer="threads")(
            delayed(_cv_cell)(name, params, X_train, y_train, tr, va)
            for tr, va in splits
        )
        mean, std = float(np.mean(scores)), float(np.std(scores))
        if best is None or mean > best["cv_mean"]:
            best = {"params": {k: (list(v) if isinstance(v, tuple) else v)
                               for k, v in params.items()},
                    "cv_mean": mean, "cv_std": std}
        print(f"      [{name}] {i}/{len(combos)} "
              f"{str(params):55s} cv_macro_f1={mean:.4f} +- {std:.4f}")
    return best


def tune_models(root: Path, cutoff: int, mode: str, X_train, y_train) -> dict:
    """Return the six models with tuned hyperparameters, fitted on the full
    training split. Tuning runs once per (cutoff, mode); results are cached per
    model, so an interrupted run resumes from where it stopped."""
    cache_path = _cache_path(root, cutoff, mode)
    tuned = {}
    if cache_path.exists():
        tuned = json.loads(cache_path.read_text(encoding="utf-8"))
        tuned = {k: v for k, v in tuned.items() if k in GRIDS}
        if len(tuned) == len(GRIDS):
            print(f"    [tuning] loaded cached 5-fold CV results for Day {cutoff} "
                  f"{FEATURE_SET_NAMES[mode]}")
        else:
            print(f"    [tuning] resuming Day {cutoff} {FEATURE_SET_NAMES[mode]}: "
                  f"{len(tuned)}/{len(GRIDS)} models cached, tuning the rest")
    else:
        print(f"    [tuning] stratified 5-fold CV (macro-F1) on train only - "
              f"Day {cutoff} {FEATURE_SET_NAMES[mode]}")

    for name, grid in GRIDS.items():
        if name in tuned:
            continue
        tuned[name] = _tune_one_model(name, grid, X_train, y_train)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(tuned, indent=2), encoding="utf-8")

    _record_hyperparameters(root, cutoff, mode, tuned)

    models = {}
    for name in GRIDS:
        params = {k: tuple(v) if isinstance(v, list) else v
                  for k, v in tuned[name]["params"].items()}
        model = _build_from_params(name, params)
        if name in ("xgboost", "lightgbm"):
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train, y_train, test_size=FINAL_VAL_FRACTION,
                random_state=CV_SEED, stratify=y_train,
            )
            model = _fit_fold(name, model, X_fit, y_fit, X_val, y_val)
        else:
            model.fit(X_train, y_train)
        models[name] = model
        print(f"    [tuning] {name:20s} best {str(params):45s} "
              f"cv_macro_f1={tuned[name]['cv_mean']:.4f}")
    return models


def _record_hyperparameters(root: Path, cutoff: int, mode: str, tuned: dict) -> None:
    """Append the chosen parameters of this (cutoff, mode) to the tracked table."""
    path = root / "reports" / "tables" / "hyperparameters.csv"
    rows = [
        {
            "cutoff": cutoff,
            "feature_set": FEATURE_SET_NAMES[mode],
            "model": name,
            "params": json.dumps(tuned[name]["params"]),
            "cv_macro_f1_mean": round(tuned[name]["cv_mean"], 6),
            "cv_macro_f1_std": round(tuned[name]["cv_std"], 6),
        }
        for name in GRIDS
    ]
    if path.exists():
        table = pd.read_csv(path)
        table = table.loc[
            ~((table["cutoff"] == cutoff) & (table["feature_set"] == FEATURE_SET_NAMES[mode]))
        ]
        table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
    else:
        table = pd.DataFrame(rows)
    table = table.sort_values(["cutoff", "feature_set", "model"]).reset_index(drop=True)
    table.to_csv(path, index=False)
