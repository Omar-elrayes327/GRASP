"""Fairness analysis across demographic groups (Phase 8.6)."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
)
from sklearn.preprocessing import label_binarize

FAIRNESS_GROUPS = ["gender", "disability", "age_band", "imd_band"]


def _safe_pr_auc(y_bin: np.ndarray, y_proba: np.ndarray) -> float:
    values = []
    for i in range(y_bin.shape[1]):
        if y_bin[:, i].sum() == 0:
            continue
        values.append(average_precision_score(y_bin[:, i], y_proba[:, i]))
    return float(np.mean(values)) if values else np.nan


def group_fairness(
    test: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    group_vars: list[str] = FAIRNESS_GROUPS,
) -> pd.DataFrame:
    """Per-group accuracy, macro F1, and macro PR-AUC on the test split."""
    y_bin = label_binarize(test["final_result"], classes=classes)
    rows = []
    for var in group_vars:
        for group_value, sub in test.groupby(var, dropna=False, sort=False):
            idx = sub.index.to_numpy()
            y_true = sub["final_result"].to_numpy()
            y_pred_group = np.asarray(y_pred)[idx]
            rows.append(
                {
                    "group_var": var,
                    "group": group_value,
                    "n": len(sub),
                    "accuracy": accuracy_score(y_true, y_pred_group),
                    "macro_f1": f1_score(
                        y_true, y_pred_group, average="macro",
                        labels=classes, zero_division=0,
                    ),
                    "pr_auc_macro": _safe_pr_auc(y_bin[idx], y_proba[idx]),
                }
            )
    return pd.DataFrame(rows)
