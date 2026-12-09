"""Fairness analysis across demographic groups (Phase 8.6)."""

import numpy as np
import pandas as pd
from scipy import stats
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


def compute_disparity_metrics(
    test: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    group_vars: list[str] = FAIRNESS_GROUPS,
) -> pd.DataFrame:
    """Compute fairness disparity metrics: demographic parity, equalized odds.

    For each group variable, computes:
    - Demographic parity: difference in prediction rates across groups
    - Equalized odds: difference in TPR/FPR across groups for each class
    - Statistical significance: p-value from chi-squared test
    """
    rows = []
    for var in group_vars:
        groups = test.groupby(var, dropna=False, sort=False)
        group_names = list(groups.groups.keys())
        n_groups = len(group_names)
        if n_groups < 2:
            continue

        for cls in classes:
            cls_idx = np.where(np.asarray(test["final_result"]) == cls)[0]
            y_true_cls = np.isin(test["final_result"].to_numpy(), [cls])
            y_pred_cls = np.isin(y_pred, [cls])

            tpr_by_group = []
            fpr_by_group = []
            pred_rate_by_group = []
            group_sizes = []

            for group_value, sub in groups:
                idx = sub.index.to_numpy()
                y_true_g = y_true_cls[idx]
                y_pred_g = y_pred_cls[idx]

                pos_mask = y_true_g
                neg_mask = ~y_true_g

                tpr = y_pred_g[pos_mask].mean() if pos_mask.any() else 0.0
                fpr = y_pred_g[neg_mask].mean() if neg_mask.any() else 0.0
                pred_rate = y_pred_g.mean()

                tpr_by_group.append(tpr)
                fpr_by_group.append(fpr)
                pred_rate_by_group.append(pred_rate)
                group_sizes.append(len(idx))

            tpr_by_group = np.array(tpr_by_group)
            fpr_by_group = np.array(fpr_by_group)
            pred_rate_by_group = np.array(pred_rate_by_group)

            pred_counts = np.array([
                y_pred_cls[test.index.isin(groups.groups[g])].sum()
                for g in group_names
            ])
            total_counts = np.array([len(groups.groups[g]) for g in group_names])
            if len(pred_counts) >= 2:
                contingency = np.array([pred_counts, total_counts - pred_counts])
                chi2, p_value = stats.chi2_contingency(contingency)[:2]
            else:
                chi2, p_value = np.nan, np.nan

            rows.append({
                "group_var": var,
                "class": cls,
                "n_groups": n_groups,
                "demographic_parity_gap": float(pred_rate_by_group.max() - pred_rate_by_group.min()),
                "tpr_gap": float(tpr_by_group.max() - tpr_by_group.min()),
                "fpr_gap": float(fpr_by_group.max() - fpr_by_group.min()),
                "chi2": float(chi2) if not np.isnan(chi2) else np.nan,
                "p_value": float(p_value) if not np.isnan(p_value) else np.nan,
                "significant_005": bool(p_value < 0.05) if not np.isnan(p_value) else False,
            })

    return pd.DataFrame(rows)
