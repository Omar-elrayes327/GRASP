"""Multi-class evaluation metrics used across all ML experiments."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize

from src.data_processing.split import SEED

np.random.seed(SEED)


def evaluate(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray,
             classes: list[str]) -> dict:
    """Full metric suite for one model on one cutoff.

    ``y_proba`` columns must follow ``classes`` order.
    """
    y_bin = label_binarize(y_true, classes=classes)
    metrics: dict = {
        "accuracy": accuracy_score(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "top2_accuracy": top_k_accuracy_score(y_true, y_proba, k=2, labels=classes),
        "top3_accuracy": top_k_accuracy_score(y_true, y_proba, k=3, labels=classes),
    }
    for average in ("macro", "weighted"):
        metrics[f"{average}_precision"] = precision_score(y_true, y_pred, average=average, labels=classes)
        metrics[f"{average}_recall"] = recall_score(y_true, y_pred, average=average, labels=classes)
        metrics[f"{average}_f1"] = f1_score(y_true, y_pred, average=average, labels=classes)
    metrics["micro_f1"] = f1_score(y_true, y_pred, average="micro", labels=classes)

    roc_aucs, pr_aucs = [], []
    for i, cls in enumerate(classes):
        metrics[f"roc_auc_{cls}"] = roc_auc_score(y_bin[:, i], y_proba[:, i])
        metrics[f"pr_auc_{cls}"] = average_precision_score(y_bin[:, i], y_proba[:, i])
        roc_aucs.append(metrics[f"roc_auc_{cls}"])
        pr_aucs.append(metrics[f"pr_auc_{cls}"])
        mask = y_true == cls
        if mask.any():
            pred_cls = np.asarray(y_pred) == cls
            metrics[f"precision_{cls}"] = precision_score(mask, pred_cls, zero_division=0)
            metrics[f"recall_{cls}"] = recall_score(mask, pred_cls, zero_division=0)
            metrics[f"f1_{cls}"] = f1_score(mask, pred_cls, zero_division=0)
    metrics["roc_auc_macro"] = float(np.mean(roc_aucs))
    metrics["pr_auc_macro"] = float(np.mean(pr_aucs))
    return metrics


def confusion_table(y_true: pd.Series, y_pred: np.ndarray, classes: list[str]) -> pd.DataFrame:
    table = pd.crosstab(
        pd.Series(y_true, name="true"),
        pd.Series(y_pred, name="predicted"),
        dropna=False,
    ).reindex(index=classes, columns=classes, fill_value=0)
    return table.stack().rename("count").reset_index()
