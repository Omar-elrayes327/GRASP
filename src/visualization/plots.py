"""Final visualizations for Phase 8/9 (ROC/PR curves, comparisons, SHAP)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.pipelines.experiment import CLASSES, MODEL_NAMES

BEFORE_STYLE = {"linestyle": "--", "color": "#8C8C8C"}
AFTER_STYLE = {"linestyle": "-", "color": "#C0392B"}


def plot_roc_pr(
    before: pd.DataFrame,
    after: pd.DataFrame,
    before_model: str,
    after_model: str,
    cutoff: int,
    out_dir: Path,
) -> None:
    """Per-class ROC and PR curves for the best Before- vs best After-SNA model."""
    y_bin = label_binarize(before["final_result"], classes=CLASSES)
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for i, (ax, cls) in enumerate(zip(axes.ravel(), CLASSES)):
            y = y_bin[:, i]
            for label, table, style, model in (
                ("Before SNA", before, BEFORE_STYLE, before_model),
                ("After SNA", after, AFTER_STYLE, after_model),
            ):
                proba = table[f"{model}__{cls}"].to_numpy()
                model_label = MODEL_NAMES.get(model, model)
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y, proba)
                    ax.plot(fpr, tpr, lw=2,
                            label=f"{model_label} ({label}, AUC={auc(fpr, tpr):.3f})",
                            **style)
                    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
                    ax.set_xlabel("False positive rate")
                    ax.set_ylabel("True positive rate")
                else:
                    precision, recall, _ = precision_recall_curve(y, proba)
                    ax.plot(recall, precision, lw=2,
                            label=f"{model_label} ({label}, "
                                  f"AP={average_precision_score(y, proba):.3f})",
                            **style)
                    ax.set_xlabel("Recall")
                    ax.set_ylabel("Precision")
            ax.set_title(f"{cls}")
            ax.legend(fontsize=8, loc="best")
        fig.suptitle(
            f"Day {cutoff} — {MODEL_NAMES.get(before_model, before_model)} (Before) vs "
            f"{MODEL_NAMES.get(after_model, after_model)} (After): {kind.upper()}",
            y=1.0,
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"{kind}_curves_day{cutoff}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_model_comparison(comparison: pd.DataFrame, metric: str, out_dir: Path) -> None:
    for cutoff in (28, 56):
        sub = comparison.loc[comparison["cutoff"] == cutoff]
        pivot = sub.pivot(index="model", columns="feature_set", values=metric)
        ax = pivot.plot(kind="bar", figsize=(10, 5), rot=15,
                        color=[BEFORE_STYLE["color"], AFTER_STYLE["color"]])
        ax.set_title(f"Day {cutoff}: {metric} — Before vs After SNA")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_ylim(0, pivot.max().max() * 1.2)
        ax.legend(title="Feature set")
        ax.grid(axis="y", alpha=0.3)
        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(out_dir / f"comparison_{metric}_day{cutoff}.png", dpi=150)
        plt.close(fig)


def plot_class_gains(per_class_gains: pd.DataFrame, out_dir: Path) -> None:
    for cutoff in (28, 56):
        sub = per_class_gains.loc[per_class_gains["cutoff"] == cutoff]
        melt = sub.melt(
            id_vars=["model"], value_vars=[f"delta_f1_{c}" for c in CLASSES],
            var_name="class_label", value_name="delta_f1",
        )
        melt["class_label"] = melt["class_label"].str.replace("delta_f1_", "")
        pivot = melt.pivot(index="class_label", columns="model", values="delta_f1")
        ax = pivot.plot(kind="bar", figsize=(10, 5), rot=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"Day {cutoff}: per-class F1 gain from network features")
        ax.set_ylabel("Delta macro F1 (After - Before)")
        ax.grid(axis="y", alpha=0.3)
        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(out_dir / f"class_gains_day{cutoff}.png", dpi=150)
        plt.close(fig)


def plot_shap_bars(tables: dict[str, pd.DataFrame], cutoff: int, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, cls in zip(axes.ravel(), CLASSES):
        table = tables[cls].sort_values("mean_abs_shap").tail(12)
        ax.barh(table["feature"], table["mean_abs_shap"], color="#2C7FB8")
        ax.set_title(cls)
        ax.set_xlabel("Mean |SHAP|")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"Day {cutoff}: top features by mean |SHAP| (XGBoost, network-aware)")
    fig.tight_layout()
    fig.savefig(out_dir / f"shap_importance_day{cutoff}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
