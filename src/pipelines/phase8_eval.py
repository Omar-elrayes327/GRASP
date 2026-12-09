"""Phase 8: Before vs After SNA comparison, SHAP, fairness, comparative report.

Run from the repository root after Phases 6 and 7:

    python -m src.pipelines.phase8_eval

Outputs (reports/tables/): experiment_comparison.csv, sna_gains.csv,
per_class_gains.csv, model_ranking.csv, shap_top_features_day*.csv,
fairness_day*.csv; figures in reports/figures/ML/; and
reports/comparative_report.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.clean import KEY_COLS, project_root
from src.evaluation.explain import shap_importance, shap_top_features_csv
from src.evaluation.fairness import compute_disparity_metrics, group_fairness
from src.evaluation.gcn_explain import gcn_feature_saliency, gcn_saliency_csv
from src.models.tuning import tune_models
from src.pipelines.experiment import CLASSES, CUTOFFS, MODEL_NAMES_INV, prepare_experiment
from src.visualization.plots import plot_class_gains, plot_model_comparison, plot_shap_bars

KEY_METRICS = [
    "accuracy", "macro_f1", "weighted_f1", "micro_f1", "cohen_kappa",
    "roc_auc_macro", "pr_auc_macro", "top2_accuracy", "top3_accuracy",
]
SHAP_SAMPLE = 2000


def load_comparison(tables_dir: Path) -> pd.DataFrame:
    frames = []
    for mode, file_name, feature_set in (
        ("traditional", "ml_before_sna", "Before SNA"),
        ("network", "ml_after_sna", "After SNA"),
    ):
        for cutoff in CUTOFFS:
            frame = pd.read_csv(tables_dir / f"{file_name}_day{cutoff}.csv")
            frame["cutoff"] = cutoff
            frame["feature_set"] = feature_set
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def compute_gains(comparison: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for cutoff in CUTOFFS:
        for model in comparison["model"].unique():
            before = comparison.loc[
                (comparison.cutoff == cutoff)
                & (comparison.feature_set == "Before SNA")
                & (comparison.model == model)
            ]
            after = comparison.loc[
                (comparison.cutoff == cutoff)
                & (comparison.feature_set == "After SNA")
                & (comparison.model == model)
            ]
            if before.empty or after.empty:
                continue  # graph-only models (e.g. GCN) have no Before-SNA run
            before = before.iloc[0]
            after = after.iloc[0]
            row = {"cutoff": cutoff, "model": model}
            for metric in metrics:
                row[f"before_{metric}"] = before[metric]
                row[f"after_{metric}"] = after[metric]
                row[f"delta_{metric}"] = after[metric] - before[metric]
            rows.append(row)
    return pd.DataFrame(rows)


def run_shap(root: Path, tables_dir: Path, fig_dir: Path) -> None:
    for cutoff in CUTOFFS:
        prepared = prepare_experiment(root, cutoff, "network")
        tuned = tune_models(root, cutoff, "network",
                            prepared["X_train"], prepared["y_train"])
        for model_key in ("xgboost", "lightgbm"):
            model = tuned[model_key]
            sample = prepared["X_test"][:SHAP_SAMPLE]
            tables = shap_importance(model, sample, prepared["feature_names"])
            suffix = f"_{model_key}" if model_key != "xgboost" else ""
            shap_top_features_csv(
                tables,
                tables_dir / f"shap_top_features_day{cutoff}{suffix}.csv",
            )
            if model_key == "xgboost":
                plot_shap_bars(tables, cutoff, fig_dir)
            top5 = {cls: ", ".join(t["feature"].head(5)) for cls, t in tables.items()}
            print(f"Day {cutoff} SHAP ({model_key}) top-5: {top5}")


def run_fairness(root: Path, tables_dir: Path) -> None:
    for cutoff in CUTOFFS:
        results = pd.read_csv(tables_dir / f"ml_after_sna_day{cutoff}.csv")
        best_model = results.loc[results["macro_f1"].idxmax(), "model"]
        proba = pd.read_csv(root / "data" / "processed" / f"test_proba_after_sna_day{cutoff}.csv")
        best_internal = MODEL_NAMES_INV[best_model]
        proba_cols = [f"{best_internal}__{cls}" for cls in CLASSES]
        y_proba = proba[proba_cols].to_numpy()
        y_pred = np.asarray(CLASSES)[y_proba.argmax(axis=1)]

        features = pd.read_csv(root / "data" / "processed" / f"features_day{cutoff}.csv")
        test = features.loc[features["split"] == "test"].reset_index(drop=True)
        merged = test.merge(proba[KEY_COLS + proba_cols], on=KEY_COLS, how="left")
        fairness = group_fairness(merged, y_pred, y_proba, CLASSES)
        fairness.insert(0, "cutoff", cutoff)
        fairness.insert(1, "model", best_model)
        fairness.to_csv(tables_dir / f"fairness_day{cutoff}.csv", index=False)

        disparity = compute_disparity_metrics(merged, y_pred, y_proba, CLASSES)
        disparity.insert(0, "cutoff", cutoff)
        disparity.insert(1, "model", best_model)
        disparity.to_csv(tables_dir / f"fairness_disparity_day{cutoff}.csv", index=False)

        sig = disparity.loc[disparity["significant_005"]]
        print(f"Day {cutoff} fairness ({best_model}): "
              f"{len(sig)} significant disparities at p<0.05")
        if not sig.empty:
            for _, row in sig.iterrows():
                print(f"  {row['group_var']}/{row['class']}: "
                      f"DP gap={row['demographic_parity_gap']:.3f}, "
                      f"TPR gap={row['tpr_gap']:.3f}, p={row['p_value']:.4f}")


def write_comparative_report(
    comparison: pd.DataFrame,
    gains: pd.DataFrame,
    per_class_gains: pd.DataFrame,
    ranking: pd.DataFrame,
    tables_dir: Path,
) -> None:
    sections = [
        "# Comparative Report: Before SNA vs After SNA\n",
        "Comparison of the six models on traditional features only (Before SNA) "
        "versus traditional + network features (After SNA), plus the GCN on the "
        "student-resource graph, on the identical stratified train/test split, "
        "at both cutoffs.\n",
        "## 1. All experiments\n",
        comparison.sort_values(["cutoff", "feature_set", "macro_f1"], ascending=[True, True, False])
        .to_markdown(index=False),
        "\n## 2. Metric gains from network features (After - Before)\n",
        gains.to_markdown(index=False),
        "\n## 3. Per-class gains (F1 and PR-AUC)\n",
        per_class_gains.to_markdown(index=False),
        "\n## 4. Model ranking (by macro F1)\n",
        ranking.to_markdown(index=False),
        "\n## 5. SHAP and fairness\n",
        "Top SHAP features per class are in `reports/tables/shap_top_features_day*.csv` "
        "with figures in `reports/figures/ML/`. Demographic fairness metrics are in "
        "`reports/tables/fairness_day*.csv`.\n",
    ]
    (tables_dir.parent / "comparative_report.md").write_text(
        "\n".join(sections), encoding="utf-8"
    )


def run_gcn_explain(root: Path, tables_dir: Path) -> None:
    for cutoff in CUTOFFS:
        print(f"Day {cutoff} GCN saliency (gradient-based)...")
        tables = gcn_feature_saliency(root, cutoff)
        gcn_saliency_csv(tables, tables_dir / f"gcn_saliency_day{cutoff}.csv")
        top5 = {cls: ", ".join(t["feature"].head(5)) for cls, t in tables.items()}
        print(f"  top-5: {top5}")


def main() -> None:
    root = project_root()
    tables_dir = root / "reports" / "tables"
    fig_dir = root / "reports" / "figures" / "ML"
    fig_dir.mkdir(parents=True, exist_ok=True)

    comparison = load_comparison(tables_dir)
    comparison.to_csv(tables_dir / "experiment_comparison.csv", index=False)

    gains = compute_gains(comparison, KEY_METRICS)
    gains.to_csv(tables_dir / "sna_gains.csv", index=False)

    class_metrics = []
    for cls in CLASSES:
        class_metrics += [f"f1_{cls}", f"pr_auc_{cls}", f"roc_auc_{cls}"]
    per_class_gains = compute_gains(comparison, class_metrics)
    per_class_gains.to_csv(tables_dir / "per_class_gains.csv", index=False)

    ranking = comparison.copy()
    ranking["rank_macro_f1"] = ranking.groupby(["cutoff", "feature_set"])["macro_f1"].rank(
        ascending=False
    ).astype(int)
    ranking["rank_accuracy"] = ranking.groupby(["cutoff", "feature_set"])["accuracy"].rank(
        ascending=False
    ).astype(int)
    ranking = ranking[
        ["cutoff", "feature_set", "model", "accuracy", "macro_f1", "roc_auc_macro",
         "rank_macro_f1", "rank_accuracy"]
    ].sort_values(["cutoff", "feature_set", "rank_macro_f1"])
    ranking.to_csv(tables_dir / "model_ranking.csv", index=False)

    print("=== Gains (delta macro_f1, After - Before) ===")
    print(gains[["cutoff", "model", "delta_macro_f1", "delta_roc_auc_macro", "delta_pr_auc_macro"]]
          .to_string(index=False))
    print("\n=== Ranking ===")
    print(ranking.to_string(index=False))

    run_shap(root, tables_dir, fig_dir)
    run_gcn_explain(root, tables_dir)
    run_fairness(root, tables_dir)

    plot_model_comparison(comparison, "macro_f1", fig_dir)
    plot_model_comparison(comparison, "roc_auc_macro", fig_dir)
    plot_class_gains(per_class_gains, fig_dir)

    write_comparative_report(comparison, gains, per_class_gains, ranking, tables_dir)
    print("\nComparative report written to reports/comparative_report.md")


if __name__ == "__main__":
    main()
