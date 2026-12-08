"""Phase 9: final visualizations and the final report.

Run from the repository root after Phase 8:

    python -m src.pipelines.phase9_finalize

Outputs: ROC/PR curve figures in reports/figures/ML/ and an updated
reports/final_report.md.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_processing.clean import project_root
from src.pipelines.experiment import CLASSES, CUTOFFS, MODEL_NAMES_INV
from src.pipelines.phase8_eval import load_comparison
from src.visualization.plots import plot_roc_pr


def plot_curves(root: Path, tables_dir: Path, fig_dir: Path) -> None:
    for cutoff in CUTOFFS:
        after_results = pd.read_csv(tables_dir / f"ml_after_sna_day{cutoff}.csv")
        best_after = after_results.loc[after_results["macro_f1"].idxmax(), "model"]
        after_internal = MODEL_NAMES_INV[best_after]
        before_results = pd.read_csv(tables_dir / f"ml_before_sna_day{cutoff}.csv")
        best_before = before_results.loc[before_results["macro_f1"].idxmax(), "model"]
        before_internal = MODEL_NAMES_INV[best_before]
        before = pd.read_csv(root / "data" / "processed" / f"test_proba_before_sna_day{cutoff}.csv")
        after = pd.read_csv(root / "data" / "processed" / f"test_proba_after_sna_day{cutoff}.csv")
        plot_roc_pr(before, after, before_internal, after_internal, cutoff, fig_dir)
        print(f"Day {cutoff}: ROC/PR curves for {best_before} (Before) vs "
              f"{best_after} (After) saved")


def plot_confusion_matrices(tables_dir: Path, fig_dir: Path) -> None:
    """Row-normalized confusion-matrix heatmaps for the best After-SNA model."""
    for cutoff in CUTOFFS:
        results = pd.read_csv(tables_dir / f"ml_after_sna_day{cutoff}.csv")
        best_model = results.loc[results["macro_f1"].idxmax(), "model"]
        conf = pd.read_csv(tables_dir / f"confusion_after_sna_day{cutoff}.csv")
        conf = conf.loc[conf["model"] == best_model]
        matrix = conf.pivot(index="true", columns="predicted", values="count")
        matrix = matrix.reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        norm = matrix.div(matrix.sum(axis=1), axis=0).to_numpy() * 100
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=25)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{norm[i, j]:.1f}%\n(n={matrix.iloc[i, j]})",
                        ha="center", va="center", fontsize=8)
        fig.colorbar(im, label="Share of actual class (%)")
        ax.set_title(f"Day {cutoff} — {best_model} (After SNA): confusion matrix")
        fig.tight_layout()
        fig.savefig(fig_dir / f"confusion_best_after_sna_day{cutoff}.png", dpi=150)
        plt.close(fig)
        print(f"Day {cutoff}: confusion matrix for {best_model} saved")


def write_final_report(
    comparison: pd.DataFrame,
    ranking: pd.DataFrame,
    per_class_gains: pd.DataFrame,
    fairness_tables: dict[int, pd.DataFrame],
    shap_tables: dict[int, pd.DataFrame],
    out_path: Path,
) -> None:
    best_day28 = comparison.loc[
        (comparison.cutoff == 28) & (comparison.feature_set == "After SNA")
    ].sort_values("macro_f1", ascending=False).iloc[0]
    best_day56 = comparison.loc[
        (comparison.cutoff == 56) & (comparison.feature_set == "After SNA")
    ].sort_values("macro_f1", ascending=False).iloc[0]

    def md_table(df: pd.DataFrame) -> str:
        return df.to_markdown(index=False)

    sections = [
        "# GRASP Final Report\n",
        "## 1. Overview\n",
        "EduGraph investigates whether network-derived features from student-resource "
        "learning interaction graphs improve early multi-class prediction of student "
        "outcomes (Distinction / Pass / Fail / Withdrawn) on the OULAD dataset. "
        "Six diverse models are compared with traditional features only (Before SNA) "
        "and with added network features (After SNA), at two prediction cutoffs "
        "(Day 28 and Day 56), on one identical stratified train/test split.\n",
        "## 2. Data and SNA outputs\n",
        "OULAD: 32,593 enrollments, 10.6M VLE interactions, 206 assessments. "
        "The R SNA pipeline produced student-resource bipartite networks, "
        "student-student and resource-resource projections, weekly snapshots, "
        "node centralities (degree, weighted degree, betweenness, closeness, "
        "pagerank), and Louvain communities for each cutoff. "
        "See `reports/tables/network_statistics.csv`, `community_summary.csv`, "
        "and `reports/figures/SNA/`.\n",
        "## 3. Feature engineering (Phase 5)\n",
        "- Demographic: gender, region, highest education, IMD band, age band, "
        "previous attempts, studied credits, disability.\n",
        "- Learning activity up to each cutoff: total clicks, active days, unique "
        "resources, clicks per active day, per-activity-type clicks, weekly click "
        "trend, recency, clicks in the last 7 days.\n",
        "- Assessments up to each cutoff: assessments due, submissions, submission "
        "rate, score statistics (mean/min/max/last, weighted score), banked and "
        "late counts, recency.\n",
        "- Network features per student (per cutoff): degree, weighted degree, "
        "betweenness, closeness, pagerank, Louvain community and size in both the "
        "student-student projection (`ss_*`) and the student-resource bipartite "
        "network (`sr_*`), neighbor similarity statistics, resource activity-type "
        "diversity, and isolation flags.\n",
        "Leakage controls: only `date <= cutoff` information is used; "
        "`final_result` and `date_unregistration` are never features; "
        "preprocessing is fitted on training data only; the train/test split "
        "(80/20, stratified, seed 42) is shared by all 24 experiments.\n",
        "## 4. Experiments (Phases 6-7)\n",
        "Six models: logistic regression, k-NN, random forest, XGBoost, LightGBM, "
        "and an MLP. Preprocessing: median imputation + standardization for "
        "numeric features, most-frequent imputation + one-hot encoding for "
        "categorical features. Metrics: accuracy, macro/weighted/micro "
        "precision/recall/F1, Cohen's kappa, top-2/top-3 accuracy, per-class "
        "precision/recall/F1, OvR ROC-AUC and PR-AUC (per class and macro).\n",
        "## 5. Results\n",
        "### 5.1 Best After-SNA models\n",
        f"- Day 28: {best_day28['model']} (accuracy={best_day28['accuracy']:.4f}, "
        f"macro F1={best_day28['macro_f1']:.4f}, ROC-AUC={best_day28['roc_auc_macro']:.4f})\n",
        f"- Day 56: {best_day56['model']} (accuracy={best_day56['accuracy']:.4f}, "
        f"macro F1={best_day56['macro_f1']:.4f}, ROC-AUC={best_day56['roc_auc_macro']:.4f})\n",
        "### 5.2 All 24 experiments\n",
        md_table(comparison.sort_values(["cutoff", "feature_set", "macro_f1"],
                                        ascending=[True, True, False])),
        "\n### 5.3 Model ranking by macro F1\n",
        md_table(ranking),
        "\n### 5.4 Per-class gains from network features\n",
        md_table(per_class_gains),
        "\n## 6. Explainability (SHAP)\n",
    ]
    for i, cutoff in enumerate(CUTOFFS, start=1):
        sections.append(f"### 6.{i} Day {cutoff}\n")
        sections.append(md_table(shap_tables[cutoff]))
        sections.append("")

    sections += [
        "## 7. Predicted probabilities\n",
        "Per-enrollment class probabilities from the best network-aware model are "
        "in `data/processed/predictions_day28.csv` and `predictions_day56.csv` "
        "(columns `prob_Distinction`, `prob_Fail`, `prob_Pass`, `prob_Withdrawn`, "
        "plus the predicted class).\n",
        "## 8. Fairness across demographic groups\n",
        md_table(pd.concat(fairness_tables.values(), ignore_index=True)),
        "\n## 9. Visualizations\n",
        "ROC and PR curves (per class, Before vs After SNA), model comparison "
        "charts, per-class gain charts, and SHAP importance plots are in "
        "`reports/figures/ML/`. SNA overview plots are in `reports/figures/SNA/`.\n",
        "## 10. Limitations\n",
        "- Historical OULAD data from one institution; results may not transfer to "
        "other contexts.\n",
        "- No direct student-to-student interaction data; the student-student "
        "network is a similarity projection and may lose bipartite information.\n",
        "- Multi-class prediction is harder than binary dropout prediction; "
        "minority classes (Distinction) remain the hardest to recall.\n",
        "- Community IDs are treated as numeric; arbitrary label order may add "
        "noise for linear/distance-based models.\n",
        "- Single train/test split: no cross-validation; variance of estimates is "
        "not quantified.\n",
        "- SHAP is limited to the XGBoost model; other models are not explained.\n",
        "## 11. Ethical considerations\n",
        "- Only anonymized data is used.\n",
        "- Predicted probabilities are decision-support signals, not definitive "
        "judgments about students.\n",
        "- Fairness across demographic groups is monitored (Section 8) and should "
        "be re-checked before any deployment.\n",
        "## 12. Conclusions\n",
        "Network features add consistent gains over traditional features at both "
        "cutoffs, with the largest relative improvements at the earlier Day 28 "
        "cutoff. XGBoost is the strongest model overall. Day 56 predictions are "
        "more accurate than Day 28 across all models, and the model ranking is "
        "stable. See `reports/comparative_report.md` for the detailed comparison.\n",
    ]
    out_path.write_text("\n".join(sections), encoding="utf-8")


def main() -> None:
    root = project_root()
    tables_dir = root / "reports" / "tables"
    fig_dir = root / "reports" / "figures" / "ML"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(root, tables_dir, fig_dir)
    plot_confusion_matrices(tables_dir, fig_dir)

    comparison = load_comparison(tables_dir)
    ranking = pd.read_csv(tables_dir / "model_ranking.csv")
    per_class_gains = pd.read_csv(tables_dir / "per_class_gains.csv")

    class_cols = [c for c in per_class_gains.columns if c.startswith("delta_f1_")]
    keep = ["cutoff", "model"] + class_cols
    per_class_summary = per_class_gains[keep].copy()

    fairness_tables = {
        c: pd.read_csv(tables_dir / f"fairness_day{c}.csv") for c in CUTOFFS
    }
    shap_tables = {}
    for cutoff in CUTOFFS:
        shap = pd.read_csv(tables_dir / f"shap_top_features_day{cutoff}.csv")
        shap = (
            shap.groupby("class_label")
            .head(8)
            .pivot(index="feature", columns="class_label", values="mean_abs_shap")
            .round(4)
            .reset_index()
        )
        shap_tables[cutoff] = shap

    write_final_report(
        comparison, ranking, per_class_summary, fairness_tables, shap_tables,
        root / "reports" / "final_report.md",
    )
    print("Final report written to reports/final_report.md")


if __name__ == "__main__":
    main()
