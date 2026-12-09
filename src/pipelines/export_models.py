"""Persist the best trained models to artifacts/models/ as reusable bundles.

Run from the repository root after Phase 7:

    python -m src.pipelines.export_models

For each cutoff (28, 56) and feature mode (traditional, network), re-fits the
model that achieved the best macro-F1 in the saved experiment tables (using its
tuned hyperparameters from the Phase 6/7 tuning cache) on the identical train
split, and writes a joblib bundle containing the fitted preprocessor, the
fitted model, feature columns, class labels and the recorded metrics. The GCN
bundles saved by Phase 7 are registered in the manifest as well (without
retraining). A manifest.csv lists every bundle. The directory contents are
gitignored by design (big binary artifacts are not tracked).
"""

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.data_processing.clean import project_root
from src.models.gnn import train_and_evaluate
from src.models.tuning import tune_models
from src.pipelines.experiment import (
    CLASSES,
    CUTOFFS,
    MODEL_NAMES,
    MODEL_NAMES_INV,
    MODE_FILE_NAMES,
    prepare_experiment,
)

FEATURE_SET_NAMES = {"traditional": "Before SNA", "network": "After SNA"}
MODE_BUNDLE_NAMES = {"traditional": "best_before_sna", "network": "best_after_sna"}


def _saved_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def gcn_bundle_dict(cutoff: int, out: dict, metrics: dict) -> dict:
    return {
        "cutoff": cutoff,
        "feature_set": FEATURE_SET_NAMES["network"],
        "model_name": "gcn",
        "classes": CLASSES,
        "feature_cols": out["feature_cols"],
        "preprocessor": out["preprocessor"],
        "model_state": out["model"].state_dict(),
        "gcn_kwargs": {k: out["graph"][k] for k in ("in_dim", "hidden", "dropout")},
        "graph": out["graph"],
        "metrics": metrics,
        "saved_at": _saved_at(),
    }


def save_gcn_bundle(root: Path, cutoff: int, out: dict, metrics: dict) -> Path:
    """Persist a freshly trained GCN (called by Phase 7 so training runs once)."""
    models_dir = root / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / f"gcn_day{cutoff}.joblib"
    joblib.dump(gcn_bundle_dict(cutoff, out, metrics), bundle_path)
    return bundle_path


def export_best_models(root) -> pd.DataFrame:
    models_dir = root / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cutoff in CUTOFFS:
        for mode, file_name in MODE_FILE_NAMES.items():
            results = pd.read_csv(root / "reports" / "tables" / f"{file_name}_day{cutoff}.csv")
            best_idx = results["macro_f1"].idxmax()
            best_name = results.loc[best_idx, "model"]
            best_metrics = results.loc[best_idx].to_dict()
            internal = MODEL_NAMES_INV[best_name]

            if internal == "gcn":
                out = train_and_evaluate(root, cutoff, mode)
                bundle_path = save_gcn_bundle(root, cutoff, out, best_metrics)
            else:
                prepared = prepare_experiment(root, cutoff, mode)
                tuned = tune_models(root, cutoff, mode,
                                    prepared["X_train"], prepared["y_train"])
                model = tuned[internal]
                bundle_path = models_dir / f"{internal}_{MODE_BUNDLE_NAMES[mode]}_day{cutoff}.joblib"
                joblib.dump(
                    {
                        "cutoff": cutoff,
                        "feature_set": FEATURE_SET_NAMES[mode],
                        "model_name": internal,
                        "classes": CLASSES,
                        "feature_cols": prepared["feature_cols"],
                        "preprocessor": prepared["preprocessor"],
                        "model": model,
                        "metrics": best_metrics,
                        "saved_at": _saved_at(),
                    },
                    bundle_path,
                )

            size_mb = bundle_path.stat().st_size / 1e6
            rows.append(
                {
                    "cutoff": cutoff,
                    "feature_set": FEATURE_SET_NAMES[mode],
                    "model": best_name,
                    "model_internal": internal,
                    "accuracy": best_metrics["accuracy"],
                    "macro_f1": best_metrics["macro_f1"],
                    "roc_auc_macro": best_metrics["roc_auc_macro"],
                    "file": bundle_path.name,
                    "size_mb": round(size_mb, 2),
                }
            )
            print(f"Day {cutoff} {FEATURE_SET_NAMES[mode]}: {best_name} "
                  f"(macro_f1={best_metrics['macro_f1']:.4f}) -> {bundle_path.name} "
                  f"({size_mb:.2f} MB)")

    # GCN bundles are saved by Phase 7; register them here too (they are
    # trained once and never retrained, unlike the tabular best models).
    for cutoff in CUTOFFS:
        gcn_path = models_dir / f"gcn_day{cutoff}.joblib"
        if gcn_path.exists() and not any(r["file"] == gcn_path.name for r in rows):
            results = pd.read_csv(
                root / "reports" / "tables" / f"ml_after_sna_day{cutoff}.csv"
            )
            gcn_row = results.loc[results["model"] == MODEL_NAMES["gcn"]].iloc[0]
            size_mb = gcn_path.stat().st_size / 1e6
            rows.append(
                {
                    "cutoff": cutoff,
                    "feature_set": FEATURE_SET_NAMES["network"],
                    "model": gcn_row["model"],
                    "model_internal": "gcn",
                    "accuracy": gcn_row["accuracy"],
                    "macro_f1": gcn_row["macro_f1"],
                    "roc_auc_macro": gcn_row["roc_auc_macro"],
                    "file": gcn_path.name,
                    "size_mb": round(size_mb, 2),
                }
            )
            print(f"Day {cutoff} After SNA: GCN bundle registered "
                  f"(macro_f1={gcn_row['macro_f1']:.4f}) -> {gcn_path.name}")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(models_dir / "manifest.csv", index=False)
    print(f"Manifest written to {models_dir / 'manifest.csv'}")
    return manifest


def main() -> None:
    root = project_root()
    export_best_models(root)


if __name__ == "__main__":
    main()
