"""Persist the best trained models to artifacts/models/ as reusable bundles.

Run from the repository root after Phase 7:

    python -m src.pipelines.export_models

For each cutoff (28, 56) and feature mode (traditional, network), retrains the
model that achieved the best macro-F1 in the saved experiment tables on the
identical train split, and writes a joblib bundle containing the fitted
preprocessor, the fitted model, feature columns, class labels and the recorded
metrics. A manifest.csv lists every bundle. The directory contents are
gitignored by design (big binary artifacts are not tracked).
"""

from datetime import datetime, timezone

import joblib
import pandas as pd

from src.data_processing.clean import project_root
from src.models.baselines import build_models
from src.pipelines.experiment import CLASSES, CUTOFFS, MODEL_NAMES, MODE_FILE_NAMES, prepare_experiment

FEATURE_SET_NAMES = {"traditional": "Before SNA", "network": "After SNA"}


def export_best_models(root) -> pd.DataFrame:
    models_dir = root / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cutoff in CUTOFFS:
        for mode, file_name in MODE_FILE_NAMES.items():
            results = pd.read_csv(root / "reports" / "tables" / f"{file_name}_day{cutoff}.csv")
            best_name = results.loc[results["macro_f1"].idxmax(), "model"]
            best_metrics = results.loc[results["macro_f1"].idxmax()].to_dict()

            prepared = prepare_experiment(root, cutoff, mode)
            model = build_models()[best_name].fit(prepared["X_train"], prepared["y_train"])

            bundle_path = models_dir / f"best_{mode}_day{cutoff}.joblib"
            joblib.dump(
                {
                    "cutoff": cutoff,
                    "feature_set": FEATURE_SET_NAMES[mode],
                    "model_name": best_name,
                    "classes": CLASSES,
                    "feature_cols": prepared["feature_cols"],
                    "preprocessor": prepared["preprocessor"],
                    "model": model,
                    "metrics": best_metrics,
                    "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
                bundle_path,
            )
            size_mb = bundle_path.stat().st_size / 1e6
            rows.append(
                {
                    "cutoff": cutoff,
                    "feature_set": FEATURE_SET_NAMES[mode],
                    "model": MODEL_NAMES[best_name],
                    "model_internal": best_name,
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

    manifest = pd.DataFrame(rows)
    manifest.to_csv(models_dir / "manifest.csv", index=False)
    print(f"Manifest written to {models_dir / 'manifest.csv'}")
    return manifest


def main() -> None:
    root = project_root()
    export_best_models(root)


if __name__ == "__main__":
    main()
