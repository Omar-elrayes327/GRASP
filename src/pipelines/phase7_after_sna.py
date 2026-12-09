"""Phase 7: network-aware ML — traditional + network features (After SNA),
plus the graph convolutional network (GCN) on the student-resource graph.

Run from the repository root (after Phase 5):

    python -m src.pipelines.phase7_after_sna
"""

import numpy as np
import pandas as pd

from src.data_processing.clean import KEY_COLS, project_root
from src.data_processing.split import SPLIT_COL
from src.evaluation.metrics import confusion_table
from src.models.gnn import train_and_evaluate, tune_gcn
from src.pipelines.experiment import CLASSES, CUTOFFS, MODEL_NAMES, run_experiment
from src.pipelines.export_models import save_gcn_bundle


def integrate_gcn(root, cutoff: int) -> None:
    """Tune (once, cached) and train the GCN, appending results to the After-SNA tables."""
    tune_gcn(root)  # no-op when the tuned config is already cached
    print(f"    [gcn] building student-resource graph for Day {cutoff}...")
    out = train_and_evaluate(root, cutoff)
    metrics = out["metrics"]
    name = MODEL_NAMES["gcn"]
    bundle_path = save_gcn_bundle(root, cutoff, out, metrics)
    print(f"    [gcn] bundle saved to {bundle_path}")

    tables_dir = root / "reports" / "tables"
    results_path = tables_dir / f"ml_after_sna_day{cutoff}.csv"
    results = pd.read_csv(results_path)
    results = results.loc[results["model"] != name]  # idempotent: replace old GCN row
    results = pd.concat(
        [results, pd.DataFrame([{"model": name, **metrics}])], ignore_index=True
    )
    results.to_csv(results_path, index=False)

    conf_path = tables_dir / f"confusion_after_sna_day{cutoff}.csv"
    conf = pd.read_csv(conf_path)
    conf = conf.loc[conf["model"] != name]
    gcn_conf = confusion_table(out["y_test_labels"], out["y_pred_labels"], CLASSES)
    gcn_conf.insert(0, "model", name)
    conf = pd.concat([conf, gcn_conf], ignore_index=True)
    conf.to_csv(conf_path, index=False)

    proba_path = root / "data" / "processed" / f"test_proba_after_sna_day{cutoff}.csv"
    proba = pd.read_csv(proba_path)
    proba = proba[[c for c in proba.columns if not c.startswith("gcn__")]]
    for i, cls in enumerate(CLASSES):
        proba[f"gcn__{cls}"] = out["test_proba"][:, i]
    proba.to_csv(proba_path, index=False)

    if "cv_macro_f1" in results.columns:
        best_name = results.loc[results["cv_macro_f1"].idxmax(), "model"]
    else:
        best_name = results.loc[results["macro_f1"].idxmax(), "model"]
    if best_name == name:
        features = pd.read_csv(root / "data" / "processed" / f"features_day{cutoff}.csv")
        predictions = features[KEY_COLS + [SPLIT_COL, "final_result"]].copy()
        predictions["model"] = name
        for i, cls in enumerate(CLASSES):
            predictions[f"prob_{cls}"] = out["all_proba"][:, i]
        predictions["predicted"] = np.asarray(CLASSES)[out["all_proba"].argmax(axis=1)]
        predictions.to_csv(
            root / "data" / "processed" / f"predictions_day{cutoff}.csv", index=False
        )
        print(f"    [gcn] new best model: {name} (macro_f1={metrics['macro_f1']:.4f}); "
              "predictions updated")
    else:
        print(f"    [gcn] {name} macro_f1={metrics['macro_f1']:.4f} "
              f"(best remains {best_name})")
    graph = out["graph"]
    print(f"    [gcn] graph: {graph['n_students']} students + {graph['n_resources']} "
          f"resources, {graph['edges']} edges, hidden={graph['hidden']}, "
          f"epochs={graph['epochs']}")


def main() -> None:
    root = project_root()
    for cutoff in CUTOFFS:
        print(f"=== Day {cutoff} After SNA (traditional + network features + GCN) ===")
        run_experiment(root, cutoff, mode="network")
        integrate_gcn(root, cutoff)
        results = pd.read_csv(root / "reports" / "tables" / f"ml_after_sna_day{cutoff}.csv")
        print(results[["model", "accuracy", "macro_f1", "weighted_f1",
                       "roc_auc_macro", "pr_auc_macro"]].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
