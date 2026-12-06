"""Phase 7: network-aware ML — traditional + network features (After SNA).

Run from the repository root (after Phase 5):

    python -m src.pipelines.ml_network
"""

from src.data_processing.clean import project_root
from src.pipelines.experiment import CUTOFFS, run_experiment


def main() -> None:
    root = project_root()
    for cutoff in CUTOFFS:
        print(f"=== Day {cutoff} network-aware (traditional + network features) ===")
        results = run_experiment(root, cutoff, mode="network")
        print(results[["model", "accuracy", "macro_f1", "weighted_f1",
                       "roc_auc_macro", "pr_auc_macro"]].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
