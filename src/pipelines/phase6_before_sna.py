"""Phase 6: ML baseline on traditional features (Before SNA).

Run from the repository root (after Phase 5):

    python -m src.pipelines.phase6_before_sna
"""

from src.data_processing.clean import project_root
from src.pipelines.experiment import CUTOFFS, run_experiment


def main() -> None:
    root = project_root()
    for cutoff in CUTOFFS:
        print(f"=== Day {cutoff} baseline (traditional features only) ===")
        results = run_experiment(root, cutoff, mode="traditional")
        print(results[["model", "accuracy", "macro_f1", "weighted_f1",
                       "roc_auc_macro", "pr_auc_macro"]].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
