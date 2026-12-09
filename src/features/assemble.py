"""Phase 5: assemble the Day 28 and Day 56 feature tables.

Run from the repository root:

    python -m src.features.assemble

Outputs:
- data/processed/train_test_split.csv  (single split reused everywhere)
- data/processed/features_day28.csv    (demographic + activity + assessment + network)
- data/processed/features_day56.csv
"""

import pandas as pd

from src.data_processing.clean import KEY_COLS, clean_tables, load_oulad, project_root
from src.data_processing.split import SPLIT_COL, create_split
from src.features.activity import build_activity
from src.features.assessments import build_assessment
from src.features.demographics import build_demographics
from src.features.network import build_network
from src.features.temporal import build_temporal

CUTOFFS = (28, 56)


def main() -> None:
    root = project_root()
    raw = load_oulad(root / "data" / "raw")
    clean = clean_tables(raw)

    demographics = build_demographics(clean["studentInfo"])
    enrollments = demographics[KEY_COLS].copy()

    split = create_split(
        clean["studentInfo"], root / "data" / "processed" / "train_test_split.csv"
    )
    print("Split saved:", split[SPLIT_COL].value_counts().to_dict())

    activity = build_activity(clean["studentVle"], clean["vle"], enrollments, CUTOFFS)
    assessment = build_assessment(
        clean["assessments"], clean["studentAssessment"], enrollments, CUTOFFS
    )
    network = build_network(
        root / "data" / "SNA_task" / "metrics",
        root / "data" / "SNA_task" / "networks",
        clean["vle"],
        CUTOFFS,
    )
    temporal = build_temporal(root / "data" / "SNA_task" / "metrics", enrollments)

    for cutoff in CUTOFFS:
        features = (
            demographics.merge(activity[cutoff], on=KEY_COLS, how="left")
            .merge(assessment[cutoff], on=KEY_COLS, how="left")
            .merge(network[cutoff], on=KEY_COLS, how="left")
            .merge(temporal, on=KEY_COLS, how="left")
        )
        features = features.merge(split, on=KEY_COLS, how="left")
        target = features.pop("final_result")
        features.insert(len(KEY_COLS), "final_result", target)
        out_path = root / "data" / "processed" / f"features_day{cutoff}.csv"
        features.to_csv(out_path, index=False)
        network_cols = [c for c in features.columns if c.startswith(("ss_", "sr_", "temp_"))]
        print(
            f"features_day{cutoff}.csv: {features.shape[0]} rows, "
            f"{features.shape[1]} columns ({len(network_cols)} network+temporal)"
        )


if __name__ == "__main__":
    main()
