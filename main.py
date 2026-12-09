"""GRASP (Graph-based Retention and Academic Success Prediction) entrypoint."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parent
ML_NOTEBOOK = PROJECT_ROOT / "notebooks" / "GRASP_ML_Final.ipynb"
CUTOFFS = (28, 56)
ASSESSMENT_COLUMNS = (
    "asm_weighted_score",
    "asm_score_min",
    "asm_score_max",
    "asm_score_last",
)


def notebook_features(table, cutoff: int):
    """Map weekly SNA columns into the notebook's cutoff and prefix conventions."""
    temporal_columns = [name for name in table if name.startswith(("temp_", "sr_temp_"))]
    if cutoff == 28:
        return table.drop(columns=temporal_columns)
    return table.rename(
        columns={name: f"sr_{name}" for name in temporal_columns if name.startswith("temp_")}
    )


def prepare_features(workspace: Path) -> None:
    """Stage input tables with the assessment columns the notebook drops."""
    import pandas as pd

    from src.data_processing.clean import KEY_COLS, NA_STRINGS
    from src.features.assessments import build_assessment

    source = PROJECT_ROOT / "data" / "processed"
    destination = workspace / "data" / "processed"
    destination.mkdir(parents=True)
    tables = {day: pd.read_csv(source / f"features_day{day}.csv") for day in CUTOFFS}
    missing_columns = {
        day: [column for column in ASSESSMENT_COLUMNS if column not in table]
        for day, table in tables.items()
    }
    if any(missing_columns.values()):
        raw = PROJECT_ROOT / "data" / "raw"
        assessments = pd.read_csv(raw / "assessments.csv", na_values=NA_STRINGS)
        submissions = pd.read_csv(raw / "studentAssessment.csv", na_values=NA_STRINGS)
        submissions = submissions.groupby(["id_assessment", "id_student"], as_index=False).first()
        for day, missing in missing_columns.items():
            if missing:
                table = tables[day]
                scores = build_assessment(assessments, submissions, table[KEY_COLS], (day,))[day]
                tables[day] = table.merge(
                    scores[KEY_COLS + missing], on=KEY_COLS, validate="one_to_one",
                )

    for day, table in tables.items():
        notebook_features(table, day).to_csv(destination / f"features_day{day}.csv", index=False)


def train_ml(output_dir: Path) -> Path:
    """Execute the notebook in a temporary workspace and publish its risk outputs."""
    import nbformat
    from nbclient import NotebookClient

    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="grasp-ml-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        workspace = staging / "workspace"
        prepare_features(workspace)
        shutil.copytree(
            PROJECT_ROOT / "src", workspace / "src", ignore=shutil.ignore_patterns("__pycache__"),
        )
        notebook = nbformat.read(ML_NOTEBOOK, as_version=4)
        NotebookClient(notebook, timeout=None, kernel_name="python3").execute(cwd=str(workspace))

        results = staging / "results"
        for folder in ("artifacts/models/risk", "reports/tables/risk"):
            shutil.copytree(workspace / folder, results / folder)
        processed = Path("data/processed")
        (results / processed).mkdir(parents=True)
        csv_files = ["risk_train_val_test.csv", *(f"risk_predictions_day{day}.csv" for day in CUTOFFS)]
        for filename in csv_files:
            shutil.copy2(workspace / processed / filename, results / processed / filename)
        results.rename(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-ml", type=Path, metavar="OUTPUT_DIR", help="Save the risk outputs in a new directory.",
    )
    args = parser.parse_args()
    if args.train_ml is not None:
        print(f"ML outputs saved in {train_ml(args.train_ml)}")
        return
    print(
        f"Run {ML_NOTEBOOK.relative_to(PROJECT_ROOT).as_posix()} with "
        "python main.py --train-ml OUTPUT_DIR. See notebooks/README.md."
    )


if __name__ == "__main__":
    main()
