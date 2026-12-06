"""Load and clean the OULAD tables (mirrors SNA/scripts/data_preparation.R)."""

from pathlib import Path

import pandas as pd

NA_STRINGS = ("", "NA", "NULL", "?")

KEY_COLS = ["code_module", "code_presentation", "id_student"]


def project_root() -> Path:
    root = Path(__file__).resolve().parents[2]
    if (root / "configs").is_dir() and (root / "data").is_dir():
        return root
    raise RuntimeError(f"Cannot locate repository root from {root}")


def load_oulad(data_dir: Path) -> dict[str, pd.DataFrame]:
    files = [
        "courses.csv",
        "assessments.csv",
        "vle.csv",
        "studentInfo.csv",
        "studentRegistration.csv",
        "studentAssessment.csv",
        "studentVle.csv",
    ]
    raw = {}
    for f in files:
        raw[f.removesuffix(".csv")] = pd.read_csv(
            data_dir / f, na_values=list(NA_STRINGS), keep_default_na=True
        )
    return raw


def _convert_if_numeric(series: pd.Series) -> pd.Series:
    if series.dtype != object:
        return series
    converted = pd.to_numeric(series, errors="coerce")
    n_original = int(series.notna().sum())
    n_converted = int(converted.notna().sum())
    if n_original > 0 and n_converted / n_original >= 0.95:
        return converted
    return series


def clean_tables(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    clean = dict(raw)

    # Natural keys documented by OULAD. Duplicates in event tables are
    # aggregated rather than silently dropped, preserving click totals.
    clean["studentVle"] = (
        clean["studentVle"]
        .groupby(KEY_COLS + ["id_site", "date"], as_index=False)["sum_click"]
        .sum()
    )
    clean["studentAssessment"] = (
        clean["studentAssessment"]
        .groupby(["id_assessment", "id_student"], as_index=False)
        .first()
    )

    # Normalize missing-value representations and types.
    for name, frame in clean.items():
        for col in frame.columns:
            series = frame[col]
            if series.dtype == object:
                series = series.str.strip()
                series = series.replace(list(NA_STRINGS), pd.NA)
            frame[col] = _convert_if_numeric(series)

    return clean
