"""Phase 5.1: demographic features (time-invariant, no cutoff needed)."""

import pandas as pd

from src.data_processing.clean import KEY_COLS

DEMOGRAPHIC_COLS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
    "disability",
]

CATEGORICAL_COLS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
]


def build_demographics(student_info: pd.DataFrame) -> pd.DataFrame:
    """One row per enrollment: keys, demographics, and the target column."""
    return student_info[KEY_COLS + DEMOGRAPHIC_COLS + ["final_result"]].copy()
