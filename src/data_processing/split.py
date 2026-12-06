"""Single stratified train/test split reused by every experiment."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_processing.clean import KEY_COLS

SPLIT_COL = "split"
TEST_SIZE = 0.2
SEED = 42


def create_split(
    student_info: pd.DataFrame, out_path: Path, test_size: float = TEST_SIZE, seed: int = SEED
) -> pd.DataFrame:
    keys = student_info[KEY_COLS].reset_index(drop=True)
    y = student_info["final_result"]
    idx_train, idx_test = train_test_split(
        keys.index, test_size=test_size, stratify=y, random_state=seed
    )
    keys[SPLIT_COL] = "train"
    keys.loc[idx_test, SPLIT_COL] = "test"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys.to_csv(out_path, index=False)
    return keys
