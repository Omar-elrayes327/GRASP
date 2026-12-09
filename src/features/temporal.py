"""Phase 5.5: temporal features from weekly SNA snapshots.

Extracts temporal dynamics from the weekly student-resource bipartite snapshots
(Week -4 to Week 6): slopes of community size, centrality metrics, and
isolation status over time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.clean import KEY_COLS
from src.features.network import parse_student_id, CENTRALITY_COLS

WEEKS = list(range(-4, 7))


def _read_weekly_centrality(metrics_dir: Path, week: int) -> pd.DataFrame:
    path = metrics_dir / f"student_resource_week{week}_centrality.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame = frame.loc[frame["type"] == "student"]
    parsed = frame["id"].map(parse_student_id)
    frame[KEY_COLS] = pd.DataFrame(parsed.tolist(), index=frame.index)
    frame["week"] = week
    return frame


def _read_weekly_communities(metrics_dir: Path, week: int) -> pd.DataFrame:
    path = metrics_dir / f"student_resource_week{week}_communities.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame = frame.loc[frame["type"] == "student"]
    parsed = frame["id"].map(parse_student_id)
    frame[KEY_COLS] = pd.DataFrame(parsed.tolist(), index=frame.index)
    frame["week"] = week
    return frame


def build_temporal(
    metrics_dir: Path,
    enrollments: pd.DataFrame,
) -> pd.DataFrame:
    """Compute temporal features from weekly bipartite snapshots.

    For each student, computes:
    - Slope of community_size over weeks (linear regression)
    - Slope of degree, pagerank over weeks
    - Change in isolation status (first week to last week)
    - Volatility (std dev) of degree over weeks
    """
    all_centrality = []
    all_communities = []

    for week in WEEKS:
        cent = _read_weekly_centrality(metrics_dir, week)
        comm = _read_weekly_communities(metrics_dir, week)
        if not cent.empty:
            all_centrality.append(cent)
        if not comm.empty:
            all_communities.append(comm)

    if not all_centrality:
        return enrollments[KEY_COLS].copy()

    cent_df = pd.concat(all_centrality, ignore_index=True)
    comm_df = pd.concat(all_communities, ignore_index=True) if all_communities else pd.DataFrame()

    merged = cent_df
    if not comm_df.empty:
        merged = merged.merge(
            comm_df[KEY_COLS + ["week", "community", "community_size"]],
            on=KEY_COLS + ["week"],
            how="left",
        )

    def _slope(group, col):
        if len(group) < 2:
            return np.nan
        x = group["week"].values
        y = group[col].values
        mask = ~np.isnan(y)
        if mask.sum() < 2:
            return np.nan
        x, y = x[mask], y[mask]
        denom = len(x) * (x**2).sum() - x.sum()**2
        if denom == 0:
            return np.nan
        return (len(x) * (x * y).sum() - x.sum() * y.sum()) / denom

    slopes = merged.groupby(KEY_COLS).apply(
        lambda g: pd.Series({
            "temp_community_size_slope": _slope(g, "community_size") if "community_size" in g.columns else np.nan,
            "temp_degree_slope": _slope(g, "degree") if "degree" in g.columns else np.nan,
            "temp_pagerank_slope": _slope(g, "pagerank") if "pagerank" in g.columns else np.nan,
            "temp_degree_volatility": g["degree"].std() if "degree" in g.columns else np.nan,
        })
    ).reset_index()

    if not comm_df.empty:
        isolation_change = merged.groupby(KEY_COLS).apply(
            lambda g: (
                int(g.sort_values("week")["degree"].iloc[-1] == 0) -
                int(g.sort_values("week")["degree"].iloc[0] == 0)
            ) if "degree" in g.columns and len(g) >= 2 else np.nan
        ).rename("temp_isolation_change").reset_index()
        slopes = slopes.merge(isolation_change, on=KEY_COLS, how="left")

    features = enrollments[KEY_COLS].merge(slopes, on=KEY_COLS, how="left")
    for col in features.columns:
        if col.startswith("temp_"):
            features[col] = features[col].fillna(0)

    return features
