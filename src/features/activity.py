"""Phase 5.2: learning-activity features computed up to each cutoff."""

import pandas as pd

from src.data_processing.clean import KEY_COLS

WEEK_MIN = -4  # earliest week bin, matches the SNA weekly snapshots


def _week_col(week: int) -> str:
    sign = "m" if week < 0 else ""
    return f"act_click_week_{sign}{abs(week)}"


def build_activity(
    events: pd.DataFrame,
    vle: pd.DataFrame,
    enrollments: pd.DataFrame,
    cutoffs: tuple[int, ...] = (28, 56),
) -> dict[int, pd.DataFrame]:
    """Clicks, active days, weekly trend, and per-activity-type clicks.

    ``events`` is the cleaned studentVle table; ``vle`` supplies activity
    types. Only rows with date <= cutoff are used (no data leakage).
    """
    meta = (
        vle[["code_module", "code_presentation", "id_site", "activity_type"]]
        .drop_duplicates(subset=["code_module", "code_presentation", "id_site"])
    )
    ev = events.merge(meta, on=["code_module", "code_presentation", "id_site"], how="left")
    ev["activity_type"] = ev["activity_type"].fillna("unknown")
    ev["week"] = (ev["date"] // 7).astype(int)

    results: dict[int, pd.DataFrame] = {}
    for cutoff in cutoffs:
        x = ev.loc[ev["date"] <= cutoff]

        agg = (
            x.groupby(KEY_COLS)
            .agg(
                act_total_clicks=("sum_click", "sum"),
                act_active_days=("date", "nunique"),
                act_unique_resources=("id_site", "nunique"),
                act_unique_activity_types=("activity_type", "nunique"),
                act_active_weeks=("week", "nunique"),
                act_last_date=("date", "max"),
            )
            .reset_index()
        )

        last7 = (
            x.loc[x["date"] > cutoff - 7]
            .groupby(KEY_COLS, as_index=False)["sum_click"]
            .sum()
            .rename(columns={"sum_click": "act_clicks_last7"})
        )

        week_cols = [_week_col(w) for w in range(WEEK_MIN, cutoff // 7 + 1)]
        weekly = (
            x.groupby(KEY_COLS + ["week"], as_index=False)["sum_click"]
            .sum()
            .pivot(index=KEY_COLS, columns="week", values="sum_click")
            .reindex(columns=range(WEEK_MIN, cutoff // 7 + 1), fill_value=0)
            .reset_index()
        )
        weekly.columns = KEY_COLS + week_cols

        # Least-squares slope of weekly clicks vs week index.
        wk = x.groupby(KEY_COLS + ["week"], as_index=False)["sum_click"].sum()
        by_key = [wk[c] for c in KEY_COLS]
        n_weeks = wk.groupby(by_key)["week"].size()
        sum_week = wk.groupby(by_key)["week"].sum()
        sum_clicks = wk.groupby(by_key)["sum_click"].sum()
        sum_week_clicks = (wk["week"] * wk["sum_click"]).groupby(by_key).sum()
        sum_week2 = (wk["week"] ** 2).groupby(by_key).sum()
        denom = n_weeks * sum_week2 - sum_week**2
        slope = ((n_weeks * sum_week_clicks - sum_week * sum_clicks) / denom.replace(0, pd.NA))
        trend = slope.rename("act_week_trend").reset_index()

        type_clicks = (
            x.groupby(KEY_COLS + ["activity_type"], as_index=False)["sum_click"]
            .sum()
            .pivot(index=KEY_COLS, columns="activity_type", values="sum_click")
            .reset_index()
        )
        type_clicks.columns = KEY_COLS + [
            f"act_clicks_{t}" for t in type_clicks.columns[len(KEY_COLS):]
        ]

        features = (
            enrollments.merge(agg, on=KEY_COLS, how="left")
            .merge(last7, on=KEY_COLS, how="left")
            .merge(weekly, on=KEY_COLS, how="left")
            .merge(trend, on=KEY_COLS, how="left")
            .merge(type_clicks, on=KEY_COLS, how="left")
        )

        features["act_days_since_last"] = (cutoff - features["act_last_date"]).fillna(cutoff)
        features["act_clicks_per_active_day"] = (
            features["act_total_clicks"] / features["act_active_days"].replace(0, pd.NA)
        )
        features = features.drop(columns=["act_last_date"])

        for col in features.columns:
            if col.startswith("act_") and col not in (
                "act_days_since_last",
                "act_clicks_per_active_day",
            ):
                features[col] = features[col].fillna(0)

        results[cutoff] = features
    return results
