"""Phase 5.3: assessment features computed up to each cutoff."""

import pandas as pd

from src.data_processing.clean import KEY_COLS


def build_assessment(
    assessments: pd.DataFrame,
    submissions: pd.DataFrame,
    enrollments: pd.DataFrame,
    cutoffs: tuple[int, ...] = (28, 56),
) -> dict[int, pd.DataFrame]:
    """Submission counts, score statistics, and submission behavior.

    Assessment deadlines come from ``assessments`` (known in advance), so
    ``asm_n_due`` counts assessments scheduled by the cutoff while score
    statistics only use submissions with ``date_submitted <= cutoff``.
    """
    sub = submissions.merge(
        assessments[
            ["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"]
        ],
        on="id_assessment",
        how="left",
    )
    sub["late"] = sub["date_submitted"] > sub["date"]

    results: dict[int, pd.DataFrame] = {}
    for cutoff in cutoffs:
        due = (
            assessments.loc[assessments["date"] <= cutoff]
            .groupby(["code_module", "code_presentation"], as_index=False)
            .size()
            .rename(columns={"size": "asm_n_due"})
        )
        submitted = sub.loc[sub["date_submitted"] <= cutoff]
        agg = (
            submitted.groupby(KEY_COLS)
            .agg(
                asm_n_submitted=("id_assessment", "size"),
                asm_score_mean=("score", "mean"),
                asm_score_min=("score", "min"),
                asm_score_max=("score", "max"),
                asm_banked_count=("is_banked", lambda s: int((s == 1).sum())),
                asm_late_count=("late", "sum"),
                asm_first_submission_day=("date_submitted", "min"),
                asm_last_submission_day=("date_submitted", "max"),
            )
            .reset_index()
        )

        latest = (
            submitted.sort_values("date_submitted")
            .groupby(KEY_COLS)
            .agg(asm_score_last=("score", "last"))
            .reset_index()
        )

        weighted = (
            submitted.assign(weighted_score=submitted["score"] * submitted["weight"])
            .groupby(KEY_COLS)
            .agg(
                score_x_weight=("weighted_score", "sum"),
                weight_sum=("weight", "sum"),
            )
        )
        weighted["asm_weighted_score"] = weighted["score_x_weight"] / weighted["weight_sum"]
        weighted = weighted.drop(columns=["score_x_weight", "weight_sum"]).reset_index()

        features = (
            enrollments.merge(due, on=["code_module", "code_presentation"], how="left")
            .merge(agg, on=KEY_COLS, how="left")
            .merge(latest, on=KEY_COLS, how="left")
            .merge(weighted, on=KEY_COLS, how="left")
        )

        features["asm_n_due"] = features["asm_n_due"].fillna(0)
        features["asm_n_submitted"] = features["asm_n_submitted"].fillna(0)
        features["asm_banked_count"] = features["asm_banked_count"].fillna(0)
        features["asm_late_count"] = features["asm_late_count"].fillna(0)
        features["asm_submission_rate"] = features["asm_n_submitted"] / features["asm_n_due"].replace(0, pd.NA)
        features["asm_days_since_last_submission"] = (
            cutoff - features["asm_last_submission_day"]
        ).fillna(cutoff)
        features = features.drop(columns=["asm_last_submission_day"])

        results[cutoff] = features
    return results
