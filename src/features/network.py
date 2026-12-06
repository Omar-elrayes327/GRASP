"""Phase 5.4: per-student network features from the SNA pipeline outputs.

Uses the R pipeline's centrality and community tables plus the edge lists,
matched to each cutoff (Day 28 / Day 56).
"""

from pathlib import Path

import pandas as pd

from src.data_processing.clean import KEY_COLS

CENTRALITY_COLS = ["degree", "weighted_degree", "betweenness", "closeness", "pagerank"]


def parse_student_id(node_id: str) -> tuple[str, str, int]:
    body = node_id.split(":", 1)[1]
    module, presentation, sid = body.rsplit("_", 2)
    return module, presentation, int(sid)


def _read_students(path: Path, prefix: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.loc[frame["type"] == "student"]
    parsed = frame["id"].map(parse_student_id)
    frame[KEY_COLS] = pd.DataFrame(parsed.tolist(), index=frame.index)
    rename = {col: f"{prefix}_{col}" for col in CENTRALITY_COLS if col in frame.columns}
    if "community" in frame.columns:
        rename["community"] = f"{prefix}_community"
        rename["community_size"] = f"{prefix}_community_size"
    frame = frame.rename(columns=rename)
    return frame[KEY_COLS + [c for c in rename.values() if c in frame.columns]]


def _similarity_stats(edges_path: Path, prefix: str) -> pd.DataFrame:
    edges = pd.read_csv(edges_path)
    if edges.empty:
        return pd.DataFrame(columns=KEY_COLS + [f"{prefix}_mean_similarity", f"{prefix}_max_similarity"])
    from_side = edges[["from", "weight"]].rename(columns={"from": "id"})
    to_side = edges[["to", "weight"]].rename(columns={"to": "id"})
    both = pd.concat([from_side, to_side], ignore_index=True)
    parsed = both["id"].map(parse_student_id)
    both[KEY_COLS] = pd.DataFrame(parsed.tolist(), index=both.index)
    stats = (
        both.groupby(KEY_COLS)["weight"]
        .agg([("mean", "mean"), ("max", "max")])
        .reset_index()
    )
    stats.columns = KEY_COLS + [f"{prefix}_mean_similarity", f"{prefix}_max_similarity"]
    return stats


def build_network(
    metrics_dir: Path,
    networks_dir: Path,
    vle: pd.DataFrame,
    cutoffs: tuple[int, ...] = (28, 56),
) -> dict[int, pd.DataFrame]:
    results: dict[int, pd.DataFrame] = {}
    for cutoff in cutoffs:
        ss = _read_students(metrics_dir / f"student_student_day{cutoff}_centrality.csv", "ss")
        ss_comm = _read_students(metrics_dir / f"student_student_day{cutoff}_communities.csv", "ss")
        sr = _read_students(metrics_dir / f"student_resource_day{cutoff}_centrality.csv", "sr")
        sr_comm = _read_students(metrics_dir / f"student_resource_day{cutoff}_communities.csv", "sr")

        ss_sim = _similarity_stats(networks_dir / f"edges_student_student_day{cutoff}.csv", "ss")

        # Bipartite edge stats: mean click weight and activity-type diversity.
        er = pd.read_csv(networks_dir / f"edges_student_resource_day{cutoff}.csv")
        er_parsed = er["from"].map(parse_student_id)
        er[KEY_COLS] = pd.DataFrame(er_parsed.tolist(), index=er.index)
        er["id_site"] = er["to"].str.split(":", n=1).str[1].str.rsplit("_", n=2).str[2].astype(int)
        er = er.merge(
            vle[["code_module", "code_presentation", "id_site", "activity_type"]],
            on=["code_module", "code_presentation", "id_site"],
            how="left",
        )
        er_stats = (
            er.groupby(KEY_COLS)
            .agg(
                sr_mean_weight=("weight", "mean"),
                sr_distinct_activity_types=("activity_type", "nunique"),
            )
            .reset_index()
        )

        merged = ss.merge(ss_comm, on=KEY_COLS, how="outer")
        merged = merged.merge(ss_sim, on=KEY_COLS, how="outer")
        merged = merged.merge(sr, on=KEY_COLS, how="outer")
        merged = merged.merge(sr_comm, on=KEY_COLS, how="outer")
        merged = merged.merge(er_stats, on=KEY_COLS, how="outer")

        # Students missing from a network are isolated: zero centrality.
        centrality_fill = {
            col: 0 for col in merged.columns
            if col.startswith(("ss_", "sr_"))
            and not col.startswith(("ss_community", "sr_community"))
        }
        merged = merged.fillna(centrality_fill)
        merged["ss_isolated"] = (merged["ss_degree"] == 0).astype(int)
        merged["sr_isolated"] = (merged["sr_degree"] == 0).astype(int)

        results[cutoff] = merged
    return results
