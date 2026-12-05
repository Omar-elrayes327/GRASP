# GRASP — Social Network Analysis (SNA) Pipeline

This directory contains the R-based SNA pipeline covering **Phase 1 (Data Understanding & Preparation)**, **Phase 3 (Network Construction)**, and **Phase 4 (SNA Metrics, Community Detection, and Visualization)**.

## Prerequisites

Install required CRAN packages:

```r
install.packages(c("data.table", "igraph", "Matrix"))
```

Shared parameters and helper functions live in `configs/sna_config.R` and `configs/sna_helpers.R`.

## Execution Order

Run from the repository root:

```r
source("SNA/scripts/data_preparation.R")
source("SNA/scripts/network_construction.R")
source("SNA/scripts/network_metrics.R")
source("SNA/scripts/community_detection.R")
source("SNA/scripts/visualization.R")
```

## Outputs

- `data/processed/oulad_clean.rds`: Cleaned OULAD tables (`?` normalized to `NA`, duplicate `studentVle` clicks aggregated).
- `data/data_documentation/`: `table_profile.csv`, `clean_table_profile.csv`, and `network_methodology.md`.
- `data/SNA_task/networks/`: Node/edge CSVs and GraphML exports for Day 28 / Day 56 bipartite, projected, and weekly snapshot (`-4:7`) networks.
- `data/SNA_task/metrics/`: Node-level centrality (`*_centrality.csv`) and Louvain community assignments (`*_communities.csv`).
- `reports/tables/`: `network_statistics.csv` and `community_summary.csv`.
- `reports/figures/SNA/`: Subsampled network overview plots (`*.png`).
