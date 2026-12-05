# GRASP

Graph-based Retention and Academic Success Prediction.

## R network pipeline

This repository implements the assigned **Phase 1, Phase 3, and Phase 4**
activities in R:

```r
install.packages(c("data.table", "igraph", "Matrix"))
source("R/01_profile_clean.R")
source("R/03_build_networks.R")
source("R/04_sna.R")
```

Run from the repository root. Phase 1 writes profiling (`outputs/profiling/`),
cleaned data (`outputs/clean/`), and `network_methodology.md` (normalizing
OULAD `?` markers as `NA`). Phase 3 constructs Day 28 / Day 56 bipartite and
per-presentation projected networks (with unified `student:`/`resource:` IDs,
zero-click enrolled students as isolated nodes, VLE `activity_type` metadata,
and sparsified top-k student-student similarity) plus weekly snapshots (`-4:7`,
capped at Day 56). Phase 4 writes structural statistics, component-aware
centrality, Louvain communities, Robins-Alexander bipartite clustering, and
overview plots to `outputs/sna/`.
