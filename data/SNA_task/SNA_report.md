# Phase 4 SNA Report

- Structural network statistics: `reports/tables/network_statistics.csv`
- Community detection summary: `reports/tables/community_summary.csv`
- Node-level centralities and communities: `data/SNA_task/metrics/`
- Network overview plots: `reports/figures/SNA/`

## Methodological Notes
- Bipartite networks report Robins-Alexander $C_4$ clustering; projected unipartite
  networks report average local transitivity.
- Closeness centrality is computed within each connected presentation component
  (0 for isolated nodes) using unweighted shortest paths.
- For graphs exceeding 500000 edges, betweenness and closeness use path cutoff 4.
