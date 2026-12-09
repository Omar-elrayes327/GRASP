# Phase 4 SNA Report

- Structural network statistics: `reports/tables/network_statistics.csv`
- Community detection summary: `reports/tables/community_summary.csv`
- Node-level centralities and communities: `data/SNA_task/metrics/`
- Adjacency and incidence matrices (sparse .rds): `data/SNA_task/matrices/`
- Degree distribution: `reports/tables/degree_distribution.csv`, `reports/figures/SNA/degree_distribution.png`
- Network overview plots: `reports/figures/SNA/`
- Structural metrics comparison: `reports/figures/SNA/structural_metrics_comparison.png`
- Temporal evolution of metrics: `reports/figures/SNA/structural_metrics_temporal.png`

## Methodological Notes
- Bipartite networks report Robins-Alexander $C_4$ clustering; projected unipartite
  networks report average local transitivity.
- Closeness centrality is computed within each connected presentation component
  (0 for isolated nodes) using unweighted shortest paths.
- For graphs exceeding 500000 edges, betweenness and closeness use path cutoff 4, diameter uses cutoff 40, and average path length is estimated from 1,000 sampled vertices.
- Diameter and average path length are computed on the largest connected component.
- Degree assortativity uses `igraph::assortativity_degree()` (Pearson correlation
  of degrees at either end of edges).
- Adjacency matrices are exported as sparse `dgCMatrix` objects (.rds).
  Incidence matrices (student × resource) are exported for bipartite graphs.
