# Phase 4c: subsampled overview network visualizations and SNA summary --------
config_path <- c("configs/sna_config.R", "../configs/sna_config.R", "../../configs/sna_config.R")
config_path <- config_path[file.exists(config_path)][1L]
if (is.na(config_path)) stop("Cannot locate configs/sna_config.R. Run from the repository root.")
source(config_path)

unlink(list.files(FIGURES_SNA_DIR, pattern = "\\.png$", full.names = TRUE))

graph_files <- sort(list.files(NETWORK_DIR, pattern = "\\.graphml$", full.names = TRUE))
if (!length(graph_files)) {
  stop("No GraphML files found in ", NETWORK_DIR, ". Run SNA/scripts/network_construction.R first.")
}

plot_network <- function(path) {
  g <- igraph::read_graph(path, format = "graphml")
  if (igraph::is_directed(g)) {
    g <- igraph::as.undirected(g, mode = "collapse",
                               edge.attr.comb = list(weight = "sum", "ignore"))
  }
  deg <- igraph::degree(g, mode = "all")
  png_path <- file.path(FIGURES_SNA_DIR, paste0(tools::file_path_sans_ext(basename(path)), ".png"))
  png_type <- if (isTRUE(capabilities("cairo"))) "cairo" else getOption("bitmapType")
  grDevices::png(png_path, width = 1400, height = 1000, res = 140, type = png_type)
  tryCatch({
    set.seed(42)
    if (igraph::vcount(g) > 0L) {
      g_plot <- g
      plot_title <- basename(path)
      if (igraph::vcount(g) > MAX_PLOT_NODES) {
        root_v <- which.max(deg)
        bfs_ord <- igraph::bfs(g, root = root_v, mode = "all", unreachable = FALSE)$order
        bfs_ord <- as.integer(bfs_ord[!is.na(bfs_ord)])
        if (length(bfs_ord) >= 2L) {
          keep <- bfs_ord[seq_len(min(length(bfs_ord), MAX_PLOT_NODES))]
        } else {
          keep <- order(deg, decreasing = TRUE)[seq_len(MAX_PLOT_NODES)]
        }
        g_plot <- igraph::induced_subgraph(g, keep)
        plot_title <- paste0(basename(path), " (connected sample, n=", igraph::vcount(g_plot), ")")
      }
      vertex_colors <- if ("type" %in% igraph::vertex_attr_names(g_plot)) {
        ifelse(igraph::vertex_attr(g_plot, "type") == "student", "#2C7FB8", "#F03B20")
      } else "#4D4D4D"
      igraph::plot.igraph(
        g_plot, layout = igraph::layout_with_fr(g_plot),
        vertex.color = vertex_colors, vertex.size = 3,
        vertex.frame.color = NA, vertex.label = NA,
        edge.width = 0.5,
        edge.color = grDevices::adjustcolor("#555555", alpha.f = 0.25),
        main = plot_title
      )
    } else {
      graphics::plot.new()
      graphics::title(main = basename(path))
    }
  }, finally = grDevices::dev.off())
  png_path
}

invisible(lapply(graph_files, plot_network))

# --- Structural metrics comparison plot ---------------------------------------

stats_file <- file.path(TABLES_DIR, "network_statistics.csv")
if (file.exists(stats_file)) {
  stats <- data.table::fread(stats_file)
  
  # Filter to core networks for comparison
  core_nets <- c("student_resource_day28", "student_resource_day56",
                 "student_student_day28", "student_student_day56",
                 "resource_resource_day28", "resource_resource_day56")
  stats_core <- stats[network %in% paste0(core_nets, ".graphml")]
  
  if (nrow(stats_core) >= 2) {
    stats_core[, network_short := gsub(".graphml$", "", network)]
    stats_core[, network_short := gsub("_", "-", network_short)]
    
    # Create multi-panel plot of structural metrics
    grDevices::png(file.path(FIGURES_SNA_DIR, "structural_metrics_comparison.png"),
                   width = 1600, height = 1200, res = 150)
    graphics::par(mfrow = c(2, 2), mar = c(6, 5, 3, 2))
    
    # Panel 1: Diameter
    graphics::barplot(stats_core$diameter, names.arg = stats_core$network_short,
                      main = "Diameter by Network", ylab = "Diameter",
                      col = "#2C7FB8", las = 2, cex.names = 0.8)
    graphics::grid()
    
    # Panel 2: Average Path Length
    graphics::barplot(stats_core$average_path_length, names.arg = stats_core$network_short,
                      main = "Average Path Length by Network", ylab = "Avg Path Length",
                      col = "#4D4D4D", las = 2, cex.names = 0.8)
    graphics::grid()
    
    # Panel 3: Degree Assortativity
    graphics::barplot(stats_core$assortativity_degree, names.arg = stats_core$network_short,
                      main = "Degree Assortativity by Network", ylab = "Assortativity",
                      col = ifelse(stats_core$assortativity_degree >= 0, "#4CAF50", "#F03B20"),
                      las = 2, cex.names = 0.8)
    graphics::abline(h = 0, lty = 2, col = "gray50")
    graphics::grid()
    
    # Panel 4: Clustering Coefficient
    graphics::barplot(stats_core$clustering_coefficient, names.arg = stats_core$network_short,
                      main = "Clustering Coefficient by Network", ylab = "Clustering",
                      col = "#FF9800", las = 2, cex.names = 0.8)
    graphics::grid()
    
    grDevices::dev.off()
  }
}

# --- Temporal evolution of structural metrics ---------------------------------

weekly_stats <- stats[network %like% "week"]
if (nrow(weekly_stats) >= 3) {
  weekly_stats[, week := as.integer(gsub(".*week(-?[0-9]+).*", "\\1", network))]
  weekly_stats <- weekly_stats[order(week)]
  
  grDevices::png(file.path(FIGURES_SNA_DIR, "structural_metrics_temporal.png"),
                 width = 1600, height = 1000, res = 150)
  graphics::par(mfrow = c(2, 2), mar = c(5, 5, 3, 2))
  
  # Panel 1: Average Path Length over time
  graphics::plot(weekly_stats$week, weekly_stats$average_path_length,
                 type = "b", pch = 16, col = "#2C7FB8", lwd = 2,
                 xlab = "Week", ylab = "Avg Path Length",
                 main = "Average Path Length Evolution")
  graphics::grid(col = "gray80")
  
  # Panel 2: Assortativity over time
  graphics::plot(weekly_stats$week, weekly_stats$assortativity_degree,
                 type = "b", pch = 16, col = "#4CAF50", lwd = 2,
                 xlab = "Week", ylab = "Assortativity",
                 main = "Degree Assortativity Evolution")
  graphics::grid(col = "gray80")
  
  # Panel 3: Clustering over time
  graphics::plot(weekly_stats$week, weekly_stats$clustering_coefficient,
                 type = "b", pch = 16, col = "#FF9800", lwd = 2,
                 xlab = "Week", ylab = "Clustering",
                 main = "Clustering Coefficient Evolution")
  graphics::grid(col = "gray80")
  
  # Panel 4: Number of communities over time
  comm_file <- file.path(TABLES_DIR, "community_summary.csv")
  if (file.exists(comm_file)) {
    comm <- data.table::fread(comm_file)
    comm_weekly <- comm[network %like% "week"]
    comm_weekly[, week := as.integer(gsub(".*week(-?[0-9]+).*", "\\1", network))]
    comm_weekly <- comm_weekly[order(week)]
    graphics::plot(comm_weekly$week, comm_weekly$num_communities,
                   type = "b", pch = 16, col = "#F03B20", lwd = 2,
                   xlab = "Week", ylab = "Communities",
                   main = "Community Count Evolution")
    graphics::grid(col = "gray80")
  }
  
  grDevices::dev.off()
}

writeLines(c(
  "# Phase 4 SNA Report",
  "",
  "- Structural network statistics: `reports/tables/network_statistics.csv`",
  "- Community detection summary: `reports/tables/community_summary.csv`",
  "- Node-level centralities and communities: `data/SNA_task/metrics/`",
  "- Adjacency and incidence matrices (sparse .rds): `data/SNA_task/matrices/`",
  "- Degree distribution: `reports/tables/degree_distribution.csv`, `reports/figures/SNA/degree_distribution.png`",
  "- Network overview plots: `reports/figures/SNA/`",
  "- Structural metrics comparison: `reports/figures/SNA/structural_metrics_comparison.png`",
  "- Temporal evolution of metrics: `reports/figures/SNA/structural_metrics_temporal.png`",
  "",
  "## Methodological Notes",
  "- Bipartite networks report Robins-Alexander $C_4$ clustering; projected unipartite",
  "  networks report average local transitivity.",
  "- Closeness centrality is computed within each connected presentation component",
  "  (0 for isolated nodes) using unweighted shortest paths.",
  paste0("- For graphs exceeding ", MAX_EXACT_CENTRALITY_EDGES,
         " edges, betweenness and closeness use path cutoff ", CENTRALITY_CUTOFF,
         ", diameter uses cutoff ", CENTRALITY_CUTOFF * 10L,
         ", and average path length is estimated from 1,000 sampled vertices."),
  "- Diameter and average path length are computed on the largest connected component.",
  "- Degree assortativity uses `igraph::assortativity_degree()` (Pearson correlation",
  "  of degrees at either end of edges).",
  "- Adjacency matrices are exported as sparse `dgCMatrix` objects (.rds).",
  "  Incidence matrices (student × resource) are exported for bipartite graphs."
), file.path(SNA_TASK_DIR, "SNA_report.md"))

message("Visualization complete. Plots saved in reports/figures/SNA/.")
