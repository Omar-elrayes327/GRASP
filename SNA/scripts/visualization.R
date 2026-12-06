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

writeLines(c(
  "# Phase 4 SNA Report",
  "",
  "- Structural network statistics: `reports/tables/network_statistics.csv`",
  "- Community detection summary: `reports/tables/community_summary.csv`",
  "- Node-level centralities and communities: `data/SNA_task/metrics/`",
  "- Network overview plots: `reports/figures/SNA/`",
  "",
  "## Methodological Notes",
  "- Bipartite networks report Robins-Alexander $C_4$ clustering; projected unipartite",
  "  networks report average local transitivity.",
  "- Closeness centrality is computed within each connected presentation component",
  "  (0 for isolated nodes) using unweighted shortest paths.",
  paste0("- For graphs exceeding ", MAX_EXACT_CENTRALITY_EDGES,
         " edges, betweenness and closeness use path cutoff ", CENTRALITY_CUTOFF, ".")
), file.path(SNA_TASK_DIR, "SNA_report.md"))

message("Visualization complete. Plots saved in reports/figures/SNA/.")
