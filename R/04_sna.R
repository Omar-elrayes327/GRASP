# Phase 4: structural statistics, centrality, communities, and plots --------
source("R/00_config.R")
PLOT_DIR <- file.path(SNA_DIR, "plots")
dir.create(PLOT_DIR, recursive = TRUE, showWarnings = FALSE)

# Remove stale SNA outputs before generating fresh summaries.
unlink(list.files(SNA_DIR, pattern = "\\.csv$", full.names = TRUE))
unlink(list.files(PLOT_DIR, pattern = "\\.png$", full.names = TRUE))

graph_files <- sort(list.files(NETWORK_DIR, pattern = "\\.graphml$", full.names = TRUE))

safe_betweenness <- function(g, is_large) {
  n <- igraph::vcount(g)
  if (!n || !igraph::ecount(g)) return(numeric(n))
  if (is_large) {
    if ("cutoff" %in% names(formals(igraph::betweenness))) {
      return(as.numeric(igraph::betweenness(
        g, directed = FALSE, weights = NA, normalized = TRUE, cutoff = CENTRALITY_CUTOFF
      )))
    }
    raw <- igraph::estimate_betweenness(
      g, directed = FALSE, cutoff = CENTRALITY_CUTOFF, weights = NA
    )
    denom <- if (n > 2) (n - 1) * (n - 2) / 2 else 1
    return(as.numeric(raw) / denom)
  }
  as.numeric(igraph::betweenness(g, directed = FALSE, weights = NA, normalized = TRUE))
}

component_closeness <- function(g, is_large) {
  n <- igraph::vcount(g)
  clo <- numeric(n)
  if (!n || !igraph::ecount(g)) return(clo)
  comp <- igraph::components(g)
  has_cutoff <- "cutoff" %in% names(formals(igraph::closeness))
  for (cid in which(comp$csize > 1L)) {
    vids <- which(comp$membership == cid)
    subg <- igraph::induced_subgraph(g, vids)
    vals <- if (is_large && has_cutoff) {
      igraph::closeness(subg, mode = "all", weights = NA,
                        normalized = TRUE, cutoff = CENTRALITY_CUTOFF)
    } else {
      igraph::closeness(subg, mode = "all", weights = NA, normalized = TRUE)
    }
    vals[!is.finite(vals)] <- 0
    clo[vids] <- as.numeric(vals)
  }
  clo
}

bipartite_clustering_c4 <- function(g, v_types) {
  if (!igraph::ecount(g)) return(0)
  el <- igraph::as_edgelist(g, names = FALSE)
  s_idx <- which(v_types == "student")
  r_idx <- which(v_types == "resource")
  if (!length(s_idx) || !length(r_idx)) return(0)
  s_map <- integer(igraph::vcount(g))
  r_map <- integer(igraph::vcount(g))
  s_map[s_idx] <- seq_along(s_idx)
  r_map[r_idx] <- seq_along(r_idx)
  from_s <- s_map[el[, 1L]] > 0L & r_map[el[, 2L]] > 0L
  from_r <- r_map[el[, 1L]] > 0L & s_map[el[, 2L]] > 0L
  s_nodes <- c(s_map[el[from_s, 1L]], s_map[el[from_r, 2L]])
  r_nodes <- c(r_map[el[from_s, 2L]], r_map[el[from_r, 1L]])
  if (!length(s_nodes)) return(0)
  B <- Matrix::sparseMatrix(i = s_nodes, j = r_nodes, x = 1,
                            dims = c(length(s_idx), length(r_idx)))
  B <- Matrix::drop0(B)
  if (length(B@x)) B@x[] <- 1
  Q <- if (nrow(B) > ncol(B)) Matrix::crossprod(B) else Matrix::tcrossprod(B)
  Q_upper <- Matrix::drop0(Matrix::triu(Q, k = 1L))
  q_vals <- Q_upper@x
  num <- if (length(q_vals)) 2 * sum(q_vals * (q_vals - 1)) else 0
  deg_s <- Matrix::rowSums(B)
  deg_r <- Matrix::colSums(B)
  ij <- Matrix::summary(B)
  L3 <- sum(as.numeric(deg_s[ij$i] - 1) * as.numeric(deg_r[ij$j] - 1))
  if (L3 > 0) num / L3 else 0
}

analyse_graph <- function(path) {
  g <- igraph::read_graph(path, format = "graphml")
  if (igraph::ecount(g)) igraph::E(g)$weight <- as.numeric(igraph::E(g)$weight)
  if (igraph::is_directed(g)) {
    g <- igraph::as.undirected(g, mode = "collapse",
                               edge.attr.comb = list(weight = "sum", "ignore"))
  }
  v_types <- if ("type" %in% igraph::vertex_attr_names(g)) igraph::vertex_attr(g, "type") else NULL
  is_bip <- !is.null(v_types) && all(v_types %in% c("student", "resource")) &&
    any(v_types == "student") && any(v_types == "resource")

  deg <- igraph::degree(g, mode = "all")
  w_deg <- if (igraph::ecount(g)) {
    igraph::strength(g, mode = "all", weights = igraph::E(g)$weight)
  } else {
    numeric(igraph::vcount(g))
  }
  is_large <- igraph::ecount(g) > MAX_EXACT_CENTRALITY_EDGES
  btw <- safe_betweenness(g, is_large)
  clo <- component_closeness(g, is_large)
  pr <- if (igraph::vcount(g)) {
    igraph::page_rank(g, directed = FALSE, weights = igraph::E(g)$weight)$vector
  } else numeric(0)

  communities <- if (igraph::vcount(g) > 2L && igraph::ecount(g) > 0L) {
    igraph::cluster_louvain(g, weights = igraph::E(g)$weight)
  } else NULL
  comm_id <- if (is.null(communities)) {
    rep(NA_integer_, igraph::vcount(g))
  } else {
    as.integer(igraph::membership(communities))
  }
  comm_size <- if (all(is.na(comm_id))) {
    rep(NA_integer_, igraph::vcount(g))
  } else {
    tab <- tabulate(comm_id)
    tab[comm_id]
  }

  clust <- if (is_bip) {
    bipartite_clustering_c4(g, v_types)
  } else {
    igraph::transitivity(g, type = "average", isolates = "zero")
  }

  nodes <- data.table::data.table(
    id = igraph::V(g)$name,
    type = if (!is.null(v_types)) as.character(v_types) else NA_character_,
    degree = as.numeric(deg),
    weighted_degree = as.numeric(w_deg),
    betweenness = as.numeric(btw),
    closeness = as.numeric(clo),
    pagerank = as.numeric(pr),
    community = comm_id,
    community_size = as.integer(comm_size)
  )
  stats <- data.table::data.table(
    network = basename(path),
    nodes = igraph::vcount(g),
    edges = igraph::ecount(g),
    density = igraph::edge_density(g, loops = FALSE),
    components = igraph::components(g)$no,
    isolated_nodes = sum(deg == 0),
    average_degree = mean(deg),
    clustering_coefficient = clust,
    clustering_metric = if (is_bip) "robins_alexander_c4" else "average_transitivity",
    modularity = if (is.null(communities)) NA_real_ else igraph::modularity(communities)
  )
  data.table::fwrite(
    nodes,
    file.path(SNA_DIR, paste0(tools::file_path_sans_ext(basename(path)), "_centrality.csv"))
  )

  # A lightweight reproducible overview plot (subsampled for large graphs).
  png_path <- file.path(PLOT_DIR, paste0(tools::file_path_sans_ext(basename(path)), ".png"))
  grDevices::png(png_path, width = 1400, height = 1000, res = 140)
  tryCatch({
    set.seed(42)
    if (igraph::vcount(g) > 0L) {
      g_plot <- g
      plot_title <- basename(path)
      if (igraph::vcount(g) > MAX_PLOT_NODES) {
        ord <- order(deg, decreasing = TRUE)
        keep <- ord[seq_len(MAX_PLOT_NODES)]
        g_plot <- igraph::induced_subgraph(g, keep)
        plot_title <- paste0(basename(path), " (top ", MAX_PLOT_NODES, " nodes by degree)")
      }
      vertex_colors <- if ("type" %in% igraph::vertex_attr_names(g_plot)) {
        ifelse(igraph::vertex_attr(g_plot, "type") == "student", "#2C7FB8", "#F03B20")
      } else "#4D4D4D"
      igraph::plot.igraph(
        g_plot, layout = igraph::layout_with_fr(g_plot),
        vertex.color = vertex_colors, vertex.size = 4,
        vertex.label = NA, edge.width = 0.6,
        main = plot_title
      )
    } else {
      graphics::plot.new(); graphics::title(main = basename(path))
    }
  }, finally = grDevices::dev.off())
  stats
}

if (!length(graph_files)) stop("No GraphML files found. Run R/03_build_networks.R first.")
stats <- data.table::rbindlist(lapply(graph_files, analyse_graph), fill = TRUE)
data.table::fwrite(stats, file.path(SNA_DIR, "network_statistics.csv"))
writeLines(c(
  "# Phase 4 SNA report",
  "",
  "The CSV files in this folder contain structural statistics and node-level",
  "centrality for every exported network. Community labels and sizes use Louvain",
  "community detection; modularity and clustering are reported per graph.",
  "",
  "- Bipartite networks report Robins-Alexander $C_4$ clustering; projected",
  "  unipartite networks report average local transitivity.",
  "- Closeness centrality is computed within each connected presentation",
  "  component (0 for isolated nodes) using unweighted shortest paths.",
  paste0("- For graphs exceeding ", MAX_EXACT_CENTRALITY_EDGES,
         " edges, betweenness and closeness use path cutoff ", CENTRALITY_CUTOFF, ".")
), file.path(SNA_DIR, "SNA_report.md"))
message("Phase 4 complete. Results are in outputs/sna/.")
