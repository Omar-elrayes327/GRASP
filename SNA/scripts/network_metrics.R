# Phase 4a: structural network statistics and node-level centrality ----------
config_path <- c("configs/sna_config.R", "../configs/sna_config.R", "../../configs/sna_config.R")
config_path <- config_path[file.exists(config_path)][1L]
if (is.na(config_path)) stop("Cannot locate configs/sna_config.R. Run from the repository root.")
source(config_path)

unlink(list.files(SNA_DIR, pattern = "_centrality\\.csv$", full.names = TRUE))

graph_files <- sort(list.files(NETWORK_DIR, pattern = "\\.graphml$", full.names = TRUE))
if (!length(graph_files)) {
  stop("No GraphML files found in ", NETWORK_DIR, ". Run SNA/scripts/network_construction.R first.")
}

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

safe_diameter <- function(g, is_large) {
  if (!igraph::ecount(g)) return(NA_integer_)
  comp <- igraph::components(g)
  largest_vids <- which(comp$membership == which.max(comp$csize))
  if (length(largest_vids) < 2L) return(NA_integer_)
  subg <- igraph::induced_subgraph(g, largest_vids)
  if (is_large) {
    if ("cutoff" %in% names(formals(igraph::diameter))) {
      return(as.integer(igraph::diameter(subg, directed = FALSE, weights = NA,
                                         unconnected = TRUE, cutoff = CENTRALITY_CUTOFF * 10L)))
    }
  }
  as.integer(igraph::diameter(subg, directed = FALSE, weights = NA, unconnected = TRUE))
}

safe_avg_path_length <- function(g, is_large, sample_n = 1000L) {
  if (!igraph::ecount(g)) return(NA_real_)
  comp <- igraph::components(g)
  largest_vids <- which(comp$membership == which.max(comp$csize))
  if (length(largest_vids) < 2L) return(NA_real_)
  subg <- igraph::induced_subgraph(g, largest_vids)
  n <- igraph::vcount(subg)
  if (is_large && n > sample_n) {
    set.seed(42)
    vids <- sample(igraph::V(subg), min(sample_n, n))
    d <- igraph::distances(subg, v = vids, to = igraph::V(subg),
                           weights = NA)
    d[!is.finite(d)] <- NA
    return(as.numeric(mean(d, na.rm = TRUE)))
  }
  avg_path_fn <- if (exists("mean_distance", where = asNamespace("igraph"), mode = "function")) {
    igraph::mean_distance
  } else {
    igraph::average_path_length
  }
  as.numeric(avg_path_fn(subg, directed = FALSE, unconnected = TRUE))
}

safe_assortativity <- function(g) {
  if (!igraph::ecount(g)) return(NA_real_)
  deg <- igraph::degree(g, mode = "all")
  if (max(deg) < 2L) return(NA_real_)
  tryCatch(as.numeric(igraph::assortativity_degree(g, directed = FALSE)),
           error = function(e) NA_real_)
}

compute_metrics <- function(path) {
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

  clust <- if (is_bip) {
    bipartite_clustering_c4(g, v_types)
  } else {
    igraph::transitivity(g, type = "average", isolates = "zero")
  }

  comp <- igraph::components(g)
  largest_comp_size <- if (length(comp$csize)) max(comp$csize) else NA_integer_
  assort <- safe_assortativity(g)
  diam <- safe_diameter(g, is_large)
  avg_path <- safe_avg_path_length(g, is_large)

  nodes <- data.table::data.table(
    id = igraph::V(g)$name,
    type = if (!is.null(v_types)) as.character(v_types) else NA_character_,
    degree = as.numeric(deg),
    weighted_degree = as.numeric(w_deg),
    betweenness = as.numeric(btw),
    closeness = as.numeric(clo),
    pagerank = as.numeric(pr)
  )
  data.table::fwrite(
    nodes,
    file.path(SNA_DIR, paste0(tools::file_path_sans_ext(basename(path)), "_centrality.csv"))
  )

  data.table::data.table(
    network = basename(path),
    nodes = igraph::vcount(g),
    edges = igraph::ecount(g),
    density = igraph::edge_density(g, loops = FALSE),
    components = comp$no,
    isolated_nodes = sum(deg == 0),
    largest_component = largest_comp_size,
    average_degree = mean(deg),
    diameter = diam,
    average_path_length = avg_path,
    assortativity_degree = assort,
    clustering_coefficient = clust,
    clustering_metric = if (is_bip) "robins_alexander_c4" else "average_transitivity"
  )
}

stats <- data.table::rbindlist(lapply(graph_files, compute_metrics), fill = TRUE)
data.table::fwrite(stats, file.path(TABLES_DIR, "network_statistics.csv"))

# --- Degree distribution (A1) ------------------------------------------------

MATRICES_DIR <- file.path(SNA_TASK_DIR, "matrices")
dir.create(MATRICES_DIR, recursive = TRUE, showWarnings = FALSE)

deg_dist_rows <- list()
for (path in graph_files) {
  g <- igraph::read_graph(path, format = "graphml")
  if (igraph::ecount(g)) igraph::E(g)$weight <- as.numeric(igraph::E(g)$weight)
  if (igraph::is_directed(g)) {
    g <- igraph::as.undirected(g, mode = "collapse",
                               edge.attr.comb = list(weight = "sum", "ignore"))
  }
  net_name <- tools::file_path_sans_ext(basename(path))
  deg <- igraph::degree(g, mode = "all")
  tab <- table(degree = deg)
  dd <- data.table::as.data.table(tab)
  dd[, network := net_name]
  dd[, proportion := as.numeric(N) / sum(N)]
  dd[, cumulative := cumsum(as.numeric(N)) / sum(N)]
  deg_dist_rows[[length(deg_dist_rows) + 1L]] <- dd

  # --- Adjacency matrix export (A4) -------------------------------------------
  adj <- igraph::as_adjacency_matrix(g, attr = "weight", sparse = TRUE)
  saveRDS(adj, file.path(MATRICES_DIR, paste0(net_name, "_adjacency.rds")))

  # --- Incidence matrix for bipartite graphs (A4) -----------------------------
  v_types <- if ("type" %in% igraph::vertex_attr_names(g)) igraph::vertex_attr(g, "type") else NULL
  is_bip <- !is.null(v_types) && all(v_types %in% c("student", "resource")) &&
    any(v_types == "student") && any(v_types == "resource")
  if (is_bip) {
    s_idx <- which(v_types == "student")
    r_idx <- which(v_types == "resource")
    el <- igraph::as_edgelist(g, names = FALSE)
    w <- if (igraph::ecount(g)) as.numeric(igraph::E(g)$weight) else rep(1, nrow(el))
    s_pos1 <- match(el[, 1], s_idx, nomatch = 0L)
    r_pos1 <- match(el[, 1], r_idx, nomatch = 0L)
    s_pos2 <- match(el[, 2], s_idx, nomatch = 0L)
    r_pos2 <- match(el[, 2], r_idx, nomatch = 0L)
    is_s1_r2 <- s_pos1 > 0L & r_pos2 > 0L
    is_r1_s2 <- r_pos1 > 0L & s_pos2 > 0L
    row_idx <- c(s_pos1[is_s1_r2], s_pos2[is_r1_s2])
    col_idx <- c(r_pos2[is_s1_r2], r_pos1[is_r1_s2])
    edge_weights <- c(w[is_s1_r2], w[is_r1_s2])
    inc <- Matrix::sparseMatrix(
      i = row_idx, j = col_idx, x = edge_weights,
      dims = c(length(s_idx), length(r_idx)),
      dimnames = list(igraph::V(g)$name[s_idx], igraph::V(g)$name[r_idx])
    )
    saveRDS(inc, file.path(MATRICES_DIR, paste0(net_name, "_incidence.rds")))
  }
}

deg_dist_all <- data.table::rbindlist(deg_dist_rows, fill = TRUE)
data.table::fwrite(deg_dist_all, file.path(TABLES_DIR, "degree_distribution.csv"))

# --- Degree distribution plot -------------------------------------------------

grDevices::png(file.path(FIGURES_SNA_DIR, "degree_distribution.png"),
               width = 1600, height = 1000, res = 150)
graphics::par(mfrow = c(2, 2), mar = c(5, 5, 3, 2))
target_nets <- c("student_student_day28", "student_student_day56",
                 "student_resource_day28", "resource_resource_day28")
for (net in target_nets) {
  sub <- deg_dist_all[network == net]
  if (!nrow(sub)) next
  sub_pos <- sub[as.numeric(degree) > 0]
  if (!nrow(sub_pos)) next
  graphics::plot(as.numeric(sub_pos$degree), as.numeric(sub_pos$proportion),
                 log = "xy", pch = 16, cex = 0.8,
                 col = grDevices::adjustcolor("#2C7FB8", alpha.f = 0.7),
                 xlab = "Degree (log)", ylab = "P(k) (log)",
                 main = paste0(net, "\n(degree distribution)"))
  graphics::grid(col = "gray80")
}
grDevices::dev.off()

message("Network metrics complete. Node centralities in data/SNA_task/metrics/, matrices in data/SNA_task/matrices/, degree distribution in reports/tables/, and summary in reports/tables/network_statistics.csv.")
