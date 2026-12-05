# Phase 4b: Louvain community detection and modularity summaries ------------
config_path <- c("configs/sna_config.R", "../configs/sna_config.R", "../../configs/sna_config.R")
config_path <- config_path[file.exists(config_path)][1L]
if (is.na(config_path)) stop("Cannot locate configs/sna_config.R. Run from the repository root.")
source(config_path)

unlink(list.files(SNA_DIR, pattern = "_communities\\.csv$", full.names = TRUE))

graph_files <- sort(list.files(NETWORK_DIR, pattern = "\\.graphml$", full.names = TRUE))
if (!length(graph_files)) {
  stop("No GraphML files found in ", NETWORK_DIR, ". Run SNA/scripts/network_construction.R first.")
}

detect_communities <- function(path) {
  g <- igraph::read_graph(path, format = "graphml")
  if (igraph::ecount(g)) igraph::E(g)$weight <- as.numeric(igraph::E(g)$weight)
  if (igraph::is_directed(g)) {
    g <- igraph::as.undirected(g, mode = "collapse",
                               edge.attr.comb = list(weight = "sum", "ignore"))
  }
  v_types <- if ("type" %in% igraph::vertex_attr_names(g)) igraph::vertex_attr(g, "type") else NULL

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

  nodes <- data.table::data.table(
    id = igraph::V(g)$name,
    type = if (!is.null(v_types)) as.character(v_types) else NA_character_,
    community = comm_id,
    community_size = as.integer(comm_size)
  )
  data.table::fwrite(
    nodes,
    file.path(SNA_DIR, paste0(tools::file_path_sans_ext(basename(path)), "_communities.csv"))
  )

  sizes <- if (all(is.na(comm_id))) integer(0) else tabulate(comm_id)
  data.table::data.table(
    network = basename(path),
    num_communities = length(sizes),
    modularity = if (is.null(communities)) NA_real_ else igraph::modularity(communities),
    largest_community_size = if (length(sizes)) max(sizes) else NA_integer_,
    mean_community_size = if (length(sizes)) mean(sizes) else NA_real_
  )
}

summary_dt <- data.table::rbindlist(lapply(graph_files, detect_communities), fill = TRUE)
data.table::fwrite(summary_dt, file.path(TABLES_DIR, "community_summary.csv"))
message("Community detection complete. Assignments in data/SNA_task/metrics/ and summary in reports/tables/community_summary.csv.")
