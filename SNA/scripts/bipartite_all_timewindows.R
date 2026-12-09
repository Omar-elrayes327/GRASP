# Comprehensive Bipartite Network Visualization: Student Communities × Resources
# Generates visualizations for Day 28, Day 56, and all weekly snapshots

suppressPackageStartupMessages({
  library(data.table)
  library(igraph)
})

source(file.path("configs", "sna_config.R"))

# ============================================================================
# Configuration
# ============================================================================

# Time windows to visualize
TIME_WINDOWS <- list(
  list(name = "day28", label = "Day 28", comm_suffix = "day28", edge_suffix = "day28"),
  list(name = "day56", label = "Day 56", comm_suffix = "day56", edge_suffix = "day56"),
  list(name = "week-4", label = "Week -4", comm_suffix = "day28", edge_suffix = "week-4"),
  list(name = "week-3", label = "Week -3", comm_suffix = "day28", edge_suffix = "week-3"),
  list(name = "week-2", label = "Week -2", comm_suffix = "day28", edge_suffix = "week-2"),
  list(name = "week-1", label = "Week -1", comm_suffix = "day28", edge_suffix = "week-1"),
  list(name = "week0", label = "Week 0", comm_suffix = "day28", edge_suffix = "week0"),
  list(name = "week1", label = "Week 1", comm_suffix = "day28", edge_suffix = "week1"),
  list(name = "week2", label = "Week 2", comm_suffix = "day28", edge_suffix = "week2"),
  list(name = "week3", label = "Week 3", comm_suffix = "day28", edge_suffix = "week3"),
  list(name = "week4", label = "Week 4", comm_suffix = "day28", edge_suffix = "week4"),
  list(name = "week5", label = "Week 5", comm_suffix = "day28", edge_suffix = "week5"),
  list(name = "week6", label = "Week 6", comm_suffix = "day28", edge_suffix = "week6"),
  list(name = "week7", label = "Week 7", comm_suffix = "day28", edge_suffix = "week7")
)

# Visualization parameters
TOP_COMMUNITIES <- 20
TOP_RESOURCES <- 50

# ============================================================================
# Load raw data (once)
# ============================================================================

cat("Loading raw data...\n")
svle <- fread(file = file.path(DATA_DIR, "studentVle.csv"))

# ============================================================================
# Function to generate bipartite visualization for one time window
# ============================================================================

generate_bipartite_viz <- function(tw) {
  cat(sprintf("\n=== Processing: %s ===\n", tw$label))
  
  # Load community labels
  comm_file <- file.path(SNA_DIR, sprintf("student_student_%s_communities.csv", tw$comm_suffix))
  if (!file.exists(comm_file)) {
    cat(sprintf("  WARNING: Community file not found: %s\n", comm_file))
    return(NULL)
  }
  
  comm <- fread(comm_file)
  comm[, id_clean := gsub("student:", "", id)]
  comm[, id_parts := strsplit(id_clean, "_")]
  comm[, code_module := sapply(id_parts, `[`, 1)]
  comm[, code_presentation := sapply(id_parts, `[`, 2)]
  comm[, id_student := as.integer(sapply(id_parts, `[`, 3))]
  
  # Load student-resource edges for this time window
  edge_file <- file.path(SNA_DIR, sprintf("../networks/edges_student_resource_%s.csv", tw$edge_suffix))
  if (!file.exists(edge_file)) {
    cat(sprintf("  WARNING: Edge file not found: %s\n", edge_file))
    return(NULL)
  }
  
  edges <- fread(edge_file)
  # edges columns: from, to, weight (from=student, to=resource)
  # Parse student IDs from 'from' column
  edges[, from_clean := gsub("student:", "", from)]
  edges[, from_parts := strsplit(from_clean, "_")]
  edges[, code_module := sapply(from_parts, `[`, 1)]
  edges[, code_presentation := sapply(from_parts, `[`, 2)]
  edges[, id_student := as.integer(sapply(from_parts, `[`, 3))]
  
  # Parse resource IDs from 'to' column
  edges[, to_clean := gsub("resource:", "", to)]
  edges[, to_parts := strsplit(to_clean, "_")]
  edges[, id_site := as.integer(sapply(to_parts, `[`, 3))]
  
  # Merge with communities
  merged <- merge(
    edges[, .(code_module, code_presentation, id_student, id_site, weight)],
    comm[, .(code_module, code_presentation, id_student, community, community_size)],
    by = c("code_module", "code_presentation", "id_student"),
    all = FALSE
  )
  
  if (nrow(merged) == 0) {
    cat("  WARNING: No interactions found after merge\n")
    return(NULL)
  }
  
  # Aggregate: for each (community, resource), sum weights
  interactions <- merged[, .(total_clicks = sum(weight, na.rm = TRUE)),
                         by = .(community, community_size, id_site)]
  
  cat(sprintf("  Dataset: %d students, %d communities, %d resources\n",
              length(unique(merged$id_student)),
              length(unique(interactions$community)),
              length(unique(interactions$id_site))))
  
  # Filter to top communities by size
  comm_sizes <- interactions[, .(max_size = max(community_size)), by = community]
  setorder(comm_sizes, -max_size)
  top_comms <- head(comm_sizes$community, TOP_COMMUNITIES)
  interactions <- interactions[community %in% top_comms]
  
  # Filter to top resources by total interaction
  res_totals <- interactions[, .(total = sum(total_clicks)), by = id_site]
  setorder(res_totals, -total)
  top_res <- head(res_totals$id_site, TOP_RESOURCES)
  interactions <- interactions[id_site %in% top_res]
  
  cat(sprintf("  Final: %d communities × %d resources\n",
              length(unique(interactions$community)),
              length(unique(interactions$id_site))))
  
  # Prepare output paths
  heatmap_path <- file.path(FIGURES_SNA_DIR, sprintf("bipartite_community_resource_%s_heatmap.png", tw$name))
  graph_path <- file.path(FIGURES_SNA_DIR, sprintf("bipartite_community_resource_%s_graph.png", tw$name))
  
  # === Heatmap ===
  heatmap_data <- interactions[, .(community_label = paste0("C", community, " (n=", community_size, ")"),
                                   resource_label = as.character(id_site),
                                   total_clicks)]
  
  comm_labels <- unique(heatmap_data$community_label)
  res_labels <- unique(heatmap_data$resource_label)
  heatmap_matrix <- matrix(0, nrow = length(comm_labels), ncol = length(res_labels),
                           dimnames = list(comm_labels, res_labels))
  for (i in 1:nrow(heatmap_data)) {
    heatmap_matrix[heatmap_data$community_label[i], heatmap_data$resource_label[i]] <- heatmap_data$total_clicks[i]
  }
  
  comm_sizes_vec <- sapply(comm_labels, function(x) as.numeric(gsub(".*n=([0-9]+)\\)", "\\1", x)))
  heatmap_matrix <- heatmap_matrix[order(-comm_sizes_vec), , drop = FALSE]
  
  png(heatmap_path, width = 2000, height = 1000, res = 150)
  par(mar = c(5, 10, 4, 2))
  image(t(heatmap_matrix[nrow(heatmap_matrix):1, ]),
        col = colorRampPalette(c("white", "#d73027"))(100),
        axes = FALSE,
        main = sprintf("Student Communities × Resources Interaction Heatmap\n%s (Top-%d communities, Top-%d resources)",
                       tw$label, TOP_COMMUNITIES, TOP_RESOURCES),
        xlab = "", ylab = "")
  axis(2, at = seq(0, 1, length.out = nrow(heatmap_matrix)),
       labels = rownames(heatmap_matrix), las = 2, cex.axis = 0.8)
  axis(1, at = seq(0, 1, length.out = ncol(heatmap_matrix)),
       labels = colnames(heatmap_matrix), las = 2, cex.axis = 0.6)
  mtext("Resource (id_site)", side = 1, line = 3)
  mtext("Student Community", side = 2, line = 8)
  dev.off()
  
  cat(sprintf("  ✓ Heatmap: %s\n", heatmap_path))
  
  # === Bipartite Graph ===
  edges_plot <- interactions[total_clicks > 0, .(from = paste0("C", community),
                                                  to = paste0("R", id_site),
                                                  weight = total_clicks)]
  
  if (nrow(edges_plot) == 0) {
    cat("  WARNING: No edges to plot\n")
    return(list(heatmap = heatmap_path, graph = NULL, n_comm = length(top_comms), n_res = length(top_res), n_edges = 0))
  }
  
  all_nodes <- unique(c(edges_plot$from, edges_plot$to))
  node_types <- ifelse(grepl("^C", all_nodes), "community", "resource")
  
  g <- graph_from_data_frame(edges_plot, directed = FALSE,
                             vertices = data.frame(name = all_nodes, type = node_types))
  
  comm_sizes_df <- interactions[, .(size = max(community_size)), by = community]
  V(g)$size <- ifelse(V(g)$type == "community",
                      comm_sizes_df$size[match(gsub("C", "", V(g)$name), comm_sizes_df$community)],
                      30)
  
  layout <- layout_as_bipartite(g, types = V(g)$type == "community")
  layout[, 1] <- layout[, 1] * 2
  layout[, 2] <- layout[, 2] * 1.5
  
  V(g)$color <- ifelse(V(g)$type == "community", "#1f77b4", "#ff7f0e")
  V(g)$size <- ifelse(V(g)$type == "community", 20, 15)
  
  max_weight <- max(E(g)$weight)
  E(g)$width <- pmax(pmin(E(g)$weight / max_weight * 4, 3), 0.5)
  
  png(graph_path, width = 2400, height = 1600, res = 150)
  par(mar = c(2, 2, 4, 2))
  plot(g,
       layout = layout,
       vertex.size = V(g)$size,
       vertex.label = NA,
       vertex.frame.color = "white",
       vertex.frame.width = 1,
       edge.color = adjustcolor("gray", alpha.f = 0.3),
       edge.width = E(g)$width,
       main = sprintf("Bipartite Graph: Student Communities × Resources\n%s (Top-%d communities, Top-%d resources)\nBlue = Communities, Orange = Resources",
                      tw$label, TOP_COMMUNITIES, TOP_RESOURCES))
  
  legend("topleft",
         legend = c("Student Communities", "VLE Resources"),
         pch = 21,
         pt.bg = c("#1f77b4", "#ff7f0e"),
         pt.cex = 2,
         bty = "n",
         cex = 1.2)
  dev.off()
  
  cat(sprintf("  ✓ Graph: %s\n", graph_path))
  
  return(list(
    heatmap = heatmap_path,
    graph = graph_path,
    n_comm = length(unique(interactions$community)),
    n_res = length(unique(interactions$id_site)),
    n_edges = nrow(edges_plot),
    total_clicks = sum(interactions$total_clicks)
  ))
}

# ============================================================================
# Generate all visualizations
# ============================================================================

cat("\n" , paste(rep("=", 60), collapse = ""), "\n")
cat("COMPREHENSIVE BIPARTITE NETWORK VISUALIZATION\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

results <- list()
for (tw in TIME_WINDOWS) {
  res <- generate_bipartite_viz(tw)
  if (!is.null(res)) {
    results[[tw$name]] <- res
  }
}

# ============================================================================
# Summary
# ============================================================================

cat("\n" , paste(rep("=", 60), collapse = ""), "\n")
cat("SUMMARY\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cat(sprintf("Generated visualizations for %d time windows:\n\n", length(results)))
for (name in names(results)) {
  res <- results[[name]]
  cat(sprintf("  %-10s: %d communities × %d resources, %d edges, %.0f total clicks\n",
              name, res$n_comm, res$n_res, res$n_edges, res$total_clicks))
  cat(sprintf("             Heatmap: %s\n", res$heatmap))
  if (!is.null(res$graph)) {
    cat(sprintf("             Graph:   %s\n", res$graph))
  }
}

cat("\n✓ All visualizations complete!\n")
