# Bipartite Network Analysis: Community-Resource Interactions by Student Outcome
# Correlates community-resource interaction patterns with Distinction/Pass/Fail/Withdrawn

suppressPackageStartupMessages({
  library(data.table)
  library(igraph)
})

source(file.path("configs", "sna_config.R"))

# ============================================================================
# Configuration
# ============================================================================

OUTCOMES <- c("Distinction", "Pass", "Fail", "Withdrawn")
TIME_WINDOW <- "day28"  # Use Day 28 for consistency
TOP_COMMUNITIES <- 20
TOP_RESOURCES <- 50

# ============================================================================
# Load data
# ============================================================================

cat("Loading data...\n")

# Student outcomes
sinfo <- fread(file.path(DATA_DIR, "studentInfo.csv"))

# Community labels
comm_file <- file.path(SNA_DIR, "student_student_day28_communities.csv")
comm <- fread(comm_file)
comm[, id_clean := gsub("student:", "", id)]
comm[, id_parts := strsplit(id_clean, "_")]
comm[, code_module := sapply(id_parts, `[`, 1)]
comm[, code_presentation := sapply(id_parts, `[`, 2)]
comm[, id_student := as.integer(sapply(id_parts, `[`, 3))]

# Student-resource edges
edge_file <- file.path(SNA_DIR, "../networks/edges_student_resource_day28.csv")
edges <- fread(edge_file)
edges[, from_clean := gsub("student:", "", from)]
edges[, from_parts := strsplit(from_clean, "_")]
edges[, code_module := sapply(from_parts, `[`, 1)]
edges[, code_presentation := sapply(from_parts, `[`, 2)]
edges[, id_student := as.integer(sapply(from_parts, `[`, 3))]
edges[, to_clean := gsub("resource:", "", to)]
edges[, to_parts := strsplit(to_clean, "_")]
edges[, id_site := as.integer(sapply(to_parts, `[`, 3))]

# Merge: edges + communities + outcomes
cat("Merging data...\n")
merged <- merge(
  edges[, .(code_module, code_presentation, id_student, id_site, weight)],
  comm[, .(code_module, code_presentation, id_student, community, community_size)],
  by = c("code_module", "code_presentation", "id_student"),
  all = FALSE
)

merged <- merge(
  merged,
  sinfo[, .(code_module, code_presentation, id_student, final_result)],
  by = c("code_module", "code_presentation", "id_student"),
  all = FALSE
)

cat(sprintf("Dataset: %d interactions, %d students, %d communities, %d resources\n",
            nrow(merged),
            length(unique(merged$id_student)),
            length(unique(merged$community)),
            length(unique(merged$id_site))))

# Check outcome distribution
cat("\nOutcome distribution:\n")
print(merged[, .N, by = final_result][order(-N)])

# ============================================================================
# Function to generate outcome-specific bipartite visualization
# ============================================================================

generate_outcome_viz <- function(outcome) {
  cat(sprintf("\n=== Processing: %s ===\n", outcome))
  
  # Filter to this outcome
  outcome_data <- merged[final_result == outcome]
  
  if (nrow(outcome_data) == 0) {
    cat("  WARNING: No data for this outcome\n")
    return(NULL)
  }
  
  # Aggregate: for each (community, resource), sum weights
  interactions <- outcome_data[, .(total_clicks = sum(weight, na.rm = TRUE)),
                               by = .(community, community_size, id_site)]
  
  cat(sprintf("  Students: %d, Communities: %d, Resources: %d\n",
              length(unique(outcome_data$id_student)),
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
  
  cat(sprintf("  Final: %d communities × %d resources, %d edges\n",
              length(unique(interactions$community)),
              length(unique(interactions$id_site)),
              nrow(interactions[total_clicks > 0])))
  
  # Output paths
  heatmap_path <- file.path(FIGURES_SNA_DIR, sprintf("bipartite_outcome_%s_heatmap.png", tolower(outcome)))
  graph_path <- file.path(FIGURES_SNA_DIR, sprintf("bipartite_outcome_%s_graph.png", tolower(outcome)))
  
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
        main = sprintf("Student Communities × Resources Interaction Heatmap\nOutcome: %s (Day 28, Top-%d communities, Top-%d resources)",
                       outcome, TOP_COMMUNITIES, TOP_RESOURCES),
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
    return(list(heatmap = heatmap_path, graph = NULL, n_comm = length(top_comms), n_res = length(top_res), n_edges = 0, total_clicks = sum(interactions$total_clicks)))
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
       main = sprintf("Bipartite Graph: Student Communities × Resources\nOutcome: %s (Day 28, Top-%d communities, Top-%d resources)\nBlue = Communities, Orange = Resources",
                      outcome, TOP_COMMUNITIES, TOP_RESOURCES))
  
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
    n_students = length(unique(outcome_data$id_student)),
    n_comm = length(unique(interactions$community)),
    n_res = length(unique(interactions$id_site)),
    n_edges = nrow(edges_plot),
    total_clicks = sum(interactions$total_clicks)
  ))
}

# ============================================================================
# Generate visualizations for all outcomes
# ============================================================================

cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("OUTCOME-SPECIFIC BIPARTITE NETWORK ANALYSIS\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

results <- list()
for (outcome in OUTCOMES) {
  res <- generate_outcome_viz(outcome)
  if (!is.null(res)) {
    results[[outcome]] <- res
  }
}

# ============================================================================
# Summary
# ============================================================================

cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("SUMMARY\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cat(sprintf("Generated visualizations for %d outcome classes:\n\n", length(results)))
for (outcome in names(results)) {
  res <- results[[outcome]]
  cat(sprintf("  %-12s: %d students, %d communities × %d resources, %d edges, %.0f total clicks\n",
              outcome, res$n_students, res$n_comm, res$n_res, res$n_edges, res$total_clicks))
  cat(sprintf("               Heatmap: %s\n", res$heatmap))
  if (!is.null(res$graph)) {
    cat(sprintf("               Graph:   %s\n", res$graph))
  }
}

cat("\n✓ All outcome visualizations complete!\n")
