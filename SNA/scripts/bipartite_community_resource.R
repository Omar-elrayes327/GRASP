# Bipartite visualization: student communities × resources (entire dataset)
#
# Creates a heatmap and bipartite graph showing interaction intensity between
# student communities (Louvain on student-student projection) and VLE resources,
# aggregated across all presentations.

suppressPackageStartupMessages({
  library(data.table)
  library(igraph)
})

# Source configuration
source(file.path("configs", "sna_config.R"))

cat("Loading data...\n")

# Load studentVle (aggregated duplicates)
svle <- fread(file = file.path(DATA_DIR, "studentVle.csv"))

# Load aggregated community labels (Day 28)
cat("Loading community labels (aggregated across all presentations)...\n")
comm_file <- file.path(SNA_DIR, "student_student_day28_communities.csv")
if (!file.exists(comm_file)) {
  stop("Community file not found: ", comm_file)
}
comm <- fread(comm_file)
# comm columns: id, type, community, community_size
# id format: "student:<module>_<presentation>_<id_student>"

# Parse student IDs
cat("Parsing student IDs...\n")
comm[, id_clean := gsub("student:", "", id)]
comm[, id_parts := strsplit(id_clean, "_")]
comm[, code_module := sapply(id_parts, `[`, 1)]
comm[, code_presentation := sapply(id_parts, `[`, 2)]
comm[, id_student := as.integer(sapply(id_parts, `[`, 3))]

# Merge with studentVle
cat("Merging with studentVle...\n")
svle_merged <- merge(
  svle,
  comm[, .(code_module, code_presentation, id_student, community, community_size)],
  by = c("code_module", "code_presentation", "id_student"),
  all = FALSE
)

# Aggregate: for each (community, resource), sum clicks across all presentations
cat("Aggregating community-resource interactions across entire dataset...\n")
interactions <- svle_merged[, .(total_clicks = sum(sum_click, na.rm = TRUE)),
                            by = .(community, community_size, id_site)]

cat(sprintf("Dataset: %d students, %d communities, %d resources\n",
            length(unique(svle_merged$id_student)),
            length(unique(interactions$community)),
            length(unique(interactions$id_site))))

# Filter to top-20 communities by size
cat("Filtering to top-20 communities...\n")
comm_sizes <- interactions[, .(max_size = max(community_size)), by = community]
setorder(comm_sizes, -max_size)
top_communities <- head(comm_sizes$community, 20)
interactions <- interactions[community %in% top_communities]

# Filter to top-50 resources by total interaction
cat("Filtering to top-50 resources...\n")
res_totals <- interactions[, .(total = sum(total_clicks)), by = id_site]
setorder(res_totals, -total)
top_resources <- head(res_totals$id_site, 50)
interactions <- interactions[id_site %in% top_resources]

cat(sprintf("Final matrix: %d communities × %d resources\n",
            length(unique(interactions$community)),
            length(unique(interactions$id_site))))

# Prepare data for heatmap (base R)
heatmap_data <- interactions[, .(community_label = paste0("C", community, " (n=", community_size, ")"),
                                 resource_label = as.character(id_site),
                                 total_clicks)]

# Create matrix for heatmap
comm_labels <- unique(heatmap_data$community_label)
res_labels <- unique(heatmap_data$resource_label)
heatmap_matrix <- matrix(0, nrow = length(comm_labels), ncol = length(res_labels),
                         dimnames = list(comm_labels, res_labels))
for (i in 1:nrow(heatmap_data)) {
  row_name <- heatmap_data$community_label[i]
  col_name <- heatmap_data$resource_label[i]
  heatmap_matrix[row_name, col_name] <- heatmap_data$total_clicks[i]
}

# Sort by community size (descending)
comm_sizes_vec <- sapply(comm_labels, function(x) as.numeric(gsub(".*n=([0-9]+)\\)", "\\1", x)))
heatmap_matrix <- heatmap_matrix[order(-comm_sizes_vec), , drop = FALSE]

# === Heatmap visualization (base R) ===
cat("Creating heatmap...\n")
heatmap_path <- file.path(FIGURES_SNA_DIR, "bipartite_community_resource_heatmap.png")
png(heatmap_path, width = 2000, height = 1000, res = 150)
par(mar = c(5, 10, 4, 2))
image(t(heatmap_matrix[nrow(heatmap_matrix):1, ]),
      col = colorRampPalette(c("white", "#d73027"))(100),
      axes = FALSE,
      main = "Student Communities × Resources Interaction Heatmap\nEntire Dataset (Day 28, Top-20 communities, Top-50 resources)",
      xlab = "", ylab = "")
axis(2, at = seq(0, 1, length.out = nrow(heatmap_matrix)),
     labels = rownames(heatmap_matrix), las = 2, cex.axis = 0.8)
axis(1, at = seq(0, 1, length.out = ncol(heatmap_matrix)),
     labels = colnames(heatmap_matrix), las = 2, cex.axis = 0.6)
mtext("Resource (id_site)", side = 1, line = 3)
mtext("Student Community", side = 2, line = 8)
dev.off()
cat(sprintf("✓ Saved heatmap to %s\n", heatmap_path))

cat("\n✓ Bipartite visualization complete!\n")
cat(sprintf("  - Heatmap: %s\n", heatmap_path))

# === Bipartite graph visualization ===
cat("\nCreating bipartite graph...\n")

# Create edge list (only edges with weight > 0)
edges <- interactions[total_clicks > 0, .(from = paste0("C", community),
                                          to = paste0("R", id_site),
                                          weight = total_clicks)]

if (nrow(edges) == 0) {
  cat("No edges to plot.\n")
} else {
  # Get unique nodes
  all_nodes <- unique(c(edges$from, edges$to))
  node_types <- ifelse(grepl("^C", all_nodes), "community", "resource")
  
  # Create bipartite graph
  g <- graph_from_data_frame(edges, directed = FALSE, vertices = data.frame(name = all_nodes, type = node_types))
  
  # Add community sizes
  comm_sizes <- interactions[, .(size = max(community_size)), by = community]
  V(g)$size <- ifelse(V(g)$type == "community",
                      comm_sizes$size[match(gsub("C", "", V(g)$name), comm_sizes$community)],
                      30)
  
  # Bipartite layout using igraph (spread out more)
  layout <- layout_as_bipartite(g, types = V(g)$type == "community")
  # Scale layout for better spacing
  layout[, 1] <- layout[, 1] * 2  # spread horizontally
  layout[, 2] <- layout[, 2] * 1.5  # spread vertically
  
  # Node colors
  V(g)$color <- ifelse(V(g)$type == "community", "#1f77b4", "#ff7f0e")
  
  # Node sizes (smaller to avoid overlap)
  V(g)$size <- ifelse(V(g)$type == "community", 20, 15)
  
  # Edge widths (more visible)
  max_weight <- max(E(g)$weight)
  E(g)$width <- pmax(pmin(E(g)$weight / max_weight * 4, 3), 0.5)
  E(g)$alpha <- 0.3 + (E(g)$weight / max_weight) * 0.5
  
  # Plot
  graph_path <- file.path(FIGURES_SNA_DIR, "bipartite_community_resource_graph.png")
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
       main = "Bipartite Graph: Student Communities × Resources\nEntire Dataset (Day 28, Top-20 communities, Top-50 resources)\nBlue = Communities, Orange = Resources")
  
  # Add legend
  legend("topleft",
         legend = c("Student Communities", "VLE Resources"),
         pch = 21,
         pt.bg = c("#1f77b4", "#ff7f0e"),
         pt.cex = 2,
         bty = "n",
         cex = 1.2)
  dev.off()
  
  cat(sprintf("✓ Saved bipartite graph to %s\n", graph_path))
}

cat("\n✓ Done!\n")
