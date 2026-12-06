# Phase 3: construct networks, snapshots, and GraphML exports ---------------
config_path <- c("configs/sna_config.R", "../configs/sna_config.R", "../../configs/sna_config.R")
config_path <- config_path[file.exists(config_path)][1L]
if (is.na(config_path)) stop("Cannot locate configs/sna_config.R. Run from the repository root.")
source(config_path)

# Remove stale network exports so parameter changes do not leave old files.
unlink(list.files(NETWORK_DIR, pattern = "\\.(graphml|csv)$", full.names = TRUE))

clean_path <- file.path(CLEAN_DIR, "oulad_clean.rds")
if (!file.exists(clean_path)) {
  stop("Missing cleaned data: ", clean_path, ". Run SNA/scripts/data_preparation.R first.")
}
clean <- readRDS(clean_path)
vle <- data.table::copy(clean$vle)
student_info <- data.table::copy(clean$studentInfo)
events <- data.table::copy(clean$studentVle)

student_info[, student_id := paste0("student:", code_module, "_", code_presentation, "_", id_student)]
all_students <- unique(
  student_info[, .(id = student_id, type = "student",
                   code_module, code_presentation, activity_type = NA_character_)],
  by = "id"
)

vle[, resource_id := paste0("resource:", code_module, "_", code_presentation, "_", id_site)]
vle_meta <- unique(
  vle[, .(id = resource_id, type = "resource",
          code_module, code_presentation, activity_type)],
  by = "id"
)

events[, student_id := paste0("student:", code_module, "_", code_presentation, "_", id_student)]
events[, resource_id := paste0("resource:", code_module, "_", code_presentation, "_", id_site)]
events[, week := as.integer(floor(date / 7))]
events[vle_meta, activity_type := i.activity_type, on = .(resource_id = id)]

make_bipartite <- function(x, suffix) {
  edges <- x[, .(weight = sum(sum_click, na.rm = TRUE)),
             by = .(from = student_id, to = resource_id)]
  active_resources <- unique(
    x[, .(id = resource_id, type = "resource",
          code_module, code_presentation, activity_type)],
    by = "id"
  )
  nodes <- data.table::rbindlist(list(all_students, active_resources),
                                 use.names = TRUE, fill = TRUE)
  nodes <- unique(nodes, by = "id")
  data.table::fwrite(nodes, file.path(NETWORK_DIR, paste0("nodes_", suffix, ".csv")))
  data.table::fwrite(edges, file.path(NETWORK_DIR, paste0("edges_", suffix, ".csv")))
  write_graphml(nodes, edges, file.path(NETWORK_DIR, paste0(suffix, ".graphml")))
  invisible(list(nodes = nodes, edges = edges))
}

project_group <- function(grp, dimension, top_k_val) {
  if (dimension == "student") {
    wide <- grp[, .(weight = sum(sum_click, na.rm = TRUE)),
                by = .(row_id = student_id, col_id = resource_id)]
  } else {
    wide <- grp[, .(weight = sum(sum_click, na.rm = TRUE)),
                by = .(row_id = resource_id, col_id = student_id)]
  }
  ids <- unique(wide$row_id)
  cols <- unique(wide$col_id)
  if (length(ids) < 2L || !length(cols)) {
    return(data.table::data.table(from = character(), to = character(),
                                  weight = numeric(), similarity = character()))
  }
  mat <- Matrix::sparseMatrix(
    i = match(wide$row_id, ids),
    j = match(wide$col_id, cols),
    x = wide$weight,
    dims = c(length(ids), length(cols)),
    dimnames = list(ids, cols)
  )
  similarity_edges(mat, ids, top_k = top_k_val)
}

make_projection <- function(x, dimension = c("student", "resource"), suffix) {
  dimension <- match.arg(dimension)
  x_proj <- if (dimension == "student" && length(EXCLUDE_PROJECTION_ACTIVITY_TYPES)) {
    x[!(activity_type %in% EXCLUDE_PROJECTION_ACTIVITY_TYPES)]
  } else {
    x
  }
  top_k_val <- if (dimension == "student") TOP_K_NEIGHBORS else NULL
  groups <- split(x_proj, by = c("code_module", "code_presentation"), drop = TRUE)
  edge_list <- lapply(groups, project_group, dimension = dimension, top_k_val = top_k_val)
  edges <- if (length(edge_list)) {
    data.table::rbindlist(edge_list, use.names = TRUE, fill = TRUE)
  } else {
    data.table::data.table(from = character(), to = character(),
                           weight = numeric(), similarity = character())
  }
  nodes <- if (dimension == "student") {
    all_students[, .(id, type, code_module, code_presentation)]
  } else {
    unique(x_proj[, .(id = resource_id, type = "resource",
                      code_module, code_presentation, activity_type)], by = "id")
  }
  data.table::fwrite(nodes, file.path(NETWORK_DIR, paste0("nodes_", suffix, ".csv")))
  data.table::fwrite(edges, file.path(NETWORK_DIR, paste0("edges_", suffix, ".csv")))
  write_graphml(nodes, edges, file.path(NETWORK_DIR, paste0(suffix, ".graphml")))
  invisible(list(nodes = nodes, edges = edges))
}

for (cut_name in names(CUTOFFS)) {
  x <- events[date <= CUTOFFS[[cut_name]]]
  make_bipartite(x, paste0("student_resource_", cut_name))
  make_projection(x, "student", paste0("student_student_", cut_name))
  make_projection(x, "resource", paste0("resource_resource_", cut_name))
}

temporal_events <- events[date <= max(CUTOFFS)]
for (wk in SNAPSHOT_WEEKS) {
  x <- temporal_events[week == wk]
  if (nrow(x)) make_bipartite(x, paste0("student_resource_week", wk))
}
message("Network construction complete. Exports are in data/SNA_task/networks/.")
