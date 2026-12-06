# Shared SNA helpers ----------------------------------------------------------

read_oulad <- function(name, data_dir = DATA_DIR) {
  path <- file.path(data_dir, name)
  if (!file.exists(path)) stop("Missing file: ", path)
  first_line <- readLines(path, n = 1L, warn = FALSE)
  if (startsWith(first_line, "version https://git-lfs.github.com")) {
    stop(
      name, " is a Git LFS pointer, not the data file. ",
      "Download the LFS object from GitHub before running the pipeline."
    )
  }
  data.table::fread(path, na.strings = c("", "NA", "NULL", "?"))
}

profile_table <- function(x, name) {
  data.table::data.table(
    table = name,
    rows = nrow(x),
    columns = ncol(x),
    duplicate_rows = sum(duplicated(x)),
    missing_cells = sum(is.na(x)),
    missing_percent = round(100 * sum(is.na(x)) / max(1, as.numeric(nrow(x)) * ncol(x)), 4),
    types = paste(sprintf("%s:%s", names(x), vapply(x, typeof, character(1))),
                  collapse = "; ")
  )
}

safe_name <- function(x) gsub("[^A-Za-z0-9_-]", "_", x)

as_sparse_dgc <- function(x) {
  if (is.null(dim(x))) {
    x <- Matrix::Matrix(x, nrow = length(x), ncol = 1L, sparse = TRUE)
  } else {
    x <- Matrix::Matrix(x, sparse = TRUE)
  }
  Matrix::drop0(methods::as(x, "dgCMatrix"))
}

cosine_similarity <- function(x) {
  x <- as_sparse_dgc(x)
  if (!nrow(x) || !ncol(x) || !length(x@x)) {
    return(Matrix::sparseMatrix(i = integer(0), j = integer(0),
                                x = numeric(0), dims = c(nrow(x), nrow(x))))
  }
  den <- sqrt(Matrix::rowSums(x^2))
  den[den == 0] <- 1
  normalized <- x
  normalized@x <- normalized@x / den[normalized@i + 1L]
  Matrix::drop0(Matrix::tcrossprod(normalized))
}

jaccard_similarity <- function(x) {
  binary <- as_sparse_dgc(x)
  if (!nrow(binary) || !ncol(binary) || !length(binary@x)) {
    return(Matrix::sparseMatrix(i = integer(0), j = integer(0),
                                x = numeric(0), dims = c(nrow(binary), nrow(binary))))
  }
  binary@x[] <- 1
  intersection <- Matrix::drop0(Matrix::tcrossprod(binary))
  totals <- Matrix::rowSums(binary)
  ij <- Matrix::summary(intersection)
  ij <- ij[ij$i <= ij$j, , drop = FALSE]
  if (!nrow(ij)) return(intersection)
  denom <- totals[ij$i] + totals[ij$j] - ij$x
  ij$x <- ifelse(denom > 0, ij$x / denom, 0)
  Matrix::sparseMatrix(i = ij$i, j = ij$j, x = ij$x,
                       dims = dim(intersection), symmetric = TRUE)
}

similarity_edges <- function(mat, ids, measure = SIMILARITY,
                             cutoff = SIMILARITY_CUTOFF,
                             top_k = NULL) {
  empty_edges <- data.table::data.table(
    from = character(), to = character(),
    weight = numeric(), similarity = character()
  )
  if (length(ids) < 2L) return(empty_edges)
  if (is.null(dim(mat))) {
    mat <- Matrix::Matrix(mat, nrow = length(ids), sparse = TRUE)
  }
  sim <- switch(
    measure,
    cosine = cosine_similarity(mat),
    jaccard = jaccard_similarity(mat),
    stop("Unsupported similarity measure: ", measure)
  )
  sim <- Matrix::drop0(sim)
  ij <- Matrix::summary(sim)
  ij <- ij[ij$i < ij$j & is.finite(ij$x) & ij$x > cutoff, , drop = FALSE]
  if (!nrow(ij)) return(empty_edges)

  if (!is.null(top_k) && is.finite(top_k) && top_k > 0L) {
    k <- as.integer(top_k)
    dt <- data.table::rbindlist(list(
      data.table::data.table(i = ij$i, j = ij$j, x = ij$x),
      data.table::data.table(i = ij$j, j = ij$i, x = ij$x)
    ))
    data.table::setorder(dt, i, -x, j)
    dt <- dt[dt[, .I[seq_len(min(.N, k))], by = i]$V1]
    dt[, `:=`(u = pmin(i, j), v = pmax(i, j))]
    data.table::setorder(dt, u, v, -x)
    dt <- unique(dt, by = c("u", "v"))
    dt[, `:=`(i = u, j = v)]
  } else {
    dt <- data.table::as.data.table(ij)
  }
  if (!nrow(dt)) return(empty_edges)

  data.table::data.table(
    from = ids[dt$i], to = ids[dt$j],
    weight = dt$x, similarity = measure
  )
}

write_graphml <- function(nodes, edges, path, directed = FALSE) {
  nodes <- data.table::as.data.table(nodes)
  edges <- data.table::as.data.table(edges)
  nodes <- nodes[!is.na(id)]
  edges <- edges[stats::complete.cases(edges)]
  edges <- edges[!is.na(from) & !is.na(to)]
  nodes <- unique(nodes, by = "id")
  g <- igraph::graph_from_data_frame(edges, directed = directed, vertices = nodes)
  igraph::write_graph(g, path, format = "graphml")
}
