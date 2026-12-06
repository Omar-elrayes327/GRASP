# Phase 1: profile, clean, and document the OULAD tables ---------------------
config_path <- c("configs/sna_config.R", "../configs/sna_config.R", "../../configs/sna_config.R")
config_path <- config_path[file.exists(config_path)][1L]
if (is.na(config_path)) stop("Cannot locate configs/sna_config.R. Run from the repository root.")
source(config_path)

files <- c("courses.csv", "assessments.csv", "vle.csv", "studentInfo.csv",
           "studentRegistration.csv", "studentAssessment.csv", "studentVle.csv")

raw <- lapply(files, read_oulad)
names(raw) <- sub("\\.csv$", "", files)

profiles <- data.table::rbindlist(
  Map(profile_table, raw, names(raw)), fill = TRUE
)
data.table::fwrite(profiles, file.path(DOC_DIR, "table_profile.csv"))

# Natural keys documented by OULAD. Duplicates in event tables are aggregated
# rather than silently dropped, preserving click totals.
clean <- raw
clean$studentVle <- clean$studentVle[
  , .(sum_click = sum(sum_click, na.rm = TRUE)),
  by = .(code_module, code_presentation, id_student, id_site, date)
]
clean$studentAssessment <- clean$studentAssessment[
  , .(date_submitted = data.table::first(date_submitted),
      is_banked = data.table::first(is_banked),
      score = data.table::first(score)),
  by = .(id_assessment, id_student)
]

# Normalize common missing-value representations (including OULAD "?") and types.
for (nm in names(clean)) {
  for (j in names(clean[[nm]])) {
    if (is.character(clean[[nm]][[j]])) {
      clean[[nm]][[j]] <- trimws(clean[[nm]][[j]])
      clean[[nm]][[j]][clean[[nm]][[j]] %in% c("", "NA", "NULL", "?")] <- NA_character_
      sample_vals <- utils::head(clean[[nm]][[j]][!is.na(clean[[nm]][[j]])], 200L)
      if (length(sample_vals) && is.numeric(utils::type.convert(sample_vals, as.is = TRUE))) {
        converted <- utils::type.convert(clean[[nm]][[j]], as.is = TRUE)
        if (is.numeric(converted)) clean[[nm]][[j]] <- converted
      }
    }
  }
}

saveRDS(clean, file.path(CLEAN_DIR, "oulad_clean.rds"), compress = FALSE)
clean_profiles <- data.table::rbindlist(
  Map(profile_table, clean, names(clean)), fill = TRUE
)
data.table::fwrite(clean_profiles, file.path(DOC_DIR, "clean_table_profile.csv"))

methodology <- c(
  "# GRASP network methodology (Phase 1)",
  "",
  "- Cutoffs: Day 28 and Day 56, using `date <= cutoff`.",
  paste0("- Weekly snapshots: weeks ", min(SNAPSHOT_WEEKS), " through ",
         max(SNAPSHOT_WEEKS), " (`week = floor(date / 7)`), capped at `date <= ",
         max(CUTOFFS), "` so pre-course weeks (`< 0`) remain distinct and no post-cutoff data leaks."),
  "- Node IDs: unified `student:<module>_<presentation>_<id_student>` and `resource:<module>_<presentation>_<id_site>` across bipartite and projected graphs.",
  "- Zero-click students: all enrolled students from `studentInfo.csv` are seeded into student-containing networks as isolated vertices when inactive.",
  "- Resource metadata: `activity_type` from `vle.csv` is attached to resource nodes.",
  "- Student-resource edge weight: sum of `sum_click` for a student-resource pair.",
  paste0("- Student-student projection: per-presentation ", SIMILARITY,
         " similarity (`similarity > ", SIMILARITY_CUTOFF, "`, top-",
         TOP_K_NEIGHBORS, " neighbors per student",
         if (length(EXCLUDE_PROJECTION_ACTIVITY_TYPES))
           paste0(", excluding ", paste(EXCLUDE_PROJECTION_ACTIVITY_TYPES, collapse = ", "))
         else "", ")."),
  "- Resource-resource projection: per-presentation similarity between resource student profiles.",
  "- The temporal network is exported as a student-resource graph per weekly snapshot.",
  "- Duplicate event rows are aggregated; OULAD `?` markers and missing values are normalized to NA."
)
writeLines(methodology, file.path(DOC_DIR, "network_methodology.md"))
message("Data preparation complete. Clean data in data/processed/ and profiles in data/data_documentation/.")
