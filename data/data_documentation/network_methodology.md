# GRASP network methodology (Phase 1)

- Cutoffs: Day 28 and Day 56, using `date <= cutoff`.
- Weekly snapshots: weeks -4 through 7 (`week = floor(date / 7)`), capped at `date <= 56` so pre-course weeks (`< 0`) remain distinct and no post-cutoff data leaks.
- Node IDs: unified `student:<module>_<presentation>_<id_student>` and `resource:<module>_<presentation>_<id_site>` across bipartite and projected graphs.
- Zero-click students: all enrolled students from `studentInfo.csv` are seeded into student-containing networks as isolated vertices when inactive.
- Resource metadata: `activity_type` from `vle.csv` is attached to resource nodes.
- Student-resource edge weight: sum of `sum_click` for a student-resource pair.
- Student-student projection: per-presentation cosine similarity (`similarity > 0.3`, top-15 neighbors per student, excluding homepage).
- Resource-resource projection: per-presentation similarity between resource student profiles.
- The temporal network is exported as a student-resource graph per weekly snapshot.
- Duplicate event rows are aggregated; OULAD `?` markers and missing values are normalized to NA.
