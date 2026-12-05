# GRASP

Graph-based Retention and Academic Success Prediction.

## Repository Structure

- `configs/`: Shared R SNA configuration and helper utilities (`sna_config.R`, `sna_helpers.R`).
- `data/`: OULAD raw tables (`raw/`), documentation (`data_documentation/`), cleaned datasets (`processed/`), schemas (`schemas/`), and SNA graph/metric outputs (`SNA_task/`).
- `SNA/`: R network pipeline (`scripts/`) and SNA documentation (`SNA/README.md`).
- `src/`: Python ML modules (`data_processing/`, `features/`, `models/`, `evaluation/`, `visualization/`, `pipelines/`).
- `artifacts/models/`: Saved model artifacts.
- `notebooks/`: Exploratory and experimental notebooks.
- `dashboard/`: Interactive dashboard entrypoint (`app.py`, `components/`).
- `reports/`: Generated figures (`figures/SNA/`), summary tables (`tables/`), and `final_report.md`.
- `tests/`: Automated tests.
- `proposal/`: Project proposal PDF.

## R SNA Pipeline

Run from the repository root:

```r
install.packages(c("data.table", "igraph", "Matrix"))
source("SNA/scripts/data_preparation.R")
source("SNA/scripts/network_construction.R")
source("SNA/scripts/network_metrics.R")
source("SNA/scripts/community_detection.R")
source("SNA/scripts/visualization.R")
```

See [SNA/README.md](SNA/README.md) for detailed outputs and methodology notes.
