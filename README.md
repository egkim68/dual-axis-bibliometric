# Dual-Axis Bibliometric Framework: Data and Code

This repository contains the aggregated journal-level data and R analysis code for:

> Kim, E., & Min, S. (2026). *Evaluating Journals Through Citation Distribution and Output-Recognition Balance: A Dual-Axis Metric Suite.*

## Files

| File | Description |
|------|-------------|
| `journal_metrics.csv` | Aggregated metrics for 72 Q1 LIS journals (see below) |
| `dual_axis_bibliometric.R` | Full R analysis script (Sections 1–9) |

## journal_metrics.csv — Column Definitions

| Column | Description |
|--------|-------------|
| `Journal` | Journal title (from SJR 2024) |
| `SJR` | SCImago Journal Rank score (2024) |
| `H_index` | H-index (SJR 2024) |
| `N` | Total articles published (2020–2023, from Scopus) |
| `N_plus` | Number of articles that received at least one citation |
| `C` | Total citations received |
| `MCR` | Mean Citation Rate = C / N |
| `CPR` | Cited Paper Rate = N+ / N |
| `CDS` | Citation Distribution Score = (MCR × CPR × N) / ln(N + 1) |
| `HIS` | Harmonic Impact Score = ln(1 + 2·N+·C / (N+ + C)) |
| `Quadrant` | I = high CDS & high HIS; II = low CDS & high HIS; III = low CDS & low HIS; IV = high CDS & low HIS |

## Data Sources

- **Article-level citation data**: Scopus (retrieved 2024; raw records not redistributed per Elsevier licensing terms)
- **SJR scores and journal metadata**: SCImago Journal Rankings 2024, freely available at [scimagojr.com](https://www.scimagojr.com)

## Reproducibility

To reproduce all tables and figures from the paper, run `dual_axis_bibliometric.R` in RStudio section by section. The script reads `journal_metrics.csv` (Section 1 aggregate step is bypassed when using the pre-computed file) and the SJR file available from SCImago.

Required R packages: `tidyverse`, `ggrepel`, `pheatmap`, `boot`, `patchwork`

## License

Code: MIT License  
Data (`journal_metrics.csv`): CC BY 4.0
