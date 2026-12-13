# Recognition Percentile

Data and R code for Kim and Min, *Separating Output from Recognition in Journal Evaluation:
A Percentile-Based Dual-Axis Indicator* (manuscript).

A journal's Recognition Percentile (RP) is the average percentile of its articles within
field and publication year. It is reported next to the number of articles (N).

## Files

* `data/articles.csv.gz`: the articles used in the paper (anonymized journal code, field, year, citations)
* `data/example_articles.csv`: the worked example of the paper (three journals)
* `R/rp_calculator.R` and `python/rp_calculator.py`: calculate N and RP from a table of journal, year and citations (same result in R or Python)
* `R/02_indicators.R`: N, RP and the other journal-level numbers (Table 4)
* `R/03_reliability.R`: reliability and persistence (Tables 5, 7 and 8)
* `R/04_rank_uncertainty.R`: rank intervals (Table 9)
* `R/00_functions.R`: helper functions used by the other scripts
* `output/`: results written by the scripts, including the RP and rank interval of every journal (by code)

## Data

Article records come from the Crossref API (journal articles, 2021 to 2025, citation counts
retrieved 13 December 2026). Journals were chosen from the 2025 SCImago list: all 285
library and information science journals, plus 80 random journals in each of six other
fields. Journals with fewer than 30 articles are left out. Journal names are replaced by codes.

## Calculating RP for your own journals

```r
source("R/rp_calculator.R")
result <- recognition_percentile(read.csv("data/example_articles.csv"))
```

In Python (needs pandas):

```
python python/rp_calculator.py data/example_articles.csv results.csv
```

The table needs one row per article (journal, year, citations) and must contain all articles of
the field, since they form the reference pool.

## Running the code

Run from this folder, with R 4.0 or later (base R only):

```
Rscript R/02_indicators.R
Rscript R/03_reliability.R
Rscript R/04_rank_uncertainty.R
```

Scripts 03 and 04 use random resampling with a fixed seed. Last decimals can differ
slightly from the paper.
