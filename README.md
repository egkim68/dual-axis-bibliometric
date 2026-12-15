# Recognition Percentile

Data and Python code for Kim and Min, *Recognition Percentile: A Journal Indicator with a Probability
Interpretation and Quantified Ranking Uncertainty* (manuscript).

A journal's Recognition Percentile (RP) is the average percentile of its articles within
field and publication year. It is reported next to the number of articles (N).

## Files

* `data/articles.csv.gz`: the articles used in the paper (anonymized journal code, field, year, citations, open access type)
* `data/example_articles.csv`: the worked example of the paper (three journals)
* `python/rp_calculator.py`: calculates N and RP from a table of journal, year and citations
* `python/02_indicators.py`: N, RP and the other journal-level numbers (Tables 4 and 6)
* `python/03_reliability.py`: reliability and persistence, including the top-10-percent share (Tables 5, 7 and 8)
* `python/04_rank_uncertainty.py`: rank intervals (Table 9)
* `python/05_shrinkage.py`: shrinking the RP of small journals toward 0.5, all seven fields (Section 3.9)
* `python/07_sjr_benchmark.py`: rank correlation of each indicator with SJR (Section 3.10); needs your own file of journal codes and SJR values, which are not published because they identify journals
* `python/08_open_access.py`: open access articles against other articles, within and between journals (Section 3.11)
* `python/09_open_access_scopus.py`: the same open access comparison from Scopus alone; needs your own Scopus export, which names journals and is not published
* `python/10_article_forecast.py`: prediction test; a journal's early-cohort score against the percentile of each late-cohort article (about 20 seconds)
* `python/11_tier_stability.py`: rank intervals and quartile stability for RP, the mean, T0, W, PP10 and the h-index in all seven fields (about 15 seconds)
* `python/12_analytic_rank_intervals.py`: rank intervals from RP and standard errors alone, checked against the bootstrap and by split-half coverage (about a minute)
* `python/13_formula_coverage_other_indicators.py`: the same split-half coverage for the mean, the year-normalized mean and W (about a minute)
* `python/06_requirements_check.py`: additivity and duplication checks (Section 3.6) and the sample description (Section 3.1)
* `python/common.py`: helper functions used by the other scripts
* `output/`: results written by the scripts, including the RP and rank interval of every journal (by code)

## Data

Article records come from the Crossref API (journal articles, 2021 to 2025, citation counts
retrieved 13 December 2026). Journals were chosen from the 2025 SCImago list: all 285
library and information science journals, plus 80 random journals in each of six other
fields. Journals with fewer than 30 articles are left out. Journal names are replaced by codes. The open access type (gold, hybrid, green, bronze, none) comes from a Scopus export matched to the Crossref records by DOI; it is available for 68 percent of the library and information science articles (`unknown` otherwise and for the other fields). One journal lists each version of an article under its own DOI; those versions are merged (citations summed, year of the first version).

## Calculating RP for your own journals

```
python python/rp_calculator.py data/example_articles.csv results.csv
```

The table needs one row per article (columns `journal`, `year`, `citations`) and must contain all
articles of the field, since they form the reference pool. Add a `field` column if the pool has
several fields. In Python, `from rp_calculator import recognition_percentile` gives the same result
for a data frame.

## Running the analysis

Run from this folder with Python 3.9 or later (numpy, pandas and scipy):

```
python python/02_indicators.py
python python/03_reliability.py
python python/04_rank_uncertainty.py
```

Scripts 03 and 04 use random resampling with a fixed seed (a minute or two each). A different
seed changes the last decimals slightly.

## License

MIT (see LICENSE).

14. `python/14_cri_comparator.py` scores the Competitive Recognition Index (CRI), its delta-method standard error, and checks the rank-interval formula for it (`output/cri_scores.csv`, `output/cri_evaluation.csv`).
15. `python/15_shared_pool_sensitivity.py` recomputes pool percentiles inside the bootstrap to test the shared reference pool, and counts indistinguishable tiers (`output/shared_pool_sensitivity.csv`).
