"""Shrinking the RP of a small journal toward 0.5 (Section 3.9 of the paper), in all seven fields.

RP of a journal with n articles is a mean of percentiles. Because the pool mean of percentiles is
exactly 0.5 in every field and year, there is a natural value to shrink toward, with no prior mean
to estimate. The shrunk score is  (n * RP + k * 0.5) / (n + k),  where k is the variance of one
article's percentile divided by the variance of true RP between journals. Its posterior standard
deviation is  s / sqrt(n + k).

Test: the early cohort (2021 and 2022) predicts the late cohort (2024 and 2025). Journals have 30 or
more articles in each cohort. Small journals are simulated by drawing n articles of each journal
from the early cohort, 300 times.  Reported: root mean squared error against the late RP, and the
share of late RPs inside a 95 percent interval around the early score (interval widened by the
sampling error of the late RP).
Run from the repository folder:  python python/05_shrinkage.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import load_articles, FIELDS

REPS = 300
ALL = load_articles()
rows = []

for seed, field in enumerate(FIELDS, start=1):
    d = ALL[ALL["field"] == field]
    early = d[d["year"].isin([2021, 2022])]
    late = d[d["year"].isin([2024, 2025])]
    e = early.groupby("journal")["u"].agg(["mean", "size"])
    l = late.groupby("journal")["u"].agg(["mean", "size", "var"])
    journals = e.index[e["size"] >= 30].intersection(l.index[l["size"] >= 30])
    target = l.loc[journals, "mean"].values
    late_var = (l.loc[journals, "var"] / l.loc[journals, "size"]).values   # sampling variance of the late RP
    groups = {j: early.loc[early["journal"] == j, "u"].values for j in journals}

    # k = noise variance of one article / variance of true RP between journals
    noise = early["u"].var()
    signal = e.loc[journals, "mean"].var() - np.mean(noise / e.loc[journals, "size"])
    k = noise / signal
    sd = np.sqrt(noise)
    rng = np.random.default_rng(seed)

    # 1. Error and interval coverage for journals with n articles
    for n in (3, 5, 10, 20, 30):
        raw_err, shr_err, raw_cov, shr_cov = [], [], [], []
        for _ in range(REPS):
            m = np.array([rng.choice(groups[j], n, replace=False).mean() for j in journals])
            shrunk = (n * m + k * 0.5) / (n + k)
            raw_err.append(np.sqrt(np.mean((m - target) ** 2)))
            shr_err.append(np.sqrt(np.mean((shrunk - target) ** 2)))
            raw_cov.append(np.mean(np.abs(m - target) <= 1.96 * np.sqrt(noise / n + late_var)))
            shr_cov.append(np.mean(np.abs(shrunk - target) <= 1.96 * np.sqrt(noise / (n + k) + late_var)))
        rows.append(dict(field=field, test="error and coverage", n=n, journals=len(journals), k=k,
                         raw=np.mean(raw_err), shrunk=np.mean(shr_err),
                         reduction_percent=100 * (1 - np.mean(shr_err) / np.mean(raw_err)),
                         coverage_raw=np.mean(raw_cov), coverage_shrunk=np.mean(shr_cov)))

    # 2. Rank correlation with the late RP when journals differ in size
    for lo, hi in ((3, 10), (3, 30)):
        raw_r, shr_r = [], []
        for _ in range(REPS):
            n = rng.integers(lo, hi + 1, len(journals))
            m = np.array([rng.choice(groups[j], int(c), replace=False).mean() for j, c in zip(journals, n)])
            raw_r.append(spearmanr(m, target)[0])
            shr_r.append(spearmanr((n * m + k * 0.5) / (n + k), target)[0])
        diff = np.array(shr_r) - np.array(raw_r)
        rows.append(dict(field=field, test=f"rank correlation, sizes {lo} to {hi}", journals=len(journals), k=k,
                         raw=np.mean(raw_r), shrunk=np.mean(shr_r), diff_low=np.quantile(diff, 0.025),
                         diff_high=np.quantile(diff, 0.975)))

    # 3. Persistence with the full early cohort
    size = e.loc[journals, "size"].values
    raw = e.loc[journals, "mean"].values
    rows.append(dict(field=field, test="persistence, full cohorts", journals=len(journals), k=k,
                     raw=spearmanr(raw, target)[0], shrunk=spearmanr((size * raw + k * 0.5) / (size + k), target)[0]))
    print(field, "journals", len(journals), f"k = {k:.2f}", flush=True)

out = pd.DataFrame(rows)
out.to_csv("output/shrinkage_test.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(4).to_string(index=False))
