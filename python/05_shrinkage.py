"""Does pulling the RP of a small journal toward 0.5 (shrinkage) help?  (Section 5 of the paper)

Early cohort (2021 and 2022) predicts late cohort (2024 and 2025) in library and information
science. Journals have 30 or more articles in each cohort, so small journals are simulated by
drawing only n articles of each journal from the early cohort.

Shrunk RP = (n * RP + k * 0.5) / (n + k), where k is the noise variance of one article's
percentile divided by the variance of true RP between journals (estimated from the data).
Run from the repository folder:  python python/05_shrinkage.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import load_articles

d = load_articles()
d = d[d["field"] == "LIS"]
early = d[d["year"].isin([2021, 2022])]
late = d[d["year"].isin([2024, 2025])]

e = early.groupby("journal")["u"].agg(["mean", "size"])
l = late.groupby("journal")["u"].agg(["mean", "size"])
journals = e.index[e["size"] >= 30].intersection(l.index[l["size"] >= 30])
target = l.loc[journals, "mean"].values                      # late-cohort RP
groups = {j: early.loc[early["journal"] == j, "u"].values for j in journals}

# k = noise variance of one article / variance of true RP between journals
noise = early["u"].var()
signal = e.loc[journals, "mean"].var() - np.mean(noise / e.loc[journals, "size"])
k = noise / signal
print(f"journals {len(journals)}, k = {k:.2f} articles")

rng = np.random.default_rng(1)
rows = []

# 1. Error of the RP value for journals with n articles (root mean squared error against the late RP)
for n in (3, 5, 10, 20, 30):
    raw_err, shr_err = [], []
    for _ in range(300):
        m = np.array([rng.choice(groups[j], n, replace=False).mean() for j in journals])
        shrunk = (n * m + k * 0.5) / (n + k)
        raw_err.append(np.sqrt(np.mean((m - target) ** 2)))
        shr_err.append(np.sqrt(np.mean((shrunk - target) ** 2)))
    rows.append(dict(test="rmse", n=n, raw=np.mean(raw_err), shrunk=np.mean(shr_err),
                     reduction_percent=100 * (1 - np.mean(shr_err) / np.mean(raw_err))))

# 2. Rank correlation with the late RP when journals differ in size (only then can shrinkage change the order)
for lo, hi in ((3, 10), (3, 30)):
    raw_r, shr_r = [], []
    for _ in range(300):
        n = rng.integers(lo, hi + 1, len(journals))
        m = np.array([rng.choice(groups[j], int(c), replace=False).mean() for j, c in zip(journals, n)])
        raw_r.append(spearmanr(m, target)[0])
        shr_r.append(spearmanr((n * m + k * 0.5) / (n + k), target)[0])
    diff = np.array(shr_r) - np.array(raw_r)
    rows.append(dict(test=f"rank correlation, sizes {lo} to {hi}", n=np.nan, raw=np.mean(raw_r), shrunk=np.mean(shr_r),
                     reduction_percent=np.nan, diff_low=np.quantile(diff, 0.025), diff_high=np.quantile(diff, 0.975)))

# 3. Persistence with the full early cohort (30 or more articles)
full_raw = e.loc[journals, "mean"].values
full_shr = (e.loc[journals, "size"].values * full_raw + k * 0.5) / (e.loc[journals, "size"].values + k)
rows.append(dict(test="persistence, full cohorts", n=np.nan, raw=spearmanr(full_raw, target)[0],
                 shrunk=spearmanr(full_shr, target)[0]))

out = pd.DataFrame(rows)
out.to_csv("output/shrinkage_test.csv", index=False)
print(out.round(4).to_string(index=False))
