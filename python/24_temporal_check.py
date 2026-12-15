"""Do the intervals cover change over time? For journals with at least 30 articles in both the early (2021-2022) and the
late (2024-2025) cohort, RP and its standard error are computed per cohort, the journals are ranked within each cohort,
and the formula interval (Equations 3 to 5) is applied to each. Agreement uses the split-half rule of script 13 (the two
ranks differ by no more than the square root of the sum of the squared average half-widths). Also reported: the share of
journals whose quartile differs between the cohorts and, for comparison, the same two measures for two random halves of
the early cohort's articles (sampling alone). Output: output/temporal_check.csv"""
import sys; sys.path.insert(0, "python")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_halfwidths, split_half_agree

rng = np.random.default_rng(24); A = load_articles(); rows = []
quart = lambda r, n: np.minimum(3, np.floor(4 * (r - 1) / n)).astype(int)


def score(groups):
    m = np.array([u.mean() for u in groups]); s = np.array([u.std(ddof=1) / np.sqrt(len(u)) for u in groups])
    return rankdata(-m), rank_halfwidths(m, s)


for f in FIELDS:
    x = A[A.field == f]
    early = {j: g.u.to_numpy() for j, g in x[x.year.isin([2021, 2022])].groupby("journal")}
    late = {j: g.u.to_numpy() for j, g in x[x.year.isin([2024, 2025])].groupby("journal")}
    names = [j for j in early if j in late and len(early[j]) >= 30 and len(late[j]) >= 30]; n = len(names)
    re_, he = score([early[j] for j in names]); rl, hl = score([late[j] for j in names])
    agree_time = split_half_agree(re_, he, rl, hl).mean(); qchange_time = (quart(re_, n) != quart(rl, n)).mean()
    ag, qc = [], []
    for _ in range(100):
        a, b = [], []
        for j in names:
            u = early[j]; p = rng.permutation(len(u)); a.append(u[p[:len(u) // 2]]); b.append(u[p[len(u) // 2:]])
        ra, ha = score(a); rb, hb = score(b)
        ag.append(split_half_agree(ra, ha, rb, hb).mean()); qc.append((quart(ra, n) != quart(rb, n)).mean())
    rows.append(dict(field=f, journals=n, agree_time=agree_time, quartile_change_time=qchange_time,
                     agree_halves_early=np.mean(ag), quartile_change_halves_early=np.mean(qc),
                     median_abs_rank_change=np.median(np.abs(re_ - rl)), median_abs_rank_change_pct=100 * np.median(np.abs(re_ - rl)) / n))
out = pd.DataFrame(rows); out.round(4).to_csv("output/temporal_check.csv", index=False); print(out.round(3).to_string(index=False))
