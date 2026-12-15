"""Sanity check of the scaling of interval width with the number of articles: every journal's articles are halved
at random (20 draws per field), and the median formula interval width is compared with the full-sample width.
Output: output/halving_check.csv"""
import sys; sys.path.insert(0, "python")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_interval

rng = np.random.default_rng(23); A = load_articles(); rows = []


def median_width(groups):
    rp = np.array([u.mean() for u in groups]); se = np.array([u.std(ddof=1) / np.sqrt(len(u)) for u in groups])
    lo, hi = rank_interval(rp, se, rankdata(-rp)); return np.median(hi - lo)


for f in FIELDS:
    groups = [g.u.to_numpy() for _, g in A[A.field == f].groupby("journal")]
    full = median_width(groups)
    half = np.mean([median_width([u[rng.permutation(len(u))[:len(u) // 2]] for u in groups]) for _ in range(20)])
    rows.append(dict(field=f, median_width_full=full, median_width_half=half, ratio=half / full))
out = pd.DataFrame(rows).round(3); out.to_csv("output/halving_check.csv", index=False); print(out.to_string(index=False))
