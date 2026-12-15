"""Share of journals whose 95 percent rank interval crosses a quartile boundary, and sensitivity of the intervals to a floor
on the article standard deviation (s >= 0.06), by field. Output: output/review_checks.csv"""
import sys; sys.path.insert(0, "python")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from common import load_articles
from rp_calculator import rank_interval

A = load_articles(); rows = []
q = lambda r, n: np.minimum(3, np.floor(4 * (r - 1) / n)).astype(int)
for f, x in A.groupby("field"):
    g = x.groupby("journal")["u"]; rp = g.mean(); s = g.std(); N = g.size(); n = len(rp)
    rk = rankdata(-rp.values)
    lo, hi = rank_interval(rp.values, (s / np.sqrt(N)).values, rk)
    lo, hi = np.clip(np.rint(lo), 1, n), np.clip(np.rint(hi), 1, n)
    cross = q(lo, n) != q(hi, n)
    s2 = np.maximum(s.values, 0.06); lo2, hi2 = rank_interval(rp.values, s2 / np.sqrt(N.values), rk)
    lo2, hi2 = np.clip(np.rint(lo2), 1, n), np.clip(np.rint(hi2), 1, n)
    low = s.values < 0.06
    chg = np.maximum(np.abs(lo - lo2), np.abs(hi - hi2))
    rows.append(dict(field=f, journals=n, share_crossing_quartile_line=cross.mean(), low_sd_journals=low.sum(),
                     floor_max_change=chg.max(), floor_journals_changed_gt1=(chg > 1).sum(), floor_nonlow_changed_gt1=((chg > 1) & ~low).sum()))
out = pd.DataFrame(rows); out.round(3).to_csv("output/review_checks.csv", index=False); print(out.round(3).to_string(index=False))
