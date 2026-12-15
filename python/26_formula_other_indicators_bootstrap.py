"""Formula intervals against the article bootstrap for citations per article (the mean), the year-normalized mean and W.
Same comparison as script 12 does for RP: each journal's articles are resampled with replacement (2,000 times), the
journals re-ranked, and the 2.5th and 97.5th percentiles of the ranks taken; the formula (rp_calculator.rank_halfwidths)
uses each journal's mean and standard error. Also reported for journals whose standard error is below a quarter of
their mean (the normal approximation is poor for a few highly skewed journals). A standard error below 10 percent of the
field median is raised to that floor, as in script 13.
Output: output/formula_bootstrap_other_indicators.csv   Run time: a few minutes."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_halfwidths

N_BOOT = 2000
rng = np.random.default_rng(2027)
COLUMNS = {"Mean": "citations", "YNM": "relative", "W": "points"}

art = load_articles()
rows = []
for f in FIELDS:
    x = art[art.field == f]
    for k, c in COLUMNS.items():
        groups = {j: g[c].to_numpy().astype(float) for j, g in x.groupby("journal")}
        names = list(groups)
        n = len(names)
        m = np.array([groups[j].mean() for j in names])
        se = np.array([groups[j].std(ddof=1) / np.sqrt(len(groups[j])) for j in names])
        se = np.maximum(se, 0.1 * np.median(se))  # floor as in script 13 (a journal whose articles all have the same value)
        boot = np.empty((n, N_BOOT))
        for i, j in enumerate(names):
            v = groups[j]
            boot[i] = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(1)
        ranks = np.apply_along_axis(lambda col: rankdata(-col), 0, boot)
        b_lo, b_hi = np.quantile(ranks, 0.025, axis=1), np.quantile(ranks, 0.975, axis=1)
        obs = rankdata(-m)
        hl, hh = rank_halfwidths(m, se)
        lo, hi = np.maximum(1, obs - hl), np.minimum(n, obs + hh)
        aw, bw = (hi - lo) / 2, (b_hi - b_lo) / 2
        err = (np.abs(np.rint(lo) - np.rint(b_lo)) + np.abs(np.rint(hi) - np.rint(b_hi))) / 2
        keep = se < 0.25 * m
        pos = bw > 0
        rows.append({"field": f, "indicator": k, "journals": n,
                     "r_with_bootstrap": pearsonr(aw, bw)[0],
                     "median_ratio": np.median(aw[pos] / bw[pos]),
                     "mean_endpoint_error": err.mean(),
                     "journals_se_below_quarter_mean": int(keep.sum()),
                     "r_se_below_quarter_mean": pearsonr(aw[keep], bw[keep])[0],
                     "median_relative_se": np.median(se[m > 0] / m[m > 0])})
        print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rows[-1].items()})
pd.DataFrame(rows).round(4).to_csv("output/formula_bootstrap_other_indicators.csv", index=False)
