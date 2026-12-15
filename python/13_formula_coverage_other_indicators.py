"""Split-half coverage of the analytic rank interval for RP, the mean, the year-normalized mean and W.
Each journal's articles are split at random into two halves; the formula (12_analytic_rank_intervals.analytic)
gives each half-sample's rank SD; coverage is the share of journals whose ranks in the two halves differ
by at most 1.96 sqrt(SD_A^2 + SD_B^2). The nominal level is 0.95. A standard error below 10 percent of the
field median (a half in which all articles have the same value) is raised to that floor.
Output: output/formula_coverage.csv   Run time: about a minute."""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from common import FIELDS, load_articles

N_SPLITS = 200
rng = np.random.default_rng(11)
COLUMNS = {"RP": "u", "Mean": "citations", "YNM": "relative", "W": "points"}


def analytic(rp, se):
    z = (rp[None, :] - rp[:, None]) / se[None, :]
    q = norm.cdf(z); np.fill_diagonal(q, 0.0)
    f = norm.pdf(z) / se[None, :]; np.fill_diagonal(f, 0.0)
    return np.sqrt(f.sum(1) ** 2 * se ** 2 + (q * (1 - q)).sum(1))


art = load_articles()
rows = []
for field in FIELDS:
    x = art[art.field == field]
    data = {k: {j: g[c].to_numpy().astype(float) for j, g in x.groupby("journal")} for k, c in COLUMNS.items()}
    names = list(data["RP"])
    cover = {k: [] for k in COLUMNS}
    for _ in range(N_SPLITS):
        perm = {j: rng.permutation(len(data["RP"][j])) for j in names}
        for k in COLUMNS:
            ranks, sds = [], []
            for half in (0, 1):
                m, s = [], []
                for j in names:
                    u = data[k][j]; h = len(u) // 2
                    v = u[perm[j][:h]] if half == 0 else u[perm[j][h:]]
                    m.append(v.mean()); s.append(v.std(ddof=1) / np.sqrt(len(v)))
                m, s = np.array(m), np.array(s)
                s = np.maximum(s, 0.1 * np.median(s))
                ranks.append(rankdata(-m)); sds.append(analytic(m, s))
            cover[k].append((np.abs(ranks[0] - ranks[1]) <= 1.96 * np.sqrt(sds[0] ** 2 + sds[1] ** 2)).mean())
    rows.append({"field": field, **{k: np.mean(v) for k, v in cover.items()}})
    print(rows[-1])
pd.DataFrame(rows).round(4).to_csv("output/formula_coverage.csv", index=False)
