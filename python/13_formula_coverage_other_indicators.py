"""Split-half agreement of the rank interval for RP, the mean, the year-normalized mean and W (Tables 2 and 5; one run for all).
RP_directional pairs the lower and upper half-widths by direction instead of averaging them.
Each journal's articles are split at random into two halves; the formula (rp_calculator.rank_halfwidths)
gives each half-sample's lower and upper half-widths; agreement is the share of journals whose ranks in the two halves
differ by no more than the combined average half-widths (rp_calculator.split_half_agree). The nominal level is 0.95. A standard error below 10 percent of the
field median (a half in which all articles have the same value) is raised to that floor.
Output: output/formula_coverage.csv   Run time: about a minute."""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_halfwidths, split_half_agree

N_SPLITS = 200
rng = np.random.default_rng(11)
COLUMNS = {"RP": "u", "Mean": "citations", "YNM": "relative", "W": "points"}


art = load_articles()
rows = []
for field in FIELDS:
    x = art[art.field == field]
    data = {k: {j: g[c].to_numpy().astype(float) for j, g in x.groupby("journal")} for k, c in COLUMNS.items()}
    names = list(data["RP"])
    cover = {k: [] for k in COLUMNS}; cover["RP_directional"] = []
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
                ranks.append(rankdata(-m)); sds.append(rank_halfwidths(m, s))
            cover[k].append(split_half_agree(ranks[0], sds[0], ranks[1], sds[1]).mean())
            if k == "RP":
                cover["RP_directional"].append(split_half_agree(ranks[0], sds[0], ranks[1], sds[1], directional=True).mean())
    rows.append({"field": field, **{k: np.mean(v) for k, v in cover.items()}})
    print(rows[-1])
pd.DataFrame(rows).round(4).to_csv("output/formula_coverage.csv", index=False)
