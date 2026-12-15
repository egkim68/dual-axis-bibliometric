"""How stable are rank intervals and quartile tiers for each indicator?
Each journal's articles are resampled with replacement and the journals re-ranked.
Reports, per field and indicator: the median 95 percent rank interval as a share of the journals,
and the average share of journals that fall in the same quartile (by rank) as in the observed ranking.
Output: output/tier_stability.csv   Run time: a few minutes."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, h_index, load_articles

N_BOOT = 1000
rng = np.random.default_rng(2026)
NAMES = ["RP", "Mean", "YNM", "T0", "W", "PP10", "h"]


def values(x):
    """Per-article arrays whose mean gives each indicator (except T0 and h)."""
    return {"RP": x.u.to_numpy(), "Mean": x.citations.to_numpy().astype(float), "YNM": x.relative.to_numpy(),
            "T0": x.log_c.to_numpy(), "W": x.points.to_numpy().astype(float),
            "PP10": (x.u >= 0.9).to_numpy().astype(float), "h": x.citations.to_numpy()}


def stat(name, draws):
    if name == "h":
        return np.array([h_index(r) for r in draws])
    m = draws.mean(1)
    return m  # T0 is an increasing function of the mean of logs, so ranks are unchanged


rows = []
d_all = load_articles()
for f in FIELDS:
    d = d_all[d_all.field == f]
    js = [values(x) for _, x in d.groupby("journal")]
    n = len(js)
    for name in NAMES:
        obs = np.array([stat(name, v[name][None, :])[0] for v in js])
        boot = np.empty((n, N_BOOT))
        for i, v in enumerate(js):
            a = v[name]
            boot[i] = stat(name, a[rng.integers(0, len(a), size=(N_BOOT, len(a)))])
        ranks = np.apply_along_axis(lambda c: rankdata(-c, method="average"), 0, boot)
        lo, hi = np.quantile(ranks, 0.025, axis=1), np.quantile(ranks, 0.975, axis=1)
        tier = lambda r: np.minimum(3, ((r - 1) * 4 // n).astype(int))
        t_obs = tier(rankdata(-obs, method="average"))
        same = (tier(ranks) == t_obs[:, None]).mean()
        rows.append({"field": f, "journals": n, "indicator": name,
                     "median_interval_share": np.median(hi - lo) / n, "same_quartile": same})
    print(f, "done")
out = pd.DataFrame(rows)
out.round(4).to_csv("output/tier_stability.csv", index=False)
print(out.pivot(index="field", columns="indicator", values="median_interval_share").round(3))
print(out.pivot(index="field", columns="indicator", values="same_quartile").round(3))
