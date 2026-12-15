"""Article-level forecasting test: a journal's score from its early cohort (2021-2022) is
used to predict the percentile of each article it published in the late cohort (2024-2025).
Metric: Spearman correlation between the journal's early score and the article's late percentile.
Output: output/article_forecast.csv   Run time: a few minutes."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles, score

INDICATORS = ["RP", "T0", "Mean", "YNM", "W", "PP10"]
N_BOOT = 500
rng = np.random.default_rng(2026)


def spearman(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


rows = []
d_all = load_articles()
for f in FIELDS:
    d = d_all[d_all.field == f]
    pred, late_u = {k: [] for k in INDICATORS}, []
    for _, x in d.groupby("journal"):
        e, l = x[x.year <= 2022], x[x.year >= 2024]
        if len(e) < 30 or len(l) < 30:
            continue
        for k in INDICATORS:
            pred[k].append(score(e, k))
        late_u.append(l["u"].to_numpy())
    n = len(late_u)
    sizes = np.array([len(u) for u in late_u])
    P = {k: np.array(v) for k, v in pred.items()}

    def stat(idx):
        y = np.concatenate([late_u[i] for i in idx])
        rep = np.repeat(idx, sizes[idx])
        return {k: spearman(P[k][rep], y) for k in INDICATORS}

    est = stat(np.arange(n))
    boots = [stat(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    for k in INDICATORS:
        r = {"field": f, "journals": n, "articles": int(sizes.sum()), "indicator": k, "rho": est[k]}
        if k != "RP":
            diff = np.array([b["RP"] - b[k] for b in boots])
            r.update(rp_minus=est["RP"] - est[k], lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5))
        rows.append(r)
    print(f, n, {k: round(v, 4) for k, v in est.items()})
pd.DataFrame(rows).to_csv("output/article_forecast.csv", index=False)
