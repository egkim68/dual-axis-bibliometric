"""Sensitivity of the rank intervals to the shared reference pool.
Fixed-pool bootstrap: each journal's articles are resampled and scored with the original percentiles (as in script 04).
Shared-pool bootstrap: after resampling, the pool percentiles are recomputed from the resampled articles of all journals
of the field and year, so journals' RP values move together through the pool. Compares the 95 percent rank interval
widths and the same-quartile probability. Also counts statistically indistinguishable tiers (greedy, from the top).
Output: output/shared_pool_sensitivity.csv    Run time: a few minutes."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles

rng = np.random.default_rng(15)
B = 200
art = load_articles()
rows = []
for field in FIELDS:
    x = art[art.field == field].reset_index(drop=True)
    jn = x.journal.astype("category"); jc = jn.cat.codes.to_numpy(); nj = jc.max() + 1
    starts = np.r_[0, np.cumsum(np.bincount(jc))[:-1]]
    order = np.argsort(jc, kind="stable"); x = x.iloc[order].reset_index(drop=True); jc = jc[order]
    cnt = np.bincount(jc); starts = np.r_[0, np.cumsum(cnt)[:-1]]
    cit = x.citations.to_numpy(); yr = x.year.to_numpy(); u0 = x.u.to_numpy()
    rk_fixed, rk_shared = [], []
    for _ in range(B):
        idx = np.concatenate([starts[j] + rng.integers(0, cnt[j], cnt[j]) for j in range(nj)])
        jr = jc[idx]
        u_fixed = u0[idx]
        d = pd.DataFrame({"y": yr[idx], "c": cit[idx]})
        g = d.groupby("y")["c"]
        u_shared = ((g.rank(method="average") - 0.5) / g.transform("size")).to_numpy()
        for u, store in ((u_fixed, rk_fixed), (u_shared, rk_shared)):
            m = np.bincount(jr, weights=u, minlength=nj) / cnt
            store.append(rankdata(-m))
    out = {}
    nq = nj / 4
    # observed ranks use original data
    m0 = np.bincount(jc, weights=u0, minlength=nj) / cnt
    r0 = rankdata(-m0)
    for name, rk in (("fixed", np.array(rk_fixed)), ("shared", np.array(rk_shared))):
        lo, hi = np.percentile(rk, [2.5, 97.5], axis=0)
        out[f"median_interval_{name}"] = np.median(hi - lo)
        out[f"same_quartile_{name}"] = (np.ceil(rk / nq) == np.ceil(r0 / nq)).mean()
    wf = np.percentile(rk_fixed, 97.5, axis=0) - np.percentile(rk_fixed, 2.5, axis=0)
    ws = np.percentile(rk_shared, 97.5, axis=0) - np.percentile(rk_shared, 2.5, axis=0)
    out["corr_width"] = np.corrcoef(wf, ws)[0, 1]
    out["median_ratio_shared_to_fixed"] = np.median(ws / np.maximum(wf, 1))
    # indistinguishable tiers
    se = np.array([x.u[jc == j].std(ddof=1) / np.sqrt(cnt[j]) for j in range(nj)])
    o = np.argsort(-m0); tiers = 0; i = 0
    while i < nj:
        top = o[i]; tiers += 1; i += 1
        while i < nj and (m0[top] - m0[o[i]]) <= 1.96 * np.sqrt(se[top] ** 2 + se[o[i]] ** 2):
            i += 1
    out["tiers"] = tiers
    rows.append({"field": field, "journals": nj, **out}); print(rows[-1], flush=True)
pd.DataFrame(rows).round(4).to_csv("output/shared_pool_sensitivity.csv", index=False)
