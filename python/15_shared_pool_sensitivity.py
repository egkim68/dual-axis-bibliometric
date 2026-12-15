"""Sensitivity of the rank intervals to the shared reference pool and to the year composition of the resamples.
Three bootstraps of the articles of every journal (1,000 resamples each, same random draws for all three):
  fixed   : articles resampled within journal, scored with the original percentiles (as in script 04)
  shared  : same draws, but the pool percentiles are recomputed from the resampled articles of all journals of the
            field and year, so that the RP values move together through the pool
  strat   : articles resampled within journal and publication year (year composition of each journal held fixed),
            original percentiles
Journal-level comparisons with 'fixed': lower and upper 95 percent endpoints, median rank, modal quartile, probability
of staying in the observed quartile. Quartile of rank r among n journals: min(3, floor(4(r-1)/n)), as in scripts 11, 12.
Also the distribution of top-decile probabilities from the fixed bootstrap and the number of heuristic tiers.
Output: output/shared_pool_sensitivity.csv   Run time: about 15 minutes."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles

B = 1000
art = load_articles()
rows = []


def tier(r, n):
    return np.minimum(3, ((r - 1) * 4 // n).astype(int))


for fi, field in enumerate(FIELDS):
    rng = np.random.default_rng(1500 + fi)
    x = art[art.field == field].copy()
    x["jc"] = x.journal.astype("category").cat.codes
    x = x.sort_values(["jc", "year"], kind="stable").reset_index(drop=True)
    jc = x.jc.to_numpy(); nj = jc.max() + 1
    cnt = np.bincount(jc); starts = np.r_[0, np.cumsum(cnt)[:-1]]
    cell = (x.groupby(["jc", "year"]).ngroup()).to_numpy()          # journal-year cells, contiguous
    ccnt = np.bincount(cell); cstart = np.r_[0, np.cumsum(ccnt)[:-1]]
    cit = x.citations.to_numpy(); yr = x.year.to_numpy(); u0 = x.u.to_numpy()
    m0 = np.bincount(jc, weights=u0, minlength=nj) / cnt
    r0 = rankdata(-m0); t0 = tier(r0, nj)
    store = {k: np.empty((B, nj)) for k in ("fixed", "shared", "strat")}
    for b in range(B):
        idx = starts[jc] + (rng.random(len(x)) * cnt[jc]).astype(int)
        store["fixed"][b] = rankdata(-(np.bincount(jc, weights=u0[idx], minlength=nj) / cnt))
        g = pd.DataFrame({"y": yr[idx], "c": cit[idx]}).groupby("y")["c"]
        us = ((g.rank(method="average") - 0.5) / g.transform("size")).to_numpy()
        store["shared"][b] = rankdata(-(np.bincount(jc, weights=us, minlength=nj) / cnt))
        ids = cstart[cell] + (rng.random(len(x)) * ccnt[cell]).astype(int)
        store["strat"][b] = rankdata(-(np.bincount(jc, weights=u0[ids], minlength=nj) / cnt))
    q = {k: np.percentile(v, [2.5, 50, 97.5], axis=0) for k, v in store.items()}
    pq = {k: np.stack([(tier(v, nj) == t).mean(0) for t in range(4)]) for k, v in store.items()}   # quartile probabilities
    out = {"field": field, "journals": nj, "resamples": B}
    for k in store:
        out[f"median_interval_{k}"] = np.median(q[k][2] - q[k][0])
        out[f"same_quartile_{k}"] = np.mean([(tier(store[k][b], nj) == t0).mean() for b in range(B)])
    for k in ("shared", "strat"):
        dl, du = np.abs(q[k][0] - q["fixed"][0]), np.abs(q[k][2] - q["fixed"][2])
        out[f"corr_width_{k}"] = np.corrcoef(q[k][2] - q[k][0], q["fixed"][2] - q["fixed"][0])[0, 1]
        out[f"median_endpoint_diff_{k}"] = np.median(np.r_[dl, du])
        out[f"max_endpoint_diff_{k}"] = np.max(np.r_[dl, du])
        out[f"share_endpoints_within_2_{k}"] = np.mean(np.maximum(dl, du) <= 2)
        out[f"max_median_rank_diff_{k}"] = np.max(np.abs(q[k][1] - q["fixed"][1]))
        out[f"modal_quartile_agree_{k}"] = np.mean(pq[k].argmax(0) == pq["fixed"].argmax(0))
        out[f"max_quartile_prob_diff_{k}"] = np.max(np.abs(pq[k] - pq["fixed"]))
        out[f"mean_quartile_prob_diff_{k}"] = np.mean(np.abs(pq[k] - pq["fixed"]))
    # top decile probabilities from the fixed bootstrap
    dec = max(1, round(0.1 * nj)); p = (store["fixed"] <= dec).mean(0)
    out.update(top_certain=int((p > .95).sum()), top_possible=int(((p >= .05) & (p <= .95)).sum()),
               top_unlikely=int(((p > 0) & (p < .05)).sum()), top_never=int((p == 0).sum()), decile_size=dec)
    # heuristic tiers
    se = np.array([x.u[jc == j].std(ddof=1) / np.sqrt(cnt[j]) for j in range(nj)])
    o = np.argsort(-m0); tiers = 0; i = 0
    while i < nj:
        top = o[i]; tiers += 1; i += 1
        while i < nj and (m0[top] - m0[o[i]]) <= 1.96 * np.sqrt(se[top] ** 2 + se[o[i]] ** 2):
            i += 1
    out["tiers"] = tiers
    rows.append(out); print(field, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
pd.DataFrame(rows).round(4).to_csv("output/shared_pool_sensitivity.csv", index=False)
