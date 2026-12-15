"""Additional sensitivity analyses requested in review.
 1. pair_thresholds.csv : distinguishable pairs (unadjusted, Bonferroni, Benjamini-Hochberg) and close neighbors at 2, 4, 5 percent
 2. size_coverage.csv   : bootstrap check of normality of RP, by journal size (share of bootstrap RP within +/-1.96 SE)
 3. shrinkage_sensitivity.csv : shrinkage toward 0.5 and toward the journal-level mean, and k times 0.5 and 2
 4. pool_subsample.csv  : six fields; RP recomputed in pools made of half of the journals (stratified by SJR quartile)
Run from the repository folder: python python/16_audit_sensitivity.py       Run time: a few minutes."""
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, skew
from common import FIELDS, load_articles

ART = load_articles()
tier = lambda r, n: np.minimum(3, ((r - 1) * 4 // n).astype(int))

# ---- 1. pairs and neighbors
rows = []
for f in FIELDS:
    g = ART[ART.field == f].groupby("journal")["u"]
    rp, se, n = g.mean().to_numpy(), (g.std() / np.sqrt(g.size())).to_numpy(), len(g)
    iu = np.triu_indices(n, 1)
    z = np.abs(rp[:, None] - rp[None, :]) / np.sqrt(se[:, None] ** 2 + se[None, :] ** 2)
    zz = z[iu]; p = 2 * norm.sf(zz); m = len(p)
    srt = np.sort(p); bh = srt <= 0.05 * np.arange(1, m + 1) / m
    bh_p = srt[np.where(bh)[0].max()] if bh.any() else 0
    order = np.argsort(-rp); out = dict(field=f, journals=n, pairs=m, unadjusted=(p < 0.05).mean(),
        bonferroni=(p < 0.05 / m).mean(), benjamini_hochberg=(p <= bh_p).mean())
    for pct in (2, 4, 5):
        k = max(2, round(pct / 100 * n))
        out[f"neighbors_{pct}pct"] = np.mean([z[order[i], order[j]] > 1.96 for i in range(n - 1) for j in range(i + 1, min(n, i + k + 1))])
    rows.append(out)
pd.DataFrame(rows).round(4).to_csv("output/pair_thresholds.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

# ---- 2. normality of RP by journal size
rng = np.random.default_rng(16)
rows = []
for f in FIELDS:
    for j, x in ART[ART.field == f].groupby("journal"):
        u = x.u.to_numpy(); N = len(u); se = u.std(ddof=1) / np.sqrt(N)
        bm = u[rng.integers(0, N, size=(2000, N))].mean(1)
        z = (bm - u.mean()) / se
        rows.append(dict(field=f, journal=j, N=N, cover=(np.abs(z) <= 1.96).mean(), sd_ratio=z.std(), skew=skew(z)))
d = pd.DataFrame(rows); d["size"] = pd.cut(d.N, [29, 59, 99, 199, 499, 1e9], labels=["30-59", "60-99", "100-199", "200-499", "500+"])
s = d.groupby("size", observed=True).agg(journals=("N", "size"), coverage=("cover", "mean"), min_coverage=("cover", "min"),
                                         sd_ratio=("sd_ratio", "mean"), median_abs_skew=("skew", lambda v: np.median(np.abs(v)))).round(4)
s.to_csv("output/size_coverage.csv"); print(s, flush=True)

# ---- 3. shrinkage targets
REPS = 100; rows = []
for seed, f in enumerate(FIELDS, 1):
    dd = ART[ART.field == f]; early = dd[dd.year.isin([2021, 2022])]; late = dd[dd.year.isin([2024, 2025])]
    e = early.groupby("journal")["u"].agg(["mean", "size"]); l = late.groupby("journal")["u"].agg(["mean", "size"])
    js = e.index[e["size"] >= 30].intersection(l.index[l["size"] >= 30])
    target = l.loc[js, "mean"].to_numpy(); groups = {j: early.loc[early.journal == j, "u"].to_numpy() for j in js}
    noise = early.u.var(); k = noise / (e.loc[js, "mean"].var() - np.mean(noise / e.loc[js, "size"]))
    jm = e.loc[js, "mean"].mean()                       # unweighted journal-level mean (early cohort)
    r = np.random.default_rng(seed)
    for n in (3, 10, 30):
        err = {c: [] for c in ("raw", "t05", "tjm", "k_half", "k_double")}
        for _ in range(REPS):
            m = np.array([r.choice(groups[j], n, replace=False).mean() for j in js])
            for c, (kk, t) in dict(raw=(0, 0.5), t05=(k, 0.5), tjm=(k, jm), k_half=(k / 2, 0.5), k_double=(2 * k, 0.5)).items():
                err[c].append(np.sqrt(np.mean(((n * m + kk * t) / (n + kk) - target) ** 2)))
        rows.append(dict(field=f, n=n, journals=len(js), k=k, journal_mean_early=jm, journal_mean_late=target.mean(),
                         **{f"rmse_{c}": np.mean(v) for c, v in err.items()}))
sh = pd.DataFrame(rows)
for c in ("t05", "tjm", "k_half", "k_double"): sh[f"reduction_{c}"] = 100 * (1 - sh[f"rmse_{c}"] / sh.rmse_raw)
sh.round(4).to_csv("output/shrinkage_sensitivity.csv", index=False)
print(sh[["field", "n", "k", "journal_mean_early", "reduction_t05", "reduction_tjm", "reduction_k_half", "reduction_k_double"]].round(3).to_string(index=False), flush=True)

# ---- 4. pools made of half of the journals (stratified by SJR quartile)
KEY_PATH = "private/journal_key.csv"   # your own file with columns code, sjr_quartile (not published: it identifies journals)
key = pd.read_csv(KEY_PATH)[["code", "sjr_quartile"]].rename(columns={"code": "journal"})
rows = []
for seed, f in enumerate(FIELDS[1:], 1):
    x = ART[ART.field == f].merge(key, on="journal", how="left"); r = np.random.default_rng(100 + seed)
    full = x.groupby("journal")["u"].mean(); q = x.groupby("journal")["sjr_quartile"].first()
    rho, shift, q_same = [], [], []
    for _ in range(100):
        keep = np.concatenate([r.choice(q.index[q == k], int(round((q == k).sum() / 2)), replace=False) for k in q.dropna().unique()])
        y = x[x.journal.isin(keep)].copy(); gp = y.groupby("year")["citations"]
        y["u2"] = (gp.rank(method="average") - 0.5) / gp.transform("size")
        sub = y.groupby("journal")["u2"].mean(); ref = full[sub.index]
        rho.append(spearmanr(sub, ref)[0]); a, b = sub.rank(ascending=False), ref.rank(ascending=False)
        shift.append(np.max(np.abs(a - b))); q_same.append((tier(a.to_numpy(), len(a)) == tier(b.to_numpy(), len(b))).mean())
    rows.append(dict(field=f, journals=len(full), half=len(keep), rank_corr=np.median(rho), min_rank_corr=np.min(rho),
                     median_max_shift=np.median(shift), same_quartile=np.mean(q_same)))
ps = pd.DataFrame(rows).round(4); ps.to_csv("output/pool_subsample.csv", index=False); print(ps.to_string(index=False))
