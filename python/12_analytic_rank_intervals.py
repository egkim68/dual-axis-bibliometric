"""Analytic rank intervals from a table of RP and standard errors, checked against the bootstrap.
The interval follows from the RP and standard error of every journal (rp_calculator.rank_halfwidths: own movement as
the change in expected rank over 1.96 standard errors, plus the variance of the number of journals above).
For comparison, tangent() is the earlier delta-method version with the local slope g_i. Checks: (1) agreement with the
article bootstrap (output/journal_rank_intervals.csv); (2) split-half agreement: the ranks from two random halves of
the articles should differ by no more than the combined average half-widths (rp_calculator.split_half_agree;
the directional pairing is reported as split_half_directional);
(3) probability of staying in the same quartile, from normal draws of RP.
Output: output/analytic_rank_intervals.csv (per journal), output/analytic_check.csv (per field).
Run time: a minute."""
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_halfwidths, split_half_agree

rng = np.random.default_rng(2026)


def tangent(rp, se):
    """SD of each journal's rank (1 = highest RP), by the delta method.
    Var(rank_i) = g_i^2 se_i^2 + sum_j q_ij (1 - q_ij), with q_ij = Phi((RP_j - RP_i) / se_j) and
    g_i = sum_j phi((RP_j - RP_i) / se_j) / se_j: the first term is the movement of journal i itself
    (it passes or is passed by every neighbor at once), the second the movement of the others."""
    z = (rp[None, :] - rp[:, None]) / se[None, :]
    q = norm.cdf(z); np.fill_diagonal(q, 0.0)
    f = norm.pdf(z) / se[None, :]; np.fill_diagonal(f, 0.0)
    return np.sqrt(f.sum(1) ** 2 * se ** 2 + (q * (1 - q)).sum(1))


def tier(r, n):
    return np.minimum(3, ((r - 1) * 4 // n).astype(int))


boot = pd.read_csv("output/journal_rank_intervals.csv")
art = load_articles()
rows, per_journal = [], []
for f in FIELDS:
    x = art[art.field == f]
    groups = {j: g.u.to_numpy() for j, g in x.groupby("journal")}
    names = list(groups)
    n = len(names)
    rp = np.array([groups[j].mean() for j in names])
    se = np.array([groups[j].std(ddof=1) / np.sqrt(len(groups[j])) for j in names])
    obs_rank = rankdata(-rp)
    hl, hh = rank_halfwidths(rp, se)
    lo, hi = np.maximum(1, obs_rank - hl), np.minimum(n, obs_rank + hh)
    b = boot[boot.field == f].set_index("journal").loc[names]
    bw = (b.rank_high - b.rank_low).to_numpy() / 2
    aw = (hi - lo) / 2
    tw = (np.minimum(n, obs_rank + 1.96 * tangent(rp, se)) - np.maximum(1, obs_rank - 1.96 * tangent(rp, se))) / 2
    err = (np.abs(np.rint(lo) - b.rank_low.to_numpy()) + np.abs(np.rint(hi) - b.rank_high.to_numpy())) / 2
    terr = (np.abs(np.rint(obs_rank - tw) - b.rank_low.to_numpy()) + np.abs(np.rint(obs_rank + tw) - b.rank_high.to_numpy())) / 2
    per_journal.append(pd.DataFrame({"field": f, "journal": names, "N": [len(groups[j]) for j in names],
                                     "RP": rp, "se": se, "rank": obs_rank, "analytic_half_width": aw,
                                     "formula_low": lo, "formula_high": hi, "bootstrap_half_width": bw,
                                     "tangent_half_width": tw}))
    # (2) split-half coverage
    cover, cover_dir = [], []
    for _ in range(200):
        A, B = [], []
        for j in names:
            u = groups[j]; k = rng.permutation(len(u)); h = len(u) // 2
            A.append(u[k[:h]]); B.append(u[k[h:]])
        res = []
        for H in (A, B):
            m = np.array([v.mean() for v in H]); s_ = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in H])
            res.append((rankdata(-m), rank_halfwidths(m, s_)))
        cover.append(split_half_agree(res[0][0], res[0][1], res[1][0], res[1][1]).mean())
        cover_dir.append(split_half_agree(res[0][0], res[0][1], res[1][0], res[1][1], directional=True).mean())
    # (3) quartile stability from normal draws
    draws = rp[None, :] + se[None, :] * rng.standard_normal((2000, n))
    rk = np.apply_along_axis(lambda c: rankdata(-c), 1, draws)
    same = (tier(rk, n) == tier(obs_rank, n)[None, :]).mean()
    rows.append({"field": f, "journals": n, "r_with_bootstrap": pearsonr(aw, bw)[0],
                 "median_analytic": np.median(aw) * 2, "median_bootstrap": np.median(bw) * 2,
                 "median_ratio": np.median(aw[bw > 0] / bw[bw > 0]), "split_half_coverage": np.mean(cover), "split_half_directional": np.mean(cover_dir),
                 "mean_endpoint_error": err.mean(), "zero_width": int(((np.rint(hi) - np.rint(lo)) == 0).sum()),
                 "r_tangent": pearsonr(tw, bw)[0], "median_ratio_tangent": np.median(tw[bw > 0] / bw[bw > 0]),
                 "mean_endpoint_error_tangent": terr.mean(),
                 "same_quartile_normal": same})
    print(f, {k: round(v, 3) for k, v in rows[-1].items() if k != "field"})
pd.concat(per_journal).round(4).to_csv("output/analytic_rank_intervals.csv", index=False)
pd.DataFrame(rows).round(4).to_csv("output/analytic_check.csv", index=False)
