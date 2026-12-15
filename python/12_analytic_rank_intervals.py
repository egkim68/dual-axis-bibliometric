"""Analytic rank intervals from a table of RP and standard errors, checked against the bootstrap.
The SD of a journal's rank follows from the RP and standard error of every journal (delta method, see analytic()).
The 95 percent interval is rank +- 1.96 SD. Checks: (1) agreement with the article bootstrap
(output/journal_rank_intervals.csv); (2) split-half coverage: the rank from one random half of the
articles should lie within 1.96 sqrt(SD_A^2 + SD_B^2) of the rank from the other half;
(3) probability of staying in the same quartile, from normal draws of RP.
Output: output/analytic_rank_intervals.csv (per journal), output/analytic_check.csv (per field).
Run time: a minute."""
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, rankdata
from common import FIELDS, load_articles

rng = np.random.default_rng(2026)


def analytic(rp, se):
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
    sd = analytic(rp, se)
    obs_rank = rankdata(-rp)
    lo, hi = obs_rank - 1.96 * sd, obs_rank + 1.96 * sd
    b = boot[boot.field == f].set_index("journal").loc[names]
    bw = (b.rank_high - b.rank_low).to_numpy() / 2
    aw = 1.96 * sd
    per_journal.append(pd.DataFrame({"field": f, "journal": names, "N": [len(groups[j]) for j in names],
                                     "RP": rp, "se": se, "rank": obs_rank, "analytic_half_width": aw,
                                     "bootstrap_half_width": bw}))
    # (2) split-half coverage
    cover = []
    for _ in range(200):
        A, B = [], []
        for j in names:
            u = groups[j]; k = rng.permutation(len(u)); h = len(u) // 2
            A.append(u[k[:h]]); B.append(u[k[h:]])
        res = []
        for H in (A, B):
            m = np.array([v.mean() for v in H]); s_ = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in H])
            res.append((rankdata(-m), analytic(m, s_)))
        diff = np.abs(res[0][0] - res[1][0])
        cover.append((diff <= 1.96 * np.sqrt(res[0][1] ** 2 + res[1][1] ** 2)).mean())
    # (3) quartile stability from normal draws
    draws = rp[None, :] + se[None, :] * rng.standard_normal((2000, n))
    rk = np.apply_along_axis(lambda c: rankdata(-c), 1, draws)
    same = (tier(rk, n) == tier(obs_rank, n)[None, :]).mean()
    rows.append({"field": f, "journals": n, "r_with_bootstrap": pearsonr(aw, bw)[0],
                 "median_analytic": np.median(aw) * 2, "median_bootstrap": np.median(bw) * 2,
                 "median_ratio": np.median(aw / bw), "split_half_coverage": np.mean(cover),
                 "same_quartile_normal": same})
    print(f, {k: round(v, 3) for k, v in rows[-1].items() if k != "field"})
pd.concat(per_journal).round(4).to_csv("output/analytic_rank_intervals.csv", index=False)
pd.DataFrame(rows).round(4).to_csv("output/analytic_check.csv", index=False)
