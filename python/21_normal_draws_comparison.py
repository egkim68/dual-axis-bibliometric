"""Formula interval against a simple parametric alternative (rank intervals from normal draws of RP with the same RP and SE).
A: agreement of the half-widths of both methods with the article bootstrap (observed data; output/analytic_rank_intervals.csv).
B: known-truth simulation (as script 17, independent articles): coverage of the true rank by the formula, by the earlier
   local-slope version (tangent_interval) and by normal draws,
   and the lowest coverage of any single journal (journal-level coverage over replications).
Output: output/normal_draws_comparison.csv   Run time: several minutes."""
import sys; sys.path.insert(0, "python")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_interval
from scipy.stats import norm


def tangent_interval(rp, se, rank):
    """Earlier delta-method version: own movement from the local slope g_i."""
    z = (rp[None, :] - rp[:, None]) / se[None, :]
    q = norm.cdf(z); np.fill_diagonal(q, 0.0); f = norm.pdf(z) / se[None, :]; np.fill_diagonal(f, 0.0)
    sd = np.sqrt(f.sum(1) ** 2 * se ** 2 + (q * (1 - q)).sum(1))
    return np.maximum(1, rank - 1.96 * sd), np.minimum(len(rp), rank + 1.96 * sd)

REPS, B = 150, 300
rng = np.random.default_rng(21)


def normal_draw_interval(rp, se, B):
    X = rp + se * rng.standard_normal((B, len(rp)))
    R = (-X).argsort(1).argsort(1) + 1
    return np.percentile(R, 2.5, axis=0), np.percentile(R, 97.5, axis=0)


def draw(mean, var, size):
    var = np.minimum(var, 0.9 * mean * (1 - mean)); k = mean * (1 - mean) / var - 1
    return rng.beta(mean * k, (1 - mean) * k, size)


A = load_articles(); T = pd.read_csv("output/analytic_rank_intervals.csv"); rows = []
BOOT = pd.read_csv("output/journal_rank_intervals.csv")
for f in FIELDS:
    t = T[T.field == f]; rp = t.RP.to_numpy(); se = t.se.to_numpy(); rk = rankdata(-rp)
    nl, nh = normal_draw_interval(rp, se, 2000); hn = (nh - nl) / 2
    hb, ha = t.bootstrap_half_width.to_numpy(), t.analytic_half_width.to_numpy()
    b = BOOT[BOOT.field == f].set_index("journal").loc[t.journal]
    bl, bh = np.rint(b.rank_low.to_numpy()), np.rint(b.rank_high.to_numpy())
    fl, fh = np.rint(t.formula_low.to_numpy()), np.rint(t.formula_high.to_numpy())
    r = dict(field=f, journals=len(t),
             obs_endpoint_err_formula=np.mean(np.abs(fl - bl) + np.abs(fh - bh)) / 2,
             obs_endpoint_err_normal=np.mean(np.abs(np.rint(nl) - bl) + np.abs(np.rint(nh) - bh)) / 2, obs_corr_formula=np.corrcoef(ha, hb)[0, 1], obs_corr_normal=np.corrcoef(hn, hb)[0, 1],
             obs_mae_formula=np.mean(np.abs(ha - hb)), obs_mae_normal=np.mean(np.abs(hn - hb)),
             formula_zero_width=int((fh == fl).sum()))
    g = A[A.field == f].groupby("journal")["u"]; th = g.mean().to_numpy(); s = g.std().to_numpy(); N = g.size().to_numpy(); n = len(th)
    true_rank = rankdata(-th); cf = np.zeros(n); cn = np.zeros(n); ct = np.zeros(n)
    for _ in range(REPS):
        rps = np.empty(n); ses = np.empty(n)
        for i in range(n):
            u = draw(th[i], s[i] ** 2, N[i]); rps[i] = u.mean(); ses[i] = u.std(ddof=1) / np.sqrt(N[i])
        rks = rankdata(-rps); lo, hi = rank_interval(rps, ses, rks); lo, hi = np.rint(lo), np.rint(hi)
        cf += (true_rank >= lo) & (true_rank <= hi)
        lt, ht = tangent_interval(rps, ses, rks); ct += (true_rank >= np.rint(lt)) & (true_rank <= np.rint(ht))
        l2, h2 = normal_draw_interval(rps, ses, B); cn += (true_rank >= np.rint(l2)) & (true_rank <= np.rint(h2))
    cf /= REPS; cn /= REPS; ct /= REPS
    r.update(sim_cov_tangent=ct.mean(), sim_p5_journal_cov_tangent=np.quantile(ct, .05), sim_cov_formula=cf.mean(), sim_cov_normal=cn.mean(), sim_min_journal_cov_formula=cf.min(), sim_min_journal_cov_normal=cn.min(),
             sim_p5_journal_cov_formula=np.quantile(cf, .05), sim_p5_journal_cov_normal=np.quantile(cn, .05),
             sim_share_below90_formula=(cf < .90).mean(), sim_share_below90_normal=(cn < .90).mean())
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).round(4).to_csv("output/normal_draws_comparison.csv", index=False)
