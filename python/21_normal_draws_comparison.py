"""Formula interval against a simple parametric alternative (rank intervals from normal draws of RP with the same RP and SE).
A: agreement of the half-widths of both methods with the article bootstrap (observed data; output/analytic_rank_intervals.csv).
B: known-truth simulation (as script 17, independent articles): coverage of the true rank by the formula and by normal draws,
   and the lowest coverage of any single journal (journal-level coverage over replications).
Output: output/normal_draws_comparison.csv   Run time: several minutes."""
import sys; sys.path.insert(0, "python")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_interval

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
for f in FIELDS:
    t = T[T.field == f]; rp = t.RP.to_numpy(); se = t.se.to_numpy(); rk = rankdata(-rp)
    nl, nh = normal_draw_interval(rp, se, 2000); hn = (nh - nl) / 2
    hb, ha = t.bootstrap_half_width.to_numpy(), t.analytic_half_width.to_numpy()
    r = dict(field=f, journals=len(t), obs_corr_formula=np.corrcoef(ha, hb)[0, 1], obs_corr_normal=np.corrcoef(hn, hb)[0, 1],
             obs_mae_formula=np.mean(np.abs(ha - hb)), obs_mae_normal=np.mean(np.abs(hn - hb)),
             formula_zero_width=int((np.rint(ha) == 0).sum()))
    g = A[A.field == f].groupby("journal")["u"]; th = g.mean().to_numpy(); s = g.std().to_numpy(); N = g.size().to_numpy(); n = len(th)
    true_rank = rankdata(-th); cf = np.zeros(n); cn = np.zeros(n)
    for _ in range(REPS):
        rps = np.empty(n); ses = np.empty(n)
        for i in range(n):
            u = draw(th[i], s[i] ** 2, N[i]); rps[i] = u.mean(); ses[i] = u.std(ddof=1) / np.sqrt(N[i])
        rks = rankdata(-rps); lo, hi = rank_interval(rps, ses, rks); lo, hi = np.rint(lo), np.rint(hi)
        cf += (true_rank >= lo) & (true_rank <= hi)
        l2, h2 = normal_draw_interval(rps, ses, B); cn += (true_rank >= np.rint(l2)) & (true_rank <= np.rint(h2))
    cf /= REPS; cn /= REPS
    r.update(sim_cov_formula=cf.mean(), sim_cov_normal=cn.mean(), sim_min_journal_cov_formula=cf.min(), sim_min_journal_cov_normal=cn.min(),
             sim_p5_journal_cov_formula=np.quantile(cf, .05), sim_p5_journal_cov_normal=np.quantile(cn, .05),
             sim_share_below90_formula=(cf < .90).mean(), sim_share_below90_normal=(cn < .90).mean())
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).round(4).to_csv("output/normal_draws_comparison.csv", index=False)
