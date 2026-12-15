"""Formula interval against a simple parametric alternative (rank intervals from normal draws of RP with the same RP and SE).
A: agreement of the half-widths of both methods with the article bootstrap (observed data; output/analytic_rank_intervals.csv).
B: known-truth simulation (as script 17, independent articles): coverage of the true rank by the formula, by the earlier
   local-slope version (tangent_interval), by normal draws and by two simpler closed-form intervals from the same table
   (pair_interval: journals significantly above or below in two-sided 5 percent tests; within_interval: journals whose RP
   lies within RP_i +/- 1.96 SE_i), the coverage at the 5th percentile of journals (journal-level coverage over
   replications) and the mean width (upper minus lower endpoint, in places). The two simpler intervals use no random
   numbers, so adding them leaves the other results unchanged.
   Also the marginal confidence sets of Mogstad et al. (2022): for journal i, the intervals for RP_k - RP_i over all k
   share one critical value, the 95th percentile of max_k |Z_k - Z_i| / sqrt(SE_i^2 + SE_k^2) with Z ~ N(0, SE^2)
   (parametric bootstrap, 500 draws, from a separate random generator so that the other results are unchanged); the
   rank set runs from 1 + (journals confidently above) to n - (journals confidently below).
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



def pair_interval(rp, se):
    d = rp[None, :] - rp[:, None]
    s = np.sqrt(se[:, None] ** 2 + se[None, :] ** 2)
    return 1 + (d > 1.96 * s).sum(1), len(rp) - (d < -1.96 * s).sum(1)


def within_interval(rp, se, rank):
    d = rp[None, :] - rp[:, None]; band = 1.96 * se[:, None]
    return rank - ((d > 0) & (d <= band)).sum(1), rank + ((d < 0) & (d >= -band)).sum(1)


def mogstad_interval(rp, se, B=500):
    n = len(rp); Z = rng_m.standard_normal((B, n)) * se
    lo = np.empty(n); hi = np.empty(n)
    for i in range(n):
        sd = np.sqrt(se[i] ** 2 + se ** 2); sd[i] = np.inf
        c = np.quantile(np.max(np.abs(Z - Z[:, [i]]) / sd, axis=1), 0.95)
        d = rp - rp[i]
        lo[i] = 1 + np.sum(d - c * sd > 0); hi[i] = n - np.sum(d + c * sd < 0)
    return lo, hi


rng_m = np.random.default_rng(2022)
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
    true_rank = rankdata(-th); cf = np.zeros(n); cn = np.zeros(n); ct = np.zeros(n); cp = np.zeros(n); cw = np.zeros(n)
    cm = np.zeros(n); wf, wp, ww, wm = [], [], [], []
    for _ in range(REPS):
        rps = np.empty(n); ses = np.empty(n)
        for i in range(n):
            u = draw(th[i], s[i] ** 2, N[i]); rps[i] = u.mean(); ses[i] = u.std(ddof=1) / np.sqrt(N[i])
        rks = rankdata(-rps); lo, hi = rank_interval(rps, ses, rks); lo, hi = np.rint(lo), np.rint(hi)
        cf += (true_rank >= lo) & (true_rank <= hi); wf.append(np.mean(hi - lo))
        pl, ph = pair_interval(rps, ses); cp += (true_rank >= pl) & (true_rank <= ph); wp.append(np.mean(ph - pl))
        wl, wh = within_interval(rps, ses, rks); cw += (true_rank >= wl) & (true_rank <= wh); ww.append(np.mean(wh - wl))
        ml, mh = mogstad_interval(rps, ses); cm += (true_rank >= ml) & (true_rank <= mh); wm.append(np.mean(mh - ml))
        lt, ht = tangent_interval(rps, ses, rks); ct += (true_rank >= np.rint(lt)) & (true_rank <= np.rint(ht))
        l2, h2 = normal_draw_interval(rps, ses, B); cn += (true_rank >= np.rint(l2)) & (true_rank <= np.rint(h2))
    cf /= REPS; cn /= REPS; ct /= REPS; cp /= REPS; cw /= REPS; cm /= REPS
    r.update(sim_cov_tangent=ct.mean(), sim_p5_journal_cov_tangent=np.quantile(ct, .05), sim_cov_formula=cf.mean(), sim_cov_normal=cn.mean(), sim_min_journal_cov_formula=cf.min(), sim_min_journal_cov_normal=cn.min(),
             sim_p5_journal_cov_formula=np.quantile(cf, .05), sim_p5_journal_cov_normal=np.quantile(cn, .05),
             sim_share_below90_formula=(cf < .90).mean(), sim_share_below90_normal=(cn < .90).mean(),
             sim_cov_pair=cp.mean(), sim_p5_journal_cov_pair=np.quantile(cp, .05),
             sim_cov_within=cw.mean(), sim_p5_journal_cov_within=np.quantile(cw, .05),
             sim_mean_width_formula=np.mean(wf), sim_mean_width_pair=np.mean(wp), sim_mean_width_within=np.mean(ww),
             sim_cov_mogstad=cm.mean(), sim_p5_journal_cov_mogstad=np.quantile(cm, .05), sim_mean_width_mogstad=np.mean(wm))
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).round(4).to_csv("output/normal_draws_comparison.csv", index=False)
