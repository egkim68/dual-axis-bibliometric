"""Coverage of the true rank in a simulation with known true RP.
For each field the observed RP, article standard deviation and article count of every journal serve as the true
values (theta_i, s_i, N_i). Article percentiles are drawn from a Beta distribution with mean theta_i and variance s_i^2,
journals are scored and ranked, and the formula interval (rank_interval) is compared with the TRUE rank from theta.
Variant 'clustered': articles come in clusters of 10 that share a random effect (intraclass correlation 0.05 and 0.10),
which the formula ignores. Reported: coverage of the true rank overall and by position (top 10 percent, middle, bottom
10 percent), mean distances below and above the observed rank, the mean of (true rank minus observed rank) for the observed top 10 percent, middle and bottom 10 percent (centering), and the share of intervals cut at 1 or n.
Output: output/simulation_known_truth.csv    Run time: about a minute."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles
from rp_calculator import rank_interval

REPS = 300
A = load_articles(); rows = []


def draw(rng, mean, var, size):
    var = np.minimum(var, 0.9 * mean * (1 - mean)); k = mean * (1 - mean) / var - 1
    return rng.beta(mean * k, (1 - mean) * k, size)


for fi, f in enumerate(FIELDS):
    g = A[A.field == f].groupby("journal")["u"]; th = g.mean().to_numpy(); s = g.std().to_numpy(); N = g.size().to_numpy(); n = len(th)
    true_rank = rankdata(-th)
    for rho in (0.0, 0.05, 0.10):
        rng = np.random.default_rng(1700 + fi); cov = []; below = []; above = []; cut = []; pos = {"top": [], "middle": [], "bottom": []}; bias = {"top": [], "middle": [], "bottom": []}; miss = []
        for _ in range(REPS):
            rp = np.empty(n); se = np.empty(n)
            for i in range(n):
                if rho == 0:
                    u = draw(rng, th[i], s[i] ** 2, N[i])
                else:
                    k = int(np.ceil(N[i] / 10)); c = draw(rng, th[i], rho * s[i] ** 2, k)
                    u = draw(rng, np.repeat(c, 10)[:N[i]], (1 - rho) * s[i] ** 2, N[i])
                rp[i] = u.mean(); se[i] = u.std(ddof=1) / np.sqrt(N[i])
            rk = rankdata(-rp); lo, hi = rank_interval(rp, se, rk)
            lo, hi = np.rint(lo), np.rint(hi); ok = (true_rank >= lo) & (true_rank <= hi); cov.append(ok.mean())
            below.append(np.mean(rk - lo)); above.append(np.mean(hi - rk)); cut.append(np.mean((lo <= 1) | (hi >= n)))
            q = true_rank / n; qo = rk / n
            for name, m in (("top", qo <= .1), ("middle", (qo > .1) & (qo <= .9)), ("bottom", qo > .9)): bias[name].append(np.mean(true_rank[m] - rk[m]))
            miss.append(np.mean(true_rank > hi) / max(1e-9, np.mean(~ok)) if (~ok).any() else np.nan)
            for name, m in (("top", q <= .1), ("middle", (q > .1) & (q <= .9)), ("bottom", q > .9)): pos[name].append(ok[m].mean())
        rows.append(dict(field=f, journals=n, cluster_icc=rho, reps=REPS, coverage=np.mean(cov), cov_top10=np.mean(pos["top"]),
                         cov_middle=np.mean(pos["middle"]), cov_bottom10=np.mean(pos["bottom"]),
                         true_minus_observed_top10=np.mean(bias["top"]), true_minus_observed_middle=np.mean(bias["middle"]), true_minus_observed_bottom10=np.mean(bias["bottom"]), share_misses_above=np.nanmean(miss), mean_below=np.mean(below), mean_above=np.mean(above), share_cut_at_edge=np.mean(cut)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).round(4).to_csv("output/simulation_known_truth.csv", index=False)
