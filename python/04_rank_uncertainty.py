"""Rank intervals, distinguishable pairs and close neighbors (Table 9, Figure 2).
Output: output/rank_uncertainty.csv, output/journal_rank_intervals.csv
Run time: under a minute."""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, h_index, load_articles

N_BOOT = 2000        # resamples for RP (as in the paper)
N_BOOT_OTHER = 1000  # resamples for W and the h-index
rng = np.random.default_rng(2026)


def rank_intervals(values, statistic, n_boot):
    """Resample each journal's articles, re-rank the journals, return 95% rank intervals."""
    n = len(values)
    boot = np.empty((n, n_boot))
    for i, v in enumerate(values):
        draws = v[rng.integers(0, len(v), size=(n_boot, len(v)))]
        boot[i] = draws.mean(1) if statistic == "mean" else [h_index(r) for r in draws]
    ranks = np.apply_along_axis(lambda c: rankdata(-c), 0, boot)
    return np.quantile(ranks, 0.025, axis=1), np.quantile(ranks, 0.975, axis=1), ranks


def analyze(d):
    journals = [(name, x) for name, x in d.groupby("journal")]
    n = len(journals)
    u = [x.u.to_numpy() for _, x in journals]
    rp = np.array([v.mean() for v in u])
    se = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in u])

    lo, hi, ranks = rank_intervals(u, "mean", N_BOOT)

    # Pairs: distinguishable when the RP difference exceeds 1.96 standard errors of the difference
    diff = np.abs(rp[:, None] - rp[None, :])
    limit = 1.96 * np.sqrt(se[:, None] ** 2 + se[None, :] ** 2)
    distinguishable = diff > limit
    share_pairs = distinguishable[np.triu_indices(n, 1)].mean()

    # Close neighbors: journals at most k places apart, k = 4 percent of the field
    k = max(2, round(0.04 * n))
    order = np.argsort(-rp)
    close = [distinguishable[order[i], order[j]]
             for i in range(n - 1) for j in range(i + 1, min(n, i + k + 1))]

    # Top decile: in it in more than 95 percent of resamples (certain), 5 to 95 percent (possible)
    decile = max(1, round(0.1 * n))
    in_top = (ranks <= decile).mean(1)

    # The same interval width for W and for the h-index
    w_lo, w_hi, _ = rank_intervals([x.points.to_numpy() for _, x in journals], "mean", N_BOOT_OTHER)
    h_lo, h_hi, _ = rank_intervals([x.citations.to_numpy() for _, x in journals], "h", N_BOOT_OTHER)

    summary = {"journals": n, "median_interval": np.median(hi - lo),
               "interval_share": np.median(hi - lo) / n, "pairs_distinguishable": share_pairs,
               "close_neighbors_distinguishable": np.mean(close),
               "top_decile_certain": int((in_top > 0.95).sum()),
               "top_decile_possible": int(((in_top >= 0.05) & (in_top <= 0.95)).sum()),
               "W_interval_share": np.median(w_hi - w_lo) / n,
               "h_interval_share": np.median(h_hi - h_lo) / n}
    detail = pd.DataFrame({"journal": [name for name, _ in journals], "N": [len(v) for v in u],
                           "RP": rp, "rank_low": lo, "rank_high": hi})
    return summary, detail


articles = load_articles()
summaries, details = [], []
for f in FIELDS:
    print("Field", f, "...")
    s, dt = analyze(articles[articles.field == f])
    summaries.append({"field": f, **s})
    details.append(dt.assign(field=f))

os.makedirs("output", exist_ok=True)
table = pd.DataFrame(summaries)
table.round(4).to_csv("output/rank_uncertainty.csv", index=False)
pd.concat(details).round(5).to_csv("output/journal_rank_intervals.csv", index=False)
print(table.round(3).to_string(index=False))
