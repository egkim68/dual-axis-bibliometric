"""Reliability, persistence and sensitivity to the most cited article (Tables 5, 7 and 8),
and 95% intervals for the difference between RP and each comparator.
Output: output/reliability_persistence.csv, output/rp_minus_comparator.csv
Run time: about a minute."""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import FIELDS, load_articles, rank_cor, score, spearman_brown

INDICATORS = ["RP", "T0", "Mean", "YNM", "W", "PP10"]
COMPARATORS = INDICATORS[1:]
N_SPLITS = 200      # random split-half repetitions averaged for the point estimates
N_BOOT_SPLITS = 50  # of these, the number used inside the bootstrap
N_BOOT = 1000       # journal resamples for the intervals
rng = np.random.default_rng(2026)


def corr_rows(a, b):
    """Pearson correlation of each row of a with the same row of b."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def reliability(half_a, half_b, pick):
    """Mean over splits of the stepped-up Spearman correlation between halves,
    for the journals in 'pick' (rows: splits, columns: journals)."""
    r = corr_rows(rankdata(half_a[:, pick], axis=1), rankdata(half_b[:, pick], axis=1))
    return spearman_brown(r).mean()


def evaluate_field(d):
    journals = [x for _, x in d.groupby("journal")]
    n = len(journals)

    # 1. Split-half: deal each journal's articles at random into two halves, score both
    half = {k: (np.empty((N_SPLITS, n)), np.empty((N_SPLITS, n))) for k in INDICATORS}
    for s in range(N_SPLITS):
        for j, x in enumerate(journals):
            order = rng.permutation(len(x))
            k = len(x) // 2
            a, b = x.iloc[order[:k]], x.iloc[order[k:]]
            for name in INDICATORS:
                half[name][0][s, j], half[name][1][s, j] = score(a, name), score(b, name)
    everyone = np.arange(n)
    split_half = {k: reliability(*half[k], everyone) for k in INDICATORS}

    # 2. Persistence: early cohort (2021-2022) against late cohort (2024-2025)
    early = [x[x.year <= 2022] for x in journals]
    late = [x[x.year >= 2024] for x in journals]
    keep = [i for i in range(n) if len(early[i]) >= 30 and len(late[i]) >= 30]
    cohort = {k: (np.array([score(early[i], k) for i in keep]),
                  np.array([score(late[i], k) for i in keep])) for k in INDICATORS}
    persistence = {k: rank_cor(*cohort[k]) for k in INDICATORS}

    # 3. Remove each journal's most cited article (other percentiles stay fixed)
    #    and count how many places the journal moves
    shifts = {}
    for k in INDICATORS:
        before = [score(x, k) for x in journals]
        after = [score(x.drop(x.citations.idxmax()), k) for x in journals]
        moved = np.abs(rankdata([-v for v in before], method="ordinal")
                       - rankdata([-v for v in after], method="ordinal"))
        shifts[k] = (np.median(moved), np.quantile(moved, 0.9), moved.max())

    table = pd.DataFrame({"indicator": INDICATORS,
                          "split_half": [split_half[k] for k in INDICATORS],
                          "persistence": [persistence[k] for k in INDICATORS],
                          "shift_median": [shifts[k][0] for k in INDICATORS],
                          "shift_p90": [shifts[k][1] for k in INDICATORS],
                          "shift_max": [shifts[k][2] for k in INDICATORS]})

    # 4. 95% intervals for RP minus each comparator, resampling journals
    first = {k: (half[k][0][:N_BOOT_SPLITS], half[k][1][:N_BOOT_SPLITS]) for k in INDICATORS}
    diff = {c: ([], []) for c in COMPARATORS}
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, n)
        pick_c = rng.integers(0, len(keep), len(keep))
        rp_split = reliability(*first["RP"], pick)
        rp_pers = rank_cor(cohort["RP"][0][pick_c], cohort["RP"][1][pick_c])
        for c in COMPARATORS:
            diff[c][0].append(rp_split - reliability(*first[c], pick))
            diff[c][1].append(rp_pers - rank_cor(cohort[c][0][pick_c], cohort[c][1][pick_c]))
    ci = pd.DataFrame([{"comparator": c,
                        "split_lo": np.quantile(diff[c][0], 0.025), "split_hi": np.quantile(diff[c][0], 0.975),
                        "persist_lo": np.quantile(diff[c][1], 0.025), "persist_hi": np.quantile(diff[c][1], 0.975)}
                       for c in COMPARATORS])
    return table, ci


articles = load_articles()
tables, cis = [], []
for f in FIELDS:
    print("Field", f, "...")
    t, c = evaluate_field(articles[articles.field == f])
    tables.append(t.assign(field=f))
    cis.append(c.assign(field=f))

os.makedirs("output", exist_ok=True)
all_table = pd.concat(tables)[["field", "indicator", "split_half", "persistence",
                               "shift_median", "shift_p90", "shift_max"]]
all_ci = pd.concat(cis)[["field", "comparator", "split_lo", "split_hi", "persist_lo", "persist_hi"]]
all_table.round(6).to_csv("output/reliability_persistence.csv", index=False)
all_ci.round(6).to_csv("output/rp_minus_comparator.csv", index=False)
print("\nLibrary and information science (Table 6)")
print(all_table[all_table.field == "LIS"].round(3).to_string(index=False))
print("\nRP minus comparator, 95% intervals (LIS)")
print(all_ci[all_ci.field == "LIS"].round(4).to_string(index=False))
