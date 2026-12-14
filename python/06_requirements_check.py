"""Checks of the requirements on real data (Section 3.6 of the paper) and sample description (Section 3.1).

Additivity (L2): split a journal's articles at random into two halves. A score obeys L2 if the
score of the whole journal equals the average of the two half scores weighted by half size.
Duplication: copy every article of a journal. A size-free score should not change.
Run from the repository folder:  python python/06_requirements_check.py
"""
import numpy as np
import pandas as pd
from common import load_articles, score, h_index

d = load_articles()
d = d[d["field"] == "LIS"]
rng = np.random.default_rng(1)


def value(x, name):
    return h_index(x["citations"]) if name == "h" else score(x, name)


names = ["RP", "Mean", "T0", "h"]
gap = {n: [] for n in names}
unchanged = {n: 0 for n in names}
journals = 0

for j, x in d.groupby("journal"):
    if len(x) < 40:
        continue
    journals += 1
    for _ in range(20):
        idx = rng.permutation(len(x))
        a, b = x.iloc[idx[: len(x) // 2]], x.iloc[idx[len(x) // 2:]]
        for n in names:
            whole = value(x, n)
            parts = (len(a) * value(a, n) + len(b) * value(b, n)) / len(x)
            gap[n].append(abs(whole - parts) / abs(parts) if parts else 0.0)

# Duplication needs every journal, not only those with 40 articles
journals_all = 0
for j, x in d.groupby("journal"):
    journals_all += 1
    twin = pd.concat([x, x])
    for n in names:
        unchanged[n] += np.isclose(value(x, n), value(twin, n), rtol=1e-9)

out = pd.DataFrame({
    "indicator": names,
    "mean_relative_gap_percent": [100 * np.mean(gap[n]) for n in names],
    "share_unchanged_by_duplication_percent": [100 * unchanged[n] / journals_all for n in names],
})
out.to_csv("output/requirements_check.csv", index=False)
print(f"{journals} journals with 40 or more articles, {journals_all} journals in all")
print(out.round(4).to_string(index=False))

# Sample description (Section 3.1)
n = d.groupby("journal").size()
print(f"\nLIS articles {len(d)}, citations {d['citations'].sum()}, by year {d.groupby('year').size().to_dict()}")
print(f"median journal {n.median():.0f} articles, quartiles {n.quantile(.25):.1f} and {n.quantile(.75):.0f}")
print(f"median article {d['citations'].median():.0f} citations, uncited {100 * (d['citations'] == 0).mean():.1f} percent, maximum {d['citations'].max()}")
