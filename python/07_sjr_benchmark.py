"""External benchmark: rank correlation of each journal indicator with SJR (Section 3.10 of the paper).

SJR (SCImago, Scopus data) is independent of the Crossref counts used for the indicators, but it is a
citation-based prestige measure, so the test shows agreement with another measure, not quality.
The SJR values identify journals, so they are not in this repository. Supply your own file with the
columns  code,sjr  (journal code as in data/articles.csv.gz) and run:
    python python/07_sjr_benchmark.py path/to/journal_sjr.csv
Journal bootstrap (2,000 resamples) gives the 95 percent interval of the difference RP minus mean.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import load_articles, score, h_index, FIELDS

NAMES = ["RP", "Mean", "T0", "YNM", "W", "PP10", "h", "C"]
sjr = pd.read_csv(sys.argv[1]).dropna().set_index("code")["sjr"]

d = load_articles()
rows = []
for j, x in d.groupby("journal"):
    if j not in sjr.index:
        continue
    r = {"field": x["field"].iloc[0], "sjr": sjr[j]}
    for n in NAMES:
        r[n] = h_index(x["citations"]) if n == "h" else x["citations"].sum() if n == "C" else score(x, n)
    rows.append(r)
t = pd.DataFrame(rows)

rng = np.random.default_rng(1)
out = []
for f in FIELDS:
    g = t[t["field"] == f].reset_index(drop=True)
    row = {"field": f, "journals": len(g)}
    for n in NAMES:
        row[n] = spearmanr(g[n], g["sjr"])[0]
    diff = []
    for _ in range(2000):
        b = g.iloc[rng.integers(0, len(g), len(g))]
        diff.append(spearmanr(b["RP"], b["sjr"])[0] - spearmanr(b["Mean"], b["sjr"])[0])
    row["RP_minus_Mean"] = row["RP"] - row["Mean"]
    row["diff_low"], row["diff_high"] = np.quantile(diff, [0.025, 0.975])
    out.append(row)
out = pd.DataFrame(out)
out.to_csv("output/sjr_benchmark.csv", index=False)
print(out.round(3).to_string(index=False))
print(out[NAMES].mean().round(3).to_dict())
