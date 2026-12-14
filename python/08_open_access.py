"""Open access and recognition: a within-journal and between-journal split (Section 3.10 of the paper).

Library and information science only. The open access type of each article comes from the Scopus export
matched to the Crossref records by DOI (column oa_type: none, gold, hybrid, green, bronze; unknown when
no Scopus record was found). Unknown articles are left out of this analysis.

Because RP is an average, the gap between the RP of open access articles and the RP of other articles
splits exactly:   gap = within + between
  within  = weighted mean over journals of (RP of open access articles - RP of other articles), journals
            with at least 10 articles of each kind, weights = harmonic mean of the two counts
  between = the rest: open access articles sit in journals of different RP than the other articles
Journal bootstrap (2,000 resamples) gives the interval of the within-journal part.
Run from the repository folder:  python python/08_open_access.py
"""
import numpy as np
import pandas as pd
from common import load_articles

d = load_articles()
d = d[(d["field"] == "LIS") & (d["oa_type"] != "unknown")].copy()
d["oa"] = d["oa_type"] != "none"
rng = np.random.default_rng(1)
MIN = 10

print(f"articles {len(d)}, open access {d['oa'].mean():.3f}, journals {d['journal'].nunique()}")
print("RP by type:", d.groupby("oa_type")["u"].mean().round(4).to_dict())

rows = []
for label, kind in (("any open access", None), ("gold", "gold"), ("hybrid", "hybrid"), ("green", "green")):
    flag = d["oa"] if kind is None else d["oa_type"] == kind
    other = d["oa_type"] == "none"
    # per journal: RP of the type and of the non-open-access articles
    a = d[flag].groupby("journal")["u"].agg(["mean", "size"])
    b = d[other].groupby("journal")["u"].agg(["mean", "size"])
    j = a.join(b, lsuffix="_oa", rsuffix="_other", how="inner")
    j = j[(j["size_oa"] >= MIN) & (j["size_other"] >= MIN)]
    w = 2 / (1 / j["size_oa"] + 1 / j["size_other"])
    diff = (j["mean_oa"] - j["mean_other"]).values
    within = np.average(diff, weights=w)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(j), len(j))
        boot.append(np.average(diff[i], weights=w.values[i]))
    total = d[flag]["u"].mean() - d[other]["u"].mean()
    rows.append(dict(type=label, articles=int(flag.sum()), journals=len(j), overall_gap=total, within=within,
                     within_low=np.quantile(boot, 0.025), within_high=np.quantile(boot, 0.975), between=total - within))

out = pd.DataFrame(rows)
out.to_csv("output/open_access.csv", index=False)
print(out.round(4).to_string(index=False))

# Same within-journal comparison with other scores: signal to noise = estimate / bootstrap standard error
rows = []
for name, col in (("RP", "u"), ("year-normalized mean", "relative"), ("raw mean citations", "citations")):
    a = d[d["oa"]].groupby("journal")[col].agg(["mean", "size"])
    b = d[d["oa_type"] == "none"].groupby("journal")[col].agg(["mean", "size"])
    j = a.join(b, lsuffix="_oa", rsuffix="_other", how="inner")
    j = j[(j["size_oa"] >= MIN) & (j["size_other"] >= MIN)]
    w = (2 / (1 / j["size_oa"] + 1 / j["size_other"])).values
    diff = (j["mean_oa"] - j["mean_other"]).values
    est = np.average(diff, weights=w)
    boot = [np.average(diff[i], weights=w[i]) for i in (rng.integers(0, len(j), len(j)) for _ in range(2000))]
    rows.append(dict(score=name, journals=len(j), within_gap=est, signal_to_noise=est / np.std(boot),
                     share_of_journals_open_access_ahead=(diff > 0).mean()))
cmp = pd.DataFrame(rows)
cmp.to_csv("output/open_access_scores.csv", index=False)
print(cmp.round(3).to_string(index=False))
