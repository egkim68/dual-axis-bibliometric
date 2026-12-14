"""Open access gap computed from Scopus alone (check on Section 3.11 of the paper).

Citations, publication year and open access type all come from one Scopus export (library and
information science, 2021 to 2025, document type Article), so no Crossref record is involved. Percentiles
are computed within publication year across the exported articles. The export names journals, so it is not
in this repository. Export the articles from Scopus with the columns Source title, Year, Cited by,
Document Type and Open Access, then run:
    python python/09_open_access_scopus.py path/to/scopus_export.csv
"""
import sys
import numpy as np
import pandas as pd

s = pd.read_csv(sys.argv[1], usecols=["Source title", "Year", "Cited by", "Document Type", "Open Access"], low_memory=False)
s = s[s["Year"].between(2021, 2025) & (s["Document Type"] == "Article")].copy()
s["c"] = s["Cited by"].fillna(0)
s["u"] = s.groupby("Year")["c"].transform(lambda x: (x.rank(method="average") - 0.5) / len(x))
s["oa"] = s["Open Access"].notna()
s["hybrid"] = s["Open Access"].fillna("").str.contains("Hybrid")
rng = np.random.default_rng(1)
MIN = 10

rows = []
for label, flag in (("any open access", s["oa"]), ("hybrid", s["hybrid"])):
    other = ~s["oa"]
    a = s[flag].groupby("Source title")["u"].agg(["mean", "size"])
    b = s[other].groupby("Source title")["u"].agg(["mean", "size"])
    j = a.join(b, lsuffix="_oa", rsuffix="_other", how="inner")
    j = j[(j["size_oa"] >= MIN) & (j["size_other"] >= MIN)]
    w = (2 / (1 / j["size_oa"] + 1 / j["size_other"])).values
    diff = (j["mean_oa"] - j["mean_other"]).values
    within = np.average(diff, weights=w)
    boot = [np.average(diff[i], weights=w[i]) for i in (rng.integers(0, len(j), len(j)) for _ in range(2000))]
    rows.append(dict(type=label, journals=len(j), within=within, within_low=np.quantile(boot, 0.025),
                     within_high=np.quantile(boot, 0.975), share_of_journals_open_access_ahead=(diff > 0).mean(),
                     overall_gap=s[flag]["u"].mean() - s[other]["u"].mean()))
out = pd.DataFrame(rows)
out.to_csv("output/open_access_scopus.csv", index=False)
print(f"{len(s)} articles, {s['Source title'].nunique()} journals")
print(out.round(4).to_string(index=False))
