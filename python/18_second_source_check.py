"""Second citation source for LIS: Crossref counts against Scopus counts for the same articles.
Articles are matched by DOI between the Crossref records and a Scopus export (LIS, 2021 to 2025, Article). On the matched
articles, percentiles are computed within publication year for each source separately, and RP is computed per journal
(Scopus source title) with at least 30 matched articles. The export names journals and is not published; run with
    python python/18_second_source_check.py crossref_folder scopus_export.csv
(crossref_folder holds one csv per journal with columns doi, c, year). Output: output/second_source_check.csv (aggregates only)."""
import glob, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

cr = pd.concat([pd.read_csv(f) for f in glob.glob(sys.argv[1] + "/*.csv")]).drop_duplicates("doi")
cr["c"] = pd.to_numeric(cr["c"], errors="coerce"); cr = cr.dropna(subset=["c"])
sc = pd.read_csv(sys.argv[2], usecols=["Source title", "Year", "Cited by", "DOI", "Document Type"], low_memory=False)
sc = sc[sc["Document Type"].eq("Article") & sc["Year"].between(2021, 2025) & sc["DOI"].notna()].copy()
sc["doi"] = sc["DOI"].str.lower().str.strip(); cr["doi"] = cr["doi"].str.lower().str.strip()
m = sc.merge(cr[["doi", "c"]], on="doi").rename(columns={"Cited by": "cs", "c": "cc"})
m["cs"] = m["cs"].fillna(0)
for k in ("cs", "cc"):
    m["u_" + k] = m.groupby("Year")[k].transform(lambda x: (x.rank(method="average") - 0.5) / len(x))
g = m.groupby("Source title").agg(n=("doi", "size"), rp_scopus=("u_cs", "mean"), rp_crossref=("u_cc", "mean"))
g = g[g.n >= 30]
rho = spearmanr(g.rp_scopus, g.rp_crossref)[0]
r1, r2 = g.rp_scopus.rank(ascending=False), g.rp_crossref.rank(ascending=False)
art = spearmanr(m.cs, m.cc)[0]
out = pd.DataFrame([dict(matched_articles=len(m), journals=len(g), article_rank_corr=art, journal_rank_corr=rho,
                         median_abs_rank_diff=np.median(np.abs(r1 - r2)), p90_abs_rank_diff=np.quantile(np.abs(r1 - r2), .9),
                         max_abs_rank_diff=np.max(np.abs(r1 - r2)), median_ratio_scopus_to_crossref_counts=np.median(m.cs[m.cc > 0] / m.cc[m.cc > 0]))])
out.round(4).to_csv("output/second_source_check.csv", index=False); print(out.T)
