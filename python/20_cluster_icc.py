"""Real-data estimate of clustering of article percentiles within journal issues (LIS).
Percentiles come from the Crossref records (folder with one csv per journal: doi, c, year, issn). Volume and issue of a sample of
journals are retrieved from the Crossref API (select=DOI,issue,volume). Output: output/cluster_icc.csv (aggregates only).
    python python/20_cluster_icc.py crossref_folder [n_journals]"""
import glob, sys, time, requests
import numpy as np, pandas as pd
cr = pd.concat([pd.read_csv(f).assign(src=f) for f in glob.glob(sys.argv[1] + "/*.csv")]).drop_duplicates("doi")
cr["doi"] = cr.doi.str.lower(); cr["u"] = cr.groupby("year")["c"].transform(lambda x: (x.rank() - 0.5) / len(x))
nj = int(sys.argv[2]) if len(sys.argv) > 2 else 30
size = cr.groupby("src").size(); pick = size[size >= 150].sample(min(nj, (size >= 150).sum()), random_state=2026).index
rows = []
for src in pick:
    d = cr[cr.src == src].copy(); issn = str(d.issn.iloc[0]).replace("-", "")
    got, cursor = [], "*"
    while True:
        for _ in range(8):
            resp = requests.get(f"https://api.crossref.org/journals/{issn}/works", params=dict(
                filter="type:journal-article,from-pub-date:2021,until-pub-date:2025", select="DOI,issue,volume", rows=1000, cursor=cursor), timeout=60)
            if resp.status_code != 429: break
            time.sleep(30)
        r = resp.json()["message"]
        if not r["items"]: break
        got += [(i["DOI"].lower(), i.get("volume"), i.get("issue")) for i in r["items"]]; cursor = r["next-cursor"]
        if len(got) >= r["total-results"]: break
    m = d.merge(pd.DataFrame(got, columns=["doi", "vol", "iss"]).drop_duplicates("doi"), on="doi")
    m["cl"] = m.vol.fillna("") + "/" + m.iss.fillna("")
    m = m[m.cl != "/"]
    k = m.groupby("cl").size(); m = m[m.cl.isin(k[k >= 2].index)]
    if m.cl.nunique() < 5: continue
    y = m.u - m.u.mean(); gm = m.groupby("cl")["u"].agg(["size", "mean"]); N, K = len(m), len(gm)
    ssb = (gm["size"] * (gm["mean"] - m.u.mean()) ** 2).sum(); ssw = ((m.u - m.cl.map(gm["mean"])) ** 2).sum()
    msb, msw = ssb / (K - 1), ssw / (N - K); n0 = (N - (gm["size"] ** 2).sum() / N) / (K - 1)
    rows.append(dict(articles=N, clusters=K, mean_cluster_size=N / K, icc=(msb - msw) / (msb + (n0 - 1) * msw)))
    time.sleep(1)
out = pd.DataFrame(rows); out.round(4).to_csv("output/cluster_icc.csv", index=False)
w = out.articles
print(len(out), "journals", int(w.sum()), "articles; ICC median", out.icc.median().round(3), "IQR", out.icc.quantile([.25, .75]).round(3).tolist(),
      "range", out.icc.min().round(3), out.icc.max().round(3), "weighted", np.average(out.icc, weights=w).round(3), "mean cluster size", out.mean_cluster_size.median().round(1))
