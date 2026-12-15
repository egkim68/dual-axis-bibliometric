"""Standing and output: each journal is placed by RP (standing per article) and by its number of articles N, the two
components of I3 = N x RP. Per field: rank correlation of RP with N, counts in the four regions defined by the median
RP rank and the median N, and the share of journals whose probability of lying in the upper half by RP (2,000 normal
draws of RP with the same standard errors) is between 5 and 95 percent. Journals with at least 30 articles.
Output: output/standing_output_map.csv (fields) and output/standing_output_journals.csv (LIS journals, for Figure 4)."""
import sys; sys.path.insert(0, "python")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import FIELDS, load_articles

rng = np.random.default_rng(25); A = load_articles(); rows = []
for f in FIELDS:
    g = A[A.field == f].groupby("journal"); N = g.size(); keep = N[N >= 30].index
    rp = g.u.mean()[keep].to_numpy(); se = (g.u.std() / np.sqrt(N))[keep].to_numpy(); n = N[keep].to_numpy(); m = len(rp)
    R = (-(rp + se * rng.standard_normal((2000, m)))).argsort(1).argsort(1) + 1
    p_top = (R <= m / 2).mean(0)
    top = (np.argsort(np.argsort(-rp)) + 1) <= m / 2; large = n >= np.median(n)
    unc = (p_top > 0.05) & (p_top < 0.95)
    rows.append(dict(field=f, journals=m, spearman_rp_n=spearmanr(rp, n)[0], median_n=np.median(n), median_rp=np.median(rp),
                     high_rp_large=int((top & large).sum()), high_rp_small=int((top & ~large).sum()),
                     low_rp_large=int((~top & large).sum()), low_rp_small=int((~top & ~large).sum()),
                     share_uncertain_half=unc.mean()))
    if f == "LIS":
        pd.DataFrame({"journal": keep, "N": n, "RP": rp, "se": se, "p_upper_half": p_top, "uncertain": unc}).round(5) \
          .to_csv("output/standing_output_journals.csv", index=False)
out = pd.DataFrame(rows); out.round(4).to_csv("output/standing_output_map.csv", index=False); print(out.round(3).to_string(index=False))
