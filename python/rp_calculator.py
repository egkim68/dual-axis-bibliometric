"""Recognition Percentile (RP) calculator with rank intervals.

Input: a CSV with one row per article and the columns
    journal    name or code of the journal
    year       publication year
    citations  number of citations of the article
(an optional column "field" makes percentiles be computed within field and year).
The table must contain ALL articles of the field and period, because together they
form the reference pool against which every article is ranked.

Use:  python rp_calculator.py articles.csv results.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def recognition_percentile(articles):
    # Reference pool: publication year (and field, if given)
    pool = ["field", "year"] if "field" in articles.columns else ["year"]

    # Percentile of an article = (average rank - 0.5) / group size.
    # Every article it out-cites counts fully, every tie (itself included) counts half.
    rank = articles.groupby(pool)["citations"].rank(method="average")
    size = articles.groupby(pool)["citations"].transform("size")
    articles = articles.assign(percentile=(rank - 0.5) / size)

    # Journal level: N, mean percentile (RP), its standard error and a rank interval.
    # Use it on one field: the rank interval compares the journals in the table.
    g = articles.groupby("journal")["percentile"]
    out = pd.DataFrame({"N": g.size(), "RP": g.mean(), "SE": g.std(ddof=1) / np.sqrt(g.size())})
    out["RP_low"] = out["RP"] - 1.96 * out["SE"]
    out["RP_high"] = out["RP"] + 1.96 * out["SE"]
    out = out.reset_index()
    out["rank"] = rankdata(-out["RP"])                # 1 = highest RP
    out["rank_low"], out["rank_high"] = rank_interval(out["RP"].to_numpy(), out["SE"].to_numpy(), out["rank"].to_numpy())
    return out


def rank_interval(rp, se, rank):
    """95 percent rank interval from RP and its standard error alone (delta method).
    Var(rank_i) = g_i^2 se_i^2 + sum_j q_ij (1 - q_ij), with q_ij = Phi((RP_j - RP_i) / se_j)
    and g_i = sum_j phi((RP_j - RP_i) / se_j) / se_j. The interval is rank +- 1.96 SD."""
    z = (rp[None, :] - rp[:, None]) / se[None, :]
    q = norm.cdf(z); np.fill_diagonal(q, 0.0)
    f = norm.pdf(z) / se[None, :]; np.fill_diagonal(f, 0.0)
    sd = np.sqrt(f.sum(1) ** 2 * se ** 2 + (q * (1 - q)).sum(1))
    return np.maximum(1, rank - 1.96 * sd), np.minimum(len(rp), rank + 1.96 * sd)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python rp_calculator.py articles.csv results.csv")
    result = recognition_percentile(pd.read_csv(sys.argv[1]))
    result.to_csv(sys.argv[2], index=False)
    print(result.round(4).to_string(index=False))
