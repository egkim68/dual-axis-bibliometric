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


def rank_halfwidths(rp, se):
    """Lower and upper half-widths of the 95 percent rank interval from RP and its standard error alone.
    E_i(x) = 1 + sum_j Phi((RP_j - x) / se_j) is the expected rank of journal i if its RP were x, and
    V_i = sum_j q_ij (1 - q_ij), with q_ij = Phi((RP_j - RP_i) / se_j), is the variance of the number of
    journals above it. The own-movement term is the change in expected rank over 1.96 standard errors:
        lower = sqrt([E_i(RP_i) - E_i(RP_i + 1.96 se_i)]^2 + 1.96^2 V_i)
        upper = sqrt([E_i(RP_i - 1.96 se_i) - E_i(RP_i)]^2 + 1.96^2 V_i)
    (lower: toward rank 1; upper: toward rank n)."""
    def above(x):
        with np.errstate(divide="ignore", invalid="ignore"):  # a standard error of 0 gives a step at the journal's RP
            q = norm.cdf((rp[None, :] - x[:, None]) / se[None, :])
        np.fill_diagonal(q, 0.0); return q
    q = above(rp); v = (q * (1 - q)).sum(1); centre = q.sum(1)
    best, worst = above(rp + 1.96 * se).sum(1), above(rp - 1.96 * se).sum(1)
    return np.sqrt((centre - best) ** 2 + 1.96 ** 2 * v), np.sqrt((worst - centre) ** 2 + 1.96 ** 2 * v)


def rank_interval(rp, se, rank):
    """95 percent rank interval (1 = highest RP), limited to 1 and n; round the endpoints to report them."""
    lo, hi = rank_halfwidths(rp, se)
    return np.maximum(1, rank - lo), np.minimum(len(rp), rank + hi)


def split_half_agree(rank_a, h_a, rank_b, h_b, directional=False):
    """True where two half-sample ranks differ by no more than the formula allows. Default: each journal's lower and
    upper half-widths are averaged, and the two averages are combined as sqrt(a^2 + b^2). directional=True: if half A
    ranks lower (larger number) than half B, A's upper and B's lower half-widths are combined, and the reverse."""
    d = rank_a - rank_b
    if directional:
        lim = np.where(d > 0, np.sqrt(h_a[1] ** 2 + h_b[0] ** 2), np.sqrt(h_a[0] ** 2 + h_b[1] ** 2))
    else:
        lim = np.sqrt(((h_a[0] + h_a[1]) / 2) ** 2 + ((h_b[0] + h_b[1]) / 2) ** 2)
    return np.abs(d) <= lim


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python rp_calculator.py articles.csv results.csv")
    result = recognition_percentile(pd.read_csv(sys.argv[1]))
    result.to_csv(sys.argv[2], index=False)
    print(result.round(4).to_string(index=False))
