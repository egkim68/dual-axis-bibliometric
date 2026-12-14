"""Shared helpers for the analysis scripts (run them from the repository folder)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FIELDS = ["LIS", "SOC", "ECO", "EDU", "CSA", "PH", "PHY"]


def h_index(citations):
    """Largest h such that h articles have at least h citations each."""
    c = np.sort(np.asarray(citations))[::-1]
    return int((c >= np.arange(1, len(c) + 1)).sum())


def load_articles(path="data/articles.csv.gz"):
    """Read the articles and add the columns the indicators need."""
    d = pd.read_csv(path)
    pool = d.groupby(["field", "year"])["citations"]

    # Percentile u of an article within its field and year: (average rank - 0.5) / pool size.
    # Every article it out-cites counts fully, every tie (itself included) counts half.
    d["u"] = (pool.rank(method="average") - 0.5) / pool.transform("size")

    d["relative"] = d["citations"] / pool.transform("mean")   # for the year-normalized mean
    d["log_c"] = np.log1p(d["citations"])                      # for the geometric-mean score

    # Class points of the weighted score W (weights of Dong et al., 2026)
    d["points"] = np.select([d.u >= 0.99, d.u >= 0.90, d.u >= 0.50], [100, 10, 2], default=0)
    return d


def score(x, name):
    """Journal score from the articles x of one journal."""
    if name == "RP":   return x["u"].mean()                       # Recognition Percentile
    if name == "Mean": return x["citations"].mean()                # mean citations per article
    if name == "YNM":  return x["relative"].mean()                # year-normalized mean
    if name == "T0":   return np.exp(x["log_c"].mean()) - 1        # geometric-mean score
    if name == "W":    return x["points"].mean()                   # class-weighted score
    if name == "PP10": return (x["u"] >= 0.90).mean()              # share of articles in the top 10 percent
    raise ValueError(name)


def spearman_brown(r):
    """Step a half-length correlation up to the reliability of the full score."""
    return 2 * r / (1 + r)


def rank_cor(x, y):
    return spearmanr(x, y)[0]
