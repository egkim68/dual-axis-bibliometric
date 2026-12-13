"""N, RP and the other journal-level numbers (Tables 4 and 6).
Output: output/journal_indicators.csv"""
import os
import pandas as pd
from common import FIELDS, h_index, load_articles, rank_cor

articles = load_articles()
by_journal = articles.groupby("journal")

journals = pd.DataFrame({
    "field": by_journal["field"].first(),
    "N": by_journal.size(),
    "C": by_journal["citations"].sum(),
    "h": by_journal["citations"].apply(h_index),
    "RP": by_journal["u"].mean(),
    "Mean": by_journal["citations"].mean(),
})
os.makedirs("output", exist_ok=True)
journals.round(6).to_csv("output/journal_indicators.csv")

# Rank correlations of Table 4 (LIS) and Table 6 (other fields)
rows = []
for f in FIELDS:
    j = journals[journals.field == f]
    rows.append({"field": f, "journals": len(j),
                 "RP_with_output": rank_cor(j.RP, j.N), "h_with_output": rank_cor(j.h, j.N),
                 "C_with_output": rank_cor(j.C, j.N), "h_with_C": rank_cor(j.h, j.C),
                 "RP_with_h": rank_cor(j.RP, j.h), "RP_with_mean": rank_cor(j.RP, j.Mean),
                 "distinct_h": j.h.nunique(), "distinct_RP": j.RP.nunique()})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# Four profiles of Figure 1 (LIS): split at the sample medians
lis = journals[journals.field == "LIS"]
big, high = lis.N >= lis.N.median(), lis.RP >= lis.RP.median()
print("\nLarge/high, small/high, large/low, small/low:",
      (big & high).sum(), (~big & high).sum(), (big & ~high).sum(), (~big & ~high).sum())
