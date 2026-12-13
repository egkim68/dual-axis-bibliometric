# 02_indicators.R
# Computes output (N) and the Recognition Percentile (RP) for every journal,
# with total citations, the mean and the h-index, and reproduces the
# correlations of Table 4 in the paper.
#
# Output: output/journal_indicators.csv

source("R/00_functions.R")
articles <- load_articles()

# One row per journal ------------------------------------------------------
by_journal <- split(articles, articles$journal)

indicators <- data.frame(
  journal = names(by_journal),
  field   = vapply(by_journal, function(d) d$field[1], character(1)),
  N       = vapply(by_journal, nrow, numeric(1)),                     # output
  C       = vapply(by_journal, function(d) sum(d$citations), numeric(1)),
  h       = vapply(by_journal, function(d) h_index(d$citations), numeric(1)),
  RP      = score_all(by_journal, "RP"),
  Mean    = score_all(by_journal, "Mean"),
  row.names = NULL
)

dir.create("output", showWarnings = FALSE)
write.csv(indicators, "output/journal_indicators.csv", row.names = FALSE)

# Library and information science: description of the sample -------------------
lis <- indicators[indicators$field == "LIS", ]
lis_articles <- articles[articles$field == "LIS", ]

cat("\nLIS sample\n")
cat("Journals:", nrow(lis), " Articles:", nrow(lis_articles),
    " Citations:", sum(lis_articles$citations), "\n")
cat("Median articles per journal:", median(lis$N), "\n")
cat("Uncited articles:", pct(mean(lis_articles$citations == 0), 1), "\n")
cat("RP range:", round(min(lis$RP), 2), "to", round(max(lis$RP), 2), "\n")

# Table 4: rank correlations among indicators ----------------------------------
# Spearman correlations use ranks only, so N and log(N) give the same result.
cat("\nTable 4: rank correlations (LIS)\n")
cat("RP with output:        ", round(rank_cor(lis$RP, lis$N), 3), "\n")
cat("h-index with output:   ", round(rank_cor(lis$h,  lis$N), 3), "\n")
cat("Total citations with output:", round(rank_cor(lis$C, lis$N), 3), "\n")
cat("h-index with citations:", round(rank_cor(lis$h,  lis$C), 3), "\n")
cat("RP with h-index:       ", round(rank_cor(lis$RP, lis$h), 3), "\n")
cat("RP with mean:          ", round(rank_cor(lis$RP, lis$Mean), 3), "\n")

# Ties: how many distinct values does each indicator take? ----------------------
cat("\nDistinct values across", nrow(lis), "journals: h-index",
    length(unique(lis$h)), ", RP", length(unique(lis$RP)), "\n")

# Four profiles by output and recognition (split at the sample medians) ---------
large <- lis$N  >= median(lis$N)     # journals at the median count as large / high
high  <- lis$RP >= median(lis$RP)
cat("\nProfiles at the medians (large/small output by high/low RP)\n")
print(table(Output = ifelse(large, "large", "small"),
            RP     = ifelse(high,  "high",  "low")))

# Replication fields: the same correlations, one line per field -----------------
cat("\nReplication fields\n")
for (f in unique(indicators$field)) {
  d <- indicators[indicators$field == f, ]
  cat(sprintf("%-4s journals %3d  RP-N %.2f  h-N %.2f  h-C %.3f  distinct h %d\n",
              f, nrow(d), rank_cor(d$RP, d$N), rank_cor(d$h, d$N),
              rank_cor(d$h, d$C), length(unique(d$h))))
}
