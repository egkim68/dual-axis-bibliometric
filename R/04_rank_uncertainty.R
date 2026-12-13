# 04_rank_uncertainty.R
# How precisely do the available articles determine a journal's rank?
#
# Each journal's articles are resampled with replacement (the journals are then
# re-ranked), 2,000 times. The 2.5th and 97.5th percentiles of a journal's rank
# form its 95 percent rank interval. The script also reports
#   - the share of journal pairs whose RP values differ by more than 1.96 standard errors
#   - the same share for close neighbors in the ordering
#   - how many top-decile journals are certain or only possible
# and, for comparison, rank-interval widths of W and of the h-index.
# These intervals reflect article-sampling uncertainty only.
#
# Output: output/rank_uncertainty.csv       (Table 9 and the W / h-index comparisons)
#         output/journal_rank_intervals.csv (RP, rank and 95 percent rank interval of every journal)

source("R/00_functions.R")
set.seed(2026)

N_BOOT_RP    <- 2000      # resamples for RP (as in the paper)
N_BOOT_OTHER <- 300       # resamples for W and the h-index

articles <- load_articles()

# ---------------------------------------------------------------------------
# Median width of the 95 percent rank intervals, as a share of the field.
#   values: list with one numeric vector per journal
#   statistic: function turning a (resampled) vector into one journal score
# Ties are given the average rank (the h-index has many ties).
# ---------------------------------------------------------------------------
interval_width_share <- function(values, statistic, n_boot) {
  n <- length(values)
  ranks <- replicate(n_boot, {
    resampled <- vapply(values, function(v) statistic(sample(v, replace = TRUE)), numeric(1))
    rank(-resampled, ties.method = "average")
  })                                                   # n journals x n_boot matrix
  lower <- apply(ranks, 1, quantile, probs = 0.025)
  upper <- apply(ranks, 1, quantile, probs = 0.975)
  list(width = median(upper - lower), share = median(upper - lower) / n, ranks = ranks,
       lower = lower, upper = upper)
}

# ---------------------------------------------------------------------------
# All the RP-based quantities for one field
# ---------------------------------------------------------------------------
analyze_field <- function(d) {
  journals <- split(d, d$journal)
  n <- length(journals)
  u <- lapply(journals, function(j) j$u)              # percentiles of each journal's articles

  rp <- sapply(u, mean)
  se <- sapply(u, function(x) sd(x) / sqrt(length(x)))  # standard error of RP

  # Rank intervals for RP ------------------------------------------------------
  rp_int <- interval_width_share(u, mean, N_BOOT_RP)

  # Pairs of journals: is the RP difference larger than 1.96 standard errors? ---
  diff_rp   <- abs(outer(rp, rp, "-"))
  diff_se   <- sqrt(outer(se^2, se^2, "+"))
  distinguishable <- diff_rp > 1.96 * diff_se
  share_pairs <- mean(distinguishable[upper.tri(distinguishable)])

  # Close neighbors: journals at most k places apart, k = 4 percent of the field --
  k <- max(2, round(0.04 * n))
  ordered <- order(rp, decreasing = TRUE)
  neighbor_ok <- c()
  for (i in 1:(n - 1)) {
    for (j in (i + 1):min(n, i + k)) {
      a <- ordered[i]; b <- ordered[j]
      neighbor_ok <- c(neighbor_ok, abs(rp[a] - rp[b]) > 1.96 * sqrt(se[a]^2 + se[b]^2))
    }
  }

  # Top decile: in it in more than 95 percent of the resamples (certain), or in
  # between 5 and 95 percent (possible)
  decile <- max(1, round(0.1 * n))
  in_top <- rowMeans(rp_int$ranks <= decile)

  # The same interval width for W and for the h-index --------------------------
  w_int <- interval_width_share(lapply(journals, function(j) j$points), mean, N_BOOT_OTHER)
  h_int <- interval_width_share(lapply(journals, function(j) j$citations), h_index, N_BOOT_OTHER)

  # One row per journal: RP, its standard error, observed rank and 95 percent rank interval
  per_journal <- data.frame(
    journal = names(journals), RP = rp, se_RP = se,
    rank = rank(-rp, ties.method = "first"),
    rank_lower = rp_int$lower, rank_upper = rp_int$upper, row.names = NULL
  )

  summary <- data.frame(
    journals = n,
    median_width_places = rp_int$width,
    width_share_RP = rp_int$share,
    width_share_W  = w_int$share,
    width_share_h  = h_int$share,
    pairs_distinguishable = share_pairs,
    neighbors_distinguishable = mean(neighbor_ok),
    neighbor_distance_k = k,
    top_decile_certain = sum(in_top > 0.95),
    top_decile_possible = sum(in_top > 0.05 & in_top <= 0.95)
  )
  list(summary = summary, per_journal = per_journal)
}

by_field <- lapply(unique(articles$field), function(f) {
  cat("Field", f, "...\n")
  analyze_field(articles[articles$field == f, ])
})
names(by_field) <- unique(articles$field)

results <- do.call(rbind, lapply(names(by_field), function(f) cbind(field = f, by_field[[f]]$summary)))
journal_ranks <- do.call(rbind, lapply(names(by_field), function(f) cbind(field = f, by_field[[f]]$per_journal)))

dir.create("output", showWarnings = FALSE)
write.csv(results, "output/rank_uncertainty.csv", row.names = FALSE)
write.csv(journal_ranks, "output/journal_rank_intervals.csv", row.names = FALSE)
print(format(results, digits = 3), row.names = FALSE)
