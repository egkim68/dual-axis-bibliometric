# 03_reliability.R
# Compares RP with the mean, the year-normalized mean, the geometric-mean score
# (T0) and the class-weighted score (W) on three measurement properties:
#   1. split-half reliability   (Tables 5 and 7, and Table 8 for W)
#   2. persistence over time    (early cohort 2021-2022 against late cohort 2024-2025)
#   3. sensitivity to the single most cited article (Table 5)
# Differences between RP and each comparator get a 95 percent interval from
# resampling journals.
#
# Output: output/reliability_persistence.csv, output/rp_minus_comparator.csv
# Run time: a few minutes (most of it is the bootstrap). Lower N_BOOT to test.

source("R/00_functions.R")
set.seed(2026)

N_BOOT        <- 1000                  # journal resamples for the intervals
INDICATORS    <- c("RP", "T0", "Mean", "YNM", "W")
COMPARATORS   <- setdiff(INDICATORS, "RP")
MIN_PER_COHORT <- 30                   # articles needed in both cohorts for persistence

articles <- load_articles()

# ---------------------------------------------------------------------------
# One split-half repetition: deal each journal's articles at random into two
# halves and score both halves. Returns, for every indicator, a two-column
# matrix (half A, half B) with one row per journal.
# ---------------------------------------------------------------------------
one_split <- function(journals) {
  halves <- lapply(journals, function(d) {
    order <- sample(nrow(d))                  # random order of the articles
    k <- nrow(d) %/% 2
    list(a = d[order[1:k], ], b = d[order[(k + 1):nrow(d)], ])
  })
  half_a <- lapply(halves, `[[`, "a")
  half_b <- lapply(halves, `[[`, "b")
  sapply(INDICATORS, function(name) {
    cbind(a = score_all(half_a, name), b = score_all(half_b, name))
  }, simplify = FALSE)
}

# Reliability of one indicator in one repetition: correlate the two halves across
# journals, then step the correlation up to full length
reliability <- function(pair_matrix, rows = seq_len(nrow(pair_matrix))) {
  spearman_brown(rank_cor(pair_matrix[rows, "a"], pair_matrix[rows, "b"]))
}

# ---------------------------------------------------------------------------
# Everything for one field
# ---------------------------------------------------------------------------
evaluate_field <- function(d, n_splits) {
  journals <- split(d, d$journal)
  n <- length(journals)

  # 1. Split-half reliability: repeat the random split and average ------------
  splits <- lapply(seq_len(n_splits), function(i) one_split(journals))
  split_half <- sapply(INDICATORS, function(name) {
    mean(sapply(splits, function(s) reliability(s[[name]])))
  })

  # 2. Persistence: score each journal in the early and the late cohort --------
  early <- lapply(journals, function(j) j[j$year <= 2022, ])
  late  <- lapply(journals, function(j) j[j$year >= 2024, ])
  enough <- sapply(early, nrow) >= MIN_PER_COHORT & sapply(late, nrow) >= MIN_PER_COHORT
  early <- early[enough]
  late  <- late[enough]
  persist_matrix <- sapply(INDICATORS, function(name) {
    cbind(early = score_all(early, name), late = score_all(late, name))
  }, simplify = FALSE)
  persistence <- sapply(INDICATORS, function(name) {
    rank_cor(persist_matrix[[name]][, "early"], persist_matrix[[name]][, "late"])
  })

  # 3. Remove each journal's most cited article (other percentiles stay fixed) ---
  #    and count how many places the journal moves in the ranking
  without_top <- lapply(journals, function(j) j[-which.max(j$citations), ])
  shift <- sapply(INDICATORS, function(name) {
    before <- rank(-score_all(journals, name),   ties.method = "first")
    after  <- rank(-score_all(without_top, name), ties.method = "first")
    moved  <- abs(before - after)
    c(median = median(moved), p90 = unname(quantile(moved, 0.9)), max = max(moved))
  })

  # 4. Intervals for RP minus each comparator (resampling journals) -----------
  difference_ci <- t(sapply(COMPARATORS, function(other) {
    split_diff <- persist_diff <- numeric(N_BOOT)
    for (b in seq_len(N_BOOT)) {
      pick <- sample(n, replace = TRUE)                 # resample journals
      split_diff[b] <- mean(sapply(splits, function(s)
        reliability(s$RP, pick) - reliability(s[[other]], pick)))
      pick_p <- sample(sum(enough), replace = TRUE)
      persist_diff[b] <-
        rank_cor(persist_matrix$RP[pick_p, "early"], persist_matrix$RP[pick_p, "late"]) -
        rank_cor(persist_matrix[[other]][pick_p, "early"], persist_matrix[[other]][pick_p, "late"])
    }
    c(split_lo = quantile(split_diff, 0.025), split_hi = quantile(split_diff, 0.975),
      persist_lo = quantile(persist_diff, 0.025), persist_hi = quantile(persist_diff, 0.975))
  }))
  colnames(difference_ci) <- c("split_lo", "split_hi", "persist_lo", "persist_hi")

  list(n_journals = n, n_cohort = sum(enough),
       table = data.frame(indicator = INDICATORS, split_half = split_half,
                          persistence = persistence,
                          shift_median = shift["median", ], shift_p90 = shift["p90", ],
                          shift_max = shift["max", ], row.names = NULL),
       ci = data.frame(comparator = COMPARATORS, difference_ci, row.names = NULL))
}

# ---------------------------------------------------------------------------
# Run all fields (30 splits for library science, 20 for the others)
# ---------------------------------------------------------------------------
results <- list()
for (f in unique(articles$field)) {
  cat("Field", f, "...\n")
  d <- articles[articles$field == f, ]
  results[[f]] <- evaluate_field(d, n_splits = if (f == "LIS") 30 else 20)
}

all_table <- do.call(rbind, lapply(names(results), function(f)
  cbind(field = f, results[[f]]$table)))
all_ci <- do.call(rbind, lapply(names(results), function(f)
  cbind(field = f, results[[f]]$ci)))
dir.create("output", showWarnings = FALSE)
write.csv(all_table, "output/reliability_persistence.csv", row.names = FALSE)
write.csv(all_ci, "output/rp_minus_comparator.csv", row.names = FALSE)

cat("\nLibrary and information science (Table 5)\n")
print(format(results$LIS$table, digits = 3), row.names = FALSE)
cat("\nRP minus comparator, 95 percent intervals (LIS)\n")
print(format(results$LIS$ci, digits = 2), row.names = FALSE)
cat("\nAll fields\n")
print(format(all_table, digits = 3), row.names = FALSE)
