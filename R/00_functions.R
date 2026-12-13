# 00_functions.R
# Shared helper functions. Every other script starts with source("R/00_functions.R").
# Run all scripts from the repository root (the folder that contains data/ and R/).

# ---------------------------------------------------------------------------
# h-index: the largest h such that h articles have at least h citations each
# ---------------------------------------------------------------------------
h_index <- function(citations) {
  sorted <- sort(citations, decreasing = TRUE)
  sum(sorted >= seq_along(sorted))
}

# ---------------------------------------------------------------------------
# Read the article file and attach everything the indicators need.
#
# Each row of data/articles.csv.gz is one article:
#   journal, field, year, citations
#
# Percentile of an article (u): its position among all articles of the same
# field and publication year. An article gets full credit for every article it
# out-cites and half credit for every tie (itself included), divided by the
# number of articles in that field and year. With average ranks this is simply
# (rank - 0.5) / n.
# ---------------------------------------------------------------------------
load_articles <- function(min_articles = 30) {
  d <- read.csv(gzfile("data/articles.csv.gz"), stringsAsFactors = FALSE)

  # Keep journals with at least min_articles articles in the window.
  # (The file already holds only such journals; the line documents the rule.)
  n_per_journal <- table(d$journal)
  d <- d[d$journal %in% names(n_per_journal)[n_per_journal >= min_articles], ]

  # Percentile within field and year (the reference pool is the field)
  d$u <- ave(d$citations, d$field, d$year,
             FUN = function(x) (rank(x) - 0.5) / length(x))

  # Columns used by the comparison indicators
  year_mean <- ave(d$citations, d$field, d$year)   # mean citations of the pool in that year
  d$relative <- d$citations / year_mean            # for the year-normalized mean
  d$log_c    <- log1p(d$citations)                 # for the geometric-mean score

  # Class points of the weighted score W (weights of Dong et al., 2026)
  d$points <- ifelse(d$u >= 0.99, 100,
              ifelse(d$u >= 0.90, 10,
              ifelse(d$u >= 0.50, 2, 0)))
  d
}

# ---------------------------------------------------------------------------
# Journal-level score from the articles of one journal (a data frame piece).
# 'name' picks the indicator; all of them are simple averages except T0.
# ---------------------------------------------------------------------------
score <- function(d, name) {
  switch(name,
    RP   = mean(d$u),                    # Recognition Percentile
    Mean = mean(d$citations),            # mean citations per article
    YNM  = mean(d$relative),             # year-normalized mean
    T0   = exp(mean(d$log_c)) - 1,       # geometric-mean score
    W    = mean(d$points),               # class-weighted score
    stop("unknown indicator: ", name))
}

# Score of every journal in a list of data frames (one data frame per journal)
score_all <- function(journal_list, name) {
  vapply(journal_list, score, numeric(1), name = name)
}

# Spearman-Brown step-up: reliability of the full score from the correlation
# between two half-score vectors
spearman_brown <- function(r) 2 * r / (1 + r)

# Spearman rank correlation, written out so scripts read clearly
rank_cor <- function(x, y) cor(x, y, method = "spearman")

# Percent formatting for printed output
pct <- function(x, digits = 0) paste0(formatC(100 * x, format = "f", digits = digits), " percent")
