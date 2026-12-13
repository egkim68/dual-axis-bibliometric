# rp_calculator.R
# Calculates N and the Recognition Percentile (RP) of journals from article-level
# citation counts.
#
# You need one row per article with three columns:
#   journal    name or code of the journal
#   year       publication year
#   citations  number of citations of the article
# The table must contain ALL articles of the field and period, because the articles of
# all journals together form the reference pool against which each article is ranked.
# If the table has a column called field, percentiles are computed within field and year.
#
# Use: source("R/rp_calculator.R"); result <- recognition_percentile(my_articles)
# Command line: Rscript R/rp_calculator.R articles.csv results.csv

recognition_percentile <- function(articles) {
  # Group of the reference pool: the publication year (and the field, if given)
  groups <- if ("field" %in% names(articles)) list(articles$field, articles$year) else list(articles$year)

  # Percentile of each article: full credit for every article it out-cites and half
  # credit for every tie (itself included), divided by the size of the group.
  # With average ranks this is (rank - 0.5) / n.
  percentile <- ave(articles$citations, groups, FUN = function(x) (rank(x) - 0.5) / length(x))

  # Journal level: number of articles, mean percentile (RP) and standard error of RP
  n  <- tapply(percentile, articles$journal, length)
  rp <- tapply(percentile, articles$journal, mean)
  se <- tapply(percentile, articles$journal, function(u) sd(u) / sqrt(length(u)))

  data.frame(journal = names(n), N = as.vector(n), RP = as.vector(rp),
             SE = as.vector(se), RP_low = as.vector(rp - 1.96 * se),
             RP_high = as.vector(rp + 1.96 * se), row.names = NULL)
}

# Command line use
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 2) stop("Usage: Rscript R/rp_calculator.R articles.csv results.csv")
  result <- recognition_percentile(read.csv(args[1]))
  write.csv(result, args[2], row.names = FALSE)
  print(result)
}
