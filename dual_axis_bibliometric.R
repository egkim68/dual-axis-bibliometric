# ══════════════════════════════════════════════════════════════════════════════
# DUAL-AXIS BIBLIOMETRIC FRAMEWORK
# Run each section independently in RStudio by selecting and pressing Ctrl+Enter
# ══════════════════════════════════════════════════════════════════════════════
# install.packages(c("tidyverse", "ggrepel", "pheatmap", "boot", "patchwork"))

library(dplyr)
library(readr)
library(tidyr)
library(stringr)
library(ggplot2)
library(ggrepel)
library(pheatmap)
library(boot)
library(patchwork)

article_file <- "N:/paper-HIS/merged_data.csv"
sjr_file     <- "N:/paper-HIS/sjr2024-lis-q1.csv"
output_dir   <- "N:/paper-HIS/output"
n_boot       <- 500

if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: LOAD & AGGREGATE  (run this first — all other sections need df)
# ══════════════════════════════════════════════════════════════════════════════
articles          <- read_csv(article_file, show_col_types = FALSE)
articles$Cited.by <- as.numeric(articles$Cited.by)
articles$Cited.by[is.na(articles$Cited.by)] <- 0
articles$jkey     <- tolower(str_trim(articles$Source.title))

agg <- articles %>%
  group_by(jkey) %>%
  summarize(N = n(), N_plus = sum(Cited.by > 0), C = sum(Cited.by), .groups = "drop")

sjr_raw      <- read_csv(sjr_file, show_col_types = FALSE)
sjr_raw$jkey <- tolower(str_trim(sjr_raw$Title))
sjr_raw$SJR  <- as.numeric(gsub(",", ".", as.character(sjr_raw$SJR)))

df <- sjr_raw %>%
  select(jkey, Journal = Title, SJR, h_index = H.index, Country) %>%
  left_join(agg, by = "jkey") %>%
  select(-jkey) %>%
  arrange(Journal)

# Compute metrics
df$P              <- df$N_plus
df$MCR            <- df$C / df$N
df$CPR            <- df$P / df$N
df$CDS            <- (df$MCR * df$CPR * df$N) / log1p(df$N)
df$HIS            <- log1p((2 * df$P * df$C) / (df$P + df$C))
df$HIS_harmonic   <- log1p((2 * df$P * df$C) / (df$P + df$C))
df$HIS_geometric  <- log1p(sqrt(df$P * df$C))
df$HIS_arithmetic <- log1p((df$P + df$C) / 2)

med_CDS <- median(df$CDS)
med_HIS <- median(df$HIS)

# ── Quadrant labels with Roman numerals ──────────────────────────────────────
# I   (right-top):    CDS high, HIS high → High dist., high balance
# II  (left-top):     CDS low,  HIS high → Balanced but narrow
# III (left-bottom):  CDS low,  HIS low  → Low dist., low balance
# IV  (right-bottom): CDS high, HIS low  → Broad but unbalanced
df$Quadrant <- ifelse(df$CDS >= med_CDS & df$HIS >= med_HIS, "I: High dist., high balance",
               ifelse(df$CDS <  med_CDS & df$HIS >= med_HIS, "II: Balanced but narrow",
               ifelse(df$CDS >= med_CDS & df$HIS <  med_HIS, "IV: Broad but unbalanced",
                                                              "III: Low dist., low balance")))
df$Quadrant <- factor(df$Quadrant, levels = c(
  "I: High dist., high balance",
  "II: Balanced but narrow",
  "III: Low dist., low balance",
  "IV: Broad but unbalanced"
))

quad_colors <- c(
  "I: High dist., high balance"  = "#1b7837",
  "II: Balanced but narrow"      = "#762a83",
  "III: Low dist., low balance"  = "#4393c3",
  "IV: Broad but unbalanced"     = "#d6604d"
)

base_theme <- theme_bw(base_size = 14) +
  theme(
    plot.title       = element_text(face = "bold", size = 15, margin = margin(b = 10)),
    plot.caption     = element_text(size = 10.5, color = "#444444", face = "italic",
                                    hjust = 0, margin = margin(t = 10)),
    axis.title       = element_text(size = 14),
    axis.text        = element_text(size = 13),
    legend.title     = element_text(size = 14),
    legend.text      = element_text(size = 13),
    panel.grid.minor = element_blank()
  )

write_csv(df, file.path(output_dir, "journal_metrics_complete.csv"))
cat("Section 1 done. Journals:", nrow(df), "\n")
print(table(df$Quadrant))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: TABLE 2 — Descriptive Statistics
# ══════════════════════════════════════════════════════════════════════════════
metric_cols <- c("N", "P", "C", "MCR", "CPR", "CDS", "HIS", "SJR")
metric_lbls <- c("N", "N+", "C", "MCR", "CPR", "CDS", "HIS", "SJR")

table2 <- do.call(rbind, lapply(seq_along(metric_cols), function(i) {
  s <- df[[metric_cols[i]]]
  data.frame(Metric = metric_lbls[i],
             Min    = round(min(s,             na.rm = TRUE), 3),
             Q1     = round(quantile(s, 0.25, na.rm = TRUE), 3),
             Median = round(median(s,          na.rm = TRUE), 3),
             Mean   = round(mean(s,            na.rm = TRUE), 3),
             Q3     = round(quantile(s, 0.75, na.rm = TRUE), 3),
             Max    = round(max(s,             na.rm = TRUE), 3),
             SD     = round(sd(s,              na.rm = TRUE), 3),
             stringsAsFactors = FALSE)
}))

print(table2)
write_csv(table2, file.path(output_dir, "table2_descriptive_stats.csv"))
cat("Table 2 saved\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: TABLE 4 — Pearson Correlation Matrix
# ══════════════════════════════════════════════════════════════════════════════
corr_vars <- c("HIS", "CDS", "SJR", "N", "P", "C", "MCR", "CPR")
corr_lbls <- c("HIS", "CDS", "SJR", "N", "N+", "C", "MCR", "CPR")
corr_mat  <- round(cor(df[, corr_vars], use = "complete.obs", method = "pearson"), 2)
rownames(corr_mat) <- corr_lbls
colnames(corr_mat) <- corr_lbls

print(corr_mat)
corr_out        <- as.data.frame(corr_mat)
corr_out$Metric <- corr_lbls
corr_out        <- corr_out[, c("Metric", corr_lbls)]
write_csv(corr_out, file.path(output_dir, "table4_correlation_matrix.csv"))
cat("Table 4 saved\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: TABLE 5 — Statistical Validation (bootstrap, ~30 sec)
# ══════════════════════════════════════════════════════════════════════════════
boot_r_ci <- function(x, y, R = n_boot) {
  d    <- na.omit(data.frame(x = x, y = y))
  stat <- function(data, idx) cor(data[idx, "x"], data[idx, "y"])
  b    <- boot(d, stat, R = R)
  round(boot.ci(b, type = "perc")$percent[4:5], 2)
}

pairs <- list(c("HIS", "SJR"), c("CDS", "SJR"), c("HIS", "CDS"))

cat("Computing bootstrap CIs (may take ~30 sec)...\n")
table5 <- do.call(rbind, lapply(seq_along(pairs), function(k) {
  p     <- pairs[[k]]
  cat("  Pair", k, "of", length(pairs), ":", p[1], "vs", p[2], "\n")
  ct    <- cor.test(df[[p[1]]], df[[p[2]]], method = "pearson")
  ci    <- boot_r_ci(df[[p[1]]], df[[p[2]]])
  stars <- ifelse(ct$p.value < .001, "***", ifelse(ct$p.value < .01, "**",
           ifelse(ct$p.value < .05,  "*", "")))
  data.frame(Pair  = paste(p[1], "-", p[2]),
             r     = round(ct$estimate, 3),
             CI_95 = paste0("[", ci[1], ", ", ci[2], "]"),
             p     = paste0(round(ct$p.value, 4), stars),
             stringsAsFactors = FALSE)
}))

alpha_vals <- seq(0, 1, by = 0.1)
cds_ranks  <- lapply(alpha_vals, function(a)
  rank(-(df$MCR^a * df$CPR^(1 - a) * df$N) / log1p(df$N)))
tau_cds <- mean(sapply(seq_len(length(cds_ranks) - 1), function(i)
  cor(cds_ranks[[i]], cds_ranks[[i + 1]], method = "kendall")))
tau_ha  <- cor(df$HIS_harmonic, df$HIS_arithmetic, method = "kendall")

table5 <- rbind(table5,
  data.frame(Pair  = "CDS(alpha): adjacent alpha average tau", r = NA, CI_95 = "--",
             p     = paste0("Kendall tau = ", round(tau_cds, 3)),
             stringsAsFactors = FALSE),
  data.frame(Pair  = "HIS(p): harmonic vs arithmetic", r = NA, CI_95 = "--",
             p     = paste0("Kendall tau = ", round(tau_ha, 3)),
             stringsAsFactors = FALSE)
)

print(table5)
write_csv(table5, file.path(output_dir, "table5_statistical_validation.csv"))
cat("Table 5 saved\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: FIGURE 1 — Dual-axis scatter
#   - Waterdrop (radial) shading per quadrant
#   - Roman numeral I-IV at quadrant centres, large bold
#   - Legend shows I-IV labels
# ══════════════════════════════════════════════════════════════════════════════
label_journals <- c(
  "Journal of Chemical Information and Modeling",
  "Education and Information Technologies",
  "IEEE Transactions on Information Theory",
  "Scientometrics",
  "Information Processing and Management",
  "International Journal of Information Management",
  "European Journal of Information Systems"
)

df_labels <- df %>%
  filter(Journal %in% label_journals) %>%
  mutate(label = case_when(
    Journal == "Journal of Chemical Information and Modeling"    ~ "JCIM",
    Journal == "Education and Information Technologies"          ~ "EIT",
    Journal == "IEEE Transactions on Information Theory"         ~ "IEEE-IT",
    Journal == "Scientometrics"                                  ~ "Sciento.",
    Journal == "Information Processing and Management"           ~ "IPM",
    Journal == "International Journal of Information Management" ~ "IJIM",
    Journal == "European Journal of Information Systems"         ~ "EJIS",
    TRUE ~ str_extract(Journal, "^\\S+")
  ))

cat("Labeled journals found:", nrow(df_labels), "of", length(label_journals), "\n")
print(df_labels[, c("Journal", "label", "CDS", "HIS", "SJR", "Quadrant")])

# Axis ranges
x_min <- min(log10(df$CDS + 1))
x_max <- max(log10(df$CDS + 1))
y_min <- min(df$HIS)
y_max <- max(df$HIS)
x_med <- log10(med_CDS + 1)
y_med <- med_HIS

# Centre of each quadrant: I (right-top), II (left-top), III (left-bottom), IV (right-bottom)
cx <- c((x_med + x_max) / 2, (x_min + x_med) / 2,
        (x_min + x_med) / 2, (x_med + x_max) / 2)
cy <- c((y_med + y_max) / 2, (y_med + y_max) / 2,
        (y_min + y_med) / 2, (y_min + y_med) / 2)

quad_fill_colors <- c("#1b7837", "#762a83", "#4393c3", "#d6604d")  # I II III IV

# Waterdrop shading: concentric ellipses fading outward
n_rings    <- 8
ellipse_df <- do.call(rbind, lapply(1:4, function(q) {
  hw_x <- abs(cx[q] - x_med) * 0.80
  hw_y <- abs(cy[q] - y_med) * 0.80
  do.call(rbind, lapply(n_rings:1, function(r) {
    scale   <- r / n_rings
    alpha_v <- 0.028 * (n_rings - r + 1)  # innermost most opaque
    theta   <- seq(0, 2 * pi, length.out = 180)
    data.frame(
      x        = cx[q] + hw_x * scale * cos(theta),
      y        = cy[q] + hw_y * scale * sin(theta),
      group    = paste0("q", q, "_r", r),
      fill_col = quad_fill_colors[q],
      alpha_v  = alpha_v,
      stringsAsFactors = FALSE
    )
  }))
}))

# Roman numeral labels at quadrant centres
quad_num_labels <- data.frame(
  x     = cx,
  y     = cy,
  label = c("I", "II", "III", "IV"),
  stringsAsFactors = FALSE
)

# Waterdrop polygon layers
waterdrop_layers <- lapply(unique(ellipse_df$group), function(g) {
  sub <- ellipse_df[ellipse_df$group == g, ]
  annotate("polygon",
           x     = sub$x,
           y     = sub$y,
           fill  = sub$fill_col[1],
           color = NA,
           alpha = sub$alpha_v[1])
})

fig1 <- ggplot(df, aes(x = log10(CDS + 1), y = HIS, color = Quadrant)) +
  geom_vline(xintercept = x_med,
             linetype = "dashed", color = "grey50", linewidth = 0.8) +
  geom_hline(yintercept = y_med,
             linetype = "dashed", color = "grey50", linewidth = 0.8) +
  waterdrop_layers +
  geom_text(data        = quad_num_labels,
            aes(x = x, y = y, label = label),
            color       = "grey50",
            size        = 16,
            fontface    = "bold",
            inherit.aes = FALSE) +
  geom_point(size = 3.0, alpha = 0.88) +
  geom_point(data = df_labels,
             aes(x = log10(CDS + 1), y = HIS),
             size = 4.5, shape = 21,
             color = "grey30", fill = NA, stroke = 0.4) +
  geom_label_repel(
    data          = df_labels,
    aes(x = log10(CDS + 1), y = HIS, label = label),
    color         = "black",
    fill          = "white",
    size          = 4.2,
    fontface      = "italic",
    box.padding   = 0.6,
    point.padding = 0.4,
    segment.color = "grey40",
    segment.size  = 0.4,
    max.overlaps  = 20,
    show.legend   = FALSE
  ) +
  scale_color_manual(values = quad_colors) +
  labs(
    title = "Figure 1. Dual-Axis Evaluation Space for Q1 LIS Journals",
    x     = expression(log[10](CDS + 1)),
    y     = "HIS",
    color = "Quadrant"
  ) +
  base_theme +
  theme(legend.position        = "inside",
        legend.position.inside = c(0.02, 0.98),
        legend.justification   = c(0, 1)) +
  guides(color = guide_legend(override.aes = list(size = 3.5)))

ggsave(file.path(output_dir, "figure1_dual_axis_scatter.png"),
       fig1, width = 11, height = 8, dpi = 300)
cat("Figure 1 saved\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: FIGURE 3 — Correlation Heatmap
# ══════════════════════════════════════════════════════════════════════════════
corr_long <- as.data.frame(corr_mat) %>%
  mutate(Row = factor(rownames(corr_mat), levels = rev(corr_lbls))) %>%
  pivot_longer(-Row, names_to = "Col", values_to = "r") %>%
  mutate(Col = factor(Col, levels = corr_lbls))

fig3 <- ggplot(corr_long, aes(x = Col, y = Row, fill = r)) +
  geom_tile(color = "white", linewidth = 0.6) +
  geom_text(aes(label = sprintf("%.2f", r)), size = 4.2, color = "black") +
  scale_fill_gradient2(
    low      = "#2166ac",
    mid      = "white",
    high     = "#d6604d",
    midpoint = 0,
    limits   = c(-1, 1),
    breaks   = c(-1, -0.5, 0, 0.5, 1),
    name     = "Pearson r"
  ) +
  labs(
    title = paste0("Figure 3. Pearson Correlation Heatmap  (n = ", nrow(df), ")"),
    x     = NULL,
    y     = NULL
  ) +
  base_theme +
  theme(
    axis.text.x       = element_text(size = 13, angle = 45, hjust = 1),
    axis.text.y       = element_text(size = 13),
    axis.ticks        = element_blank(),
    panel.grid        = element_blank(),
    panel.border      = element_blank(),
    legend.key.height = unit(1.2, "cm")
  )

ggsave(file.path(output_dir, "figure3_correlation_heatmap.png"),
       fig3, width = 8, height = 7.5, dpi = 300, bg = "white")
cat("Figure 3 saved\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: FIGURE 4 — CDS(alpha) and HIS(p) parameter sensitivity
# ══════════════════════════════════════════════════════════════════════════════
df$CDS_a0  <- (df$MCR^0   * df$CPR^1)   * df$N / log1p(df$N)
df$CDS_a05 <- (df$MCR^0.5 * df$CPR^0.5) * df$N / log1p(df$N)
df$CDS_a1  <- (df$MCR^1   * df$CPR^0)   * df$N / log1p(df$N)

cds_long <- data.frame(
  Score   = log10(c(df$CDS_a0, df$CDS_a05, df$CDS_a1) + 1),
  Variant = rep(
    c("alpha = 0 (breadth only)", "alpha = 0.5 (geometric mean)",
      "alpha = 1 (citation volume only)"),
    each = nrow(df)
  ),
  stringsAsFactors = FALSE
)
cds_long$Variant <- factor(cds_long$Variant, levels = c(
  "alpha = 0 (breadth only)", "alpha = 0.5 (geometric mean)",
  "alpha = 1 (citation volume only)"
))
medians_cds <- aggregate(Score ~ Variant, data = cds_long, FUN = median)

panel_cds <- ggplot(cds_long, aes(x = Score, fill = Variant, color = Variant)) +
  geom_density(alpha = 0.22, linewidth = 1.1, bw = "sj") +
  geom_vline(data = medians_cds,
             aes(xintercept = Score, color = Variant),
             linetype = "dashed", linewidth = 0.9) +
  scale_fill_manual(
    values = c("#e6550d", "#3182bd", "#31a354"),
    labels = c(
      expression(paste(italic(alpha), " = 0 (breadth, CPR)")),
      expression(paste(italic(alpha), " = 0.5 (balanced, MCR x CPR)")),
      expression(paste(italic(alpha), " = 1 (density, MCR)"))
    )
  ) +
  scale_color_manual(
    values = c("#e6550d", "#3182bd", "#31a354"),
    labels = c(
      expression(paste(italic(alpha), " = 0 (breadth, CPR)")),
      expression(paste(italic(alpha), " = 0.5 (balanced, MCR x CPR)")),
      expression(paste(italic(alpha), " = 1 (density, MCR)"))
    )
  ) +
  labs(
    title = expression(paste("(a)  CDS(", italic(alpha), "): sensitivity to ", italic(alpha))),
    x     = expression(log[10](CDS(italic(alpha)) + 1)),
    y     = "Density",
    fill  = NULL,
    color = NULL
  ) +
  base_theme +
  theme(
    axis.title             = element_text(size = 16),
    axis.text              = element_text(size = 15),
    legend.text            = element_text(size = 15),
    legend.position        = "inside",
    legend.position.inside = c(0.97, 0.97),
    legend.justification   = c(1, 1),
    legend.key.size        = unit(0.9, "lines"),
    plot.title             = element_text(size = 16, face = "bold")
  )

his_long <- data.frame(
  Score   = c(df$HIS_harmonic, df$HIS_geometric, df$HIS_arithmetic),
  Variant = rep(
    c("Harmonic mean (p = -1)", "Geometric mean (p = 0)", "Arithmetic mean (p = 1)"),
    each = nrow(df)
  ),
  stringsAsFactors = FALSE
)
his_long$Variant <- factor(his_long$Variant, levels = c(
  "Harmonic mean (p = -1)", "Geometric mean (p = 0)", "Arithmetic mean (p = 1)"
))
medians_his <- aggregate(Score ~ Variant, data = his_long, FUN = median)

panel_his <- ggplot(his_long, aes(x = Score, fill = Variant, color = Variant)) +
  geom_density(alpha = 0.22, linewidth = 1.1, bw = "sj") +
  geom_vline(data = medians_his,
             aes(xintercept = Score, color = Variant),
             linetype = "dashed", linewidth = 0.9) +
  scale_fill_manual(
    values = c("#e6550d", "#3182bd", "#31a354"),
    labels = c(
      expression(paste("Harmonic mean (", italic(p), " = -1)")),
      expression(paste("Geometric mean (", italic(p), " = 0)")),
      expression(paste("Arithmetic mean (", italic(p), " = 1)"))
    )
  ) +
  scale_color_manual(
    values = c("#e6550d", "#3182bd", "#31a354"),
    labels = c(
      expression(paste("Harmonic mean (", italic(p), " = -1)")),
      expression(paste("Geometric mean (", italic(p), " = 0)")),
      expression(paste("Arithmetic mean (", italic(p), " = 1)"))
    )
  ) +
  labs(
    title = expression(paste("(b)  HIS(", italic(p), "): sensitivity to ", italic(p))),
    x     = "HIS Score",
    y     = "Density",
    fill  = NULL,
    color = NULL
  ) +
  base_theme +
  theme(
    axis.title             = element_text(size = 16),
    axis.text              = element_text(size = 15),
    legend.text            = element_text(size = 15),
    legend.position        = "inside",
    legend.position.inside = c(0.97, 0.97),
    legend.justification   = c(1, 1),
    legend.key.size        = unit(0.9, "lines"),
    plot.title             = element_text(size = 16, face = "bold")
  )

fig4 <- (panel_cds | panel_his) +
  plot_annotation(
    title   = "Figure 4. Parameter Sensitivity of CDS(alpha) and HIS(p) across 72 Q1 LIS Journals",
    caption = paste0(
      "Note. n = ", nrow(df), " Q1 LIS journals. Dashed lines = sample medians. ",
      "Left panel: CDS(alpha) on log10 scale; alpha = 0 drives scores by breadth (CPR) only, ",
      "alpha = 1 by citation volume only, alpha = 0.5 by their geometric mean. ",
      "Right panel: HIS(p); harmonic mean (p = -1) imposes the strongest imbalance penalty, ",
      "arithmetic mean (p = 1) the weakest."
    ),
    theme = theme(
      plot.title   = element_text(face = "bold", size = 15, margin = margin(b = 6)),
      plot.caption = element_text(size = 11, color = "#444444", face = "italic",
                                  hjust = 0, margin = margin(t = 8))
    )
  )

ggsave(file.path(output_dir, "figure4_CDS_HIS_density.png"),
       fig4, width = 14, height = 6, dpi = 300)
cat("Figure 4 saved\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: LORENZ CONSISTENCY CHECK
# ══════════════════════════════════════════════════════════════════════════════
lorenz_dominates <- function(x, y, n_points = 100) {
  lc <- function(v) { v <- sort(v); cumsum(v) / sum(v) }
  grid   <- seq(0, 1, length.out = n_points)
  x_prop <- seq(0, 1, length.out = length(x) + 1)
  y_prop <- seq(0, 1, length.out = length(y) + 1)
  lx <- approx(x = x_prop, y = c(0, lc(x)), xout = grid, rule = 2)$y
  ly <- approx(x = y_prop, y = c(0, lc(y)), xout = grid, rule = 2)$y
  all(lx >= ly - 1e-10)
}

set.seed(42)
n_articles <- 150

sim_journal <- function(n, cpr, mcr) {
  n_cited     <- round(n * cpr)
  shape       <- 1.5
  target_mean <- mcr / cpr
  cited_counts <- pmax(1, round(
    (target_mean * (shape - 1)) * (runif(n_cited)^(-1/shape) - 1) + 1
  ))
  c(cited_counts, rep(0, n - n_cited))
}

journals_sim <- expand.grid(
  cpr = seq(0.20, 0.95, by = 0.15),
  mcr = seq(3, 30, by = 5)
) %>%
  mutate(
    id        = row_number(),
    dist      = mapply(function(cp, mc) sim_journal(n_articles, cp, mc),
                       cpr, mcr, SIMPLIFY = FALSE),
    N         = n_articles,
    N_plus    = round(cpr * N),
    C         = sapply(dist, sum),
    CDS_score = (C / N) * (N_plus / N) * N / log1p(N),
    HIS_score = log1p((2 * N_plus * C) / (N_plus + C))
  )

cat("Checking Lorenz consistency across", nrow(journals_sim), "journals...\n")

pairs_checked    <- 0
cds_violations   <- 0
his_violations   <- 0
cds_viol_details <- list()
his_viol_details <- list()

n_j <- nrow(journals_sim)
for (i in 1:(n_j - 1)) {
  for (j in (i + 1):n_j) {
    xi <- journals_sim$dist[[i]]
    xj <- journals_sim$dist[[j]]
    pairs_checked <- pairs_checked + 1
    i_dom_j <- lorenz_dominates(xi, xj)
    j_dom_i <- lorenz_dominates(xj, xi)

    if (i_dom_j && !j_dom_i && journals_sim$CDS_score[i] < journals_sim$CDS_score[j]) {
      cds_violations <- cds_violations + 1
      cds_viol_details[[length(cds_viol_details) + 1]] <- data.frame(
        metric = "CDS", journal_i = i, journal_j = j,
        cpr_i = journals_sim$cpr[i], cpr_j = journals_sim$cpr[j],
        mcr_i = journals_sim$mcr[i], mcr_j = journals_sim$mcr[j],
        score_i = journals_sim$CDS_score[i], score_j = journals_sim$CDS_score[j],
        direction = "i dominates j but score_i < score_j"
      )
    }
    if (j_dom_i && !i_dom_j && journals_sim$CDS_score[j] < journals_sim$CDS_score[i]) {
      cds_violations <- cds_violations + 1
      cds_viol_details[[length(cds_viol_details) + 1]] <- data.frame(
        metric = "CDS", journal_i = j, journal_j = i,
        cpr_i = journals_sim$cpr[j], cpr_j = journals_sim$cpr[i],
        mcr_i = journals_sim$mcr[j], mcr_j = journals_sim$mcr[i],
        score_i = journals_sim$CDS_score[j], score_j = journals_sim$CDS_score[i],
        direction = "i dominates j but score_i < score_j"
      )
    }
    if (i_dom_j && !j_dom_i && journals_sim$HIS_score[i] < journals_sim$HIS_score[j]) {
      his_violations <- his_violations + 1
      his_viol_details[[length(his_viol_details) + 1]] <- data.frame(
        metric = "HIS", journal_i = i, journal_j = j,
        cpr_i = journals_sim$cpr[i], cpr_j = journals_sim$cpr[j],
        mcr_i = journals_sim$mcr[i], mcr_j = journals_sim$mcr[j],
        score_i = journals_sim$HIS_score[i], score_j = journals_sim$HIS_score[j],
        direction = "i dominates j but score_i < score_j"
      )
    }
    if (j_dom_i && !i_dom_j && journals_sim$HIS_score[j] < journals_sim$HIS_score[i]) {
      his_violations <- his_violations + 1
      his_viol_details[[length(his_viol_details) + 1]] <- data.frame(
        metric = "HIS", journal_i = j, journal_j = i,
        cpr_i = journals_sim$cpr[j], cpr_j = journals_sim$cpr[i],
        mcr_i = journals_sim$mcr[j], mcr_j = journals_sim$mcr[i],
        score_i = journals_sim$HIS_score[j], score_j = journals_sim$HIS_score[i],
        direction = "i dominates j but score_i < score_j"
      )
    }
  }
}

cat("\nPairs checked:  ", pairs_checked)
cat("\nCDS violations: ", cds_violations,
    sprintf("(%.1f%%)", 100 * cds_violations / pairs_checked))
cat("\nHIS violations: ", his_violations,
    sprintf("(%.1f%%)", 100 * his_violations / pairs_checked))

if (cds_violations == 0 && his_violations == 0) {
  cat("\n\nBoth metrics are Lorenz-consistent in this simulation.\n")
}

write_csv(journals_sim %>% select(-dist),
          file.path(output_dir, "lorenz_simulation_journals.csv"))

lorenz_summary <- data.frame(
  metric         = c("CDS", "HIS"),
  pairs_checked  = pairs_checked,
  violations     = c(cds_violations, his_violations),
  violation_pct  = round(100 * c(cds_violations, his_violations) / pairs_checked, 1),
  interpretation = c(
    "Violations arise when MCR differences dominate at equal CPR — a design property",
    "Lower rate consistent with harmonic mean sensitivity to distributional balance"
  )
)
write_csv(lorenz_summary, file.path(output_dir, "lorenz_consistency_summary.csv"))

if (length(cds_viol_details) > 0 || length(his_viol_details) > 0) {
  all_violations <- bind_rows(bind_rows(cds_viol_details), bind_rows(his_viol_details))
  write_csv(all_violations, file.path(output_dir, "lorenz_violations_detail.csv"))
}
cat("Section 8 (Lorenz) complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: SENSITIVITY ANALYSIS — Exclude cross-listed journals
# ══════════════════════════════════════════════════════════════════════════════
cross_listed <- c(
  "Journal of Chemical Information and Modeling",
  "IEEE Transactions on Information Theory"
)

df_core <- df %>% filter(!Journal %in% cross_listed)
cat("Full sample n =", nrow(df), "| Core LIS sample n =", nrow(df_core), "\n")

med_CDS_core <- median(df_core$CDS)
med_HIS_core <- median(df_core$HIS)

df_core <- df_core %>%
  mutate(Quadrant_core = ifelse(
    CDS >= med_CDS_core & HIS >= med_HIS_core, "I: High dist., high balance",
    ifelse(CDS <  med_CDS_core & HIS >= med_HIS_core, "II: Balanced but narrow",
    ifelse(CDS >= med_CDS_core & HIS <  med_HIS_core, "IV: Broad but unbalanced",
                                                       "III: Low dist., low balance"))))

df_compare <- df %>%
  filter(!Journal %in% cross_listed) %>%
  select(Journal, Quadrant) %>%
  left_join(df_core %>% select(Journal, Quadrant_core), by = "Journal") %>%
  mutate(quadrant_changed = Quadrant != Quadrant_core)

n_changed  <- sum(df_compare$quadrant_changed, na.rm = TRUE)
pct_stable <- 100 * (1 - n_changed / nrow(df_compare))

cat(sprintf("\nQuadrant stability after excluding cross-listed journals:\n"))
cat(sprintf("  Journals changing quadrant: %d of %d (%.1f%% stable)\n",
            n_changed, nrow(df_compare), pct_stable))

cor_HIS_SJR_core <- cor.test(df_core$HIS, df_core$SJR)
cor_CDS_SJR_core <- cor.test(df_core$CDS, df_core$SJR)
cor_HIS_CDS_core <- cor.test(df_core$HIS, df_core$CDS)
cor_CDS_C_core   <- cor.test(df_core$CDS, df_core$C)

cat("\nCorrelations — full vs core LIS sample:\n")
cat(sprintf("  HIS-SJR: r = %.3f  ->  %.3f  (change: %+.3f)\n",
            cor(df$HIS, df$SJR), cor_HIS_SJR_core$estimate,
            cor_HIS_SJR_core$estimate - cor(df$HIS, df$SJR)))
cat(sprintf("  CDS-SJR: r = %.3f  ->  %.3f  (change: %+.3f)\n",
            cor(df$CDS, df$SJR), cor_CDS_SJR_core$estimate,
            cor_CDS_SJR_core$estimate - cor(df$CDS, df$SJR)))
cat(sprintf("  HIS-CDS: r = %.3f  ->  %.3f  (change: %+.3f)\n",
            cor(df$HIS, df$CDS), cor_HIS_CDS_core$estimate,
            cor_HIS_CDS_core$estimate - cor(df$HIS, df$CDS)))
cat(sprintf("  CDS-C:   r = %.3f  ->  %.3f  (change: %+.3f)\n",
            cor(df$CDS, df$C), cor_CDS_C_core$estimate,
            cor_CDS_C_core$estimate - cor(df$CDS, df$C)))

if (n_changed > 0) {
  cat("\nJournals that changed quadrant:\n")
  changed <- df_compare %>% filter(quadrant_changed)
  for (i in seq_len(nrow(changed))) {
    cat(sprintf("  %s: %s -> %s\n",
                changed$Journal[i], changed$Quadrant[i], changed$Quadrant_core[i]))
  }
} else {
  cat("\nNo journals changed quadrant.\n")
}

write_csv(df_compare, file.path(output_dir, "sensitivity_quadrant_comparison.csv"))

sensitivity_corr <- data.frame(
  pair   = c("HIS-SJR", "CDS-SJR", "HIS-CDS", "CDS-C"),
  r_full = round(c(cor(df$HIS, df$SJR), cor(df$CDS, df$SJR),
                   cor(df$HIS, df$CDS), cor(df$CDS, df$C)), 3),
  r_core = round(c(cor_HIS_SJR_core$estimate, cor_CDS_SJR_core$estimate,
                   cor_HIS_CDS_core$estimate, cor_CDS_C_core$estimate), 3),
  change = round(c(cor_HIS_SJR_core$estimate - cor(df$HIS, df$SJR),
                   cor_CDS_SJR_core$estimate - cor(df$CDS, df$SJR),
                   cor_HIS_CDS_core$estimate - cor(df$HIS, df$CDS),
                   cor_CDS_C_core$estimate   - cor(df$CDS, df$C)), 3)
)
write_csv(sensitivity_corr, file.path(output_dir, "sensitivity_correlations.csv"))

sensitivity_summary <- data.frame(
  analysis               = "Exclude structural outliers: JCIM and IEEE-IT",
  full_n                 = nrow(df),
  core_n                 = nrow(df_core),
  journals_changed       = n_changed,
  pct_stable             = round(pct_stable, 1),
  max_correlation_change = round(max(abs(sensitivity_corr$change)), 3)
)
write_csv(sensitivity_summary, file.path(output_dir, "sensitivity_summary.csv"))
cat("Sensitivity summary saved.\n")
cat("Section 9 (Sensitivity) complete.\n")
