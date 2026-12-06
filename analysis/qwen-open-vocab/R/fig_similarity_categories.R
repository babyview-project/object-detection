#!/usr/bin/env Rscript
# Part 2, category level: each main-set category's similarity to BabyView in each other dataset, by domain.
#
# x = category, y = cosine similarity between BabyView's category mean and the other dataset's category mean (DINOv3,
# z-scored across the main set; main_set.py -> results/main_set_things27/similarity_categorywise.csv), marker =
# dataset compared with BabyView. One panel per THINGS-27 domain (domain-colored strip), panels in the same order as
# fig_similarity_interaction.R (BabyView-THINGS median, least canonical first; "other" last), packed into three rows
# with the same spacing per category in every row. Within a panel, categories ordered by their mean similarity over
# the four datasets. A thin gray line spans each category's lowest to highest value. One value per category and
# dataset: no error bars (the category means are not resampled).
#
# Run from analysis/qwen-open-vocab (after make_main_figures.py has written figure_data_things27/palette.csv):
#   Rscript R/fig_similarity_categories.R
# Needs: ggplot2, dplyr, readr, patchwork (ragg optional)

suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(readr); library(patchwork) })

HERE <- if (dir.exists("results")) "." else "analysis/qwen-open-vocab"
REPO <- normalizePath(file.path(HERE, "..", ".."))
FIGDATA <- file.path(HERE, "results", "figure_data_things27")
OUTFIG <- file.path(HERE, "figures", "manuscript_things27")

PAL <- read_csv(file.path(FIGDATA, "palette.csv"), show_col_types = FALSE)
pal <- function(k) { x <- PAL |> filter(kind == k); setNames(x$color, x$key) }
DS_COLOR <- setNames(unname(pal("dataset")[c("vedb", "lvis", "things", "imagenet")]), c("VEDB", "LVIS", "THINGS", "ImageNet"))
DS_FILL <- c(DS_COLOR[c("VEDB", "LVIS", "THINGS")], ImageNet = "white")
DS_SHAPE <- c(VEDB = 21, LVIS = 22, THINGS = 24, ImageNet = 23)
DS_SIZE <- c(VEDB = 1.5, LVIS = 1.35, THINGS = 1.45, ImageNet = 1.25)
DOMAIN_COLOR <- pal("domain")
INK <- "#222222"
DSKEY <- c(vedb = "VEDB", lvis = "LVIS", things = "THINGS", imagenet = "ImageNet")
FAMILY <- tryCatch(if ("Lato" %in% systemfonts::system_fonts()$family) "Lato" else "sans", error = function(e) "sans")

main_set <- trimws(readLines(file.path(REPO, "data", "included_categories_qwen_core.txt"))); main_set <- main_set[main_set != ""]
sim <- read_csv(file.path(HERE, "results", "main_set_things27", "similarity_categorywise.csv"), show_col_types = FALSE) |>
  filter(category %in% main_set) |>
  mutate(dataset = factor(DSKEY[other], levels = names(DS_COLOR)))
stopifnot(n_distinct(sim$category) == length(main_set), all(count(sim, category)$n == 4), !anyNA(DOMAIN_COLOR[unique(sim$domain)]))

dom_order <- sim |> filter(dataset == "THINGS", domain != "other") |> group_by(domain) |>
  summarise(m = median(cosine), .groups = "drop") |> arrange(m) |> pull(domain)
dom_order <- c(dom_order, "other")
n_cat <- sim |> distinct(category, domain) |> count(domain) |> (\(x) setNames(x$n, x$domain))()

# three rows, domains kept in order, rows as even as possible
cuts <- { cs <- cumsum(n_cat[dom_order]); tot <- sum(n_cat)
          c(which.min(abs(cs - tot / 3)), which.min(abs(cs - 2 * tot / 3))) }
rows <- list(dom_order[1:cuts[1]], dom_order[(cuts[1] + 1):cuts[2]], dom_order[(cuts[2] + 1):length(dom_order)])
widest <- max(sapply(rows, \(r) sum(n_cat[r])))

cat_order <- sim |> group_by(category) |> summarise(m = mean(cosine), .groups = "drop")
sim <- sim |> left_join(cat_order, by = "category")
rng <- sim |> group_by(domain, category, m) |> summarise(lo = min(cosine), hi = max(cosine), .groups = "drop")

row_plot <- function(r, first) {
  d <- sim |> filter(domain %in% r) |>
    mutate(domain = factor(domain, levels = r, labels = sprintf("%s (%d)", r, n_cat[r])),
           category = reorder(category, -m))
  rr <- rng |> filter(domain %in% r) |>
    mutate(domain = factor(domain, levels = r, labels = sprintf("%s (%d)", r, n_cat[r])),
           category = factor(category, levels = levels(d$category)))
  strip <- tibble(domain = factor(levels(d$domain), levels = levels(d$domain)), key = r, y = 1.07)
  ggplot(d, aes(category, cosine)) +
    geom_linerange(data = rr, aes(category, ymin = lo, ymax = hi), inherit.aes = FALSE, color = "#cfcfcf", linewidth = 0.3) +
    geom_point(aes(shape = dataset, fill = dataset, size = dataset), color = INK, stroke = 0.3) +
    geom_hline(data = strip, aes(yintercept = y, color = key), linewidth = 1.6) +
    facet_grid(~domain, scales = "free_x", space = "free_x") +
    scale_shape_manual(values = DS_SHAPE, name = NULL, labels = paste("BabyView vs", names(DS_COLOR))) +
    scale_fill_manual(values = DS_FILL, name = NULL, labels = paste("BabyView vs", names(DS_COLOR))) +
    scale_size_manual(values = DS_SIZE, name = NULL, labels = paste("BabyView vs", names(DS_COLOR))) +
    scale_color_manual(values = DOMAIN_COLOR, guide = "none") +
    guides(shape = guide_legend(override.aes = list(size = 2.4, stroke = 0.4))) +
    scale_y_continuous(breaks = c(0, .25, .5, .75, 1), labels = c("0", ".25", ".50", ".75", "1"), expand = c(0, 0)) +
    scale_x_discrete(expand = expansion(add = 0.7)) +
    coord_cartesian(ylim = c(-0.06, 1), clip = "off") +
    labs(x = NULL, y = if (first) NULL else NULL) +
    theme_minimal(base_size = 7.5, base_family = FAMILY) +
    theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
          panel.grid.major.y = element_line(color = "#ececec", linewidth = 0.3),
          axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5, size = 7, color = INK),
          axis.text.y = element_text(size = 7, color = INK),
          strip.text = element_text(size = 8, face = "bold", hjust = 0, color = INK, margin = margin(t = 0, b = 9)),
          panel.spacing.x = unit(2.5, "mm"), legend.position = "top", legend.text = element_text(size = 7.5),
          plot.margin = margin(3, 2, 3, 2))
}

pl <- lapply(seq_along(rows), \(i) {
  p <- row_plot(rows[[i]], i == 1)
  pad <- widest - sum(n_cat[rows[[i]]])
  if (pad > 0.5) p + plot_spacer() + plot_layout(widths = c(sum(n_cat[rows[[i]]]) + 1.4 * length(rows[[i]]), pad)) else p
})
g <- wrap_plots(pl, ncol = 1) + plot_layout(guides = "collect") &
  theme(legend.position = "top", legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(1, "mm"),
        legend.key.width = unit(3, "mm"), legend.key.spacing.x = unit(4, "mm"))
g <- wrap_elements(g) + labs(tag = "similarity to BabyView (cosine)") +
  theme(plot.tag = element_text(angle = 90, size = 8, family = FAMILY), plot.tag.position = "left",
        plot.margin = margin(-6, 0, 0, 0))

dir.create(OUTFIG, showWarnings = FALSE, recursive = TRUE)
out <- file.path(OUTFIG, "main_fig3b_similarity_categories_R")
ggsave(paste0(out, ".pdf"), g, width = 7.0, height = 7.4, device = cairo_pdf)
ggsave(paste0(out, ".png"), g, width = 7.0, height = 7.4, dpi = 300,
       device = if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png")
cat("rows:", sapply(rows, \(r) paste(r, collapse = ", ")), sep = "\n  ")
cat("wrote", out, ".{pdf,png}\n")
