#!/usr/bin/env Rscript
# Part 2: how children's exemplars differ from each dataset's, by domain (similarity x dataset x domain).
#
# Measure (unchanged from the text): for each of the 150 main-set categories, cosine similarity between BabyView's
# category mean and the other dataset's category mean (DINOv3, z-scored across the main set; main_set.py ->
# results/main_set_things27/similarity_categorywise.csv). Higher = children's exemplars more like that dataset's.
#
# Figure: one panel per THINGS-27 domain (plus all 150 categories), x = dataset compared with BabyView (egocentric ->
# scene crops -> canonical images), y = similarity. Faint lines: individual categories (paired across datasets).
# Bold: median +- 1 SE, read from the Python figure table (results/figure_data_things27/fig3b_similarity_domains.csv,
# 10,000-draw bootstrap over categories) so every number matches the text and fig3b_similarity_domains.
# Panels whose shape differs = the dataset effect depends on the domain (the interaction).
#
# Model: linear mixed model cosine ~ dataset * domain + (1 | category) (each category measured against all four
# datasets); likelihood-ratio test of the dataset x domain interaction (ML fits), plus the dataset effect within each
# domain (emmeans, Holm within domain) -> results/figure_data_things27/fig3b_similarity_interaction_*.csv
#
# Run from analysis/qwen-open-vocab:   Rscript R/fig_similarity_interaction.R
# Needs: ggplot2, dplyr, tidyr, readr, lme4, emmeans (ragg optional, for PNG)

suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(lme4); library(emmeans)
})

HERE <- if (dir.exists("results")) "." else "analysis/qwen-open-vocab"
REPO <- normalizePath(file.path(HERE, "..", ".."))
FIGDATA <- file.path(HERE, "results", "figure_data_things27")
OUTFIG <- file.path(HERE, "figures", "manuscript_things27")

# ---- style: palette read from fig_style.py (written by make_main_figures.py -> figure_data_things27/palette.csv) --
PAL <- read_csv(file.path(FIGDATA, "palette.csv"), show_col_types = FALSE)
pal <- function(k) { x <- PAL |> filter(kind == k); setNames(x$color, x$key) }
DS_COLOR <- pal("dataset")[c(VEDB = "vedb", LVIS = "lvis", THINGS = "things", ImageNet = "imagenet")]
names(DS_COLOR) <- c("VEDB", "LVIS", "THINGS", "ImageNet")
DS_SHAPE <- c(VEDB = 21, LVIS = 22, THINGS = 24, ImageNet = 23)          # fillable: circle, square, triangle, diamond (ImageNet open)
DOMAIN_COLOR <- c(pal("domain"), all = "#9E9E9E")                      # "all": neutral gray (not a domain)
INK <- "#222222"
DSKEY <- c(vedb = "VEDB", lvis = "LVIS", things = "THINGS", imagenet = "ImageNet")
FAMILY <- tryCatch(if ("Lato" %in% systemfonts::system_fonts()$family) "Lato" else "sans", error = function(e) "sans")

# ---- data ---------------------------------------------------------------------------------------------------------
main_set <- readLines(file.path(REPO, "data", "included_categories_qwen_core.txt")) |> trimws()
main_set <- main_set[main_set != ""]
sim <- read_csv(file.path(HERE, "results", "main_set_things27", "similarity_categorywise.csv"), show_col_types = FALSE) |>
  filter(category %in% main_set) |>
  mutate(dataset = factor(DSKEY[other], levels = names(DS_COLOR)))
stopifnot(n_distinct(sim$category) == length(main_set), all(count(sim, category)$n == 4))

# domains ordered by their BabyView-THINGS median (least canonical first), "other" last; "all" panel first
dom_order <- sim |> filter(dataset == "THINGS", domain != "other") |> group_by(domain) |>
  summarise(m = median(cosine), .groups = "drop") |> arrange(m) |> pull(domain)
dom_order <- c(dom_order, "other")
n_cat <- sim |> distinct(category, domain) |> count(domain)
lab <- c(all = sprintf("all (%d)", length(main_set)),
         setNames(sprintf("%s (%d)", n_cat$domain, n_cat$n), n_cat$domain))
panels <- c("all", dom_order)

plot_cats <- bind_rows(sim |> mutate(panel = "all"), sim |> mutate(panel = domain)) |>
  mutate(panel = factor(panel, levels = panels, labels = lab[panels]))

strip <- tibble(group = panels, panel = factor(panels, levels = panels, labels = lab[panels]),
                col = unname(DOMAIN_COLOR[panels]))
stopifnot(!anyNA(strip$col))
summ <- read_csv(file.path(FIGDATA, "fig3b_similarity_domains.csv"), show_col_types = FALSE) |>
  mutate(dataset = factor(DSKEY[other], levels = names(DS_COLOR)),
         panel = factor(group, levels = panels, labels = lab[panels]))
stopifnot(nrow(summ) == 4 * length(panels))

# ---- model: does the dataset effect depend on the domain? --------------------------------------------------------
d <- sim |> mutate(domain = factor(domain, levels = dom_order))
full <- lmer(cosine ~ dataset * domain + (1 | category), data = d, REML = FALSE)
add  <- lmer(cosine ~ dataset + domain + (1 | category), data = d, REML = FALSE)
lrt <- anova(add, full)
lrt_tab <- tibble(test = "dataset x domain interaction (LRT, ML fits)", chisq = lrt$Chisq[2], df = lrt$Df[2],
                  p = lrt$`Pr(>Chisq)`[2], n_categories = n_distinct(d$category), n_obs = nrow(d))
print(lrt_tab)
full_reml <- update(full, REML = TRUE)
within <- emmeans(full_reml, pairwise ~ dataset | domain, adjust = "holm")$contrasts |> as.data.frame()
write_csv(lrt_tab, file.path(FIGDATA, "fig3b_similarity_interaction_lrt.csv"))
write_csv(within, file.path(FIGDATA, "fig3b_similarity_interaction_contrasts.csv"))

# ---- figure -------------------------------------------------------------------------------------------------------
# x: three kinds of data -- egocentric (adult) VEDB, scene photos LVIS, object-centered THINGS + ImageNet (shaded),
# with a gap before the object-centered pair (no continuum implied between the four)
XPOS <- c(VEDB = 1, LVIS = 2, THINGS = 3.5, ImageNet = 4.5)
plot_cats <- plot_cats |> mutate(x = XPOS[as.character(dataset)])
summ <- summ |> mutate(x = XPOS[as.character(dataset)])
band <- tibble(panel = factor(levels(plot_cats$panel)[1], levels = levels(plot_cats$panel)))
g <- ggplot(plot_cats, aes(x, cosine)) +
  annotate("rect", xmin = 2.95, xmax = 5.05, ymin = -0.06, ymax = 1.0, fill = "#f0f0f0") +
  geom_text(data = band, aes(x = 4, y = 0.985, label = "object-\ncentered"), inherit.aes = FALSE, size = 7 / .pt,
            family = FAMILY, color = "#6b6b6b", lineheight = 0.9, vjust = 1) +
  geom_line(aes(group = category, color = domain), alpha = 0.22, linewidth = 0.25) +
  geom_line(data = summ, aes(x, median, group = panel), inherit.aes = FALSE, color = INK, linewidth = 0.6) +
  geom_linerange(data = summ, aes(x, ymin = median - se, ymax = median + se), inherit.aes = FALSE,
                 color = INK, linewidth = 0.6) +
  geom_point(data = summ, aes(x, median, shape = dataset, fill = dataset), inherit.aes = FALSE,
             color = INK, size = 2.1, stroke = 0.4) +
  geom_segment(data = strip |> mutate(x = 0.5, xend = 5.05, y = 1.07),
               aes(x = x, xend = xend, y = y, yend = y, color = group), inherit.aes = FALSE,
               linewidth = 1.6, lineend = "butt") +
  facet_wrap(~panel, ncol = 4) +
  coord_cartesian(ylim = c(-0.06, 1), clip = "off") +
  scale_color_manual(values = DOMAIN_COLOR, guide = "none") +
  scale_shape_manual(values = DS_SHAPE, name = NULL, labels = paste("BabyView vs", names(DS_COLOR))) +
  scale_fill_manual(values = c(DS_COLOR[c("VEDB", "LVIS", "THINGS")], ImageNet = "white"), name = NULL,
                    labels = paste("BabyView vs", names(DS_COLOR))) +
  scale_y_continuous(breaks = c(0, .25, .5, .75, 1), labels = c("0", ".25", ".50", ".75", "1")) +
  scale_x_continuous(breaks = XPOS, labels = names(XPOS), expand = expansion(add = 0.45)) +
  labs(x = NULL, y = "similarity to BabyView (cosine)",
       subtitle = "VEDB: egocentric (adults)    LVIS: scene photos    shaded: object-centered images (THINGS, ImageNet)") +
  theme_minimal(base_size = 7.5, base_family = FAMILY) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        panel.grid.major.y = element_line(color = "#ececec", linewidth = 0.3),
        axis.text.x = element_text(size = 7, color = INK, angle = 30, hjust = 1, vjust = 1),
        axis.text.y = element_text(size = 7, color = INK), axis.title.y = element_text(size = 8),
        strip.text = element_text(size = 8, face = "bold", hjust = 0, color = INK, margin = margin(b = 6)),
        legend.position = "top", legend.text = element_text(size = 7.5), legend.margin = margin(0, 0, 2, 0),
        plot.subtitle = element_text(size = 7.5, color = "#555555", hjust = 0.5, margin = margin(b = 2)),
        panel.spacing.x = unit(4, "mm"), panel.spacing.y = unit(3, "mm"), plot.margin = margin(2, 4, 2, 2))

dir.create(OUTFIG, showWarnings = FALSE, recursive = TRUE)
out <- file.path(OUTFIG, "main_fig3b_similarity_interaction_R")
ggsave(paste0(out, ".pdf"), g, width = 7.0, height = 5.6, device = cairo_pdf)
if (requireNamespace("ragg", quietly = TRUE)) {
  ggsave(paste0(out, ".png"), g, width = 7.0, height = 5.6, dpi = 300, device = ragg::agg_png)
} else {
  ggsave(paste0(out, ".png"), g, width = 7.0, height = 5.6, dpi = 300)
}
cat("wrote", out, ".{pdf,png}\n")
