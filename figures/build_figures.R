suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(ggrepel)
  library(patchwork)
  library(readr)
  library(scales)
  library(tidyr)
})

args <- commandArgs(FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg))) else getwd()
repo_root <- normalizePath(file.path(script_dir, ".."))
out_dir <- file.path(repo_root, "figures", "generated")
source_dir <- file.path(repo_root, "figures", "source_data")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

read_result <- function(...) {
  readr::read_csv(file.path(repo_root, ...), show_col_types = FALSE)
}

method_levels <- c("OaMem", "Mem0", "MemGPT", "LangMem", "Zep", "Raw RAG")
api_method_levels <- c("OaMem", "Mem0", "Zep", "MemGPT", "LangMem", "Raw RAG")
pool_levels <- c("OaMem", "Semantic", "Hybrid", "BM25-Q", "BM25-Full")
variant_levels <- c("OaMem-full", "Slot-only", "No-slot-rerank", "No-ADD-boundary", "Semantic-only")

pal_method <- c(
  "OaMem" = "#2C7FB8",
  "Mem0" = "#6BAED6",
  "MemGPT" = "#9ECAE1",
  "LangMem" = "#969696",
  "Zep" = "#BDBDBD",
  "Raw RAG" = "#D95F0E",
  "Semantic" = "#7B8FA1",
  "Hybrid" = "#74A9CF",
  "BM25-Q" = "#A1D99B",
  "BM25-Full" = "#C7E9C0",
  "OaMem-full" = "#2C7FB8",
  "Slot-only" = "#6BAED6",
  "No-slot-rerank" = "#F0B35A",
  "No-ADD-boundary" = "#D95F0E",
  "Semantic-only" = "#969696",
  "Clean keys" = "#2C7FB8",
  "Drop 60% keys" = "#F0B35A",
  "No update keys" = "#D95F0E",
  "OaMem-no-status-filter" = "#D95F0E",
  "Semantic-active-only" = "#74A9CF",
  "Semantic-no-status" = "#969696",
  "BM25-Q-no-status" = "#A1D99B",
  "Hybrid-no-status" = "#C7E9C0"
)

single_col_width_mm <- 89
raster_dpi <- 900
preview_dpi <- 600
figure_family <- "Times New Roman"

theme_oamem <- function(base_size = 7.2, base_family = figure_family) {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.3, colour = "black"),
      axis.ticks = element_line(linewidth = 0.3, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.4, colour = "black"),
      legend.position = "none",
      panel.grid.major.y = element_line(linewidth = 0.2, colour = "#ECECEC"),
      plot.title = element_text(size = base_size + 0.5, face = "bold", hjust = 0),
      plot.subtitle = element_text(size = base_size - 0.3, face = "italic", colour = "#555555", hjust = 0),
      strip.background = element_blank(),
      strip.text = element_text(size = base_size - 0.1, face = "bold")
    )
}

theme_set(theme_oamem())

save_pub_r <- function(plot, name, width_mm = single_col_width_mm, height_mm = 130, dpi = raster_dpi) {
  width_in <- width_mm / 25.4
  height_in <- height_mm / 25.4
  base <- file.path(out_dir, name)

  svglite::svglite(paste0(base, ".svg"), width = width_in, height = height_in)
  print(plot)
  dev.off()

  grDevices::cairo_pdf(paste0(base, ".pdf"), width = width_in, height = height_in, family = figure_family)
  print(plot)
  dev.off()

  ragg::agg_tiff(paste0(base, ".tiff"), width = width_in, height = height_in, units = "in", res = dpi)
  print(plot)
  dev.off()

  ragg::agg_png(paste0(base, ".png"), width = width_in, height = height_in, units = "in", res = preview_dpi)
  print(plot)
  dev.off()
}

label_pct <- function(x) {
  ifelse(abs(x - round(x)) < 0.05, sprintf("%.0f", x), sprintf("%.1f", x))
}

api_run_dirs <- c("api_natural", "api_natural_seed11", "api_natural_seed23")
api_baseline <- bind_rows(lapply(api_run_dirs, function(run_dir) {
  read_result("results", "final_hard_update", run_dir, "summary.csv") %>%
    mutate(run = run_dir)
}))
api_oamem_slot_lock_dirs <- c(
  "api_natural_deepseek_oamem_slot_lock_seed67",
  "api_natural_deepseek_oamem_slot_lock_seed11",
  "api_natural_deepseek_oamem_slot_lock_seed23"
)
api_oamem_slot_lock <- bind_rows(lapply(api_oamem_slot_lock_dirs, function(run_dir) {
  read_result("results", "final_hard_update", run_dir, "summary.csv") %>%
    mutate(run = run_dir)
}))
api <- bind_rows(
  api_baseline %>% filter(method != "OaMem"),
  api_oamem_slot_lock
)
ablation <- read_result("results", "final_hard_update", "mechanisms_natural", "ablation.csv")
robustness <- read_result("results", "final_hard_update", "mechanisms_natural", "robustness.csv")
stale <- read_result("results", "final_hard_update", "mechanisms_natural", "stale.csv")

# Figure 1: update decisions and candidate efficiency.
api_overall <- api %>%
  filter(gold_operation == "overall", method %in% api_method_levels) %>%
  group_by(method) %>%
  summarise(
    exact_pct = 100 * mean(exact_accuracy),
    exact_sd = 100 * sd(exact_accuracy),
    .groups = "drop"
  ) %>%
  mutate(
    method = factor(method, levels = rev(api_method_levels)),
    label_y = exact_pct + exact_sd + 0.8,
    fill = as.character(method)
  )

api_update <- api %>%
  filter(gold_operation == "UPDATE", method %in% api_method_levels) %>%
  mutate(correct_run = exact_accuracy * cases) %>%
  group_by(method) %>%
  summarise(
    correct = mean(correct_run),
    correct_sd = sd(correct_run),
    cases = mean(cases),
    .groups = "drop"
  ) %>%
  mutate(
    method = factor(method, levels = rev(api_method_levels)),
    label_y = correct + correct_sd + 0.7,
    label = paste0(sprintf("%.1f", correct), "/", round(cases))
  )

write_csv(bind_rows(
  api_overall %>% transmute(panel = "a_overall_api", method = as.character(method), exact_pct, exact_sd),
  api_update %>% transmute(panel = "b_update_api", method = as.character(method), correct, correct_sd, cases)
), file.path(source_dir, "fig_update_results.csv"))

p1a <- ggplot(api_overall, aes(x = method, y = exact_pct, fill = fill)) +
  geom_col(width = 0.62) +
  geom_errorbar(aes(ymin = exact_pct - exact_sd, ymax = exact_pct + exact_sd), width = 0.18, linewidth = 0.25) +
  geom_text(aes(y = label_y, label = label_pct(exact_pct)), hjust = 0, size = 2.25, family = figure_family) +
  coord_flip(clip = "off") +
  scale_fill_manual(values = pal_method) +
  scale_y_continuous(limits = c(0, 108), breaks = c(0, 50, 100), expand = expansion(mult = c(0, 0.06))) +
  labs(title = "Operation-target accuracy", subtitle = "API experiment, mean ± s.d. over 3 runs", x = NULL, y = "Exact accuracy (%)")

p1b <- ggplot(api_update, aes(x = method, y = correct, fill = as.character(method))) +
  geom_col(width = 0.62) +
  geom_errorbar(aes(ymin = correct - correct_sd, ymax = correct + correct_sd), width = 0.18, linewidth = 0.25) +
  geom_text(aes(y = label_y, label = label), hjust = 0, size = 2.25, family = figure_family) +
  coord_flip(clip = "off") +
  scale_fill_manual(values = pal_method) +
  scale_y_continuous(limits = c(0, 54), breaks = c(0, 25, 50), expand = expansion(mult = c(0, 0.06))) +
  labs(title = "UPDATE decisions", subtitle = "Mean correct decisions out of 50", x = NULL, y = "Correct decisions")

fig_update_results <- p1a / p1b +
  plot_layout(heights = c(1, 1)) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8, face = "bold", family = figure_family))

save_pub_r(fig_update_results, "fig_update_results", height_mm = 108)

# Figure 2: operation and lifecycle failure modes.
lifecycle_stale <- stale %>%
  filter(k == 3, method %in% c("OaMem-full", "Semantic-active-only", "OaMem-no-status-filter", "Semantic-no-status")) %>%
  transmute(
    method = factor(method, levels = rev(c("OaMem-full", "Semantic-active-only", "OaMem-no-status-filter", "Semantic-no-status"))),
    active_target_recall = 100 * active_target_recall,
    stale_candidate_exposure = 100 * stale_candidate_rate,
    label_x = pmax(100 * stale_candidate_rate, 1.2)
  )

stale_qa <- stale %>%
  filter(k == 1, method %in% c("OaMem-full", "Semantic-active-only", "BM25-Q-no-status", "OaMem-no-status-filter", "Semantic-no-status", "Hybrid-no-status")) %>%
  mutate(method = factor(method, levels = rev(c("OaMem-full", "Semantic-active-only", "BM25-Q-no-status", "OaMem-no-status-filter", "Semantic-no-status", "Hybrid-no-status")))) %>%
  transmute(
    method,
    `Current answer top-1` = 100 * current_answer_top1_accuracy,
    `Stale answer top-1` = 100 * stale_top1_rate
  ) %>%
  pivot_longer(-method, names_to = "metric", values_to = "value")

stale_label_map <- c(
  "OaMem-full" = "OaMem full",
  "Semantic-active-only" = "Semantic active",
  "BM25-Q-no-status" = "BM25-Q no status",
  "OaMem-no-status-filter" = "OaMem no status",
  "Semantic-no-status" = "Semantic no status",
  "Hybrid-no-status" = "Hybrid no status"
)

lifecycle_label_map <- c(
  "OaMem-full" = "OaMem full",
  "Semantic-active-only" = "Semantic active",
  "OaMem-no-status-filter" = "OaMem no status",
  "Semantic-no-status" = "Semantic no status"
)

write_csv(bind_rows(
  lifecycle_stale %>% transmute(panel = "a_lifecycle_stale", method = as.character(method), stale_candidate_exposure, active_target_recall),
  stale_qa %>% transmute(panel = "b_post_update_qa", method = as.character(method), metric, value)
), file.path(source_dir, "fig_failure_modes.csv"))

p2a <- ggplot(lifecycle_stale, aes(x = method, y = stale_candidate_exposure, fill = as.character(method))) +
  geom_col(width = 0.62) +
  geom_text(aes(y = label_x, label = label_pct(stale_candidate_exposure)), hjust = 0, size = 2.25, family = figure_family) +
  coord_flip(clip = "off") +
  scale_fill_manual(values = pal_method) +
  scale_x_discrete(labels = lifecycle_label_map) +
  scale_y_continuous(limits = c(0, 108), breaks = c(0, 50, 100), expand = expansion(mult = c(0, 0.06))) +
  labs(title = "Stale candidate exposure", subtitle = "Lifecycle stress test at k = 3", x = NULL, y = "Stale candidate exposure (%)")

p2c <- ggplot(stale_qa, aes(x = method, y = value, fill = metric)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62) +
  geom_hline(yintercept = 50, linewidth = 0.25, linetype = "dashed", colour = "#9B9B9B") +
  coord_flip() +
  scale_fill_manual(values = c("Current answer top-1" = "#2C7FB8", "Stale answer top-1" = "#D95F0E")) +
  scale_x_discrete(labels = stale_label_map) +
  scale_y_continuous(limits = c(0, 105), breaks = c(0, 50, 100)) +
  labs(title = "Post-update answer source", subtitle = "QA stress test at k = 1", x = NULL, y = "Top-1 rate (%)") +
  guides(fill = guide_legend(keywidth = grid::unit(4, "mm"), keyheight = grid::unit(3, "mm"))) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.box.margin = margin(t = -5),
    legend.margin = margin(t = -2, b = -2)
  )

fig_failure_modes <- p2a / p2c +
  plot_layout(heights = c(0.85, 1.15)) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8, face = "bold", family = figure_family))

save_pub_r(fig_failure_modes, "fig_failure_modes", height_mm = 118)

# Figure 3: mechanism ablation.
update_rank1 <- ablation %>%
  filter(k == 3, operation == "overall", method %in% c("OaMem-full", "Slot-only", "No-slot-rerank", "Semantic-only")) %>%
  mutate(
    method = factor(method, levels = rev(c("OaMem-full", "Slot-only", "No-slot-rerank", "Semantic-only"))),
    recall_pct = 100 * target_recall
  )

ablation_label_map <- c(
  "OaMem-full" = "OaMem full",
  "Slot-only" = "Slot only",
  "No-slot-rerank" = "No slot rerank",
  "Semantic-only" = "Semantic only"
)

key_robustness <- robustness %>%
  filter(operation == "overall", method %in% c("Clean keys", "Drop 60% keys", "No update keys")) %>%
  mutate(
    method = factor(method, levels = c("Clean keys", "Drop 60% keys", "No update keys")),
    recall_pct = 100 * target_recall
  )

key_label_positions <- tibble::tibble(
  method = factor(c("Clean keys", "No update keys", "Drop 60% keys"), levels = c("Clean keys", "Drop 60% keys", "No update keys")),
  label = c("Clean", "No keys", "Drop 60%"),
  k = c(10.25, 10.25, 10.25),
  recall_pct = c(98.8, 95.5, 85.3)
)

write_csv(bind_rows(
  update_rank1 %>% transmute(panel = "a_update_rank1", method = as.character(method), recall_pct),
  key_robustness %>% transmute(panel = "b_key_robustness", method = as.character(method), k, recall_pct, avg_keys_per_memory, empty_key_rate)
), file.path(source_dir, "fig_ablation.csv"))

p3a <- ggplot(update_rank1, aes(x = method, y = recall_pct, fill = as.character(method))) +
  geom_col(width = 0.62) +
  geom_text(aes(label = label_pct(recall_pct)), hjust = -0.12, size = 2.25, family = figure_family) +
  coord_flip(clip = "off") +
  scale_fill_manual(values = pal_method) +
  scale_x_discrete(labels = ablation_label_map) +
  scale_y_continuous(limits = c(0, 108), breaks = c(0, 50, 100), expand = expansion(mult = c(0, 0.06))) +
  labs(title = "Target recall under natural updates", subtitle = "Overall Recall@3", x = NULL, y = "Target recall (%)")

p3b <- ggplot(key_robustness, aes(x = k, y = recall_pct, colour = method)) +
  geom_line(linewidth = 0.45) +
  geom_point(size = 1.9) +
  geom_text(data = key_label_positions, aes(label = label), size = 2.25, family = figure_family, hjust = 0, show.legend = FALSE) +
  scale_colour_manual(values = pal_method) +
  scale_x_continuous(breaks = c(1, 3, 5, 10), limits = c(1, 11.8)) +
  scale_y_continuous(limits = c(60, 101.4), breaks = c(60, 80, 100)) +
  labs(title = "Recall after key removal", subtitle = "No-API target recall across candidate budgets", x = "Candidate budget k", y = "Target recall (%)")

fig_ablation <- p3a / p3b +
  plot_layout(heights = c(0.9, 1.1)) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8, face = "bold", family = figure_family))

save_pub_r(fig_ablation, "fig_ablation", height_mm = 118)

cat("Generated figures in:", out_dir, "\n")
