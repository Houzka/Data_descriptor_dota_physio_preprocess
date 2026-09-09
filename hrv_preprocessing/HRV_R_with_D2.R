#!/usr/bin/env Rscript
# Compute HRV metrics from the wide RR segment table exported by HRV_RR_EXPORT.py.

suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(purrr)
  library(jsonlite)
  library(RHRV)
  library(tibble)
})

args <- commandArgs(trailingOnly = TRUE)
input_path <- if (length(args) >= 1) args[[1]] else "rr_raw_segments_wide.csv"
output_csv <- if (length(args) >= 2) args[[2]] else "hrv_results_by_segment.csv"

if (!file.exists(input_path)) {
  stop(paste("Input file does not exist:", input_path))
}

input_ext <- tolower(tools::file_ext(input_path))
if (input_ext %in% c("xlsx", "xls")) {
  df <- readxl::read_excel(input_path)
} else {
  df <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
}

df <- df %>%
  mutate(
    participant_id = as.character(participant_id),
    recording = as.character(recording)
  )

df_long <- df %>%
  pivot_longer(
    cols = matches("^(relax1|game[1-5]|relax2)_(start_s|stop_s|rr_n|rr)$"),
    names_to = c("segment", ".value"),
    names_pattern = "^(relax1|game[1-5]|relax2)_(start_s|stop_s|rr_n|rr)$"
  ) %>%
  rename(rr_raw = rr) %>%
  filter(!is.na(rr_raw)) %>%
  mutate(
    participant_id = as.character(participant_id),
    recording = as.character(recording),
    segment = as.character(segment)
  )

parse_rr <- function(x) {
  if (is.na(x)) return(numeric(0))
  x <- str_trim(as.character(x))
  out <- tryCatch(jsonlite::fromJSON(x), error = function(e) NULL)
  if (!is.null(out)) return(as.numeric(out))
  x2 <- str_remove_all(x, "\\[|\\]")
  x2 <- str_replace_all(x2, "\\s+", "")
  if (nchar(x2) == 0) return(numeric(0))
  as.numeric(str_split(x2, ",", simplify = TRUE))
}

clean_rr <- function(rr_s, mad_cut = 3.5) {
  rr_s <- rr_s[is.finite(rr_s)]
  rr_s <- rr_s[rr_s >= 0.3 & rr_s <= 2.0]
  if (length(rr_s) < 5) return(rr_s)
  med <- median(rr_s)
  madv <- mad(rr_s, constant = 1)
  if (madv == 0) return(rr_s)
  z <- abs(rr_s - med) / madv
  rr_s[z <= mad_cut]
}

extract_tail_rr <- function(rr_s, window_s, segment = NULL, game_only = TRUE) {
  rr_s <- rr_s[is.finite(rr_s)]
  if (length(rr_s) == 0) return(numeric(0))
  seg_chr <- if (is.null(segment)) "" else tolower(as.character(segment))
  if (isTRUE(game_only) && !str_detect(seg_chr, "^game")) return(numeric(0))
  beat_times <- cumsum(rr_s)
  total_s <- max(beat_times, na.rm = TRUE)
  if (!is.finite(total_s) || total_s <= 0) return(numeric(0))
  if (total_s <= window_s) return(rr_s)
  keep <- beat_times >= (total_s - window_s)
  rr_tail <- rr_s[keep]
  if (length(rr_tail) == 0) rr_s else rr_tail
}

add_suffix <- function(tbl, suffix) {
  out <- as_tibble(tbl)
  names(out) <- paste0(names(out), suffix)
  out
}

calc_time_metrics <- function(rr_s) {
  rr_s <- rr_s[is.finite(rr_s)]
  if (length(rr_s) < 5) {
    return(tibble(n = length(rr_s), mean_hr_bpm = NA_real_, rmssd_ms = NA_real_, sdnn_ms = NA_real_))
  }
  rr_ms <- rr_s * 1000
  d <- diff(rr_ms)
  tibble(
    n = length(rr_s),
    mean_hr_bpm = 60 / mean(rr_s),
    rmssd_ms = sqrt(mean(d^2, na.rm = TRUE)),
    sdnn_ms = sd(rr_ms, na.rm = TRUE)
  )
}

calc_poincare <- function(rr_s) {
  rr_s <- rr_s[is.finite(rr_s)]
  if (length(rr_s) < 5) return(tibble(sd1 = NA_real_, sd2 = NA_real_))
  rr_ms <- rr_s * 1000
  x <- rr_ms[-length(rr_ms)]
  y <- rr_ms[-1]
  tibble(
    sd1 = sqrt(0.5) * sd(y - x, na.rm = TRUE),
    sd2 = sqrt(0.5) * sd(y + x, na.rm = TRUE)
  )
}

create_delay_embedding <- function(x, embedding_dim = 10, lag = 1) {
  x <- x[is.finite(x)]
  n <- length(x)
  needed <- (embedding_dim - 1) * lag + 1
  if (n < needed) return(matrix(numeric(0), nrow = 0, ncol = embedding_dim))
  idx <- seq_len(n - (embedding_dim - 1) * lag)
  emb <- sapply(0:(embedding_dim - 1), function(k) x[idx + k * lag])
  as.matrix(emb)
}

calc_d2_metrics <- function(
    rr_s,
    embedding_dim = 10,
    lag = 1,
    min_embedded_points = 50,
    max_embedded_points = 1500,
    radius_min_sd = 0.05,
    radius_max_sd = 0.50,
    radius_n = 20,
    reference_radius_sd = 0.15
) {
  rr_s <- rr_s[is.finite(rr_s)]
  empty <- tibble(
    d2 = NA_real_,
    d2_r2 = NA_real_,
    d2_n_embedded = NA_integer_,
    d2_n_distances = NA_real_,
    d2_correlation_integral_15sd = NA_real_
  )
  if (length(rr_s) < 20) return(empty)

  rr_ms <- rr_s * 1000
  rr_sd <- sd(rr_ms, na.rm = TRUE)
  if (!is.finite(rr_sd) || rr_sd <= 0) return(empty)

  emb <- create_delay_embedding(rr_ms, embedding_dim = embedding_dim, lag = lag)
  n_emb <- nrow(emb)
  if (n_emb < min_embedded_points) {
    empty$d2_n_embedded <- n_emb
    return(empty)
  }

  if (n_emb > max_embedded_points) {
    keep <- unique(round(seq(1, n_emb, length.out = max_embedded_points)))
    emb <- emb[keep, , drop = FALSE]
    n_emb <- nrow(emb)
  }

  distances <- as.numeric(stats::dist(emb, method = "euclidean"))
  distances <- distances[is.finite(distances) & distances > 0]
  if (length(distances) < 100) {
    empty$d2_n_embedded <- n_emb
    empty$d2_n_distances <- length(distances)
    return(empty)
  }

  radii <- exp(seq(log(radius_min_sd * rr_sd), log(radius_max_sd * rr_sd), length.out = radius_n))
  c_r <- map_dbl(radii, ~ mean(distances < .x))
  valid <- is.finite(c_r) & c_r > 0 & c_r < 1

  if (sum(valid) < 5) {
    d2_val <- NA_real_
    d2_r2 <- NA_real_
  } else {
    fit <- lm(log(c_r[valid]) ~ log(radii[valid]))
    d2_val <- unname(coef(fit)[2])
    d2_r2 <- summary(fit)$r.squared
  }

  r_ref <- reference_radius_sd * rr_sd
  c_ref <- mean(distances < r_ref)
  tibble(
    d2 = d2_val,
    d2_r2 = d2_r2,
    d2_n_embedded = n_emb,
    d2_n_distances = length(distances),
    d2_correlation_integral_15sd = c_ref
  )
}

calc_freq_metrics_rhrv <- function(rr_s, interp_freq = 4, min_duration_s = 120) {
  rr_s <- rr_s[is.finite(rr_s)]
  if (length(rr_s) < 20) {
    return(tibble(lf_power = NA_real_, hf_power = NA_real_, lf_hf = NA_real_, duration_s = NA_real_))
  }
  beat_times <- cumsum(rr_s)
  duration_s <- max(beat_times, na.rm = TRUE)
  if (!is.finite(duration_s) || duration_s < min_duration_s) {
    return(tibble(lf_power = NA_real_, hf_power = NA_real_, lf_hf = NA_real_, duration_s = duration_s))
  }

  hrv.data <- CreateHRVData()
  hrv.data <- LoadBeatVector(hrv.data, beat_times)
  hrv.data <- BuildNIHR(hrv.data)
  hrv.data <- FilterNIHR(hrv.data)
  hrv.data <- InterpolateNIHR(hrv.data, freqhr = interp_freq)
  hrv.data <- CreateFreqAnalysis(hrv.data)
  hrv.data <- CalculatePowerBand(
    hrv.data,
    indexFreqAnalysis = 1,
    size = 4096,
    shift = 1024,
    type = "fourier",
    ULFmin = 0.0, ULFmax = 0.0033,
    VLFmin = 0.0033, VLFmax = 0.04,
    LFmin = 0.04, LFmax = 0.15,
    HFmin = 0.15, HFmax = 0.40
  )
  fa <- hrv.data$FreqAnalysis[[1]]
  lf <- suppressWarnings(as.numeric(fa$LF))
  hf <- suppressWarnings(as.numeric(fa$HF))
  lf_hf_val <- ifelse(is.finite(lf) & is.finite(hf) & hf > 0, lf / hf, NA_real_)
  tibble(lf_power = lf, hf_power = hf, lf_hf = lf_hf_val, duration_s = duration_s)
}

results <- df_long %>%
  mutate(
    rr_vec = map(rr_raw, parse_rr),
    rr_clean = map(rr_vec, clean_rr),
    time = map(rr_clean, calc_time_metrics),
    freq = map(rr_clean, calc_freq_metrics_rhrv),
    poincare = map(rr_clean, calc_poincare),
    d2_metrics = map(rr_clean, calc_d2_metrics),
    rr_last5m = map2(rr_clean, segment, ~ extract_tail_rr(.x, window_s = 5 * 60, segment = .y, game_only = TRUE)),
    rr_last3m = map2(rr_clean, segment, ~ extract_tail_rr(.x, window_s = 3 * 60, segment = .y, game_only = TRUE)),
    time_last5m = map(rr_last5m, ~ add_suffix(calc_time_metrics(.x), "_last5m")),
    freq_last5m = map(rr_last5m, ~ add_suffix(calc_freq_metrics_rhrv(.x), "_last5m")),
    poincare_last5m = map(rr_last5m, ~ add_suffix(calc_poincare(.x), "_last5m")),
    d2_last5m = map(rr_last5m, ~ add_suffix(calc_d2_metrics(.x), "_last5m")),
    time_last3m = map(rr_last3m, ~ add_suffix(calc_time_metrics(.x), "_last3m")),
    freq_last3m = map(rr_last3m, ~ add_suffix(calc_freq_metrics_rhrv(.x), "_last3m")),
    poincare_last3m = map(rr_last3m, ~ add_suffix(calc_poincare(.x), "_last3m")),
    d2_last3m = map(rr_last3m, ~ add_suffix(calc_d2_metrics(.x), "_last3m"))
  ) %>%
  select(
    participant_id, recording, segment, start_s, stop_s, rr_n,
    time, freq, poincare, d2_metrics,
    time_last5m, freq_last5m, poincare_last5m, d2_last5m,
    time_last3m, freq_last3m, poincare_last3m, d2_last3m
  ) %>%
  unnest(time) %>%
  unnest(freq) %>%
  unnest(poincare) %>%
  unnest(d2_metrics) %>%
  unnest(time_last5m) %>%
  unnest(freq_last5m) %>%
  unnest(poincare_last5m) %>%
  unnest(d2_last5m) %>%
  unnest(time_last3m) %>%
  unnest(freq_last3m) %>%
  unnest(poincare_last3m) %>%
  unnest(d2_last3m) %>%
  mutate(
    sd2_sd1_ratio = ifelse(is.finite(sd2) & is.finite(sd1) & sd1 > 0, sd2 / sd1, NA_real_),
    sd2_sd1_ratio_last5m = ifelse(
      is.finite(sd2_last5m) & is.finite(sd1_last5m) & sd1_last5m > 0,
      sd2_last5m / sd1_last5m,
      NA_real_
    ),
    sd2_sd1_ratio_last3m = ifelse(
      is.finite(sd2_last3m) & is.finite(sd1_last3m) & sd1_last3m > 0,
      sd2_last3m / sd1_last3m,
      NA_real_
    ),
    segment = factor(
      segment,
      levels = c("relax1", "game1", "game2", "game3", "game4", "game5", "relax2")
    )
  )

output_dir <- dirname(output_csv)
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(results, output_csv, row.names = FALSE)
message("Wrote ", nrow(results), " rows to ", output_csv)
