#!/usr/bin/env Rscript
# Full verification and Monte Carlo benchmark for dshp_code_new/dshp_core_and_experiments.R

suppressPackageStartupMessages({
  library(parallel)
})

# Portable path resolution relative to DSHP_Release_Package/experiments/
args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
pkg_root <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
source(file.path(pkg_root, "dshp", "dshp_core_and_experiments.R"))
data_dir <- file.path(pkg_root, "results")
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)

cat("==============================================================================\n")
cat("[R-1] Proposition 1 Exact Algebraic FWL Schur Identity (20 random seeds)\n")
cat("==============================================================================\n")

prop1_rows <- lapply(42:61, function(sd) {
  set.seed(sd)
  K <- 5L; p <- 40L
  n_vec <- c(120L, 160L, 210L, 145L, 190L)
  N <- sum(n_vec)
  S_tilde <- c(2L, 5L, 10L, 16L, 23L, 31L)
  I1 <- c(1L, 3L, 5L); I2 <- c(2L, 4L, 6L)
  S_g_hat <- S_tilde[I1]; U_hat <- S_tilde[I2]
  donor_pool <- paste0("GTEX-", 1000:1259)

  Sig_A <- matrix(0, 3, 3); g_A <- numeric(3); Omg_A <- matrix(0, 3, 3)
  Sig_B <- matrix(0, 3, 3); g_B <- numeric(3); Omg_B <- matrix(0, 3, 3)
  donA <- list(); donB <- list()

  for (k in seq_len(K)) {
    nk <- n_vec[k]; wk <- nk / N
    Xk <- matrix(rnorm(nk * p), nk, p)
    yk <- as.numeric(Xk[, 2] * 1.2 - Xk[, 10] * 0.8 + Xk[, 5] * (0.5 * k) + rnorm(nk, sd = 1.1))
    S_ds_k <- c(3L, 8L, 12L, 25L + k - 1L)
    d_k <- sample(donor_pool, nk, replace = FALSE)

    # Path A
    rA <- residualize_qr_r(Xk[, S_tilde, drop = FALSE], yk, Xk[, S_ds_k, drop = FALSE])
    Xt <- rA$X_tilde; yt <- rA$y_tilde
    St <- crossprod(Xt) / nk; gt <- as.numeric(crossprod(Xt, yt)) / nk
    tht <- as.numeric(solve(St, gt)); et <- as.numeric(yt - Xt %*% tht)
    hcA <- nk / (nk - length(S_ds_k) - length(S_tilde))
    Ot <- hcA * crossprod(Xt, Xt * (et^2)) / nk
    Lk <- matrix(0, 6, 3); Lk[I1, ] <- diag(3)
    Lk[I2, ] <- -solve(St[I2, I2], St[I2, I1])

    Sig_A <- Sig_A + wk * (t(Lk) %*% St %*% Lk)
    g_A <- g_A + wk * as.numeric(t(Lk) %*% gt)
    Omg_A <- Omg_A + wk * (t(Lk) %*% Ot %*% Lk)
    for (i in seq_len(nk)) {
      did <- d_k[i]
      v <- as.numeric(t(Lk) %*% (sqrt(hcA) * Xt[i, ] * et[i]))
      donA[[did]] <- if (is.null(donA[[did]])) v else (donA[[did]] + v)
    }

    # Path B
    S_chk <- sort(union(S_ds_k, U_hat))
    rB <- residualize_qr_r(Xk[, S_g_hat, drop = FALSE], yk, Xk[, S_chk, drop = FALSE])
    Xc <- rB$X_tilde; yc <- rB$y_tilde
    Sc <- crossprod(Xc) / nk; gc <- as.numeric(crossprod(Xc, yc)) / nk
    thc <- as.numeric(solve(Sc, gc)); ec <- as.numeric(yc - Xc %*% thc)
    hcB <- nk / (nk - length(S_chk) - length(S_g_hat))
    Oc <- hcB * crossprod(Xc, Xc * (ec^2)) / nk

    Sig_B <- Sig_B + wk * Sc
    g_B <- g_B + wk * gc
    Omg_B <- Omg_B + wk * Oc
    for (i in seq_len(nk)) {
      did <- d_k[i]
      v <- sqrt(hcB) * Xc[i, ] * ec[i]
      donB[[did]] <- if (is.null(donB[[did]])) v else (donB[[did]] + v)
    }
  }
  beta_A <- as.numeric(solve(Sig_A, g_A))
  beta_B <- as.numeric(solve(Sig_B, g_B))
  Omg_clu_A <- Reduce(`+`, lapply(donA, tcrossprod)) / N
  Omg_clu_B <- Reduce(`+`, lapply(donB, tcrossprod)) / N

  data.frame(
    seed = sd,
    max_diff_Sigma_agg = max(abs(Sig_A - Sig_B)),
    max_diff_g_agg = max(abs(g_A - g_B)),
    max_diff_beta_g = max(abs(beta_A - beta_B)),
    max_diff_Omega_HC1 = max(abs(Omg_A - Omg_B)),
    max_diff_Omega_Clustered = max(abs(Omg_clu_A - Omg_clu_B))
  )
})
df_prop1_r <- do.call(rbind, prop1_rows)
write.csv(df_prop1_r, file.path(data_dir, "r_prop1_verification_20seeds.csv"), row.names = FALSE)
for (cn in setdiff(names(df_prop1_r), "seed")) {
  cat(sprintf("  %-26s: max=%.3e, median=%.3e\n", cn, max(df_prop1_r[[cn]]), median(df_prop1_r[[cn]])))
  stopifnot(max(df_prop1_r[[cn]]) < 1e-12)
}

cat("\n==============================================================================\n")
cat("[R-2] R Implementation Stress Test 1 Benchmark (R=100, K=15, n=220, p=200)\n")
cat("==============================================================================\n")
t0 <- proc.time()[3]
K <- 15L; n_per <- 220L; p <- 200L; rho <- 0.4; reps <- 100L
idx <- seq_len(p)
Sigma <- rho^abs(outer(idx, idx, "-"))
L_chol <- t(chol(Sigma))

S_g_true <- 1:4
beta_g_true <- rep(0, p); beta_g_true[S_g_true] <- c(1.2, -1.0, 1.0, -0.9)
adv_coords <- 5:7
adv_profiles <- rbind(
  seq(0.60, 1.80, length.out = K),
  seq(1.75, 0.55, length.out = K),
  0.65 + 1.15 * (((seq_len(K) - 1L) %% 3L) / 2.0)
)

run_one_rep_r <- function(r) {
  set.seed(202601L + r)
  X_list <- vector("list", K); y_list <- vector("list", K); beta_trues <- vector("list", K)
  for (k in seq_len(K)) {
    Xk <- matrix(rnorm(n_per * p), n_per, p) %*% t(L_chol)
    dk <- rep(0, p)
    dk[adv_coords] <- adv_profiles[, k]
    for (j_ex in 8:15) {
      if (runif(1) < 0.30) dk[j_ex] <- sample(c(-1, 1), 1) * runif(1, 0.7, 1.1)
    }
    bk <- beta_g_true + dk
    sigma_k <- 0.85 + 0.35 * ((k - 1) / (K - 1))
    sd_vec <- sigma_k * sqrt(1.0 + 0.6 * (Xk[, 1]^2))
    yk <- as.numeric(Xk %*% bk + rnorm(n_per, sd = sd_vec))
    X_list[[k]] <- Xk; y_list[[k]] <- yk; beta_trues[[k]] <- bk
  }
  denom_full <- mean(vapply(beta_trues, function(b) sqrt(sum(b^2)), numeric(1)))
  denom_comm <- sqrt(sum(beta_g_true^2))

  fit <- dshp_fit(X_list, y_list, r_max = 2L, ic_type = "bic", hc_type = "HC1")
  tp <- length(intersect(fit$S_g_hat, S_g_true))
  fp <- length(setdiff(fit$S_g_hat, S_g_true))
  fn <- length(setdiff(S_g_true, fit$S_g_hat))
  f1 <- (2 * tp) / (2 * tp + fp + fn)
  full_l2 <- mean(mapply(function(bh, bt) sqrt(sum((bh - bt)^2)), fit$beta_k_hats, beta_trues)) / denom_full
  comm_l2 <- sqrt(sum((fit$beta_g_hat - beta_g_true)^2)) / denom_comm

  cov_flags <- numeric(length(S_g_true))
  ci_lens <- numeric(0)
  scb_ok <- TRUE
  for (ii in seq_along(S_g_true)) {
    jt <- S_g_true[ii]
    pos <- which(fit$S_g_hat == jt)
    if (length(pos) == 1L) {
      lo <- fit$ci_ind[pos, 1]; hi <- fit$ci_ind[pos, 2]
      cov_flags[ii] <- as.numeric(lo <= beta_g_true[jt] && beta_g_true[jt] <= hi)
      ci_lens <- c(ci_lens, hi - lo)
      slo <- fit$scb_ind$band[pos, 1]; shi <- fit$scb_ind$band[pos, 2]
      if (!(slo <= beta_g_true[jt] && beta_g_true[jt] <= shi)) scb_ok <- FALSE
    } else {
      cov_flags[ii] <- 0.0
      scb_ok <- FALSE
    }
  }
  data.frame(
    rep = r, f1 = f1, fp = fp, fn = fn,
    full_l2 = full_l2, comm_l2 = comm_l2,
    cov_marg = mean(cov_flags),
    ci_len = if (length(ci_lens) > 0) mean(ci_lens) else NA_real_,
    cov_scb = as.numeric(scb_ok)
  )
}

res_list <- mclapply(seq_len(reps), run_one_rep_r, mc.cores = 24L)
df_r_st1 <- do.call(rbind, res_list)
write.csv(df_r_st1, file.path(data_dir, "r_stress_test_1_raw.csv"), row.names = FALSE)

sum_r <- data.frame(
  Method = "R_DSHP",
  reps = reps, p = p,
  Sg_F1_mean = mean(df_r_st1$f1),
  FP_mean = mean(df_r_st1$fp),
  FN_mean = mean(df_r_st1$fn),
  Exact_Sg_Rate = mean(df_r_st1$fp == 0 & df_r_st1$fn == 0),
  Full_L2_mean = mean(df_r_st1$full_l2),
  Comm_L2_mean = mean(df_r_st1$comm_l2),
  Cov_95_Marg = mean(df_r_st1$cov_marg),
  CI_Len_mean = mean(df_r_st1$ci_len, na.rm = TRUE),
  Cov_95_SCB = mean(df_r_st1$cov_scb),
  elapsed_sec = as.numeric(proc.time()[3] - t0)
)
write.csv(sum_r, file.path(data_dir, "r_stress_test_1_summary.csv"), row.names = FALSE)
print(sum_r, row.names = FALSE)
cat(sprintf("\nR benchmark completed in %.1fs!\n", sum_r$elapsed_sec))
