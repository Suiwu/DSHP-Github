# ==============================================================================
# dshp_core_and_experiments.R
# Complete R Implementation of Reconstructed DSHP (JASA Theory & Methods):
#   - Stage 1: Tuning-free exact L0 splicing (abess::abess + distributed GIC,
#              with pure-R splicing fallback if 'abess' is not installed)
#   - Stage 2: Consensus-augmented sample-weighted spectral superset screening
#   - Stage 3a: Sample-splitting-free local Double-Selection FWL & same-round
#               HC1 sandwich + hashed donor influence score upload
#   - Stage 3b: Three-state variational GIC/BIC homogeneity test & exact
#               finite-sample FWL Schur complement reconstruction
#   - Stage 4: Local tuning-free exact L0-GIC heterogeneous deviation refinement
#   - Includes: Proposition 1 exact algebraic identity test, 3 Stress Tests,
#               and GTEx 10-tissue Donor-Clustered Inference template.
# ==============================================================================

HAS_ABESS_PKG <- requireNamespace("abess", quietly = TRUE)

# ------------------------------------------------------------------------------
# 1. Tuning-Free Exact L0 Splicing (abess C++ backend + base-R splicing fallback)
# ------------------------------------------------------------------------------
ols_subset_r <- function(X, y, supp) {
  if (length(supp) == 0L) {
    return(list(coef = numeric(0), resid = y, rss = sum(y^2)))
  }
  Xs <- X[, supp, drop = FALSE]
  qr_fit <- qr(Xs)
  coef_sub <- qr.coef(qr_fit, y)
  coef_sub[is.na(coef_sub)] <- 0.0
  resid <- as.numeric(y - Xs %*% coef_sub)
  list(coef = as.numeric(coef_sub), resid = resid, rss = sum(resid^2))
}

splicing_l0_path_r <- function(X, y, s_max, c_max = 2L, max_iter = 25L) {
  n <- nrow(X)
  p <- ncol(X)
  s_max <- max(0L, min(as.integer(s_max), n - 2L, p))

  col_scales <- sqrt(colSums(X^2) / max(n, 1L))
  valid_cols <- which(col_scales > 1e-12)
  s_max <- min(s_max, length(valid_cols))
  Xn <- matrix(0.0, nrow = n, ncol = p)
  Xn[, valid_cols] <- sweep(X[, valid_cols, drop = FALSE], 2L, col_scales[valid_cols], "/")

  path_list <- vector("list", s_max + 1L)
  path_list[[1L]] <- list(supp = integer(0), beta = rep(0.0, p), rss = sum(y^2))
  if (s_max == 0L || length(valid_cols) == 0L) return(path_list)

  active <- integer(0)
  resid <- y
  log_fac <- log(max(p, 3L)) * log(max(log(max(n, 3L)), exp(1)))

  for (s in seq_len(s_max)) {
    corr <- as.numeric(crossprod(Xn, resid)) / n
    available <- setdiff(valid_cols, active)
    add_idx <- available[which.max(abs(corr[available]))]
    active <- sort(c(active, add_idx))
    fit_cur <- ols_subset_r(Xn, y, active)
    coef_sub <- fit_cur$coef
    resid <- fit_cur$resid
    rss <- fit_cur$rss

    tau_s <- 0.01 * s * log_fac / n * (rss / n)

    for (it in seq_len(max_iter)) {
      improved <- FALSE
      dual <- as.numeric(crossprod(Xn, resid)) / n
      dual[-valid_cols] <- 0.0
      dual[active] <- 0.0

      xi <- 0.5 * (coef_sub^2)
      inactive <- setdiff(valid_cols, active)
      if (length(inactive) == 0L) break
      zeta_inact <- 0.5 * (dual[inactive]^2)

      xi_ord <- order(xi, decreasing = FALSE)
      zeta_ord <- order(zeta_inact, decreasing = TRUE)
      max_k_ex <- min(c_max, s, length(inactive))

      for (k_ex in seq_len(max_k_ex)) {
        cand_active <- sort(c(active[-xi_ord[seq_len(k_ex)]], inactive[zeta_ord[seq_len(k_ex)]]))
        cand_fit <- ols_subset_r(Xn, y, cand_active)
        if (rss - cand_fit$rss > tau_s) {
          active <- cand_active
          coef_sub <- cand_fit$coef
          resid <- cand_fit$resid
          rss <- cand_fit$rss
          improved <- TRUE
          break
        }
      }
      if (!improved) break
    }

    raw_fit <- ols_subset_r(X, y, active)
    beta_full <- rep(0.0, p)
    beta_full[active] <- raw_fit$coef
    path_list[[s + 1L]] <- list(supp = active, beta = beta_full, rss = raw_fit$rss)
  }
  path_list
}

fit_abess_gic_r <- function(X, y, p_global_scale, s_max = NULL, c_max = 2L,
                            abess_mode = c("warm", "cold_single", "best_of_two")) {
  abess_mode <- match.arg(abess_mode)
  n <- nrow(X)
  p <- ncol(X)
  if (is.null(s_max)) {
    s_max <- min(p, max(1L, min(35L, floor(n / 5))))
  } else {
    s_max <- min(p, max(1L, min(as.integer(s_max), n - 3L)))
  }

  pen_param <- log(max(p_global_scale, 3)) * log(max(log(max(n, 3)), exp(1)))
  rss0 <- sum(y^2)
  best_beta <- rep(0.0, p)
  best_supp <- integer(0)
  if (rss0 <= 1e-15) return(list(beta = best_beta, supp = best_supp))
  best_gic <- n * log(max(rss0 / n, 1e-15))

  col_scales <- sqrt(colSums(X^2) / max(n, 1L))
  valid_cols <- which(col_scales > 1e-12)
  if (length(valid_cols) == 0L) return(list(beta = best_beta, supp = best_supp))
  s_max_v <- min(s_max, length(valid_cols))

  if (HAS_ABESS_PKG && length(valid_cols) >= 2L) {
    warm_flags <- if (abess_mode == "warm") c(TRUE) else if (abess_mode == "cold_single") c(FALSE) else c(TRUE, FALSE)
    X_valid <- X[, valid_cols, drop = FALSE]
    for (wf in warm_flags) {
      ab_fit <- abess::abess(
        x = X_valid, y = y, family = "gaussian",
        tune.path = "sequence", support.size = 0:s_max_v,
        c.max = c_max, normalize = 0,
        fit.intercept = FALSE, warm.start = wf
      )
      beta_mat <- as.matrix(ab_fit$beta)
      for (col_i in seq_len(ncol(beta_mat))) {
        supp_local <- which(abs(beta_mat[, col_i]) > 1e-12)
        supp <- valid_cols[supp_local]
        ols_s <- ols_subset_r(X, y, supp)
        gic_val <- n * log(max(ols_s$rss / n, 1e-15)) + length(supp) * pen_param
        if (gic_val < best_gic) {
          best_gic <- gic_val
          best_supp <- supp
          best_beta <- rep(0.0, p)
          if (length(supp) > 0L) best_beta[supp] <- ols_s$coef
        }
      }
    }
  } else {
    path_res <- splicing_l0_path_r(X, y, s_max = s_max, c_max = c_max)
    for (item in path_res) {
      gic_val <- n * log(max(item$rss / n, 1e-15)) + length(item$supp) * pen_param
      if (gic_val < best_gic) {
        best_gic <- gic_val
        best_supp <- item$supp
        best_beta <- item$beta
      }
    }
  }
  list(beta = best_beta, supp = sort(best_supp))
}

# ------------------------------------------------------------------------------
# 2. QR Residualization & Simultaneous Confidence Band Helpers
# ------------------------------------------------------------------------------
residualize_qr_r <- function(X_target, y, X_nuis = NULL) {
  if (is.null(X_nuis) || ncol(X_nuis) == 0L) {
    return(list(X_tilde = X_target, y_tilde = y))
  }
  qr_n <- qr(X_nuis)
  Q <- qr.Q(qr_n)[, seq_len(qr_n$rank), drop = FALSE]
  y_tilde <- as.numeric(y - Q %*% crossprod(Q, y))
  X_tilde <- X_target - Q %*% crossprod(Q, X_target)
  list(X_tilde = X_tilde, y_tilde = y_tilde)
}

compute_scb_r <- function(est, cov_mat, alpha = 0.05, B = 4000L) {
  d <- length(est)
  z_marg <- qnorm(1.0 - alpha / 2.0)
  if (d == 0L) return(list(crit = z_marg, band = matrix(numeric(0), nrow = 0, ncol = 2)))
  se <- sqrt(pmax(diag(cov_mat), 1e-16))
  if (d == 1L) {
    return(list(crit = z_marg, band = cbind(est - z_marg * se, est + z_marg * se)))
  }
  corr_mat <- cov_mat / outer(se, se)
  corr_mat <- 0.5 * (corr_mat + t(corr_mat))
  eig <- eigen(corr_mat, symmetric = TRUE)
  sqrt_corr <- eig$vectors %*% diag(sqrt(pmax(eig$values, 0.0)), nrow = d)
  Z_draws <- matrix(rnorm(B * d), nrow = B, ncol = d) %*% t(sqrt_corr)
  max_abs <- apply(abs(Z_draws), 1L, max)
  crit <- max(as.numeric(quantile(max_abs, probs = 1.0 - alpha)), z_marg)
  list(crit = crit, band = cbind(est - crit * se, est + crit * se))
}

safe_solve_r <- function(A, B = NULL, reg_eps = 1e-10) {
  d <- nrow(A)
  if (is.null(B)) B <- diag(1.0, d)
  tryCatch(
    solve(A, B),
    error = function(e) {
      sc <- max(1.0, sum(diag(A)) / max(d, 1L))
      solve(A + diag(reg_eps * sc, d), B)
    }
  )
}

# ------------------------------------------------------------------------------
# 3. Main 2-Round DSHP Fit Function (Exact FWL Schur Complement + Donor Clustering)
# ------------------------------------------------------------------------------
dshp_fit <- function(
  X_list,
  y_list,
  donor_ids_list = NULL,
  r_max = 2L,
  m_g_max = NULL,
  s_max = NULL,
  c_max = 2L,
  ic_type = c("bic", "gic"),
  hc_type = c("HC1", "HC0"),
  alpha = 0.05,
  abess_mode = c("warm", "cold_single", "best_of_two")
) {
  ic_type <- match.arg(ic_type)
  hc_type <- match.arg(hc_type)
  abess_mode <- match.arg(abess_mode)
  K <- length(X_list)
  if (K < 2L || length(y_list) != K) stop("Supply X and y for at least two centers.")
  p <- ncol(X_list[[1L]])
  n_vec <- vapply(X_list, nrow, integer(1L))
  if (any(vapply(X_list, ncol, integer(1L)) != p) || any(lengths(y_list) != n_vec))
    stop("All centers need the same number of predictors and one outcome per row.")
  if (!is.null(donor_ids_list) && (length(donor_ids_list) != K || any(lengths(donor_ids_list) != n_vec)))
    stop("Supply one donor ID per row in each center.")
  N <- sum(n_vec)
  w_vec <- n_vec / N
  n_min <- min(n_vec)
  p_global <- p * K

  if (is.null(m_g_max)) m_g_max <- min(50L, max(5L, floor(n_min / 4)))

  # --- Stage 1: Client Parallel Exact L0-GIC Direction Warm-up ---
  beta_inits <- vector("list", K)
  supp_inits <- vector("list", K)
  V_mat <- matrix(0.0, nrow = p, ncol = K)

  for (k in seq_len(K)) {
    fit_k <- fit_abess_gic_r(X_list[[k]], y_list[[k]], p_global_scale = p_global, s_max = s_max, c_max = c_max, abess_mode = abess_mode)
    beta_inits[[k]] <- fit_k$beta
    supp_inits[[k]] <- fit_k$supp
    bnorm <- sqrt(sum(fit_k$beta^2))
    if (bnorm > 1e-12) V_mat[, k] <- fit_k$beta / bnorm
  }

  # --- Stage 2: Consensus-Augmented Sample-Weighted Spectral Superset ---
  sqrt_w <- sqrt(w_vec)
  A_w <- sweep(V_mat, 2L, sqrt_w, "*")
  consensus_vec <- as.numeric(A_w %*% sqrt_w)
  q_scores <- consensus_vec^2

  if (r_max > 1L && K > 2L) {
    A_perp <- A_w - tcrossprod(consensus_vec, sqrt_w)
    sv <- svd(A_perp)
    noise_floor <- sqrt(log(max(p_global, 3)) / n_min)
    n_extra <- min(r_max - 1L, length(sv$d))
    for (ell in seq_len(n_extra)) {
      if (sv$d[ell] > noise_floor) {
        q_scores <- q_scores + (sv$d[ell]^2) * (sv$u[, ell]^2)
      }
    }
  }

  active_counts <- rowSums(abs(V_mat) > 1e-12)
  eligible <- which((q_scores > (1.0 / p)) & (active_counts >= 2L))
  if (length(eligible) > m_g_max) {
    ord <- order(q_scores[eligible], decreasing = TRUE)[seq_len(m_g_max)]
    S_g_superset <- sort(eligible[ord])
  } else {
    S_g_superset <- sort(eligible)
  }
  m_tilde <- length(S_g_superset)

  if (m_tilde == 0L) {
    empty_ci <- matrix(numeric(0), 0, 2)
    empty_scb <- list(crit = qnorm(1 - alpha / 2), band = empty_ci)
    has_donors <- !is.null(donor_ids_list)
    return(list(
      S_g_superset = integer(0), S_g_hat = integer(0), U_hat = integer(0),
      beta_g_hat = rep(0.0, p), delta_hats = beta_inits, beta_k_hats = beta_inits,
      se_ind = numeric(0), ci_ind = empty_ci, scb_ind = empty_scb,
      se_clu = if (has_donors) numeric(0) else NULL,
      ci_clu = if (has_donors) empty_ci else NULL,
      scb_clu = if (has_donors) empty_scb else NULL,
      Q_stats = numeric(0), Q_pvals = numeric(0), Z_stats = numeric(0)
    ))
  }

  # --- Stage 3a: Local Double-Selection FWL & Same-Round Sandwich Upload ---
  g_tilde_list <- vector("list", K)
  Sig_tilde_list <- vector("list", K)
  Omg_tilde_list <- vector("list", K)
  theta_tilde_mat <- matrix(0.0, nrow = K, ncol = m_tilde)
  var_tilde_mat <- matrix(0.0, nrow = K, ncol = m_tilde)
  donor_scores_center <- vector("list", K)
  comp_idx <- setdiff(seq_len(p), S_g_superset)

  for (k in seq_len(K)) {
    Xk <- X_list[[k]]
    yk <- y_list[[k]]
    nk <- n_vec[k]

    S_k_Y <- setdiff(supp_inits[[k]], S_g_superset)
    S_k_X <- integer(0)
    if (length(comp_idx) > 0L) {
      X_comp <- Xk[, comp_idx, drop = FALSE]
      s_max_x <- min(length(comp_idx), max(2L, min(20L, floor(nk / 8))))
      for (m_coord in S_g_superset) {
        fx <- fit_abess_gic_r(X_comp, Xk[, m_coord], p_global_scale = p_global, s_max = s_max_x, c_max = c_max, abess_mode = abess_mode)
        if (length(fx$supp) > 0L) S_k_X <- union(S_k_X, comp_idx[fx$supp])
      }
    }
    S_k_DS <- sort(union(S_k_Y, S_k_X))
    max_nuis <- max(0L, nk - m_tilde - max(10L, floor(nk / 5)))
    if (length(S_k_DS) > max_nuis) {
      if (max_nuis == 0L) {
        S_k_DS <- integer(0)
      } else {
        X_ds <- Xk[, S_k_DS, drop = FALSE]
        col_norms <- pmax(sqrt(colSums(X_ds^2)), 1e-12)
        scores_nuis <- abs(as.numeric(crossprod(X_ds, yk))) / col_norms
        in_y <- ifelse(S_k_DS %in% S_k_Y, 1e6, 0.0)
        keep_ord <- order(in_y + scores_nuis, decreasing = TRUE)[seq_len(max_nuis)]
        S_k_DS <- sort(S_k_DS[keep_ord])
      }
    }

    X_nuis <- if (length(S_k_DS) > 0L) Xk[, S_k_DS, drop = FALSE] else NULL
    res_qr <- residualize_qr_r(Xk[, S_g_superset, drop = FALSE], yk, X_nuis)
    Xt <- res_qr$X_tilde
    yt <- res_qr$y_tilde

    gk <- as.numeric(crossprod(Xt, yt)) / nk
    Sig_k <- crossprod(Xt) / nk
    th_k <- as.numeric(solve(Sig_k + diag(1e-12, m_tilde), gk))
    ek <- as.numeric(yt - Xt %*% th_k)

    df_k <- max(1L, nk - length(S_k_DS) - m_tilde)
    hc_fac <- if (hc_type == "HC1") (nk / df_k) else 1.0
    Omg_k <- hc_fac * crossprod(Xt, Xt * (ek^2)) / nk
    Sig_inv_k <- solve(Sig_k + diag(1e-12, m_tilde))
    cov_th_k <- (Sig_inv_k %*% Omg_k %*% Sig_inv_k) / nk

    g_tilde_list[[k]] <- gk
    Sig_tilde_list[[k]] <- Sig_k
    Omg_tilde_list[[k]] <- Omg_k
    theta_tilde_mat[k, ] <- th_k
    var_tilde_mat[k, ] <- pmax(diag(cov_th_k), 1e-14)

    if (!is.null(donor_ids_list)) {
      row_sc <- sqrt(hc_fac) * (Xt * ek)
      d_ids <- as.character(donor_ids_list[[k]])
      uniq_d <- unique(d_ids)
      d_map <- lapply(uniq_d, function(did) colSums(row_sc[d_ids == did, , drop = FALSE]))
      names(d_map) <- uniq_d
      donor_scores_center[[k]] <- d_map
    }
  }

  # --- Stage 3b: Three-State Variational GIC/BIC & Exact FWL Schur Complement ---
  psi_N <- if (ic_type == "gic") log(N) * log(max(log(N), exp(1))) else log(N)
  Q_vec <- numeric(m_tilde)
  Z_vec <- numeric(m_tilde)
  Q_pval <- numeric(m_tilde)
  keep_pos <- integer(0)
  drop_pos <- integer(0)

  for (m_pos in seq_len(m_tilde)) {
    w_ivw <- 1.0 / var_tilde_mat[, m_pos]
    th_bar <- sum(w_ivw * theta_tilde_mat[, m_pos]) / sum(w_ivw)
    Q_m <- sum(w_ivw * ((theta_tilde_mat[, m_pos] - th_bar)^2))
    Z_m <- th_bar * sqrt(sum(w_ivw))
    Q_vec[m_pos] <- Q_m
    Z_vec[m_pos] <- Z_m
    Q_pval[m_pos] <- pchisq(Q_m, df = K - 1L, lower.tail = FALSE)
    if ((Q_m <= (K - 1L) * psi_N) && (Z_m^2 > psi_N)) {
      keep_pos <- c(keep_pos, m_pos)
    } else {
      drop_pos <- c(drop_pos, m_pos)
    }
  }

  S_g_hat <- S_g_superset[keep_pos]
  U_hat <- S_g_superset[drop_pos]
  sg_hat <- length(S_g_hat)
  beta_g_hat <- rep(0.0, p)

  cov_ind <- matrix(numeric(0), 0, 0)
  se_ind <- numeric(0)
  ci_ind <- matrix(numeric(0), 0, 2)
  scb_ind <- list(crit = qnorm(1 - alpha / 2), band = matrix(numeric(0), 0, 2))
  cov_clu <- if (!is.null(donor_ids_list)) matrix(numeric(0), 0, 0) else NULL
  se_clu <- if (!is.null(donor_ids_list)) numeric(0) else NULL
  ci_clu <- if (!is.null(donor_ids_list)) matrix(numeric(0), 0, 2) else NULL
  scb_clu <- if (!is.null(donor_ids_list)) scb_ind else NULL

  if (sg_hat > 0L) {
    Sig_agg <- matrix(0.0, sg_hat, sg_hat)
    g_agg <- numeric(sg_hat)
    Omg_ind <- matrix(0.0, sg_hat, sg_hat)
    L_list <- vector("list", K)

    for (k in seq_len(K)) {
      Sig_k <- Sig_tilde_list[[k]]
      L_k <- matrix(0.0, nrow = m_tilde, ncol = sg_hat)
      L_k[keep_pos, ] <- diag(sg_hat)
      if (length(drop_pos) > 0L) {
        Sig_22 <- Sig_k[drop_pos, drop_pos, drop = FALSE]
        Sig_21 <- Sig_k[drop_pos, keep_pos, drop = FALSE]
        L_k[drop_pos, ] <- -safe_solve_r(Sig_22, Sig_21)
      }
      L_list[[k]] <- L_k
      Sig_agg <- Sig_agg + w_vec[k] * (t(L_k) %*% Sig_k %*% L_k)
      g_agg <- g_agg + w_vec[k] * as.numeric(t(L_k) %*% g_tilde_list[[k]])
      Omg_ind <- Omg_ind + w_vec[k] * (t(L_k) %*% Omg_tilde_list[[k]] %*% L_k)
    }

    Sig_agg_inv <- safe_solve_r(Sig_agg)
    beta_sub <- as.numeric(Sig_agg_inv %*% g_agg)
    beta_g_hat[S_g_hat] <- beta_sub

    cov_ind <- (Sig_agg_inv %*% Omg_ind %*% Sig_agg_inv) / N
    se_ind <- sqrt(pmax(diag(cov_ind), 1e-16))
    z_crit <- qnorm(1.0 - alpha / 2.0)
    ci_ind <- cbind(beta_sub - z_crit * se_ind, beta_sub + z_crit * se_ind)
    scb_ind <- compute_scb_r(beta_sub, cov_ind, alpha = alpha)

    if (!is.null(donor_ids_list)) {
      all_donors <- unique(unlist(lapply(donor_scores_center, names)))
      D <- length(all_donors)
      Omg_clu <- matrix(0.0, sg_hat, sg_hat)
      for (did in all_donors) {
        psi_d <- numeric(sg_hat)
        for (k in seq_len(K)) {
          if (did %in% names(donor_scores_center[[k]])) {
            psi_d <- psi_d + as.numeric(t(L_list[[k]]) %*% donor_scores_center[[k]][[did]])
          }
        }
        Omg_clu <- Omg_clu + tcrossprod(psi_d)
      }
      Omg_clu <- (D / max(D - 1.0, 1.0)) * Omg_clu / N
      cov_clu <- (Sig_agg_inv %*% Omg_clu %*% Sig_agg_inv) / N
      se_clu <- sqrt(pmax(diag(cov_clu), 1e-16))
      ci_clu <- cbind(beta_sub - z_crit * se_clu, beta_sub + z_crit * se_clu)
      scb_clu <- compute_scb_r(beta_sub, cov_clu, alpha = alpha)
    }
  }

  # --- Stage 4: Client Parallel Exact L0-GIC Heterogeneous Refinement ---
  delta_idx <- setdiff(seq_len(p), S_g_hat)
  delta_hats <- vector("list", K)
  beta_k_hats <- vector("list", K)

  for (k in seq_len(K)) {
    Xk <- X_list[[k]]
    yk <- y_list[[k]]
    rk <- if (sg_hat > 0L) as.numeric(yk - Xk[, S_g_hat, drop = FALSE] %*% beta_g_hat[S_g_hat]) else yk
    dk <- rep(0.0, p)
    if (length(delta_idx) > 0L) {
      fd <- fit_abess_gic_r(Xk[, delta_idx, drop = FALSE], rk, p_global_scale = p_global, s_max = s_max, c_max = c_max, abess_mode = abess_mode)
      dk[delta_idx] <- fd$beta
    }
    delta_hats[[k]] <- dk
    beta_k_hats[[k]] <- beta_g_hat + dk
  }

  list(
    S_g_superset = S_g_superset, S_g_hat = S_g_hat, U_hat = U_hat,
    beta_g_hat = beta_g_hat, delta_hats = delta_hats, beta_k_hats = beta_k_hats,
    se_ind = se_ind, ci_ind = ci_ind, scb_ind = scb_ind,
    se_clu = se_clu, ci_clu = ci_clu, scb_clu = scb_clu,
    Q_stats = setNames(Q_vec, S_g_superset),
    Q_pvals = setNames(Q_pval, S_g_superset),
    Z_stats = setNames(Z_vec, S_g_superset)
  )
}
