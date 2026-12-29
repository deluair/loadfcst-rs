#!/usr/bin/env Rscript
# Independent R reference oracle & benchmark for `loadfcst-rs`.
#
# Uses ONLY pre-installed packages: base, stats, utils, splines, sandwich, data.table.
# Zero install.packages() calls, zero jsonlite dependency.
#
# Matches the exact mathematical specification in `docs/MATH_SPEC.md` and
# `benchmarks/bench_python.py`:
#   1. Tao Hong (2014, GEFCom) 285-column hourly load OLS + HC1 + Newey-West HAC (L=24)
#   2. Penalized cubic B-spline (clamped, C^1 linear boundary extrapolation,
#      exact 2-pt Gauss-Legendre Omega, Wood sum-to-zero Householder constraint,
#      fixed lambda=10 for parity & REML for benchmark) + Newey-West HAC (L=24)
#      Note: splines::splineDesign() + exact unscaled Omega is used instead of
#      mgcv::gam() because mgcv internally rescales penalty matrices S.
#   3. Quadratic HDD/CDD (65F = 18.3333C base) via stats::lm + sandwich::vcovHC/NeweyWest
#   4. Deschenes-Greenstone (2011) temperature bins via stats::lm + sandwich::NeweyWest
#   5. Multi-quantile Pinball-loss regression via Frisch-Newton Mehrotra
#      predictor-corrector primal-dual IPM (Portnoy & Koenker 1997; MATH_SPEC 6.2)
#   6. Taylor (2003) multiplicative DSHW (s1=24, s2=168, AR(1) adjustment)
#   7. CMIP6 warming stress projections (+1.5C/+2.5C/+4.0C parity; 20 scenarios +
#      200 Krinsky-Robb draws for scale benchmark)
#
# Writes clean RFC-8259 JSON to `benchmarks/r_results.json`.

suppressPackageStartupMessages({
  library(data.table)
  library(stats)
  library(splines)
  library(sandwich)
})

STANDARD_DEGREE_DAY_BASE_C <- (65.0 - 32.0) * 5.0 / 9.0
SPLINE_EVAL_GRID <- c(-5.0, 0.0, 5.0, 10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0)
TEMP_BIN_EDGES <- c(0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0)
TEMP_BIN_REF <- 4L # 0-based bin index for [15, 20) C
PARITY_QUANTILES <- c(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
BENCH_QUANTILES <- round(0.05 * seq_len(19L), 10)
DSHW_FIXED_PARAMS <- c(alpha = 0.05, gamma = 0.0, delta = 0.20, omega = 0.25, phi = 0.85)

CORE_SCENARIOS <- list(
  list(name = "SSP1-2.6 (+1.5C)", ssp = "SSP1-2.6", kind = "uniform", params = c(1.5)),
  list(name = "SSP2-4.5 (+2.5C)", ssp = "SSP2-4.5", kind = "uniform", params = c(2.5)),
  list(name = "SSP5-8.5 (+4.0C)", ssp = "SSP5-8.5", kind = "uniform", params = c(4.0))
)

# ---------------------------------------------------------------------------
# Path resolution (works from repo root or from benchmarks/)
# ---------------------------------------------------------------------------

resolve_repo_root <- function() {
  if (file.exists("benchmarks/data/parity.csv")) {
    return(normalizePath(".", winslash = "/", mustWork = TRUE))
  }
  if (file.exists("data/parity.csv")) {
    return(normalizePath("..", winslash = "/", mustWork = TRUE))
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- sub("^--file=", "", file_arg[1L])
    script_dir <- dirname(normalizePath(script_path, winslash = "/", mustWork = TRUE))
    return(normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = TRUE))
  }
  stop("Could not locate repository root containing benchmarks/data/parity.csv")
}

# ---------------------------------------------------------------------------
# Minimal RFC-8259 JSON serializer in base R (no jsonlite)
# ---------------------------------------------------------------------------

j_escape <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

j_num <- function(x) {
  if (is.na(x) || !is.finite(x)) "null" else sprintf("%.17g", as.numeric(x))
}

j_int <- function(x) {
  if (is.na(x) || !is.finite(x)) "null" else sprintf("%.0f", as.numeric(x))
}

# Wrap explicit JSON arrays so length-1 vectors always emit [...] instead of scalar.
j_arr <- function(x) structure(list(values = x), class = "json_array")
j_int_arr <- function(x) structure(list(values = as.integer(x)), class = "json_int_array")

to_json <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "json_array")) {
    vals <- x$values
    if (length(vals) == 0L) return("[]")
    return(paste0("[", paste(vapply(vals, j_num, character(1L)), collapse = ", "), "]"))
  }
  if (inherits(x, "json_int_array")) {
    vals <- x$values
    if (length(vals) == 0L) return("[]")
    return(paste0("[", paste(vapply(vals, j_int, character(1L)), collapse = ", "), "]"))
  }
  if (is.logical(x) && length(x) == 1L) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x) && length(x) == 1L) {
    return(j_int(x))
  }
  if (is.numeric(x) && length(x) == 1L) {
    return(j_num(x))
  }
  if (is.character(x) && length(x) == 1L) {
    if (is.na(x)) return("null")
    return(j_escape(x))
  }
  if (is.numeric(x) || is.integer(x)) {
    if (length(x) == 0L) return("[]")
    fn <- if (is.integer(x)) j_int else j_num
    return(paste0("[", paste(vapply(x, fn, character(1L)), collapse = ", "), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      if (length(x) == 0L) return("[]")
      return(paste0("[", paste(vapply(x, to_json, character(1L)), collapse = ", "), "]"))
    }
    if (length(x) == 0L) return("{}")
    pairs <- vapply(seq_along(x), function(i) {
      paste0(j_escape(nms[i]), ": ", to_json(x[[i]]))
    }, character(1L))
    return(paste0("{", paste(pairs, collapse = ", "), "}"))
  }
  stop(paste("Unsupported type in to_json():", paste(class(x), collapse = ",")))
}

# ---------------------------------------------------------------------------
# Data loading & forecast metrics
# ---------------------------------------------------------------------------

load_hourly_dt <- function(path) {
  dt <- data.table::fread(path, data.table = TRUE, showProgress = FALSE)
  required <- c("year", "month", "day", "day_of_week", "hour", "is_holiday", "load_mw", "temp_c")
  missing <- setdiff(required, names(dt))
  if (length(missing) > 0L) {
    stop(sprintf("%s missing required columns: %s", path, paste(sort(missing), collapse = ", ")))
  }
  if (!("time_index" %in% names(dt))) {
    dt[, time_index := seq_len(.N)]
  }
  dt
}

compute_forecast_metrics <- function(y, yhat) {
  err <- y - yhat
  abs_err <- abs(err)
  rss <- sum(err * err)
  rmse <- sqrt(rss / length(y))
  mae <- mean(abs_err)
  mape_pct <- 100.0 * mean(abs_err / abs(y))
  denom <- abs(y) + abs(yhat)
  smape_vec <- ifelse(denom > 0.0, 2.0 * abs_err / denom, 0.0)
  smape_pct <- 100.0 * mean(smape_vec)
  mbe <- mean(yhat - y)
  list(rss = rss, rmse = rmse, mae = mae, mape_pct = mape_pct, smape_pct = smape_pct, mbe = mbe)
}

# ---------------------------------------------------------------------------
# Covariance helpers (Newey-West Bartlett HAC, PSD sqrt factor)
# ---------------------------------------------------------------------------

hac_bartlett_sandwich <- function(x, resid, bread, effective_rank, maxlags = 24L) {
  n <- nrow(x)
  scores <- x * resid
  meat <- crossprod(scores)
  denom <- as.numeric(maxlags + 1L)
  if (maxlags >= 1L) {
    for (lag in seq_len(maxlags)) {
      w <- 1.0 - lag / denom
      if (abs(w) <= 1e-15) next
      gamma <- crossprod(
        scores[(lag + 1L):n, , drop = FALSE],
        scores[1L:(n - lag), , drop = FALSE]
      )
      meat <- meat + w * (gamma + t(gamma))
    }
  }
  c_dof <- as.numeric(n) / (as.numeric(n) - effective_rank)
  vcov_mat <- c_dof * (bread %*% meat %*% bread)
  0.5 * (vcov_mat + t(vcov_mat))
}

symmetric_psd_sqrt_factor <- function(mat, rel_tol = 1e-12) {
  sym <- 0.5 * (mat + t(mat))
  eg <- eigen(sym, symmetric = TRUE)
  evals <- eg$values
  evecs <- eg$vectors
  max_ev <- if (length(evals) > 0L) max(evals) else 0.0
  if (max_ev <= .Machine$double.xmin) {
    return(list(r_fac = matrix(0.0, nrow = 0L, ncol = ncol(mat)), pos_evals = numeric(0)))
  }
  cutoff <- rel_tol * max_ev
  pos <- which(evals > cutoff)
  pos_evals <- evals[pos]
  pos_vecs <- evecs[, pos, drop = FALSE]
  r_fac <- sweep(t(pos_vecs), 1L, sqrt(pos_evals), "*")
  list(r_fac = r_fac, pos_evals = pos_evals)
}

# ---------------------------------------------------------------------------
# 1. Tao Hong (2014, GEFCom) 285-column vanilla hourly load model
# ---------------------------------------------------------------------------

build_tao_hong_vanilla_design <- function(dt) {
  n <- nrow(dt)
  t_idx <- as.numeric(dt$time_index)
  month <- as.integer(dt$month)
  dow <- as.integer(dt$day_of_week)
  hour <- as.integer(dt$hour)
  temp <- as.numeric(dt$temp_c)

  x <- matrix(0.0, nrow = n, ncol = 285L)
  x[, 1L] <- 1.0
  x[, 2L] <- t_idx

  m_rows <- which(month >= 2L)
  if (length(m_rows) > 0L) {
    m_off <- month[m_rows] - 2L # 0..10
    x[cbind(m_rows, 3L + m_off)] <- 1.0
  }

  d_rows <- which(dow >= 1L)
  if (length(d_rows) > 0L) {
    d_off <- dow[d_rows] - 1L # 0..5
    x[cbind(d_rows, 14L + d_off)] <- 1.0
  }

  h_rows <- which(hour >= 1L)
  if (length(h_rows) > 0L) {
    h_off <- hour[h_rows] - 1L # 0..22
    x[cbind(h_rows, 20L + h_off)] <- 1.0
  }

  dh_rows <- which(dow >= 1L & hour >= 1L)
  if (length(dh_rows) > 0L) {
    x[cbind(dh_rows, 43L + (dow[dh_rows] - 1L) * 23L + (hour[dh_rows] - 1L))] <- 1.0
  }

  t1 <- temp
  t2 <- t1 * temp
  t3 <- t2 * temp
  powers <- list(t1, t2, t3)
  x[, 181L] <- t1
  x[, 182L] <- t2
  x[, 183L] <- t3

  if (length(m_rows) > 0L) {
    m_off <- month[m_rows] - 2L
    for (k in 1L:3L) {
      tk <- powers[[k]]
      x[cbind(m_rows, 184L + (k - 1L) * 11L + m_off)] <- tk[m_rows]
    }
  }

  if (length(h_rows) > 0L) {
    h_off <- hour[h_rows] - 1L
    for (k in 1L:3L) {
      tk <- powers[[k]]
      x[cbind(h_rows, 217L + (k - 1L) * 23L + h_off)] <- tk[h_rows]
    }
  }

  x
}

fit_ols_scaled <- function(x, y, hac_lags = 24L, need_hc1 = TRUE) {
  n <- nrow(x)
  p <- ncol(x)
  scales <- sqrt(colSums(x * x))
  nz <- which(scales > 0.0)
  inv_scales <- numeric(p)
  inv_scales[nz] <- 1.0 / scales[nz]

  xs_nz <- sweep(x[, nz, drop = FALSE], 2L, scales[nz], "/")
  fit <- stats::lm.fit(xs_nz, y)
  rk <- as.integer(fit$rank)
  p_nz <- length(nz)

  beta_s <- fit$coefficients
  beta_s[is.na(beta_s)] <- 0.0
  beta <- numeric(p)
  beta[nz] <- beta_s * inv_scales[nz]

  fitted <- as.numeric(fit$fitted.values)
  resid <- as.numeric(fit$residuals)
  rss <- sum(resid * resid)
  sigma2 <- rss / as.numeric(n - rk)
  tss <- sum((y - mean(y))^2)
  r2 <- 1.0 - rss / tss
  adj_r2 <- 1.0 - (1.0 - r2) * as.numeric(n - 1L) / as.numeric(n - rk)

  # Unscrambled inverse Hessian (X_s' X_s)^{-1} from pivoted QR.
  piv <- fit$qr$pivot[seq_len(rk)]
  r_mat <- qr.R(fit$qr)[seq_len(rk), seq_len(rk), drop = FALSE]
  r_inv <- backsolve(r_mat, diag(rk))
  bread_piv <- tcrossprod(r_inv)
  bread_nz <- matrix(0.0, nrow = p_nz, ncol = p_nz)
  bread_nz[piv, piv] <- bread_piv

  se_ols <- numeric(p)
  se_ols[nz] <- sqrt(pmax(0.0, diag(bread_nz) * sigma2)) * inv_scales[nz]

  se_hc1 <- NULL
  if (need_hc1) {
    c_hc1 <- as.numeric(n) / as.numeric(n - rk)
    meat_hc1 <- crossprod(xs_nz, xs_nz * (c_hc1 * resid * resid))
    vcov_hc1 <- bread_nz %*% meat_hc1 %*% bread_nz
    se_hc1 <- numeric(p)
    se_hc1[nz] <- sqrt(pmax(0.0, diag(vcov_hc1))) * inv_scales[nz]
  }

  vcov_hac <- hac_bartlett_sandwich(xs_nz, resid, bread_nz, as.numeric(rk), maxlags = hac_lags)
  se_hac <- numeric(p)
  se_hac[nz] <- sqrt(pmax(0.0, diag(vcov_hac))) * inv_scales[nz]

  sigma2_mle <- max(rss, .Machine$double.eps) / as.numeric(n)
  log_lik <- -0.5 * as.numeric(n) * (log(2.0 * pi) + log(sigma2_mle) + 1.0)
  aic <- -2.0 * log_lik + 2.0 * as.numeric(rk)
  bic <- -2.0 * log_lik + as.numeric(rk) * log(as.numeric(n))
  dw <- if (rss > 0.0) sum(diff(resid)^2) / rss else 2.0

  metrics <- compute_forecast_metrics(y, fitted)
  list(
    n_features = p,
    rank = rk,
    rss = rss,
    sigma2 = sigma2,
    r_squared = r2,
    adj_r_squared = adj_r2,
    rmse = metrics$rmse,
    mae = metrics$mae,
    mape_pct = metrics$mape_pct,
    smape_pct = metrics$smape_pct,
    mbe = metrics$mbe,
    durbin_watson = dw,
    aic = aic,
    bic = bic,
    coefficients = j_arr(beta),
    std_errors_ols = j_arr(se_ols),
    std_errors_hc1 = if (need_hc1) j_arr(se_hc1) else NULL,
    std_errors_hac_bartlett_l24 = j_arr(se_hac)
  )
}

# ---------------------------------------------------------------------------
# 2. Penalized cubic B-spline (exact Omega, Wood sum-to-zero, REML / fixed)
# ---------------------------------------------------------------------------

householder_nullspace <- function(c_vec) {
  j <- length(c_vec)
  nrm <- sqrt(sum(c_vec * c_vec))
  v <- c_vec
  alpha <- if (v[1L] >= 0.0) -nrm else nrm
  v[1L] <- v[1L] - alpha
  v_sq <- sum(v * v)
  beta <- if (v_sq > 0.0) 2.0 / v_sq else 0.0
  eye_tail <- diag(j)[, -1L, drop = FALSE]
  eye_tail - beta * outer(v, v[-1L])
}

build_clamped_cubic_knots <- function(temps, knot_mode, n_interior) {
  min_t <- min(temps)
  max_t <- max(temps)
  if (knot_mode == "uniform") {
    interior <- min_t + (seq_len(n_interior) / (n_interior + 1L)) * (max_t - min_t)
  } else if (knot_mode == "quantile") {
    qs <- seq_len(n_interior) / (n_interior + 1L)
    raw_q <- as.numeric(stats::quantile(temps, probs = qs, type = 7, names = FALSE))
    kept <- numeric(0)
    for (cf in raw_q) {
      if (cf > min_t + 1e-12 && cf < max_t - 1e-12 &&
          (length(kept) == 0L || abs(cf - kept[length(kept)]) > 1e-12)) {
        kept <- c(kept, cf)
      }
    }
    if (length(kept) == 0L) kept <- 0.5 * (min_t + max_t)
    interior <- kept
  } else {
    stop(paste("Unsupported knot_mode:", knot_mode))
  }
  knots <- c(rep(min_t, 4L), interior, rep(max_t, 4L))
  list(knots = knots, lo = min_t, hi = max_t)
}

eval_bspline_linear_extrap <- function(x, knots, lo, hi) {
  n_basis <- length(knots) - 4L
  out <- matrix(0.0, nrow = length(x), ncol = n_basis)

  in_idx <- which(x >= lo & x <= hi)
  if (length(in_idx) > 0L) {
    out[in_idx, ] <- splines::splineDesign(
      knots, x[in_idx], ord = 4L, derivs = 0L, outer.ok = TRUE
    )
  }

  lo_idx <- which(x < lo)
  if (length(lo_idx) > 0L) {
    b_lo <- as.numeric(splines::splineDesign(knots, lo, ord = 4L, derivs = 0L, outer.ok = TRUE))
    d_lo <- as.numeric(splines::splineDesign(knots, lo, ord = 4L, derivs = 1L, outer.ok = TRUE))
    dx <- x[lo_idx] - lo
    out[lo_idx, ] <- matrix(b_lo, nrow = length(lo_idx), ncol = n_basis, byrow = TRUE) +
      outer(dx, d_lo)
  }

  hi_idx <- which(x > hi)
  if (length(hi_idx) > 0L) {
    b_hi <- as.numeric(splines::splineDesign(knots, hi, ord = 4L, derivs = 0L, outer.ok = TRUE))
    d_hi <- as.numeric(splines::splineDesign(knots, hi, ord = 4L, derivs = 1L, outer.ok = TRUE))
    dx <- x[hi_idx] - hi
    out[hi_idx, ] <- matrix(b_hi, nrow = length(hi_idx), ncol = n_basis, byrow = TRUE) +
      outer(dx, d_hi)
  }
  out
}

exact_integrated_d2_penalty <- function(knots) {
  n_basis <- length(knots) - 4L
  gl_xi <- c(-1.0 / sqrt(3.0), 1.0 / sqrt(3.0))
  omega <- matrix(0.0, nrow = n_basis, ncol = n_basis)
  for (s in seq_len(length(knots) - 1L)) {
    a <- knots[s]
    b <- knots[s + 1L]
    if (b - a <= 1e-15) next
    mid <- 0.5 * (a + b)
    half <- 0.5 * (b - a)
    pts <- mid + half * gl_xi
    vals <- splines::splineDesign(knots, pts, ord = 4L, derivs = 2L, outer.ok = TRUE)
    omega <- omega + half * crossprod(vals)
  }
  0.5 * (omega + t(omega))
}

fit_penalized_spline_r <- function(
  y,
  temps,
  knot_mode = "uniform",
  n_interior = 5L,
  fixed_lambda = 10.0,
  ref_temp_c = 18.0,
  hac_lags = 24L
) {
  n <- length(y)
  kb <- build_clamped_cubic_knots(temps, knot_mode, n_interior)
  knots <- kb$knots
  lo <- kb$lo
  hi <- kb$hi

  raw_b <- eval_bspline_linear_extrap(temps, knots, lo, hi)
  raw_p <- exact_integrated_d2_penalty(knots)

  c_vec <- colSums(raw_b)
  zc <- householder_nullspace(c_vec)
  b_eff <- raw_b %*% zc
  p_b <- t(zc) %*% raw_p %*% zc
  p_b <- 0.5 * (p_b + t(p_b))

  x <- cbind(1.0, b_eff)
  p <- ncol(x)
  psd <- symmetric_psd_sqrt_factor(p_b, rel_tol = 1e-12)
  r_p <- psd$r_fac
  pos_evals <- psd$pos_evals
  r_p_padded <- cbind(matrix(0.0, nrow = nrow(r_p), ncol = 1L), r_p)

  # Thin QR pre-factorization so each candidate lambda costs O(p^3).
  qrx <- qr(x, LAPACK = TRUE)
  q_x <- qr.Q(qrx)
  r_x <- matrix(0.0, nrow = p, ncol = p)
  r_x[, qrx$pivot] <- qr.R(qrx)
  qty <- drop(crossprod(q_x, y))
  y_orth <- y - as.numeric(q_x %*% qty)
  rss_orth <- sum(y_orth * y_orth)
  xtx <- crossprod(r_x)

  eval_lambda <- function(lam, need_inverse = FALSE) {
    if (lam > 0.0) {
      m_stack <- rbind(r_x, sqrt(lam) * r_p_padded)
      b_stack <- c(qty, numeric(nrow(r_p_padded)))
    } else {
      m_stack <- r_x
      b_stack <- qty
    }
    qrm <- qr(m_stack, LAPACK = TRUE)
    piv_m <- qrm$pivot
    r_m <- qr.R(qrm)[seq_len(p), seq_len(p), drop = FALSE]
    qtb <- drop(crossprod(qr.Q(qrm), b_stack))[seq_len(p)]
    theta_piv <- backsolve(r_m, qtb)
    theta <- numeric(p)
    theta[piv_m] <- theta_piv

    diff_vec <- qty - as.numeric(r_x %*% theta)
    rss_val <- max(0.0, rss_orth + sum(diff_vec * diff_vec))

    m0 <- p - length(pos_evals)
    n_m0 <- as.numeric(n - m0)
    rp_th <- as.numeric(r_p_padded %*% theta)
    rss_pen <- max(.Machine$double.eps, rss_val + lam * sum(rp_th * rp_th))
    log_det_a <- 2.0 * sum(log(abs(diag(r_m))))
    sum_ln_mu <- if (lam > 0.0) sum(log(lam * pos_evals)) else 0.0
    reml <- 0.5 * n_m0 * log(rss_pen / n_m0) + 0.5 * log_det_a - 0.5 * sum_ln_mu

    if (!need_inverse) {
      return(list(theta = theta, edf_total = 0.0, edf_spline = 0.0, reml = reml, h_inv = NULL))
    }

    r_inv <- backsolve(r_m, diag(p))
    h_piv <- tcrossprod(r_inv)
    h_inv <- matrix(0.0, nrow = p, ncol = p)
    h_inv[piv_m, piv_m] <- h_piv
    h_inv <- 0.5 * (h_inv + t(h_inv))

    h_xtx <- h_inv %*% xtx
    edf_total <- sum(diag(h_xtx))
    edf_spline <- sum(diag(h_xtx[-1L, -1L, drop = FALSE]))

    list(theta = theta, edf_total = edf_total, edf_spline = edf_spline, reml = reml, h_inv = h_inv)
  }

  if (!is.null(fixed_lambda)) {
    lam_star <- as.numeric(fixed_lambda)
  } else {
    grid <- seq(-6.0, 10.0, length.out = 33L)
    best_l10 <- 0.0
    best_val <- Inf
    for (l10 in grid) {
      val <- eval_lambda(10.0^l10, need_inverse = FALSE)$reml
      if (val < best_val) {
        best_val <- val
        best_l10 <- l10
      }
    }
    opt_res <- stats::optimize(
      function(l10) eval_lambda(10.0^l10, need_inverse = FALSE)$reml,
      interval = c(max(-8.0, best_l10 - 1.0), min(12.0, best_l10 + 1.0)),
      tol = 1e-8
    )
    lam_star <- 10.0^opt_res$minimum
  }

  sol <- eval_lambda(lam_star, need_inverse = TRUE)
  theta <- sol$theta
  edf_total <- sol$edf_total
  edf_spline <- sol$edf_spline
  h_inv <- sol$h_inv

  fitted <- as.numeric(x %*% theta)
  resid <- y - fitted
  rss <- sum(resid * resid)
  gcv <- as.numeric(n) * rss / ((as.numeric(n) - edf_total)^2)
  vcov_hac <- hac_bartlett_sandwich(x, resid, h_inv, edf_total, maxlags = hac_lags)
  se_hac <- sqrt(pmax(0.0, as.numeric(diag(vcov_hac))))

  b_grid <- eval_bspline_linear_extrap(SPLINE_EVAL_GRID, knots, lo, hi) %*% zc
  b_ref <- eval_bspline_linear_extrap(ref_temp_c, knots, lo, hi) %*% zc
  diff_b <- b_grid - matrix(b_ref[1L, ], nrow = length(SPLINE_EVAL_GRID), ncol = ncol(b_grid), byrow = TRUE)
  alpha <- theta[-1L]
  v_alpha <- vcov_hac[-1L, -1L, drop = FALSE]
  resp <- as.numeric(diff_b %*% alpha)
  var_resp <- rowSums((diff_b %*% v_alpha) * diff_b)
  se_resp <- sqrt(pmax(0.0, var_resp))

  curve <- lapply(seq_along(SPLINE_EVAL_GRID), function(i) {
    list(temp_c = SPLINE_EVAL_GRID[i], response_mw = resp[i], std_error = se_resp[i])
  })

  list(
    out = list(
      lambda = lam_star,
      edf_total = edf_total,
      edf_spline = edf_spline,
      rss = rss,
      gcv = gcv,
      coefficients = j_arr(theta),
      std_errors_hac_l24 = j_arr(se_hac),
      response_curve = curve
    ),
    theta = theta,
    knots = knots,
    lo = lo,
    hi = hi,
    zc = zc,
    x = x,
    fitted = fitted,
    vcov_hac = vcov_hac
  )
}

# ---------------------------------------------------------------------------
# 3. Quadratic HDD/CDD (stats::lm + sandwich::vcovHC & sandwich::NeweyWest)
# ---------------------------------------------------------------------------

build_hdd_cdd_quad_matrix <- function(temps) {
  base <- STANDARD_DEGREE_DAY_BASE_C
  hdd <- pmax(0.0, base - temps)
  cdd <- pmax(0.0, temps - base)
  cbind(1.0, hdd, hdd * hdd, cdd, cdd * cdd)
}

fit_hdd_cdd_quad_r <- function(y, temps, hac_lags = 24L) {
  base <- STANDARD_DEGREE_DAY_BASE_C
  hdd <- pmax(0.0, base - temps)
  cdd <- pmax(0.0, temps - base)
  df_mod <- data.frame(y = y, hdd = hdd, hdd2 = hdd * hdd, cdd = cdd, cdd2 = cdd * cdd)
  mod <- stats::lm(y ~ hdd + hdd2 + cdd + cdd2, data = df_mod)
  resid <- as.numeric(stats::residuals(mod))
  fitted <- as.numeric(stats::fitted(mod))
  rss <- sum(resid * resid)
  tss <- sum((y - mean(y))^2)
  r2 <- 1.0 - rss / tss
  metrics <- compute_forecast_metrics(y, fitted)

  vcov_hc1 <- sandwich::vcovHC(mod, type = "HC1")
  vcov_hac <- sandwich::NeweyWest(mod, lag = hac_lags, prewhite = FALSE, adjust = TRUE)
  se_ols <- as.numeric(summary(mod)$coefficients[, "Std. Error"])
  se_hc1 <- sqrt(pmax(0.0, as.numeric(diag(vcov_hc1))))
  se_hac <- sqrt(pmax(0.0, as.numeric(diag(vcov_hac))))

  list(
    base_heat_c = base,
    base_cool_c = base,
    rss = rss,
    r_squared = r2,
    rmse = metrics$rmse,
    mae = metrics$mae,
    mape_pct = metrics$mape_pct,
    coefficients = j_arr(as.numeric(stats::coef(mod))),
    std_errors_ols = j_arr(se_ols),
    std_errors_hc1 = j_arr(se_hc1),
    std_errors_hac_l24 = j_arr(se_hac)
  )
}

# ---------------------------------------------------------------------------
# 4. Deschenes-Greenstone (2011) temperature-bin model (stats::lm + sandwich)
# ---------------------------------------------------------------------------

fit_temperature_bins_r <- function(y, temps, hac_lags = 24L) {
  n <- length(y)
  n_bins <- length(TEMP_BIN_EDGES) + 1L
  b_idx <- findInterval(temps, TEMP_BIN_EDGES, rightmost.closed = FALSE, left.open = FALSE)
  x_no_int <- matrix(0.0, nrow = n, ncol = n_bins - 1L)
  non_ref <- which(b_idx != TEMP_BIN_REF)
  if (length(non_ref) > 0L) {
    col_idx <- ifelse(b_idx[non_ref] < TEMP_BIN_REF, b_idx[non_ref] + 1L, b_idx[non_ref])
    x_no_int[cbind(non_ref, col_idx)] <- 1.0
  }
  mod <- stats::lm(y ~ x_no_int)
  resid <- as.numeric(stats::residuals(mod))
  rss <- sum(resid * resid)
  tss <- sum((y - mean(y))^2)
  r2 <- 1.0 - rss / tss
  se_ols <- as.numeric(summary(mod)$coefficients[, "Std. Error"])
  vcov_hac <- sandwich::NeweyWest(mod, lag = hac_lags, prewhite = FALSE, adjust = TRUE)
  se_hac <- sqrt(pmax(0.0, as.numeric(diag(vcov_hac))))

  list(
    rss = rss,
    r_squared = r2,
    coefficients = j_arr(as.numeric(stats::coef(mod))),
    std_errors_ols = j_arr(se_ols),
    std_errors_hac_l24 = j_arr(se_hac)
  )
}

# ---------------------------------------------------------------------------
# 5. Multi-quantile Pinball regression (Frisch-Newton Mehrotra IPM)
# ---------------------------------------------------------------------------

max_step_len <- function(vec, dvec) {
  neg <- which(dvec < 0.0)
  if (length(neg) == 0L) return(1.0)
  min(1.0, min(-vec[neg] / dvec[neg]))
}

chol_solve_upper <- function(r_chol, b) {
  backsolve(r_chol, backsolve(r_chol, b, transpose = TRUE))
}

solve_quantile_fn_r <- function(x, y, q, tol = 1e-12, max_iter = 100L) {
  n <- nrow(x)
  p <- ncol(x)
  scales <- sqrt(colSums(x * x))
  nz <- which(scales > 0.0)
  xs <- matrix(0.0, nrow = n, ncol = p)
  xs[, nz] <- sweep(x[, nz, drop = FALSE], 2L, scales[nz], "/")

  y_scale <- max(abs(y))
  if (y_scale == 0.0) y_scale <- 1.0
  ys <- y / y_scale

  # Strictly interior start from scaled OLS residuals.
  ols_fit <- stats::lm.fit(xs[, nz, drop = FALSE], ys)
  beta <- numeric(p)
  b_init <- ols_fit$coefficients
  b_init[is.na(b_init)] <- 0.0
  beta[nz] <- b_init

  r0 <- ys - as.numeric(xs %*% beta)
  u <- pmax(r0, 0.0) + 0.05
  v <- pmax(-r0, 0.0) + 0.05
  d <- rep(1.0 - q, n)
  s <- rep(q, n)
  rhs_d <- (1.0 - q) * colSums(xs)
  eta <- 0.99995
  rel_gap <- Inf
  converged <- FALSE
  y_norm_denom <- 1.0 + max(abs(ys))
  rd_norm_denom <- 1.0 + max(abs(rhs_d))

  for (it in seq_len(max_iter)) {
    xb <- as.numeric(xs %*% beta)
    rd <- rhs_d - as.numeric(crossprod(xs, d))
    rp <- ys - xb - u + v
    gap <- sum(d * v + s * u)
    dual_obj <- sum(ys * d)
    rel_gap <- gap / (1.0 + abs(dual_obj))
    p_inf <- max(abs(rp)) / y_norm_denom
    d_inf <- max(abs(rd)) / rd_norm_denom
    if (rel_gap < tol && p_inf < tol && d_inf < tol) {
      converged <- TRUE
      break
    }

    mu <- gap / (2.0 * as.numeric(n))
    w <- 1.0 / (v / d + u / s)
    w <- pmin(pmax(w, 1e-30), 1e30)
    xw <- xs * w
    a_mat <- crossprod(xs, xw)
    a_mat <- 0.5 * (a_mat + t(a_mat))
    r_chol <- tryCatch(
      chol(a_mat),
      error = function(e) {
        d_max <- max(diag(a_mat), 1.0)
        chol(a_mat + diag(1e-12 * d_max, nrow = p, ncol = p))
      }
    )

    # Affine-scaling predictor step.
    res_cur <- ys - xb
    db_aff <- chol_solve_upper(r_chol, as.numeric(crossprod(xw, res_cur)) - rd)
    dd_aff <- w * (res_cur - as.numeric(xs %*% db_aff))
    ds_aff <- -dd_aff
    dv_aff <- -v - (v / d) * dd_aff
    du_aff <- -u - (u / s) * ds_aff

    ap_aff <- min(max_step_len(u, du_aff), max_step_len(v, dv_aff))
    ad_aff <- min(max_step_len(d, dd_aff), max_step_len(s, ds_aff))
    mu_aff <- (sum((d + ad_aff * dd_aff) * (v + ap_aff * dv_aff)) +
               sum((s + ad_aff * ds_aff) * (u + ap_aff * du_aff))) / (2.0 * as.numeric(n))
    sigma <- if (mu > 0.0) (mu_aff / mu)^3 else 0.0
    sigma <- min(max(sigma, 0.0), 1.0)

    # Mehrotra corrector + centering step (reuses the same Cholesky factor).
    cv <- (sigma * mu - dd_aff * dv_aff) / d
    cu <- (sigma * mu - ds_aff * du_aff) / s
    xi <- res_cur + cv - cu
    db <- chol_solve_upper(r_chol, as.numeric(crossprod(xw, xi)) - rd)
    dd <- w * (xi - as.numeric(xs %*% db))
    ds <- -dd
    dv <- -v + cv - (v / d) * dd
    du <- -u + cu - (u / s) * ds

    ap <- min(1.0, eta * min(max_step_len(u, du), max_step_len(v, dv)))
    ad <- min(1.0, eta * min(max_step_len(d, dd), max_step_len(s, ds)))
    beta <- beta + ap * db
    u <- u + ap * du
    v <- v + ap * dv
    d <- d + ad * dd
    s <- s + ad * ds
  }

  beta_orig <- numeric(p)
  beta_orig[nz] <- beta[nz] * y_scale / scales[nz]
  resid <- y - as.numeric(x %*% beta_orig)
  loss <- mean(ifelse(resid >= 0.0, q * resid, (q - 1.0) * resid))

  list(
    quantile = as.numeric(q),
    coefficients = j_arr(beta_orig),
    beta_vec = beta_orig,
    pinball_loss = loss,
    duality_gap = rel_gap,
    converged = converged
  )
}

fit_multi_quantile_r <- function(x, y, quantiles, tol = 1e-12, max_iter = 100L) {
  n <- nrow(x)
  m <- length(quantiles)
  fits <- lapply(quantiles, function(q) solve_quantile_fn_r(x, y, q, tol = tol, max_iter = max_iter))
  pred_mat <- matrix(0.0, nrow = n, ncol = m)
  for (j in seq_len(m)) {
    pred_mat[, j] <- as.numeric(x %*% fits[[j]]$beta_vec)
  }
  diffs <- pred_mat[, -1L, drop = FALSE] - pred_mat[, -m, drop = FALSE]
  raw_crossings <- as.integer(sum(rowSums(diffs < -1e-12) > 0L))

  sorted_mat <- if (raw_crossings > 0L) t(apply(pred_mat, 1L, sort)) else pred_mat
  pl_vec <- numeric(m)
  for (j in seq_len(m)) {
    qj <- quantiles[j]
    rj <- y - sorted_mat[, j]
    pl_vec[j] <- mean(ifelse(rj >= 0.0, qj * rj, (qj - 1.0) * rj))
  }
  mean_pl <- mean(pl_vec)

  q_out <- lapply(fits, function(f) {
    list(
      quantile = f$quantile,
      coefficients = f$coefficients,
      pinball_loss = f$pinball_loss,
      duality_gap = f$duality_gap,
      converged = f$converged
    )
  })

  list(
    mean_pinball_loss = mean_pl,
    crps_approx = 2.0 * mean_pl,
    raw_crossing_count = raw_crossings,
    quantiles = q_out
  )
}

# ---------------------------------------------------------------------------
# 6. Taylor (2003) multiplicative DSHW (no trend, AR(1) residual adjustment)
# ---------------------------------------------------------------------------

run_dshw_fixed_r <- function(y, params = DSHW_FIXED_PARAMS, s1 = 24L, s2 = 168L, horizon = 24L) {
  n <- length(y)
  alpha <- unname(params["alpha"])
  delta <- unname(params["delta"])
  omega <- unname(params["omega"])
  phi <- unname(params["phi"])

  level <- mean(y[seq_len(s2)])
  n_days <- (2L * s2) %/% s1
  blocks <- matrix(y[seq_len(2L * s2)], nrow = s1, ncol = n_days)
  day_means <- colMeans(blocks)
  intraday <- rowMeans(sweep(blocks, 2L, day_means, "/"))
  intraday <- intraday / mean(intraday)

  y_bar <- 0.5 * (y[seq_len(s2)] + y[(s2 + 1L):(2L * s2)])
  intraweek <- y_bar / (level * intraday[((seq_len(s2) - 1L) %% s1) + 1L])
  intraweek <- intraweek / mean(intraweek)

  d_buf <- intraday
  w_buf <- intraweek
  fitted <- numeric(n)
  e_raw_prev <- 0.0
  one_m_alpha <- 1.0 - alpha
  one_m_delta <- 1.0 - delta
  one_m_omega <- 1.0 - omega

  i1 <- 1L
  i2 <- 1L
  for (t in seq_len(n)) {
    yt <- y[t]
    d_prev <- d_buf[i1]
    w_prev <- w_buf[i2]
    dw <- d_prev * w_prev
    base_pred <- level * dw
    fitted[t] <- base_pred + phi * e_raw_prev
    e_raw_prev <- yt - base_pred
    level <- alpha * (yt / dw) + one_m_alpha * level
    d_buf[i1] <- delta * (yt / (level * w_prev)) + one_m_delta * d_prev
    w_buf[i2] <- omega * (yt / (level * d_prev)) + one_m_omega * w_prev
    if (i1 == s1) i1 <- 1L else i1 <- i1 + 1L
    if (i2 == s2) i2 <- 1L else i2 <- i2 + 1L
  }

  metrics <- compute_forecast_metrics(y, fitted)
  d_idx <- ((i1 - 1L + (seq_len(horizon) - 1L)) %% s1) + 1L
  w_idx <- ((i2 - 1L + (seq_len(horizon) - 1L)) %% s2) + 1L
  fc <- level * d_buf[d_idx] * w_buf[w_idx] + (phi^seq_len(horizon)) * e_raw_prev

  list(
    sse = metrics$rss,
    rmse = metrics$rmse,
    mae = metrics$mae,
    mape_pct = metrics$mape_pct,
    forecast_24h = j_arr(fc)
  )
}

# ---------------------------------------------------------------------------
# 7. CMIP6 warming & extreme-heat stress projections
# ---------------------------------------------------------------------------

standard_twenty_scenarios <- function(hot_p90) {
  scens <- list()
  idx <- 1L
  for (step in seq_len(10L)) {
    delta <- step * 0.5
    ssp <- if (delta <= 1.5) "SSP1-2.6" else if (delta <= 3.0) "SSP2-4.5" else "SSP5-8.5"
    scens[[idx]] <- list(
      name = sprintf("Uniform +%.1fC", delta),
      ssp = ssp,
      kind = "uniform",
      params = c(delta)
    )
    idx <- idx + 1L
  }
  seas_defs <- list(
    list(1.5, "SSP1-2.6"), list(2.0, "SSP2-4.5"), list(2.5, "SSP2-4.5"),
    list(3.5, "SSP3-7.0"), list(4.0, "SSP5-8.5")
  )
  for (sd in seas_defs) {
    delta <- sd[[1L]]
    scens[[idx]] <- list(
      name = sprintf("Summer-Peak +%.1fC", delta),
      ssp = sd[[2L]],
      kind = "seasonal",
      params = c(0.85 * delta, 0.95 * delta, 1.25 * delta, 0.95 * delta, 0.20 * delta, 15.0)
    )
    idx <- idx + 1L
  }
  ext_defs <- list(
    list(1.5, 1.15, "SSP1-2.6"), list(2.5, 1.25, "SSP2-4.5"),
    list(3.0, 1.30, "SSP3-7.0"), list(4.0, 1.40, "SSP5-8.5"),
    list(4.5, 1.50, "SSP5-8.5")
  )
  for (ed in ext_defs) {
    delta <- ed[[1L]]
    scale <- ed[[2L]]
    scens[[idx]] <- list(
      name = sprintf("Extreme-Heat +%.1fC (x%.2f tail)", delta, scale),
      ssp = ed[[3L]],
      kind = "extreme",
      params = c(delta, scale, hot_p90)
    )
    idx <- idx + 1L
  }
  scens
}

apply_warming_temps <- function(temps, months, hours, kind, params) {
  if (kind == "uniform") {
    return(temps + params[1L])
  }
  if (kind == "seasonal") {
    wc <- params[1L]; spc <- params[2L]; suc <- params[3L]
    auc <- params[4L]; amp <- params[5L]; peak_hr <- params[6L]
    season_shift <- ifelse(
      months %in% c(12L, 1L, 2L), wc,
      ifelse(months %in% c(3L, 4L, 5L), spc,
             ifelse(months %in% c(6L, 7L, 8L), suc, auc))
    )
    angle <- 2.0 * pi * (as.numeric(hours) - peak_hr) / 24.0
    return(temps + season_shift + amp * cos(angle))
  }
  if (kind == "extreme") {
    return(temps + params[1L] + (params[2L] - 1.0) * pmax(0.0, temps - params[3L]))
  }
  stop(paste("Unknown scenario kind:", kind))
}

run_cmip6_spline_stress <- function(sp_fit, dt, twenty_scenarios = FALSE, n_kr_draws = 0L, seed = 20261228L) {
  temps <- as.numeric(dt$temp_c)
  months <- as.integer(dt$month)
  hours <- as.integer(dt$hour)
  n <- length(temps)

  theta <- sp_fit$theta
  base_pred <- sp_fit$fitted
  base_energy <- sum(base_pred)
  base_peak <- max(base_pred)
  base_q95 <- as.numeric(stats::quantile(base_pred, probs = 0.95, type = 7, names = FALSE))
  base_q99 <- as.numeric(stats::quantile(base_pred, probs = 0.99, type = 7, names = FALSE))
  cap_thr <- base_q99

  scens <- if (twenty_scenarios) {
    hot_p90 <- as.numeric(stats::quantile(temps, probs = 0.90, type = 7, names = FALSE))
    standard_twenty_scenarios(hot_p90)
  } else {
    CORE_SCENARIOS
  }

  theta_draws_t <- NULL
  if (n_kr_draws > 0L) {
    set.seed(seed)
    psd <- symmetric_psd_sqrt_factor(sp_fit$vcov_hac, rel_tol = 1e-12)
    r_fac <- psd$r_fac
    z <- matrix(stats::rnorm(n_kr_draws * nrow(r_fac)), nrow = n_kr_draws, ncol = nrow(r_fac))
    theta_draws <- sweep(z %*% r_fac, 2L, theta, "+")
    theta_draws_t <- t(theta_draws)
    base_mat <- sp_fit$x %*% theta_draws_t
    base_max_draws <- apply(base_mat, 2L, max)
    base_q_draws <- apply(base_mat, 2L, stats::quantile, probs = c(0.95, 0.99), type = 7, names = FALSE)
  }

  impacts <- vector("list", length(scens))
  for (i in seq_along(scens)) {
    sc <- scens[[i]]
    t_stress <- apply_warming_temps(temps, months, hours, sc$kind, sc$params)
    b_stress <- eval_bspline_linear_extrap(t_stress, sp_fit$knots, sp_fit$lo, sp_fit$hi) %*% sp_fit$zc
    x_stress <- cbind(1.0, b_stress)
    s_pred <- as.numeric(x_stress %*% theta)

    d_energy <- sum(s_pred - base_pred)
    d_peak <- max(s_pred) - base_peak
    d_q95 <- as.numeric(stats::quantile(s_pred, probs = 0.95, type = 7, names = FALSE)) - base_q95
    d_q99 <- as.numeric(stats::quantile(s_pred, probs = 0.99, type = 7, names = FALSE)) - base_q99
    exc_hours <- as.integer(sum(s_pred > cap_thr))

    if (!is.null(theta_draws_t)) {
      # Analytical HAC delta-method SE for aggregate energy change (matches Rust climate.rs).
      sum_d <- colSums(x_stress - sp_fit$x)
      var_e <- as.numeric(crossprod(sum_d, sp_fit$vcov_hac %*% sum_d))
      invisible(sqrt(max(0.0, var_e)))
      # Krinsky-Robb simulation matching Rust (peak, peak_pct, q95, q99 SD & 95% CIs).
      stress_mat <- x_stress %*% theta_draws_t
      stress_max_draws <- apply(stress_mat, 2L, max)
      stress_q_draws <- apply(stress_mat, 2L, stats::quantile, probs = c(0.95, 0.99), type = 7, names = FALSE)
      d_peak_draws <- stress_max_draws - base_max_draws
      d_peak_pct_draws <- 100.0 * d_peak_draws / ifelse(abs(base_max_draws) > 1e-15, base_max_draws, 1.0)
      d_q95_draws <- stress_q_draws[1L, ] - base_q_draws[1L, ]
      d_q99_draws <- stress_q_draws[2L, ] - base_q_draws[2L, ]
      for (arr in list(d_peak_draws, d_peak_pct_draws, d_q95_draws, d_q99_draws)) {
        invisible(stats::sd(arr))
        invisible(stats::quantile(arr, probs = c(0.025, 0.975), type = 7, names = FALSE))
      }
    }

    impacts[[i]] <- list(
      scenario = sc$name,
      delta_energy_mwh = d_energy,
      delta_energy_pct = 100.0 * d_energy / base_energy,
      delta_peak_mw = d_peak,
      delta_peak_pct = 100.0 * d_peak / base_peak,
      delta_q95_mw = d_q95,
      delta_q99_mw = d_q99,
      exceedance_hours = exc_hours
    )
  }

  list(
    baseline_energy_mwh = base_energy,
    baseline_peak_mw = base_peak,
    impacts = impacts
  )
}

# ---------------------------------------------------------------------------
# Parity & benchmark runners
# ---------------------------------------------------------------------------

run_parity_hourly <- function(csv_path) {
  t0 <- proc.time()[["elapsed"]]
  dt <- load_hourly_dt(csv_path)
  y <- as.numeric(dt$load_mw)
  temps <- as.numeric(dt$temp_c)

  x_th <- build_tao_hong_vanilla_design(dt)
  th_out <- fit_ols_scaled(x_th, y, hac_lags = 24L, need_hc1 = TRUE)

  sp_fit <- fit_penalized_spline_r(
    y, temps, knot_mode = "uniform", n_interior = 5L,
    fixed_lambda = 10.0, ref_temp_c = 18.0, hac_lags = 24L
  )

  hdd_out <- fit_hdd_cdd_quad_r(y, temps, hac_lags = 24L)
  tb_out <- fit_temperature_bins_r(y, temps, hac_lags = 24L)
  x_hdd <- build_hdd_cdd_quad_matrix(temps)
  q_out <- fit_multi_quantile_r(x_hdd, y, PARITY_QUANTILES, tol = 1e-13, max_iter = 120L)
  dshw_out <- if (length(y) >= 336L) run_dshw_fixed_r(y) else NULL
  cmip6_out <- run_cmip6_spline_stress(sp_fit, dt, twenty_scenarios = FALSE, n_kr_draws = 0L)

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  list(
    metrics = list(
      dataset_kind = "hourly_load_temp",
      source = as.character(csv_path),
      n_obs = as.integer(length(y)),
      elapsed_ms = elapsed_ms,
      tao_hong_vanilla = th_out,
      penalized_spline_fixed = sp_fit$out,
      hdd_cdd_quadratic = hdd_out,
      temperature_bins = tb_out,
      multi_quantile_pinball = q_out,
      dshw_fixed = dshw_out,
      cmip6_point_stress = cmip6_out
    ),
    elapsed_ms = elapsed_ms
  )
}

run_bench_hourly_once <- function(dt) {
  t_total <- proc.time()[["elapsed"]]
  y <- as.numeric(dt$load_mw)
  temps <- as.numeric(dt$temp_c)

  t0 <- proc.time()[["elapsed"]]
  x_th <- build_tao_hong_vanilla_design(dt)
  th <- fit_ols_scaled(x_th, y, hac_lags = 24L, need_hc1 = FALSE)
  tao_hong_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t1 <- proc.time()[["elapsed"]]
  sp_fit <- fit_penalized_spline_r(
    y, temps, knot_mode = "quantile", n_interior = 8L,
    fixed_lambda = NULL, ref_temp_c = 18.0, hac_lags = 24L
  )
  spline_ms <- (proc.time()[["elapsed"]] - t1) * 1000.0

  t2 <- proc.time()[["elapsed"]]
  x_hdd <- build_hdd_cdd_quad_matrix(temps)
  q_fit <- fit_multi_quantile_r(x_hdd, y, BENCH_QUANTILES, tol = 1e-10, max_iter = 100L)
  quantile_19_ms <- (proc.time()[["elapsed"]] - t2) * 1000.0

  t3 <- proc.time()[["elapsed"]]
  cmip6_rep <- run_cmip6_spline_stress(sp_fit, dt, twenty_scenarios = TRUE, n_kr_draws = 200L)
  cmip6_20_ms <- (proc.time()[["elapsed"]] - t3) * 1000.0

  t4 <- proc.time()[["elapsed"]]
  dshw_mape <- if (length(y) >= 336L) run_dshw_fixed_r(y)$mape_pct else 0.0
  dshw_ms <- (proc.time()[["elapsed"]] - t4) * 1000.0

  total_ms <- (proc.time()[["elapsed"]] - t_total) * 1000.0
  max_delta_peak <- max(vapply(cmip6_rep$impacts, function(imp) imp$delta_peak_mw, numeric(1L)))

  list(
    total_ms = total_ms,
    components = c(
      tao_hong_285_hac = tao_hong_ms,
      penalized_spline_reml = spline_ms,
      multi_quantile_19 = quantile_19_ms,
      cmip6_20_scenarios_kr200 = cmip6_20_ms,
      dshw_filter = dshw_ms
    ),
    estimates = list(
      tao_hong_r_squared = th$r_squared,
      tao_hong_rmse_mw = th$rmse,
      tao_hong_mape_pct = th$mape_pct,
      spline_lambda = sp_fit$out$lambda,
      spline_edf = sp_fit$out$edf_total,
      mean_pinball_loss_19q = q_fit$mean_pinball_loss,
      cmip6_max_delta_peak_mw = max_delta_peak,
      dshw_mape_pct = dshw_mape
    )
  )
}

main <- function() {
  repo_root <- resolve_repo_root()
  parity_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_csv <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  out_json <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_csv)) stop(paste("Missing:", parity_csv))
  if (!file.exists(scale_csv)) stop(paste("Missing:", scale_csv))

  cat(sprintf("[R] %s\n", R.version.string))
  cat(sprintf("[R] Running parity on %s ...\n", parity_csv))
  parity_res <- run_parity_hourly(parity_csv)
  cat(sprintf("  parity done in %.1f ms (n=%d)\n", parity_res$elapsed_ms, parity_res$metrics$n_obs))

  cat(sprintf("[R] Loading %s ...\n", scale_csv))
  scale_dt <- load_hourly_dt(scale_csv)
  scale_n <- as.integer(nrow(scale_dt))

  # Run 3 timed iterations on scale.csv, capping to 1 if first run > 15s (total < 60s).
  cat(sprintf("[R] Running scale benchmark on %s (n=%d) ...\n", scale_csv, scale_n))
  scale_runs <- list()
  t_s1 <- proc.time()[["elapsed"]]
  r1 <- run_bench_hourly_once(scale_dt)
  ms1 <- (proc.time()[["elapsed"]] - t_s1) * 1000.0
  scale_runs[[1L]] <- r1
  scale_runs_ms <- c(ms1)
  cat(sprintf("  run 1: %.1f ms\n", ms1))

  if (ms1 <= 15000.0) {
    for (rep_i in 2L:3L) {
      if (sum(scale_runs_ms) >= 45000.0) break
      t_sr <- proc.time()[["elapsed"]]
      rr <- run_bench_hourly_once(scale_dt)
      msr <- (proc.time()[["elapsed"]] - t_sr) * 1000.0
      scale_runs[[length(scale_runs) + 1L]] <- rr
      scale_runs_ms <- c(scale_runs_ms, msr)
      cat(sprintf("  run %d: %.1f ms\n", rep_i, msr))
    }
  } else {
    cat("  run 1 exceeded 15,000 ms; capping at 1 iteration to keep runtime <60s.\n")
  }

  scale_ms_median <- stats::median(scale_runs_ms)
  comp_names <- names(scale_runs[[1L]]$components)
  comp_med <- list()
  for (cn in comp_names) {
    comp_med[[cn]] <- stats::median(vapply(scale_runs, function(r) unname(r$components[cn]), numeric(1L)))
  }

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    packages = list(
      data.table = as.character(utils::packageVersion("data.table")),
      sandwich = as.character(utils::packageVersion("sandwich")),
      splines = as.character(utils::packageVersion("splines"))
    ),
    parity_metrics = parity_res$metrics,
    parity_ms = parity_res$elapsed_ms,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = j_arr(scale_runs_ms),
    scale_n = scale_n,
    scale_component_ms = comp_med,
    scale_estimates = scale_runs[[length(scale_runs)]]$estimates
  )

  json_text <- to_json(payload)
  writeLines(paste0(json_text, "\n"), con = out_json, sep = "", useBytes = TRUE)
  cat(sprintf(
    "[ok] Wrote %s (parity=%.1f ms, scale_median=%.1f ms across %d run(s), n=%d)\n",
    out_json, parity_res$elapsed_ms, scale_ms_median, length(scale_runs_ms), scale_n
  ))
}

main()
