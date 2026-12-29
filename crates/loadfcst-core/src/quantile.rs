//! Multi-quantile Pinball-Loss load forecasting (`q = 0.05..0.95`) via Frisch-Newton
//! primal-dual interior-point LP (Portnoy & Koenker 1997) and Huber-smoothed penalized solvers,
//! with monotone non-crossing rearrangement (Chernozhukov, Fernandez-Val & Galichon 2010).

use crate::cov::{
    is_symmetric_psd, kernel_weight, rule_of_thumb_bandwidth, student_t_two_sided_p_value,
    CovarianceEstimate, KernelType,
};
use crate::error::{LoadfcstError, Result};
use crate::linalg::{
    cholesky_into, dot_product, empirical_quantile_type7, fast_axpy_4x, fast_dot_4x,
    fast_dual_axpy_4x, neumaier_add_step, neumaier_sum, normal_inv_cdf, normal_pdf, qr_pivoted,
    resolve_thread_count, solve_ols_qr, CholeskyDecomposition, Matrix, F64_EPS,
};
use crate::metrics::{
    compute_pinball_summary, compute_winkler_summary, pinball_loss_scalar, PinballSummary,
    WinklerSummary,
};

/// Optimization solver for quantile regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantileSolver {
    /// Exact Mehrotra predictor-corrector Frisch-Newton primal-dual IPM for bounded dual LP.
    FrischNewtonIpm,
    /// Huber-smoothed check-loss continuation IRLS/Newton (supports quadratic roughness penalty).
    HuberSmoothedIrls,
}

/// Post-processing method to eliminate quantile crossing across `q_1 < ... < q_M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonCrossingMethod {
    /// Leave raw per-quantile predictions unmodified.
    None,
    /// Order-statistic sorting rearrangement (Chernozhukov, Fernandez-Val & Galichon 2010).
    Rearrangement,
    /// Pool Adjacent Violators Algorithm (isotonic `L2` projection).
    IsotonicPava,
}

/// Configuration for multi-quantile Pinball-Loss load forecasting.
#[derive(Debug, Clone)]
pub struct QuantileConfig {
    /// Strictly increasing target quantile levels in `(0, 1)` (default: `0.05, 0.10, ..., 0.95`).
    pub quantiles: Vec<f64>,
    /// Underlying quantile regression solver.
    pub solver: QuantileSolver,
    /// Non-crossing post-processing method.
    pub non_crossing: NonCrossingMethod,
    /// Optional `L2` / spline roughness regularization strength (`0.0` = unpenalized exact LP).
    pub penalty_lambda: f64,
    /// Relative duality gap / gradient convergence tolerance (default: `1e-10`).
    pub tol: f64,
    /// Maximum interior-point or IRLS iterations per quantile.
    pub max_iter: usize,
    /// Number of parallel worker threads across quantiles (`std::thread::scope`).
    pub n_threads: usize,
}

impl Default for QuantileConfig {
    fn default() -> Self {
        let quantiles = (1..=19).map(|k| (k as f64) * 0.05).collect();
        Self {
            quantiles,
            solver: QuantileSolver::FrischNewtonIpm,
            non_crossing: NonCrossingMethod::Rearrangement,
            penalty_lambda: 0.0,
            tol: 1e-10,
            max_iter: 100,
            n_threads: 1,
        }
    }
}

impl QuantileConfig {
    /// Validates quantile grid monotonicity, tolerances, and penalty settings.
    pub fn validate(&self) -> Result<()> {
        if self.quantiles.is_empty() {
            return Err(LoadfcstError::InvalidParameter {
                name: "quantiles".to_string(),
                reason: "quantile grid cannot be empty".to_string(),
            });
        }
        let mut prev = 0.0_f64;
        for &q in &self.quantiles {
            if !q.is_finite() || !(q > 0.0 && q < 1.0) || q <= prev {
                return Err(LoadfcstError::InvalidQuantile { value: q });
            }
            prev = q;
        }
        if self.penalty_lambda < 0.0 || !self.penalty_lambda.is_finite() {
            return Err(LoadfcstError::InvalidParameter {
                name: "penalty_lambda".to_string(),
                reason: "penalty_lambda must be finite and >= 0".to_string(),
            });
        }
        if self.tol <= 0.0 || !self.tol.is_finite() {
            return Err(LoadfcstError::InvalidParameter {
                name: "tol".to_string(),
                reason: "tol must be finite and > 0".to_string(),
            });
        }
        if self.max_iter == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "max_iter".to_string(),
                reason: "max_iter must be >= 1".to_string(),
            });
        }
        Ok(())
    }
}

/// Fitted linear or penalized quantile regression at a single quantile level `q`.
#[derive(Debug, Clone)]
pub struct QuantileRegressionFit {
    /// Target quantile level `q in (0, 1)`.
    pub quantile: f64,
    /// Estimated coefficient vector `beta_hat(q)` of length `p`.
    pub coefficients: Vec<f64>,
    /// In-sample average pinball loss `PL(q)`.
    pub pinball_loss: f64,
    /// Final duality gap (IPM) or gradient infinity norm (Huber IRLS).
    pub duality_gap: f64,
    /// Number of solver iterations taken.
    pub iterations: usize,
    /// Whether the solver met the configured tolerance.
    pub converged: bool,
}

/// Collection of fitted quantile regressions across `q_1 < ... < q_M`.
#[derive(Debug, Clone)]
pub struct MultiQuantileFit {
    /// Configuration used.
    pub config: QuantileConfig,
    /// Individual fitted models aligned with `config.quantiles`.
    pub fits: Vec<QuantileRegressionFit>,
    /// In-sample multi-quantile pinball evaluation (after non-crossing treatment).
    pub in_sample_pinball: PinballSummary,
    /// Number of observations where raw quantiles exhibited at least one crossing before adjustment.
    pub raw_crossing_count: usize,
}

/// Out-of-sample or counterfactual multi-quantile predictions.
#[derive(Debug, Clone)]
pub struct MultiQuantileForecast {
    /// Target quantile levels `q_1 < ... < q_M`.
    pub quantiles: Vec<f64>,
    /// Predicted quantile matrix `predictions[t][m]` (post non-crossing treatment).
    pub predictions: Vec<Vec<f64>>,
    /// Number of forecast rows that required crossing rearrangement.
    pub crossing_rows_fixed: usize,
}

impl MultiQuantileForecast {
    /// Evaluates multi-quantile pinball loss against realized outcomes `actual`.
    pub fn evaluate_pinball(&self, actual: &[f64]) -> Result<PinballSummary> {
        compute_pinball_summary(actual, &self.quantiles, &self.predictions)
    }

    /// Evaluates Winkler score for the central prediction interval formed by quantile indices
    /// `(lower_idx, upper_idx)` at nominal significance `alpha`.
    pub fn evaluate_winkler(
        &self,
        actual: &[f64],
        lower_idx: usize,
        upper_idx: usize,
        alpha: f64,
    ) -> Result<WinklerSummary> {
        if lower_idx >= self.quantiles.len()
            || upper_idx >= self.quantiles.len()
            || lower_idx >= upper_idx
        {
            return Err(LoadfcstError::InvalidParameter {
                name: "quantile_indices".to_string(),
                reason: format!(
                    "expected 0 <= lower_idx < upper_idx < {}, got ({lower_idx}, {upper_idx})",
                    self.quantiles.len()
                ),
            });
        }
        let lower: Vec<f64> = self.predictions.iter().map(|row| row[lower_idx]).collect();
        let upper: Vec<f64> = self.predictions.iter().map(|row| row[upper_idx]).collect();
        compute_winkler_summary(actual, &lower, &upper, alpha)
    }
}

/// Stateless namespace for single- and multi-quantile Pinball-Loss regression.
pub struct QuantileModel;

impl QuantileModel {
    /// Fits a single quantile regression `q` on design matrix `X` and response `y`.
    pub fn fit_single(
        x: &Matrix,
        y: &[f64],
        quantile: f64,
        penalty: Option<&Matrix>,
        config: &QuantileConfig,
    ) -> Result<QuantileRegressionFit> {
        if !(quantile > 0.0 && quantile < 1.0) || !quantile.is_finite() {
            return Err(LoadfcstError::InvalidQuantile { value: quantile });
        }
        if x.rows() != y.len() {
            return Err(LoadfcstError::DimensionMismatch {
                context: "QuantileModel::fit_single".to_string(),
                expected: format!("y length {}", x.rows()),
                actual: format!("y length {}", y.len()),
            });
        }
        if x.rows() <= x.cols() {
            return Err(LoadfcstError::InsufficientObservations {
                required: x.cols() + 1,
                actual: x.rows(),
            });
        }
        x.validate_finite("QuantileModel::fit_single(X)")?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(LoadfcstError::NonFiniteValue {
                context: "QuantileModel::fit_single(y)".to_string(),
            });
        }
        if let Some(p_mat) = penalty {
            if p_mat.rows() != x.cols() || p_mat.cols() != x.cols() {
                return Err(LoadfcstError::DimensionMismatch {
                    context: "QuantileModel::fit_single(penalty)".to_string(),
                    expected: format!("{}x{}", x.cols(), x.cols()),
                    actual: format!("{}x{}", p_mat.rows(), p_mat.cols()),
                });
            }
            p_mat.validate_finite("QuantileModel::fit_single(penalty)")?;
        }

        let use_huber = config.solver == QuantileSolver::HuberSmoothedIrls
            || (config.penalty_lambda > 0.0 && penalty.is_some());
        if use_huber {
            fit_single_huber_irls(x, y, quantile, penalty, config)
        } else {
            let prep = prepare_frisch_newton_design(x, y)?;
            fit_single_frisch_newton_prepared(x, y, &prep, quantile, config)
        }
    }

    /// Fits all configured quantiles in parallel using `std::thread::scope`, sharing the
    /// scaled full-rank QR basis and OLS warm start across all quantiles.
    pub fn fit_multi(
        x: &Matrix,
        y: &[f64],
        penalty: Option<&Matrix>,
        config: &QuantileConfig,
    ) -> Result<MultiQuantileFit> {
        config.validate()?;
        if x.rows() != y.len() {
            return Err(LoadfcstError::DimensionMismatch {
                context: "QuantileModel::fit_multi".to_string(),
                expected: format!("y length {}", x.rows()),
                actual: format!("y length {}", y.len()),
            });
        }
        if x.rows() <= x.cols() {
            return Err(LoadfcstError::InsufficientObservations {
                required: x.cols() + 1,
                actual: x.rows(),
            });
        }
        x.validate_finite("QuantileModel::fit_multi(X)")?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(LoadfcstError::NonFiniteValue {
                context: "QuantileModel::fit_multi(y)".to_string(),
            });
        }

        let use_huber = config.solver == QuantileSolver::HuberSmoothedIrls
            || (config.penalty_lambda > 0.0 && penalty.is_some());
        let prep_fn = if use_huber {
            None
        } else {
            Some(prepare_frisch_newton_design(x, y)?)
        };

        let m_q = config.quantiles.len();
        let workers = resolve_thread_count(config.n_threads).min(m_q);

        let solve_one = |q: f64| -> Result<QuantileRegressionFit> {
            if let Some(ref prep) = prep_fn {
                fit_single_frisch_newton_prepared(x, y, prep, q, config)
            } else {
                Self::fit_single(x, y, q, penalty, config)
            }
        };

        let fits: Vec<QuantileRegressionFit> = if workers <= 1 {
            let mut out = Vec::with_capacity(m_q);
            for &q in &config.quantiles {
                out.push(solve_one(q)?);
            }
            out
        } else {
            let chunk = m_q.div_ceil(workers);
            let chunk_results: Vec<Result<Vec<QuantileRegressionFit>>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for slice in config.quantiles.chunks(chunk) {
                    let solve_ref = &solve_one;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(slice.len());
                        for &q in slice {
                            local.push(solve_ref(q)?);
                        }
                        Ok(local)
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    match h.join() {
                        Ok(res) => out.push(res),
                        Err(_) => out.push(Err(LoadfcstError::InvalidParameter {
                            name: "n_threads".to_string(),
                            reason: "worker thread panicked in QuantileModel::fit_multi"
                                .to_string(),
                        })),
                    }
                }
                out
            });
            let mut flat = Vec::with_capacity(m_q);
            for res in chunk_results {
                flat.extend(res?);
            }
            flat
        };

        let n = x.rows();
        let mut raw_preds: Vec<Vec<f64>> = vec![vec![0.0; m_q]; n];
        let mut pred_col = vec![0.0_f64; n];
        for (m, fit) in fits.iter().enumerate() {
            x.matvec_fast_into(&fit.coefficients, &mut pred_col)?;
            for t in 0..n {
                raw_preds[t][m] = pred_col[t];
            }
        }

        let mut raw_crossing_count = 0_usize;
        for row in &mut raw_preds {
            if is_row_crossed_tol(row, 1e-12) {
                raw_crossing_count += 1;
            }
            let _ = Self::enforce_non_crossing_row(row, config.non_crossing)?;
        }

        let in_sample_pinball = compute_pinball_summary(y, &config.quantiles, &raw_preds)?;
        Ok(MultiQuantileFit {
            config: config.clone(),
            fits,
            in_sample_pinball,
            raw_crossing_count,
        })
    }

    /// Predicts all quantiles on new design matrix `x_new` and enforces configured non-crossing rule.
    pub fn predict(fit: &MultiQuantileFit, x_new: &Matrix) -> Result<MultiQuantileForecast> {
        let n = x_new.rows();
        if n == 0 {
            return Err(LoadfcstError::InsufficientObservations {
                required: 1,
                actual: 0,
            });
        }
        let m_q = fit.fits.len();
        if m_q == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "fits".to_string(),
                reason: "MultiQuantileFit contains no fitted quantiles".to_string(),
            });
        }
        let p = fit.fits[0].coefficients.len();
        if x_new.cols() != p {
            return Err(LoadfcstError::DimensionMismatch {
                context: "QuantileModel::predict".to_string(),
                expected: format!("{p} columns"),
                actual: format!("{} columns", x_new.cols()),
            });
        }

        let mut predictions = vec![vec![0.0; m_q]; n];
        let mut pred_col = vec![0.0_f64; n];
        for (m, qfit) in fit.fits.iter().enumerate() {
            x_new.matvec_fast_into(&qfit.coefficients, &mut pred_col)?;
            for t in 0..n {
                predictions[t][m] = pred_col[t];
            }
        }

        let mut crossing_rows_fixed = 0_usize;
        for row in &mut predictions {
            if Self::enforce_non_crossing_row(row, fit.config.non_crossing)? {
                crossing_rows_fixed += 1;
            }
        }

        Ok(MultiQuantileForecast {
            quantiles: fit.config.quantiles.clone(),
            predictions,
            crossing_rows_fixed,
        })
    }

    /// Enforces monotonicity across a single row of quantile estimates in place.
    /// Returns `true` if the row was modified to remove at least one crossing.
    pub fn enforce_non_crossing_row(row: &mut [f64], method: NonCrossingMethod) -> Result<bool> {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(LoadfcstError::NonFiniteValue {
                context: "QuantileModel::enforce_non_crossing_row".to_string(),
            });
        }
        if row.len() <= 1 || !is_row_crossed(row) {
            return Ok(false);
        }
        match method {
            NonCrossingMethod::None => Ok(false),
            NonCrossingMethod::Rearrangement => {
                row.sort_by(f64::total_cmp);
                Ok(true)
            }
            NonCrossingMethod::IsotonicPava => {
                // O(M) Pool Adjacent Violators Algorithm for unweighted isotonic regression.
                let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(row.len());
                for &val in row.iter() {
                    blocks.push((val, 1));
                    while blocks.len() >= 2 {
                        let len = blocks.len();
                        let (sum_prev, cnt_prev) = blocks[len - 2];
                        let (sum_curr, cnt_curr) = blocks[len - 1];
                        if sum_prev / (cnt_prev as f64) > sum_curr / (cnt_curr as f64) {
                            blocks.pop();
                            blocks[len - 2] = (sum_prev + sum_curr, cnt_prev + cnt_curr);
                        } else {
                            break;
                        }
                    }
                }
                let mut idx = 0_usize;
                for (sum, cnt) in blocks {
                    let avg = sum / (cnt as f64);
                    for _ in 0..cnt {
                        row[idx] = avg;
                        idx += 1;
                    }
                }
                Ok(true)
            }
        }
    }
}

#[inline]
fn is_row_crossed(row: &[f64]) -> bool {
    row.windows(2).any(|w| w[0] > w[1])
}

#[inline]
fn is_row_crossed_tol(row: &[f64], tol: f64) -> bool {
    row.windows(2).any(|w| w[0] > w[1] + tol)
}

/// Scales non-zero columns of `X` and `y` for numerical conditioning inside IPM / IRLS.
fn scale_design_and_response(x: &Matrix, y: &[f64]) -> Result<(Matrix, Vec<f64>, Vec<f64>, f64)> {
    let n = x.rows();
    let p = x.cols();
    let nf = n as f64;

    let y_mean = neumaier_sum(y) / nf;
    let y_var_terms: Vec<f64> = y.iter().map(|&v| (v - y_mean) * (v - y_mean)).collect();
    let y_std = (neumaier_sum(&y_var_terms) / nf).sqrt();
    let y_scale = y_std.max(y_mean.abs()).max(1.0);
    let y_scaled: Vec<f64> = y.iter().map(|&v| v / y_scale).collect();

    let mut col_scales = vec![0.0_f64; p];
    let x_data = x.as_slice();
    for r in 0..n {
        let row = &x_data[r * p..(r + 1) * p];
        for j in 0..p {
            col_scales[j] += row[j] * row[j];
        }
    }
    let mut max_rms = 0.0_f64;
    for s in &mut col_scales {
        let rms = (*s / nf).sqrt();
        *s = rms;
        if rms > max_rms {
            max_rms = rms;
        }
    }
    let scale_floor = 1e-12 * max_rms.min(1.0);
    for s in &mut col_scales {
        if *s <= scale_floor {
            *s = 0.0;
        }
    }

    let mut x_scaled = Matrix::zeros(n, p)?;
    let xs_data = x_scaled.as_mut_slice();
    for r in 0..n {
        let src = &x_data[r * p..(r + 1) * p];
        let dst = &mut xs_data[r * p..(r + 1) * p];
        for j in 0..p {
            if col_scales[j] > 0.0 {
                dst[j] = src[j] / col_scales[j];
            }
        }
    }
    Ok((x_scaled, y_scaled, col_scales, y_scale))
}

/// Shared scaled full-rank design basis, `X_a^T 1`, and OLS warm start reused across all
/// quantile levels in `QuantileModel::fit_multi`.
struct PreparedFrischNewton {
    xa: Matrix,
    ys: Vec<f64>,
    col_scales: Vec<f64>,
    y_scale: f64,
    active_cols: Vec<usize>,
    xt1: Vec<f64>,
    beta_ols: Vec<f64>,
    y_inf: f64,
}

fn prepare_frisch_newton_design(x: &Matrix, y: &[f64]) -> Result<PreparedFrischNewton> {
    let n = x.rows();
    let p = x.cols();
    let (xs, ys, col_scales, y_scale) = scale_design_and_response(x, y)?;

    let qr_basis = qr_pivoted(&xs)?;
    if qr_basis.rank == 0 {
        return Err(LoadfcstError::SingularMatrix {
            context: "fit_single_frisch_newton(zero rank design)".to_string(),
        });
    }
    let mut active_cols: Vec<usize> = qr_basis.perm[..qr_basis.rank]
        .iter()
        .copied()
        .filter(|&j| col_scales[j] > 0.0)
        .collect();
    active_cols.sort_unstable();
    if active_cols.is_empty() {
        return Err(LoadfcstError::SingularMatrix {
            context: "fit_single_frisch_newton(all zero columns)".to_string(),
        });
    }
    let pa = active_cols.len();
    let mut xa = Matrix::zeros(n, pa)?;
    let xa_data = xa.as_mut_slice();
    let xs_data = xs.as_slice();
    for r in 0..n {
        let src = &xs_data[r * p..(r + 1) * p];
        let dst = &mut xa_data[r * pa..(r + 1) * pa];
        for (ja, &orig_j) in active_cols.iter().enumerate() {
            dst[ja] = src[orig_j];
        }
    }

    let ones = vec![1.0_f64; n];
    let xt1 = xa.xty(&ones)?;
    let beta_ols = match solve_ols_qr(&xa, &ys) {
        Ok(sol) => sol.coefficients,
        Err(_) => vec![0.0_f64; pa],
    };
    let y_inf = ys.iter().fold(0.0_f64, |acc, &val| acc.max(val.abs()));

    Ok(PreparedFrischNewton {
        xa,
        ys,
        col_scales,
        y_scale,
        active_cols,
        xt1,
        beta_ols,
        y_inf,
    })
}

/// Mehrotra Predictor-Corrector Frisch-Newton Primal-Dual IPM (Portnoy & Koenker 1997)
/// with full workspace reuse (zero heap allocations inside IPM iterations).
fn fit_single_frisch_newton_prepared(
    x: &Matrix,
    y: &[f64],
    prep: &PreparedFrischNewton,
    tau: f64,
    config: &QuantileConfig,
) -> Result<QuantileRegressionFit> {
    let n = x.rows();
    let p = x.cols();
    let xa = &prep.xa;
    let ys = &prep.ys;
    let pa = prep.active_cols.len();

    let rhs_dual: Vec<f64> = prep.xt1.iter().map(|&v| (1.0 - tau) * v).collect();
    let mut beta = prep.beta_ols.clone();

    // Strictly interior dual-feasible initialization: d_i = 1 - tau, s_i = tau.
    let mut d = vec![1.0 - tau; n];
    let mut s = vec![tau; n];

    // Pre-allocated workspace buffers (zero allocations inside the IPM loop).
    let mut xbeta = vec![0.0_f64; n];
    xa.matvec_fast_into(&beta, &mut xbeta)?;
    let mut u = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let ri = ys[i] - xbeta[i];
        let eps = 0.25_f64;
        if ri >= 0.0 {
            u.push(ri + eps);
            v.push(eps);
        } else {
            u.push(eps);
            v.push(-ri + eps);
        }
    }

    let y_inf = prep.y_inf;
    let mut converged = false;
    let mut iterations = 0_usize;
    let mut rel_gap = f64::INFINITY;
    let damp = 0.99995_f64;

    let mut xtd = vec![0.0_f64; pa];
    let mut r_d = vec![0.0_f64; pa];
    let mut w = vec![0.0_f64; n];
    let mut w_res = vec![0.0_f64; n];
    let mut xi = vec![0.0_f64; n];
    let mut w_xi = vec![0.0_f64; n];
    let mut xtwx = Matrix::zeros(pa, pa)?;
    let mut chol_trial = Matrix::zeros(pa, pa)?;
    let mut chol_dec = CholeskyDecomposition {
        lower: Matrix::zeros(pa, pa)?,
    };
    let mut chol_ws = vec![0.0_f64; pa];
    let mut xtw_res = vec![0.0_f64; pa];
    let mut rhs_aff = vec![0.0_f64; pa];
    let mut dbeta_aff = vec![0.0_f64; pa];
    let mut x_dbeta_aff = vec![0.0_f64; n];
    let mut dd_aff = vec![0.0_f64; n];
    let mut du_aff = vec![0.0_f64; n];
    let mut dv_aff = vec![0.0_f64; n];
    let mut xtw_xi = vec![0.0_f64; pa];
    let mut rhs_corr = vec![0.0_f64; pa];
    let mut dbeta = vec![0.0_f64; pa];
    let mut x_dbeta = vec![0.0_f64; n];
    let mut dd = vec![0.0_f64; n];
    let mut du = vec![0.0_f64; n];
    let mut dv = vec![0.0_f64; n];

    for iter in 1..=config.max_iter {
        iterations = iter;
        xa.matvec_fast_into(&beta, &mut xbeta)?;

        // Check KKT residuals & duality gap.
        let gap = fast_dot_4x(&d, &v) + fast_dot_4x(&s, &u);
        let mut primal_obj = 0.0_f64;
        let mut primal_infeas = 0.0_f64;
        for i in 0..n {
            let ri = ys[i] - xbeta[i];
            primal_obj += pinball_loss_scalar(ri, tau);
            primal_infeas = primal_infeas.max((ri - u[i] + v[i]).abs());
        }
        xa.xty_into(&d, &mut xtd)?;
        let mut dual_infeas = 0.0_f64;
        for j in 0..pa {
            r_d[j] = rhs_dual[j] - xtd[j];
            dual_infeas = dual_infeas.max(r_d[j].abs());
        }

        rel_gap = gap.abs() / (1.0 + primal_obj.abs());
        let p_err = primal_infeas / (1.0 + y_inf);
        let d_err = dual_infeas / (1.0 + (n as f64));
        if rel_gap < config.tol && p_err < config.tol.max(1e-9) && d_err < config.tol.max(1e-9) {
            converged = true;
            break;
        }

        let mu = (gap / ((2 * n) as f64)).max(1e-30);

        // Diagonal scaling weights w_i = (v_i / d_i + u_i / s_i)^{-1}.
        for i in 0..n {
            let inv_w = (v[i] / d[i]) + (u[i] / s[i]);
            w[i] = (1.0 / inv_w.max(1e-16)).clamp(1e-16, 1e16);
        }

        xa.xtwx_into(&w, &mut xtwx)?;
        factor_spd_into_with_fallback(&xtwx, &mut chol_trial, &mut chol_dec.lower)?;

        // 1) Affine-scaling predictor step.
        for i in 0..n {
            w_res[i] = w[i] * (ys[i] - xbeta[i]);
        }
        xa.xty_into(&w_res, &mut xtw_res)?;
        for j in 0..pa {
            rhs_aff[j] = xtw_res[j] - r_d[j];
        }
        chol_dec.solve_into(&rhs_aff, &mut chol_ws, &mut dbeta_aff)?;
        xa.matvec_fast_into(&dbeta_aff, &mut x_dbeta_aff)?;

        let mut alpha_p_aff = 1.0_f64;
        let mut alpha_d_aff = 1.0_f64;
        for i in 0..n {
            let ddi = w[i] * (ys[i] - xbeta[i] - x_dbeta_aff[i]);
            let dsi = -ddi;
            let dvi = -v[i] - (v[i] / d[i]) * ddi;
            let dui = -u[i] + (u[i] / s[i]) * ddi;
            dd_aff[i] = ddi;
            du_aff[i] = dui;
            dv_aff[i] = dvi;

            if ddi < 0.0 {
                alpha_d_aff = alpha_d_aff.min(-d[i] / ddi);
            }
            if dsi < 0.0 {
                alpha_d_aff = alpha_d_aff.min(-s[i] / dsi);
            }
            if dui < 0.0 {
                alpha_p_aff = alpha_p_aff.min(-u[i] / dui);
            }
            if dvi < 0.0 {
                alpha_p_aff = alpha_p_aff.min(-v[i] / dvi);
            }
        }

        // Affine complementarity gap -> Mehrotra centering parameter sigma = (mu_aff / mu)^3.
        let mut gap_aff = 0.0_f64;
        for i in 0..n {
            let d_try = (d[i] + alpha_d_aff * dd_aff[i]).max(0.0);
            let s_try = (s[i] - alpha_d_aff * dd_aff[i]).max(0.0);
            let u_try = (u[i] + alpha_p_aff * du_aff[i]).max(0.0);
            let v_try = (v[i] + alpha_p_aff * dv_aff[i]).max(0.0);
            gap_aff += d_try * v_try + s_try * u_try;
        }
        let mu_aff = gap_aff / ((2 * n) as f64);
        let sigma = (mu_aff / mu).clamp(0.0, 1.0).powi(3);

        // 2) Corrector + centering step reusing the same Cholesky factor.
        let sigma_mu = sigma * mu;
        for i in 0..n {
            let rhs_dv = sigma_mu - dd_aff[i] * dv_aff[i];
            let rhs_su = sigma_mu + dd_aff[i] * du_aff[i]; // since ds_aff = -dd_aff
            xi[i] = (ys[i] - xbeta[i]) + (rhs_dv / d[i]) - (rhs_su / s[i]);
            w_xi[i] = w[i] * xi[i];
        }
        xa.xty_into(&w_xi, &mut xtw_xi)?;
        for j in 0..pa {
            rhs_corr[j] = xtw_xi[j] - r_d[j];
        }
        chol_dec.solve_into(&rhs_corr, &mut chol_ws, &mut dbeta)?;
        xa.matvec_fast_into(&dbeta, &mut x_dbeta)?;

        let mut alpha_p = 1.0_f64;
        let mut alpha_d = 1.0_f64;
        for i in 0..n {
            let rhs_dv = sigma_mu - dd_aff[i] * dv_aff[i];
            let rhs_su = sigma_mu + dd_aff[i] * du_aff[i];
            let ddi = w[i] * (xi[i] - x_dbeta[i]);
            let dsi = -ddi;
            let dvi = (-d[i] * v[i] + rhs_dv - v[i] * ddi) / d[i];
            let dui = (-s[i] * u[i] + rhs_su + u[i] * ddi) / s[i];
            dd[i] = ddi;
            du[i] = dui;
            dv[i] = dvi;

            if ddi < 0.0 {
                alpha_d = alpha_d.min(-d[i] / ddi);
            }
            if dsi < 0.0 {
                alpha_d = alpha_d.min(-s[i] / dsi);
            }
            if dui < 0.0 {
                alpha_p = alpha_p.min(-u[i] / dui);
            }
            if dvi < 0.0 {
                alpha_p = alpha_p.min(-v[i] / dvi);
            }
        }

        let step_p = (damp * alpha_p).min(1.0);
        let step_d = (damp * alpha_d).min(1.0);
        fast_axpy_4x(&mut beta, step_p, &dbeta);
        for i in 0..n {
            u[i] = (u[i] + step_p * du[i]).max(1e-30);
            v[i] = (v[i] + step_p * dv[i]).max(1e-30);
            // Update d and s independently along dd and -dd to avoid 1.0 - d[i]
            // catastrophic cancellation when d[i] -> 1 at active dual bounds.
            d[i] = (d[i] + step_d * dd[i]).clamp(1e-30, 1.0);
            s[i] = (s[i] - step_d * dd[i]).clamp(1e-30, 1.0);
        }
    }

    // Back-transform scaled coefficients to original X and y units.
    let mut coefficients = vec![0.0_f64; p];
    for (ja, &orig_j) in prep.active_cols.iter().enumerate() {
        coefficients[orig_j] = beta[ja] * prep.y_scale / prep.col_scales[orig_j];
    }

    x.matvec_fast_into(&coefficients, &mut xbeta)?;
    let mut loss_s = 0.0_f64;
    let mut loss_c = 0.0_f64;
    for i in 0..n {
        neumaier_add_step(
            &mut loss_s,
            &mut loss_c,
            pinball_loss_scalar(y[i] - xbeta[i], tau),
        );
    }
    let pinball_loss = (loss_s + loss_c) / (n as f64);

    Ok(QuantileRegressionFit {
        quantile: tau,
        coefficients,
        pinball_loss,
        duality_gap: rel_gap,
        iterations,
        converged,
    })
}

fn factor_spd_into_with_fallback(a: &Matrix, trial: &mut Matrix, lower: &mut Matrix) -> Result<()> {
    if cholesky_into(a, lower).is_ok() {
        return Ok(());
    }
    let p = a.rows();
    let a_data = a.as_slice();
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        max_diag = max_diag.max(a_data[i * p + i].abs());
    }
    let base = max_diag.max(1.0);
    for exp in [-12, -10, -8, -6] {
        let jitter = 10.0_f64.powi(exp) * base;
        let td = trial.as_mut_slice();
        td.copy_from_slice(a_data);
        for i in 0..p {
            td[i * p + i] += jitter;
        }
        if cholesky_into(trial, lower).is_ok() {
            return Ok(());
        }
    }
    cholesky_into(a, lower)
}

/// Huber-smoothed check-loss continuation IRLS/Newton solver supporting quadratic roughness penalties.
fn fit_single_huber_irls(
    x: &Matrix,
    y: &[f64],
    tau: f64,
    penalty: Option<&Matrix>,
    config: &QuantileConfig,
) -> Result<QuantileRegressionFit> {
    let n = x.rows();
    let p = x.cols();
    let nf = n as f64;
    let lambda = config.penalty_lambda;

    let (xs, ys, col_scales, y_scale) = scale_design_and_response(x, y)?;

    // Transform penalty into scaled coordinates: P_scaled[i, j] = P[i, j] * y_scale / (col_scales[i] * col_scales[j]).
    // Check: (lambda / 2) beta^T P beta = (lambda / 2) * y_scale^2 * beta_s^T (D^{-1} P D^{-1}) beta_s,
    // while pinball loss scales linearly by y_scale => divide penalty term by y_scale so objective scales by y_scale!
    let p_scaled = if let (Some(p_mat), true) = (penalty, lambda > 0.0) {
        let mut ps = Matrix::zeros(p, p)?;
        let ps_data = ps.as_mut_slice();
        let p_data = p_mat.as_slice();
        for i in 0..p {
            if col_scales[i] <= 0.0 {
                continue;
            }
            for j in 0..p {
                if col_scales[j] <= 0.0 {
                    continue;
                }
                ps_data[i * p + j] = p_data[i * p + j] * y_scale / (col_scales[i] * col_scales[j]);
            }
        }
        ps.symmetrize_in_place()?;
        Some(ps)
    } else {
        None
    };

    let mut beta = match solve_ols_qr(&xs, &ys) {
        Ok(sol) => sol.coefficients,
        Err(_) => vec![0.0_f64; p],
    };

    // Pre-allocated workspaces for zero-allocation Huber IRLS/Newton iterations.
    let mut pred = vec![0.0_f64; n];
    let mut psi = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let mut xt_psi = vec![0.0_f64; p];
    let mut grad = vec![0.0_f64; p];
    let mut pb = vec![0.0_f64; p];
    let mut hess = Matrix::zeros(p, p)?;
    let mut chol_trial = Matrix::zeros(p, p)?;
    let mut chol_dec = CholeskyDecomposition {
        lower: Matrix::zeros(p, p)?,
    };
    let mut chol_ws = vec![0.0_f64; p];
    let mut neg_grad = vec![0.0_f64; p];
    let mut dir = vec![0.0_f64; p];
    let mut cand = vec![0.0_f64; p];
    let mut cand_pred = vec![0.0_f64; n];

    let eval_huber_obj =
        |b: &[f64], delta: f64, pred_ws: &mut [f64], pb_ws: &mut [f64]| -> Result<f64> {
            xs.matvec_fast_into(b, pred_ws)?;
            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            let t_pos = tau * delta;
            let t_neg = -(1.0 - tau) * delta;
            let c_pos = 0.5 * tau * tau * delta;
            let c_neg = 0.5 * (1.0 - tau) * (1.0 - tau) * delta;
            let inv_delta = 1.0 / delta;
            for i in 0..n {
                let u = ys[i] - pred_ws[i];
                let val = if u > t_pos {
                    tau * u - c_pos
                } else if u < t_neg {
                    (tau - 1.0) * u - c_neg
                } else {
                    0.5 * u * u * inv_delta
                };
                neumaier_add_step(&mut s, &mut c, val);
            }
            let mut obj = (s + c) / nf;
            if let Some(ps) = &p_scaled {
                ps.matvec_fast_into(b, pb_ws)?;
                obj += 0.5 * lambda * fast_dot_4x(b, pb_ws);
            }
            Ok(obj)
        };

    let deltas = [1e-1_f64, 1e-2, 1e-4, 1e-6];
    let max_per_stage = (config.max_iter / deltas.len()).max(15);
    let mut total_iters = 0_usize;
    let mut grad_inf = f64::INFINITY;
    let mut converged = false;

    for (stage_idx, &delta) in deltas.iter().enumerate() {
        let stage_tol = if stage_idx + 1 == deltas.len() {
            config.tol.max(1e-8)
        } else {
            (delta * 1e-3).max(1e-7)
        };
        let t_pos = tau * delta;
        let t_neg = -(1.0 - tau) * delta;
        let w_tail = (1e-5 / delta) / nf;
        let w_mid = (1.0 / delta) / nf;
        let inv_delta = 1.0 / delta;
        let inv_nf = 1.0 / nf;

        for _ in 0..max_per_stage {
            total_iters += 1;
            xs.matvec_fast_into(&beta, &mut pred)?;
            for i in 0..n {
                let u = ys[i] - pred[i];
                if u > t_pos {
                    psi[i] = tau;
                    weights[i] = w_tail;
                } else if u < t_neg {
                    psi[i] = tau - 1.0;
                    weights[i] = w_tail;
                } else {
                    psi[i] = u * inv_delta;
                    weights[i] = w_mid;
                }
            }
            xs.xty_into(&psi, &mut xt_psi)?;
            for j in 0..p {
                grad[j] = -xt_psi[j] * inv_nf;
            }
            if let Some(ps) = &p_scaled {
                ps.matvec_fast_into(&beta, &mut pb)?;
                fast_axpy_4x(&mut grad, lambda, &pb);
            }

            grad_inf = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
            if grad_inf < stage_tol {
                if stage_idx + 1 == deltas.len() {
                    converged = true;
                }
                break;
            }

            xs.xtwx_into(&weights, &mut hess)?;
            if let Some(ps) = &p_scaled {
                fast_axpy_4x(hess.as_mut_slice(), lambda, ps.as_slice());
            }
            factor_spd_into_with_fallback(&hess, &mut chol_trial, &mut chol_dec.lower)?;
            for j in 0..p {
                neg_grad[j] = -grad[j];
            }
            chol_dec.solve_into(&neg_grad, &mut chol_ws, &mut dir)?;
            let gtd = dot_product(&grad, &dir)?;
            if gtd >= 0.0 {
                break;
            }

            // Armijo backtracking line search (zero allocations).
            let f0 = eval_huber_obj(&beta, delta, &mut cand_pred, &mut pb)?;
            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ls in 0..25 {
                for j in 0..p {
                    cand[j] = beta[j] + step * dir[j];
                }
                let fc = eval_huber_obj(&cand, delta, &mut cand_pred, &mut pb)?;
                if fc <= f0 + 1e-4 * step * gtd {
                    beta.copy_from_slice(&cand);
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
            if total_iters >= config.max_iter {
                break;
            }
        }
        if total_iters >= config.max_iter {
            break;
        }
    }

    let mut coefficients = vec![0.0_f64; p];
    for j in 0..p {
        if col_scales[j] > 0.0 {
            coefficients[j] = beta[j] * y_scale / col_scales[j];
        }
    }

    x.matvec_fast_into(&coefficients, &mut pred)?;
    let mut loss_s = 0.0_f64;
    let mut loss_c = 0.0_f64;
    for i in 0..n {
        neumaier_add_step(
            &mut loss_s,
            &mut loss_c,
            pinball_loss_scalar(y[i] - pred[i], tau),
        );
    }
    let pinball_loss = (loss_s + loss_c) / nf;

    if !converged && grad_inf <= F64_EPS.sqrt() {
        converged = true;
    }

    Ok(QuantileRegressionFit {
        quantile: tau,
        coefficients,
        pinball_loss,
        duality_gap: grad_inf,
        iterations: total_iters,
        converged,
    })
}

/// Computes Powell (1991) / Koenker (2005) kernel-density Jacobian + Bartlett HAC sandwich
/// covariance, standard errors, `t`-statistics, and `p`-values for a fitted quantile regression.
///
/// Uses the Bofinger/Hall-Sheather Gaussian kernel bandwidth to estimate the conditional residual
/// density Hessian `J = (1 / (n h_n)) sum_t phi(u_t / h_n) x_t x_t'` and Bartlett HAC outer-product
/// meat on quantile subgradient scores `psi_tau(u_t) = tau - I(u_t < 0)`.
pub fn quantile_sandwich_cov(
    x: &Matrix,
    y: &[f64],
    fit: &QuantileRegressionFit,
    hac_bandwidth: Option<usize>,
) -> Result<CovarianceEstimate> {
    let n = x.rows();
    let p = x.cols();
    if y.len() != n || fit.coefficients.len() != p {
        return Err(LoadfcstError::DimensionMismatch {
            context: "quantile_sandwich_cov".to_string(),
            expected: format!("y len {n}, beta len {p}"),
            actual: format!("y len {}, beta len {}", y.len(), fit.coefficients.len()),
        });
    }
    if n <= p {
        return Err(LoadfcstError::InsufficientObservations {
            required: p + 1,
            actual: n,
        });
    }

    let fitted = x.matvec(&fit.coefficients)?;
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let q25 = empirical_quantile_type7(&residuals, 0.25)?;
    let q75 = empirical_quantile_type7(&residuals, 0.75)?;
    let iqr_sd = ((q75 - q25) / 1.348_979_500_392_163_4).max(1e-8);
    let nf = n as f64;
    let mean_r = neumaier_sum(&residuals) / nf;
    let var_terms: Vec<f64> = residuals
        .iter()
        .map(|&r| (r - mean_r) * (r - mean_r))
        .collect();
    let sd_r = (neumaier_sum(&var_terms) / ((n - 1) as f64))
        .sqrt()
        .max(1e-8);
    let sigma_scale = sd_r.min(iqr_sd).max(1e-6);

    // Koenker (2005) Hall-Sheather / Silverman Gaussian kernel bandwidth.
    let tau = fit.quantile;
    let z_tau = normal_inv_cdf(tau)?;
    let phi_z = normal_pdf(z_tau).max(1e-6);
    let h_prob = (nf.powf(-1.0 / 3.0)
        * (1.5 * phi_z * phi_z / (2.0 * z_tau * z_tau + 1.0)).powf(1.0 / 3.0))
    .clamp(1e-3, 0.20);
    let q_hi = normal_inv_cdf((tau + h_prob).min(0.999))?;
    let q_lo = normal_inv_cdf((tau - h_prob).max(0.001))?;
    let h_n = (sigma_scale * (q_hi - q_lo) * 0.5).max(1e-6 * sd_r);

    // Kernel Jacobian matrix J_n = (1 / (n * h_n)) sum_t phi(e_t / h_n) x_t x_t^T.
    let k_weights: Vec<f64> = residuals
        .iter()
        .map(|&u| normal_pdf(u / h_n) / (nf * h_n))
        .collect();
    let j_mat = x.xtwx(&k_weights)?;
    let qr_j = qr_pivoted(&j_mat)?;
    // Since J_n is symmetric PSD, (J_n^T J_n)^{-1} J_n^T = J_n^+ via qr_j:
    let mut j_inv = Matrix::zeros(p, p)?;
    let mut e_col = vec![0.0_f64; p];
    for c in 0..p {
        e_col[c] = 1.0;
        let sol = qr_j.solve_least_squares(&e_col)?;
        e_col[c] = 0.0;
        for (r, &val) in sol.iter().enumerate().take(p) {
            j_inv.set(r, c, val)?;
        }
    }
    j_inv.symmetrize_in_place()?;

    // Bartlett HAC meat on subgradient scores s_t = x_t * (tau - I(e_t < 0)).
    let bw = hac_bandwidth
        .unwrap_or_else(|| rule_of_thumb_bandwidth(n))
        .min(n - 1);
    let x_data = x.as_slice();
    let mut scores = vec![0.0_f64; n * p];
    for t in 0..n {
        let psi = if residuals[t] < 0.0 { tau - 1.0 } else { tau };
        let xr = &x_data[t * p..(t + 1) * p];
        let sr = &mut scores[t * p..(t + 1) * p];
        for j in 0..p {
            sr[j] = xr[j] * psi;
        }
    }

    let mut omega = vec![0.0_f64; p * p];
    for t in 0..n {
        let st = &scores[t * p..(t + 1) * p];
        for i in 0..p {
            let si = st[i];
            if si == 0.0 {
                continue;
            }
            fast_axpy_4x(&mut omega[i * p + i..(i + 1) * p], si, &st[i..p]);
        }
    }
    for lag in 1..=bw {
        let w = kernel_weight(KernelType::Bartlett, lag, bw as f64);
        for t in lag..n {
            let st = &scores[t * p..(t + 1) * p];
            let sl = &scores[(t - lag) * p..(t - lag + 1) * p];
            for i in 0..p {
                let sti = w * st[i];
                let sli = w * sl[i];
                if sti == 0.0 && sli == 0.0 {
                    continue;
                }
                fast_dual_axpy_4x(
                    &mut omega[i * p + i..(i + 1) * p],
                    sti,
                    &sl[i..p],
                    sli,
                    &st[i..p],
                );
            }
        }
    }
    let scale_om = 1.0 / (nf * nf);
    for i in 0..p {
        for j in i..p {
            omega[i * p + j] *= scale_om;
        }
        for j in 0..i {
            omega[i * p + j] = omega[j * p + i];
        }
    }
    let omega_mat = Matrix::from_row_major(p, p, omega)?;
    let dof_adj = nf / ((n - qr_j.rank.max(1)) as f64);
    let mut vcov = j_inv.matmul(&omega_mat)?.matmul(&j_inv)?.scale(dof_adj)?;
    vcov.symmetrize_in_place()?;

    let is_psd = is_symmetric_psd(&vcov);
    let df_inf = (n - qr_j.rank.max(1)) as f64;
    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    for (j, &bj) in fit.coefficients.iter().enumerate() {
        let se = vcov.get(j, j)?.max(0.0).sqrt();
        let t_val = if se > f64::MIN_POSITIVE && (bj / se).is_finite() {
            bj / se
        } else {
            0.0
        };
        let p_val = if se > f64::MIN_POSITIVE && (bj / se).is_finite() {
            student_t_two_sided_p_value(t_val, df_inf)?
        } else if bj == 0.0 {
            1.0
        } else {
            0.0
        };
        std_errors.push(se);
        t_stats.push(t_val);
        p_values.push(p_val);
    }

    Ok(CovarianceEstimate {
        vcov,
        std_errors,
        t_stats,
        p_values,
        bandwidth_used: bw,
        df_inference: df_inf,
        is_psd,
    })
}
