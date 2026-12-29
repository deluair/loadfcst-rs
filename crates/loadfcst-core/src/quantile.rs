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
    compute_pinball_summary, compute_pinball_summary_flat, compute_winkler_summary,
    pinball_loss_scalar, PinballSummary, WinklerSummary,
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
            // Dynamic AtomicUsize work-stealing across all workers so tail/median quantiles
            // balance evenly instead of static chunks(m_q.div_ceil(workers)) leaving cores idle.
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let mut slots: Vec<std::sync::Mutex<Option<Result<QuantileRegressionFit>>>> =
                (0..m_q).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    let solve_ref = &solve_one;
                    let q_ref = &config.quantiles;
                    let next_ref = &next_idx;
                    let slots_ref = &slots;
                    handles.push(s.spawn(move || loop {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= q_ref.len() {
                            break;
                        }
                        let res = solve_ref(q_ref[idx]);
                        if let Ok(mut guard) = slots_ref[idx].lock() {
                            *guard = Some(res);
                        }
                    }));
                }
                for h in handles {
                    let _ = h.join();
                }
            });
            let mut out = Vec::with_capacity(m_q);
            for (idx, slot) in slots.iter_mut().enumerate() {
                let maybe = slot.get_mut().map(Option::take).unwrap_or(None);
                match maybe {
                    Some(res) => out.push(res?),
                    None => {
                        return Err(LoadfcstError::InvalidParameter {
                            name: "n_threads".to_string(),
                            reason: format!(
                                "worker thread panicked in QuantileModel::fit_multi at index {idx}"
                            ),
                        });
                    }
                }
            }
            out
        };

        let n = x.rows();
        let mut raw_preds = vec![0.0_f64; n * m_q];
        let mut pred_col = vec![0.0_f64; n];
        for (m, fit) in fits.iter().enumerate() {
            x.matvec_fast_into(&fit.coefficients, &mut pred_col)?;
            for t in 0..n {
                raw_preds[t * m_q + m] = pred_col[t];
            }
        }

        let mut raw_crossing_count = 0_usize;
        for row in raw_preds.chunks_exact_mut(m_q) {
            if is_row_crossed_tol(row, 1e-12) {
                raw_crossing_count += 1;
            }
            let _ = Self::enforce_non_crossing_row(row, config.non_crossing)?;
        }

        let in_sample_pinball = compute_pinball_summary_flat(y, &config.quantiles, &raw_preds)?;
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
    let mut yv_s = 0.0_f64;
    let mut yv_c = 0.0_f64;
    for &v in y {
        let d = v - y_mean;
        neumaier_add_step(&mut yv_s, &mut yv_c, d * d);
    }
    let y_std = ((yv_s + yv_c) / nf).sqrt();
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

/// Cache-line-sized (64-byte) per-observation Frisch-Newton IPM state.
/// Packing all 8 row scalars together converts 8-10 separate 350 KB memory streams into
/// a single sequential stream and eliminates the `inv_d` / `inv_s` arrays (~700 KB/thread).
#[repr(C)]
#[derive(Clone, Copy)]
struct IpmRow {
    d: f64,
    s: f64,
    u: f64,
    v: f64,
    w: f64,
    res: f64,
    dd_aff: f64,
    dd: f64,
}

/// Computes `(1/d, 1/s)` using a single `f64` division whenever `d * s > 1e-200` (eliminates
/// half of scalar `vdivsd` latency across IPM passes; safe fallback handles extreme tails).
#[inline]
fn inv_pair(di: f64, si: f64) -> (f64, f64) {
    let ds = di * si;
    if ds > 1e-200 {
        let inv_ds = 1.0 / ds;
        (si * inv_ds, di * inv_ds)
    } else {
        (1.0 / di, 1.0 / si)
    }
}

/// Computes `w = clamp(1 / max(v/d + u/s, 1e-16), 1e-16, 1e16)` using a single division.
#[inline]
fn ipm_weight(di: f64, si: f64, ui: f64, vi: f64) -> f64 {
    let ds = di * si;
    if ds > 1e-200 {
        let denom = (vi * si + ui * di).max(1e-16 * ds);
        (ds / denom).clamp(1e-16, 1e16)
    } else {
        let inv_w = vi / di + ui / si;
        (1.0 / inv_w.max(1e-16)).clamp(1e-16, 1e16)
    }
}

/// Folds a 64-row block accumulator into `(hi, lo)` double-double totals via Knuth TwoSum.
#[inline]
fn fold_dd_block<const P: usize>(hi: &mut [f64], lo: &mut [f64], blk: &[f64]) {
    for j in 0..P {
        crate::linalg::two_sum_step(&mut hi[j], &mut lo[j], blk[j]);
    }
}

/// Mehrotra Predictor-Corrector Frisch-Newton Primal-Dual IPM (Portnoy & Koenker 1997)
/// with 64-byte AoS row packing, fused single-pass KKT+Gram assembly, exact linear
/// corrector RHS (`X^T W xi = X^T W r + sigma*mu * v_sigma - v_aff` in double-double
/// precision, eliminating the entire Pass 3 scan over `X`), and zero inner-loop allocations.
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

    // Pre-allocated single contiguous AoS state buffer (zero allocations inside IPM loop).
    let xa_data = xa.as_slice();
    let d_init = 1.0 - tau;
    let s_init = tau;
    let mut rows = Vec::with_capacity(n);
    for (i, &yi) in ys.iter().enumerate() {
        let xrow = &xa_data[i * pa..(i + 1) * pa];
        let xb = if pa == 5 {
            xrow[0] * beta[0]
                + xrow[1] * beta[1]
                + xrow[2] * beta[2]
                + xrow[3] * beta[3]
                + xrow[4] * beta[4]
        } else if pa <= 8 {
            let mut acc = 0.0_f64;
            for j in 0..pa {
                acc += xrow[j] * beta[j];
            }
            acc
        } else {
            fast_dot_4x(xrow, &beta)
        };
        let ri = yi - xb;
        let eps = 0.25_f64;
        let (ui, vi) = if ri >= 0.0 {
            (ri + eps, eps)
        } else {
            (eps, -ri + eps)
        };
        rows.push(IpmRow {
            d: d_init,
            s: s_init,
            u: ui,
            v: vi,
            w: 1.0,
            res: ri,
            dd_aff: 0.0,
            dd: 0.0,
        });
    }

    let y_inf = prep.y_inf;
    let mut converged = false;
    let mut iterations = 0_usize;
    let mut rel_gap = f64::INFINITY;
    let damp = 0.99995_f64;
    let two_n_f = (2 * n) as f64;

    let mut xtd = vec![0.0_f64; pa];
    let mut r_d = vec![0.0_f64; pa];
    let mut xtwx = Matrix::zeros(pa, pa)?;
    let mut chol_trial = Matrix::zeros(pa, pa)?;
    let mut chol_dec = CholeskyDecomposition {
        lower: Matrix::zeros(pa, pa)?,
    };
    let mut chol_ws = vec![0.0_f64; pa];
    let mut xtw_res = vec![0.0_f64; pa];
    let mut xtw_res_lo = vec![0.0_f64; pa];
    let mut v_sigma = vec![0.0_f64; pa];
    let mut v_sigma_lo = vec![0.0_f64; pa];
    let mut v_aff = vec![0.0_f64; pa];
    let mut v_aff_lo = vec![0.0_f64; pa];
    let mut rhs_aff = vec![0.0_f64; pa];
    let mut dbeta_aff = vec![0.0_f64; pa];
    let mut rhs_corr = vec![0.0_f64; pa];
    let mut dbeta = vec![0.0_f64; pa];
    let mut blk_s = vec![0.0_f64; pa];
    let mut blk_a = vec![0.0_f64; pa];

    for iter in 1..=config.max_iter {
        iterations = iter;

        // Pass 1 (fused): compute res, gap, primal_obj, primal_infeas, w, xtd = X^T d,
        // xtw_res = X^T W r (double-double), and Gram matrix X^T W X in ONE scan over X.
        let mut gap = 0.0_f64;
        let mut primal_obj = 0.0_f64;
        let mut primal_infeas = 0.0_f64;
        let g = xtwx.as_mut_slice();
        g.fill(0.0);
        xtd.fill(0.0);
        xtw_res.fill(0.0);
        xtw_res_lo.fill(0.0);

        if pa == 5 {
            let b0 = beta[0];
            let b1 = beta[1];
            let b2 = beta[2];
            let b3 = beta[3];
            let b4 = beta[4];
            let mut g00 = 0.0;
            let mut g01 = 0.0;
            let mut g02 = 0.0;
            let mut g03 = 0.0;
            let mut g04 = 0.0;
            let mut g11 = 0.0;
            let mut g12 = 0.0;
            let mut g13 = 0.0;
            let mut g14 = 0.0;
            let mut g22 = 0.0;
            let mut g23 = 0.0;
            let mut g24 = 0.0;
            let mut g33 = 0.0;
            let mut g34 = 0.0;
            let mut g44 = 0.0;
            let mut xd_hi = [0.0_f64; 5];
            let mut xd_lo = [0.0_f64; 5];
            let mut wr_hi = [0.0_f64; 5];
            let mut wr_lo = [0.0_f64; 5];

            for b_start in (0..n).step_by(64) {
                let b_end = (b_start + 64).min(n);
                let mut xd_blk = [0.0_f64; 5];
                let mut wr_blk = [0.0_f64; 5];
                for i in b_start..b_end {
                    let xrow = &xa_data[i * 5..(i + 1) * 5];
                    let x0 = xrow[0];
                    let x1 = xrow[1];
                    let x2 = xrow[2];
                    let x3 = xrow[3];
                    let x4 = xrow[4];
                    let row = &mut rows[i];
                    let ri = ys[i] - (x0 * b0 + x1 * b1 + x2 * b2 + x3 * b3 + x4 * b4);
                    row.res = ri;
                    let di = row.d;
                    let si = row.s;
                    let ui = row.u;
                    let vi = row.v;
                    gap += di * vi + si * ui;
                    primal_obj += pinball_loss_scalar(ri, tau);
                    primal_infeas = primal_infeas.max((ri - ui + vi).abs());
                    let wi = ipm_weight(di, si, ui, vi);
                    row.w = wi;

                    xd_blk[0] += di * x0;
                    xd_blk[1] += di * x1;
                    xd_blk[2] += di * x2;
                    xd_blk[3] += di * x3;
                    xd_blk[4] += di * x4;

                    let wri = wi * ri;
                    wr_blk[0] += wri * x0;
                    wr_blk[1] += wri * x1;
                    wr_blk[2] += wri * x2;
                    wr_blk[3] += wri * x3;
                    wr_blk[4] += wri * x4;

                    let wx0 = wi * x0;
                    g00 += wx0 * x0;
                    g01 += wx0 * x1;
                    g02 += wx0 * x2;
                    g03 += wx0 * x3;
                    g04 += wx0 * x4;
                    let wx1 = wi * x1;
                    g11 += wx1 * x1;
                    g12 += wx1 * x2;
                    g13 += wx1 * x3;
                    g14 += wx1 * x4;
                    let wx2 = wi * x2;
                    g22 += wx2 * x2;
                    g23 += wx2 * x3;
                    g24 += wx2 * x4;
                    let wx3 = wi * x3;
                    g33 += wx3 * x3;
                    g34 += wx3 * x4;
                    g44 += (wi * x4) * x4;
                }
                fold_dd_block::<5>(&mut xd_hi, &mut xd_lo, &xd_blk);
                fold_dd_block::<5>(&mut wr_hi, &mut wr_lo, &wr_blk);
            }
            for j in 0..5 {
                xtd[j] = xd_hi[j] + xd_lo[j];
                xtw_res[j] = wr_hi[j];
                xtw_res_lo[j] = wr_lo[j];
            }
            g[0] = g00;
            g[1] = g01;
            g[2] = g02;
            g[3] = g03;
            g[4] = g04;
            g[5] = g01;
            g[6] = g11;
            g[7] = g12;
            g[8] = g13;
            g[9] = g14;
            g[10] = g02;
            g[11] = g12;
            g[12] = g22;
            g[13] = g23;
            g[14] = g24;
            g[15] = g03;
            g[16] = g13;
            g[17] = g23;
            g[18] = g33;
            g[19] = g34;
            g[20] = g04;
            g[21] = g14;
            g[22] = g24;
            g[23] = g34;
            g[24] = g44;
        } else if pa <= 8 {
            let mut g_acc = [0.0_f64; 64];
            let mut xd_hi = [0.0_f64; 8];
            let mut xd_lo = [0.0_f64; 8];
            let mut wr_hi = [0.0_f64; 8];
            let mut wr_lo = [0.0_f64; 8];
            for b_start in (0..n).step_by(64) {
                let b_end = (b_start + 64).min(n);
                let mut xd_blk = [0.0_f64; 8];
                let mut wr_blk = [0.0_f64; 8];
                for i in b_start..b_end {
                    let xrow = &xa_data[i * pa..(i + 1) * pa];
                    let mut xb = 0.0_f64;
                    for j in 0..pa {
                        xb += xrow[j] * beta[j];
                    }
                    let row = &mut rows[i];
                    let ri = ys[i] - xb;
                    row.res = ri;
                    let di = row.d;
                    let si = row.s;
                    let ui = row.u;
                    let vi = row.v;
                    gap += di * vi + si * ui;
                    primal_obj += pinball_loss_scalar(ri, tau);
                    primal_infeas = primal_infeas.max((ri - ui + vi).abs());
                    let wi = ipm_weight(di, si, ui, vi);
                    row.w = wi;
                    let wri = wi * ri;
                    for rj in 0..pa {
                        let xr = xrow[rj];
                        xd_blk[rj] += di * xr;
                        wr_blk[rj] += wri * xr;
                        let wxr = wi * xr;
                        let base = rj * pa;
                        for cj in rj..pa {
                            g_acc[base + cj] += wxr * xrow[cj];
                        }
                    }
                }
                for j in 0..pa {
                    crate::linalg::two_sum_step(&mut xd_hi[j], &mut xd_lo[j], xd_blk[j]);
                    crate::linalg::two_sum_step(&mut wr_hi[j], &mut wr_lo[j], wr_blk[j]);
                }
            }
            for j in 0..pa {
                xtd[j] = xd_hi[j] + xd_lo[j];
                xtw_res[j] = wr_hi[j];
                xtw_res_lo[j] = wr_lo[j];
            }
            for rj in 0..pa {
                for cj in rj..pa {
                    let val = g_acc[rj * pa + cj];
                    g[rj * pa + cj] = val;
                    g[cj * pa + rj] = val;
                }
            }
        } else {
            let mut xd_lo = vec![0.0_f64; pa];
            for b_start in (0..n).step_by(64) {
                let b_end = (b_start + 64).min(n);
                blk_s.fill(0.0);
                blk_a.fill(0.0);
                for i in b_start..b_end {
                    let xrow = &xa_data[i * pa..(i + 1) * pa];
                    let xb = fast_dot_4x(xrow, &beta);
                    let row = &mut rows[i];
                    let ri = ys[i] - xb;
                    row.res = ri;
                    let di = row.d;
                    let si = row.s;
                    let ui = row.u;
                    let vi = row.v;
                    gap += di * vi + si * ui;
                    primal_obj += pinball_loss_scalar(ri, tau);
                    primal_infeas = primal_infeas.max((ri - ui + vi).abs());
                    let wi = ipm_weight(di, si, ui, vi);
                    row.w = wi;
                    fast_axpy_4x(&mut blk_s, di, xrow);
                    fast_axpy_4x(&mut blk_a, wi * ri, xrow);
                    for rj in 0..pa {
                        let wxr = wi * xrow[rj];
                        if wxr == 0.0 {
                            continue;
                        }
                        fast_axpy_4x(&mut g[rj * pa + rj..(rj + 1) * pa], wxr, &xrow[rj..pa]);
                    }
                }
                for j in 0..pa {
                    crate::linalg::two_sum_step(&mut xtd[j], &mut xd_lo[j], blk_s[j]);
                    crate::linalg::two_sum_step(&mut xtw_res[j], &mut xtw_res_lo[j], blk_a[j]);
                }
            }
            for j in 0..pa {
                xtd[j] += xd_lo[j];
            }
            for rj in 0..pa {
                for cj in 0..rj {
                    g[rj * pa + cj] = g[cj * pa + rj];
                }
            }
        }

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

        let mu = (gap / two_n_f).max(1e-30);
        factor_spd_into_with_fallback(&xtwx, &mut chol_trial, &mut chol_dec.lower)?;

        // 1) Affine-scaling predictor solve.
        for j in 0..pa {
            rhs_aff[j] = (xtw_res[j] + xtw_res_lo[j]) - r_d[j];
        }
        chol_dec.solve_into(&rhs_aff, &mut chol_ws, &mut dbeta_aff)?;

        // Pass 2 (fused): compute dd_aff, predictor step lengths, AND double-double linear
        // corrector basis vectors v_sigma = X^T W (1/d - 1/s) and
        // v_aff = X^T W ((dd_aff * dv_aff)/d + (dd_aff * du_aff)/s).
        // Eliminates the ENTIRE Pass 3 scan over X and rows!
        let mut alpha_p_aff = 1.0_f64;
        let mut alpha_d_aff = 1.0_f64;
        v_sigma.fill(0.0);
        v_sigma_lo.fill(0.0);
        v_aff.fill(0.0);
        v_aff_lo.fill(0.0);

        if pa == 5 {
            let db0 = dbeta_aff[0];
            let db1 = dbeta_aff[1];
            let db2 = dbeta_aff[2];
            let db3 = dbeta_aff[3];
            let db4 = dbeta_aff[4];
            let mut vs_hi = [0.0_f64; 5];
            let mut vs_lo = [0.0_f64; 5];
            let mut va_hi = [0.0_f64; 5];
            let mut va_lo = [0.0_f64; 5];
            for b_start in (0..n).step_by(64) {
                let b_end = (b_start + 64).min(n);
                let mut vs_blk = [0.0_f64; 5];
                let mut va_blk = [0.0_f64; 5];
                for i in b_start..b_end {
                    let xrow = &xa_data[i * 5..(i + 1) * 5];
                    let x0 = xrow[0];
                    let x1 = xrow[1];
                    let x2 = xrow[2];
                    let x3 = xrow[3];
                    let x4 = xrow[4];
                    let x_dba = x0 * db0 + x1 * db1 + x2 * db2 + x3 * db3 + x4 * db4;
                    let row = &mut rows[i];
                    let wi = row.w;
                    let ddi = wi * (row.res - x_dba);
                    let di = row.d;
                    let si = row.s;
                    let ui = row.u;
                    let vi = row.v;
                    let (id, is) = inv_pair(di, si);
                    let dvi = -vi - (vi * id) * ddi;
                    let dui = -ui + (ui * is) * ddi;
                    row.dd_aff = ddi;
                    if (-ddi) * alpha_d_aff > di {
                        alpha_d_aff = -di / ddi;
                    }
                    if ddi * alpha_d_aff > si {
                        alpha_d_aff = si / ddi;
                    }
                    if (-dui) * alpha_p_aff > ui {
                        alpha_p_aff = -ui / dui;
                    }
                    if (-dvi) * alpha_p_aff > vi {
                        alpha_p_aff = -vi / dvi;
                    }
                    let c_sig = wi * (id - is);
                    let c_aff = wi * (ddi * dvi * id + ddi * dui * is);
                    vs_blk[0] += c_sig * x0;
                    vs_blk[1] += c_sig * x1;
                    vs_blk[2] += c_sig * x2;
                    vs_blk[3] += c_sig * x3;
                    vs_blk[4] += c_sig * x4;
                    va_blk[0] += c_aff * x0;
                    va_blk[1] += c_aff * x1;
                    va_blk[2] += c_aff * x2;
                    va_blk[3] += c_aff * x3;
                    va_blk[4] += c_aff * x4;
                }
                fold_dd_block::<5>(&mut vs_hi, &mut vs_lo, &vs_blk);
                fold_dd_block::<5>(&mut va_hi, &mut va_lo, &va_blk);
            }
            v_sigma.copy_from_slice(&vs_hi);
            v_sigma_lo.copy_from_slice(&vs_lo);
            v_aff.copy_from_slice(&va_hi);
            v_aff_lo.copy_from_slice(&va_lo);
        } else {
            for b_start in (0..n).step_by(64) {
                let b_end = (b_start + 64).min(n);
                blk_s.fill(0.0);
                blk_a.fill(0.0);
                for i in b_start..b_end {
                    let xrow = &xa_data[i * pa..(i + 1) * pa];
                    let x_dba = if pa <= 8 {
                        let mut acc = 0.0_f64;
                        for j in 0..pa {
                            acc += xrow[j] * dbeta_aff[j];
                        }
                        acc
                    } else {
                        fast_dot_4x(xrow, &dbeta_aff)
                    };
                    let row = &mut rows[i];
                    let wi = row.w;
                    let ddi = wi * (row.res - x_dba);
                    let di = row.d;
                    let si = row.s;
                    let ui = row.u;
                    let vi = row.v;
                    let (id, is) = inv_pair(di, si);
                    let dvi = -vi - (vi * id) * ddi;
                    let dui = -ui + (ui * is) * ddi;
                    row.dd_aff = ddi;
                    if (-ddi) * alpha_d_aff > di {
                        alpha_d_aff = -di / ddi;
                    }
                    if ddi * alpha_d_aff > si {
                        alpha_d_aff = si / ddi;
                    }
                    if (-dui) * alpha_p_aff > ui {
                        alpha_p_aff = -ui / dui;
                    }
                    if (-dvi) * alpha_p_aff > vi {
                        alpha_p_aff = -vi / dvi;
                    }
                    let c_sig = wi * (id - is);
                    let c_aff = wi * (ddi * dvi * id + ddi * dui * is);
                    if pa <= 8 {
                        for j in 0..pa {
                            let xj = xrow[j];
                            blk_s[j] += c_sig * xj;
                            blk_a[j] += c_aff * xj;
                        }
                    } else {
                        fast_axpy_4x(&mut blk_s, c_sig, xrow);
                        fast_axpy_4x(&mut blk_a, c_aff, xrow);
                    }
                }
                for j in 0..pa {
                    crate::linalg::two_sum_step(&mut v_sigma[j], &mut v_sigma_lo[j], blk_s[j]);
                    crate::linalg::two_sum_step(&mut v_aff[j], &mut v_aff_lo[j], blk_a[j]);
                }
            }
        }

        // Affine complementarity gap -> Mehrotra centering parameter sigma = (mu_aff / mu)^3.
        // 4x-unrolled independent accumulators break serial add latency and pipeline `inv_pair`.
        let mut g0 = 0.0_f64;
        let mut g1 = 0.0_f64;
        let mut g2 = 0.0_f64;
        let mut g3 = 0.0_f64;
        let mut row_chunks = rows.chunks_exact(4);
        for chunk in row_chunks.by_ref() {
            let r0 = &chunk[0];
            let (id0, is0) = inv_pair(r0.d, r0.s);
            let dvi0 = -r0.v - (r0.v * id0) * r0.dd_aff;
            let dui0 = -r0.u + (r0.u * is0) * r0.dd_aff;
            g0 += (r0.d + alpha_d_aff * r0.dd_aff).max(0.0) * (r0.v + alpha_p_aff * dvi0).max(0.0)
                + (r0.s - alpha_d_aff * r0.dd_aff).max(0.0) * (r0.u + alpha_p_aff * dui0).max(0.0);

            let r1 = &chunk[1];
            let (id1, is1) = inv_pair(r1.d, r1.s);
            let dvi1 = -r1.v - (r1.v * id1) * r1.dd_aff;
            let dui1 = -r1.u + (r1.u * is1) * r1.dd_aff;
            g1 += (r1.d + alpha_d_aff * r1.dd_aff).max(0.0) * (r1.v + alpha_p_aff * dvi1).max(0.0)
                + (r1.s - alpha_d_aff * r1.dd_aff).max(0.0) * (r1.u + alpha_p_aff * dui1).max(0.0);

            let r2 = &chunk[2];
            let (id2, is2) = inv_pair(r2.d, r2.s);
            let dvi2 = -r2.v - (r2.v * id2) * r2.dd_aff;
            let dui2 = -r2.u + (r2.u * is2) * r2.dd_aff;
            g2 += (r2.d + alpha_d_aff * r2.dd_aff).max(0.0) * (r2.v + alpha_p_aff * dvi2).max(0.0)
                + (r2.s - alpha_d_aff * r2.dd_aff).max(0.0) * (r2.u + alpha_p_aff * dui2).max(0.0);

            let r3 = &chunk[3];
            let (id3, is3) = inv_pair(r3.d, r3.s);
            let dvi3 = -r3.v - (r3.v * id3) * r3.dd_aff;
            let dui3 = -r3.u + (r3.u * is3) * r3.dd_aff;
            g3 += (r3.d + alpha_d_aff * r3.dd_aff).max(0.0) * (r3.v + alpha_p_aff * dvi3).max(0.0)
                + (r3.s - alpha_d_aff * r3.dd_aff).max(0.0) * (r3.u + alpha_p_aff * dui3).max(0.0);
        }
        let mut gap_aff = (g0 + g1) + (g2 + g3);
        for row in row_chunks.remainder() {
            let (id, is) = inv_pair(row.d, row.s);
            let dvi = -row.v - (row.v * id) * row.dd_aff;
            let dui = -row.u + (row.u * is) * row.dd_aff;
            gap_aff += (row.d + alpha_d_aff * row.dd_aff).max(0.0)
                * (row.v + alpha_p_aff * dvi).max(0.0)
                + (row.s - alpha_d_aff * row.dd_aff).max(0.0)
                    * (row.u + alpha_p_aff * dui).max(0.0);
        }
        let mu_aff = gap_aff / two_n_f;
        let sigma = (mu_aff / mu).clamp(0.0, 1.0).powi(3);
        let sigma_mu = sigma * mu;

        // 2) Corrector + centering solve in O(p) using pre-accumulated double-double basis vectors!
        for j in 0..pa {
            let mut s_val = xtw_res[j];
            let mut c_val = xtw_res_lo[j];
            crate::linalg::two_sum_step(&mut s_val, &mut c_val, sigma_mu * v_sigma[j]);
            c_val += sigma_mu * v_sigma_lo[j];
            crate::linalg::two_sum_step(&mut s_val, &mut c_val, -v_aff[j]);
            c_val -= v_aff_lo[j];
            rhs_corr[j] = (s_val + c_val) - r_d[j];
        }
        chol_dec.solve_into(&rhs_corr, &mut chol_ws, &mut dbeta)?;

        // Pass 3 (was Pass 4): compute dd and corrector step lengths.
        let mut alpha_p = 1.0_f64;
        let mut alpha_d = 1.0_f64;
        if pa == 5 {
            let db0 = dbeta[0];
            let db1 = dbeta[1];
            let db2 = dbeta[2];
            let db3 = dbeta[3];
            let db4 = dbeta[4];
            for (i, row) in rows.iter_mut().enumerate() {
                let xrow = &xa_data[i * 5..(i + 1) * 5];
                let x_db =
                    xrow[0] * db0 + xrow[1] * db1 + xrow[2] * db2 + xrow[3] * db3 + xrow[4] * db4;
                let di = row.d;
                let si = row.s;
                let ui = row.u;
                let vi = row.v;
                let dda = row.dd_aff;
                let (id, is) = inv_pair(di, si);
                let dva = -vi - (vi * id) * dda;
                let dua = -ui + (ui * is) * dda;
                let rhs_dv = sigma_mu - dda * dva;
                let rhs_su = sigma_mu + dda * dua;
                let xi_i = row.res + rhs_dv * id - rhs_su * is;
                let ddi = row.w * (xi_i - x_db);
                let dvi = (-di * vi + rhs_dv - vi * ddi) * id;
                let dui = (-si * ui + rhs_su + ui * ddi) * is;
                row.dd = ddi;
                if (-ddi) * alpha_d > di {
                    alpha_d = -di / ddi;
                }
                if ddi * alpha_d > si {
                    alpha_d = si / ddi;
                }
                if (-dui) * alpha_p > ui {
                    alpha_p = -ui / dui;
                }
                if (-dvi) * alpha_p > vi {
                    alpha_p = -vi / dvi;
                }
            }
        } else {
            for (i, row) in rows.iter_mut().enumerate() {
                let xrow = &xa_data[i * pa..(i + 1) * pa];
                let x_db = if pa <= 8 {
                    let mut acc = 0.0_f64;
                    for j in 0..pa {
                        acc += xrow[j] * dbeta[j];
                    }
                    acc
                } else {
                    fast_dot_4x(xrow, &dbeta)
                };
                let di = row.d;
                let si = row.s;
                let ui = row.u;
                let vi = row.v;
                let dda = row.dd_aff;
                let (id, is) = inv_pair(di, si);
                let dva = -vi - (vi * id) * dda;
                let dua = -ui + (ui * is) * dda;
                let rhs_dv = sigma_mu - dda * dva;
                let rhs_su = sigma_mu + dda * dua;
                let xi_i = row.res + rhs_dv * id - rhs_su * is;
                let ddi = row.w * (xi_i - x_db);
                let dvi = (-di * vi + rhs_dv - vi * ddi) * id;
                let dui = (-si * ui + rhs_su + ui * ddi) * is;
                row.dd = ddi;
                if (-ddi) * alpha_d > di {
                    alpha_d = -di / ddi;
                }
                if ddi * alpha_d > si {
                    alpha_d = si / ddi;
                }
                if (-dui) * alpha_p > ui {
                    alpha_p = -ui / dui;
                }
                if (-dvi) * alpha_p > vi {
                    alpha_p = -vi / dvi;
                }
            }
        }

        // Pass 4 (was Pass 5): update primal/dual variables in-place on single AoS stream.
        let step_p = (damp * alpha_p).min(1.0);
        let step_d = (damp * alpha_d).min(1.0);
        fast_axpy_4x(&mut beta, step_p, &dbeta);
        for row in &mut rows {
            let di = row.d;
            let si = row.s;
            let ui = row.u;
            let vi = row.v;
            let dda = row.dd_aff;
            let ddi = row.dd;
            let (id, is) = inv_pair(di, si);
            let dva = -vi - (vi * id) * dda;
            let dua = -ui + (ui * is) * dda;
            let rhs_dv = sigma_mu - dda * dva;
            let rhs_su = sigma_mu + dda * dua;
            let dvi = (-di * vi + rhs_dv - vi * ddi) * id;
            let dui = (-si * ui + rhs_su + ui * ddi) * is;
            row.u = (ui + step_p * dui).max(1e-30);
            row.v = (vi + step_p * dvi).max(1e-30);
            // Update d and s independently along dd and -dd to avoid 1.0 - d[i]
            // catastrophic cancellation when d[i] -> 1 at active dual bounds.
            row.d = (di + step_d * ddi).clamp(1e-30, 1.0);
            row.s = (si - step_d * ddi).clamp(1e-30, 1.0);
        }
    }

    // Back-transform scaled coefficients to original X and y units.
    let mut coefficients = vec![0.0_f64; p];
    for (ja, &orig_j) in prep.active_cols.iter().enumerate() {
        coefficients[orig_j] = beta[ja] * prep.y_scale / prep.col_scales[orig_j];
    }

    let mut xbeta = vec![0.0_f64; n];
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
