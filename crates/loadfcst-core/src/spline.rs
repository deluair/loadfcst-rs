//! Penalized Cubic B-Splines (GCV/REML), Deschenes & Greenstone (2011) temperature-bin models,
//! and Auffhammer & Mansur (2014) nonlinear HDD/CDD climate-damage response estimators.

use std::collections::{BTreeMap, VecDeque};

use crate::calendar::{cdd, hdd};
use crate::cov::{
    driscoll_kraay_se, newey_west_hac, student_t_two_sided_p_value, CovarianceEstimate,
    DriscollKraayConfig, NeweyWestConfig, PanelIndex,
};
use crate::error::{LoadfcstError, Result};
use crate::linalg::{
    brent_minimize, empirical_quantile_type7, fast_norm_sq_4x, neumaier_add_step, neumaier_sum,
    qr_pivoted, solve_ols_qr, student_t_inv_cdf, symmetric_psd_sqrt_factor,
    thin_qr_factor_and_qty_with_threads, Matrix, OlsSolution, F64_EPS,
};

/// Rule for placing interior knots along the temperature domain `[a, b]`.
#[derive(Debug, Clone, PartialEq)]
pub enum KnotPlacement {
    /// Equally spaced interior knots across `[a, b]`.
    Uniform(usize),
    /// Empirical quantile interior knots (Hyndman-Fan Type 7).
    Quantile(usize),
    /// Explicit strictly increasing interior knots inside `(a, b)`.
    Custom(Vec<f64>),
}

/// Extrapolation behavior when evaluating B-splines outside the historical support `[a, b]`
/// (e.g., under CMIP6 `+4.0°C` extreme-heat stress projections).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplineExtrapolation {
    /// `C^1`-continuous linear tangent continuation at boundaries `a` and `b` (default).
    LinearBoundary,
    /// Constant clamping to boundary endpoints `a` and `b`.
    Clamp,
}

/// Identifiability constraint resolving partition-of-unity collinearity with an intercept/FE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SplineIdentifiability {
    /// No identifiability reduction (use when intercept is omitted).
    Unconstrained,
    /// Wood (`mgcv`) sum-to-zero constraint `1' B alpha = 0` via Householder nullspace `Z_c`.
    SumToZero,
    /// Anchor response curve to zero at reference temperature `T_ref` (`f(T_ref) = 0`).
    AnchorReference(f64),
}

/// Roughness penalty matrix construction for penalized cubic B-splines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenaltyType {
    /// Exact integrated squared second derivative `Omega_ij = integral B_i''(t) B_j''(t) dt`
    /// evaluated via exact Gauss-Legendre quadrature per knot interval.
    IntegratedSecondDerivative,
    /// Second-order finite-difference P-spline penalty `D_2' D_2` (Eilers & Marx 1996).
    SecondDifference,
}

/// Smoothing parameter `lambda` selection criterion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SmoothingSelection {
    /// Fixed user-supplied smoothing parameter `lambda >= 0`.
    Fixed(f64),
    /// Generalized Cross-Validation (`GCV`) with optional Wood inflation `gamma >= 1.0`.
    Gcv {
        /// Effective DOF inflation factor (default: `1.0`; `1.4` resists undersmoothing).
        gamma: f64,
    },
    /// Restricted Maximum Likelihood (`REML`, Wood 2011).
    Reml,
}

/// Clamped cubic B-spline basis defined over `[lower_bound, upper_bound]`.
#[derive(Debug, Clone)]
pub struct BSplineBasis {
    /// Spline polynomial degree (default: `3` = cubic).
    pub degree: usize,
    /// Full clamped knot vector `t_0 <= ... <= t_{J+k}` of length `n_basis + degree + 1`.
    pub knots: Vec<f64>,
    /// Number of raw basis functions `J = n_interior_knots + degree + 1`.
    pub n_basis: usize,
    /// Lower boundary knot `a`.
    pub lower_bound: f64,
    /// Upper boundary knot `b`.
    pub upper_bound: f64,
    /// Extrapolation rule outside `[a, b]`.
    pub extrapolation: SplineExtrapolation,
}

impl BSplineBasis {
    /// Constructs a clamped B-spline basis from observed temperatures and knot rule.
    pub fn from_temperatures(
        temps: &[f64],
        degree: usize,
        placement: &KnotPlacement,
        extrapolation: SplineExtrapolation,
    ) -> Result<Self> {
        if temps.len() < 4 {
            return Err(LoadfcstError::InsufficientObservations {
                required: 4,
                actual: temps.len(),
            });
        }
        if degree == 0 || degree > 5 {
            return Err(LoadfcstError::InvalidParameter {
                name: "degree".to_string(),
                reason: format!("spline degree must be in 1..=5, got {degree}"),
            });
        }
        if temps.iter().any(|v| !v.is_finite()) {
            return Err(LoadfcstError::NonFiniteValue {
                context: "BSplineBasis::from_temperatures".to_string(),
            });
        }

        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        for &t in temps {
            if t < min_t {
                min_t = t;
            }
            if t > max_t {
                max_t = t;
            }
        }
        if (max_t - min_t) <= 1e-12 {
            return Err(LoadfcstError::InvalidParameter {
                name: "temps".to_string(),
                reason: "temperature series has zero range; cannot construct B-spline basis"
                    .to_string(),
            });
        }

        let mut interior: Vec<f64> = match placement {
            KnotPlacement::Uniform(k_int) => {
                if *k_int == 0 {
                    return Err(LoadfcstError::InvalidParameter {
                        name: "knots".to_string(),
                        reason: "must have at least 1 interior knot".to_string(),
                    });
                }
                let mut v = Vec::with_capacity(*k_int);
                for j in 1..=*k_int {
                    let frac = (j as f64) / ((*k_int + 1) as f64);
                    v.push(min_t + frac * (max_t - min_t));
                }
                v
            }
            KnotPlacement::Quantile(k_int) => {
                if *k_int == 0 {
                    return Err(LoadfcstError::InvalidParameter {
                        name: "knots".to_string(),
                        reason: "must have at least 1 interior knot".to_string(),
                    });
                }
                let mut work = temps.to_vec();
                let n_len = work.len();
                let mut offset = 0_usize;
                let mut v = Vec::with_capacity(*k_int);
                for j in 1..=*k_int {
                    let q = (j as f64) / ((*k_int + 1) as f64);
                    let pos = q * ((n_len - 1) as f64);
                    let lo = (pos.floor() as usize).min(n_len - 1);
                    let hi = (pos.ceil() as usize).min(n_len - 1);
                    let frac = pos - (lo as f64);
                    let rel_lo = lo.saturating_sub(offset);
                    let sub = &mut work[offset..];
                    let (_, val_lo_ref, right) = sub.select_nth_unstable_by(rel_lo, f64::total_cmp);
                    let val_lo = *val_lo_ref;
                    let val_hi = if hi == lo {
                        val_lo
                    } else {
                        right.iter().copied().fold(f64::INFINITY, f64::min)
                    };
                    offset += rel_lo;
                    let cand = val_lo + frac * (val_hi - val_lo);
                    if cand > min_t + 1e-12 && cand < max_t - 1e-12 {
                        let dup = v
                            .last()
                            .map(|&prev: &f64| (cand - prev).abs() <= 1e-12)
                            .unwrap_or(false);
                        if !dup {
                            v.push(cand);
                        }
                    }
                }
                if v.is_empty() {
                    v.push(0.5 * (min_t + max_t));
                }
                v
            }
            KnotPlacement::Custom(custom) => {
                if custom.is_empty() {
                    return Err(LoadfcstError::InvalidParameter {
                        name: "knots".to_string(),
                        reason: "custom interior knots cannot be empty".to_string(),
                    });
                }
                let mut prev = min_t;
                for &k in custom {
                    if !k.is_finite() || k <= prev || k >= max_t {
                        return Err(LoadfcstError::InvalidParameter {
                            name: "knots".to_string(),
                            reason: format!(
                                "custom knot {k} must be strictly increasing inside ({min_t}, {max_t})"
                            ),
                        });
                    }
                    prev = k;
                }
                custom.clone()
            }
        };
        interior.sort_by(f64::total_cmp);

        let n_basis = interior.len() + degree + 1;
        let mut knots = Vec::with_capacity(n_basis + degree + 1);
        for _ in 0..=degree {
            knots.push(min_t);
        }
        knots.extend_from_slice(&interior);
        for _ in 0..=degree {
            knots.push(max_t);
        }

        Ok(Self {
            degree,
            knots,
            n_basis,
            lower_bound: min_t,
            upper_bound: max_t,
            extrapolation,
        })
    }

    /// Evaluates the raw `n x J` B-spline design matrix `B(x)` via Cox-de Boor recursion.
    pub fn eval_matrix(&self, x: &[f64]) -> Result<Matrix> {
        if x.is_empty() {
            return Err(LoadfcstError::InsufficientObservations {
                required: 1,
                actual: 0,
            });
        }
        let n = x.len();
        let j_cnt = self.n_basis;
        let mut out = Matrix::zeros(n, j_cnt)?;
        let out_data = out.as_mut_slice();

        // Precompute boundary values and slopes for fast LinearBoundary extrapolation.
        let b_lo = self.eval_in_domain_derivatives(self.lower_bound, 0);
        let d_lo = self.eval_in_domain_derivatives(self.lower_bound, 1);
        let b_hi = self.eval_in_domain_derivatives(self.upper_bound, 0);
        let d_hi = self.eval_in_domain_derivatives(self.upper_bound, 1);

        for (r, &xv) in x.iter().enumerate() {
            if !xv.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: format!("BSplineBasis::eval_matrix at row {r}"),
                });
            }
            let row = &mut out_data[r * j_cnt..(r + 1) * j_cnt];
            if xv < self.lower_bound {
                match self.extrapolation {
                    SplineExtrapolation::LinearBoundary => {
                        let dx = xv - self.lower_bound;
                        for j in 0..j_cnt {
                            row[j] = b_lo[j] + d_lo[j] * dx;
                        }
                    }
                    SplineExtrapolation::Clamp => {
                        row.copy_from_slice(&b_lo);
                    }
                }
            } else if xv > self.upper_bound {
                match self.extrapolation {
                    SplineExtrapolation::LinearBoundary => {
                        let dx = xv - self.upper_bound;
                        for j in 0..j_cnt {
                            row[j] = b_hi[j] + d_hi[j] * dx;
                        }
                    }
                    SplineExtrapolation::Clamp => {
                        row.copy_from_slice(&b_hi);
                    }
                }
            } else {
                self.eval_in_domain_value_into(xv, row);
            }
        }
        Ok(out)
    }

    /// Evaluates the degree-`k` local nonzero B-spline basis values at in-domain point `x`
    /// into `n_vals[..=k]`, returning the starting basis column index `base = span - k`.
    #[inline]
    fn eval_in_domain_local_basis(&self, x: f64, n_vals: &mut [f64; 6]) -> usize {
        let k = self.degree;
        let j_cnt = self.n_basis;
        let t = &self.knots;

        let at_upper = (x - self.upper_bound).abs() <= 1e-15 || x >= self.upper_bound;
        let span = if at_upper {
            let mut s = j_cnt - 1;
            while s > k && t[s] >= t[s + 1] {
                s -= 1;
            }
            s
        } else {
            let rel = t[k..j_cnt].partition_point(|&tk| tk <= x);
            (k + rel).saturating_sub(1).clamp(k, j_cnt - 1)
        };

        let mut left = [0.0_f64; 6];
        let mut right = [0.0_f64; 6];
        n_vals[0] = 1.0;
        for j in 1..=k {
            left[j] = x - t[span + 1 - j];
            right[j] = t[span + j] - x;
            let mut saved = 0.0_f64;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                let temp = if denom > 0.0 { n_vals[r] / denom } else { 0.0 };
                n_vals[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            n_vals[j] = saved;
        }
        span - k
    }

    /// Evaluates the degree-`k` B-spline basis at in-domain point `x` directly into `row`
    /// using Piegl & Tiller's local-support algorithm (O(log J + k^2), zero heap allocations).
    #[inline]
    fn eval_in_domain_value_into(&self, x: f64, row: &mut [f64]) {
        let k = self.degree;
        let mut n_vals = [0.0_f64; 6];
        let base = self.eval_in_domain_local_basis(x, &mut n_vals);
        row[base..=(base + k)].copy_from_slice(&n_vals[..=k]);
    }

    /// Accumulates column sums `c = B(x)^T 1` directly using local support (zero dense allocation).
    pub(crate) fn eval_col_sums(&self, x: &[f64]) -> Result<Vec<f64>> {
        let j_cnt = self.n_basis;
        let k = self.degree;
        let b_lo = self.eval_in_domain_derivatives(self.lower_bound, 0);
        let d_lo = self.eval_in_domain_derivatives(self.lower_bound, 1);
        let b_hi = self.eval_in_domain_derivatives(self.upper_bound, 0);
        let d_hi = self.eval_in_domain_derivatives(self.upper_bound, 1);
        let mut sums = vec![0.0_f64; j_cnt];
        let mut comp = vec![0.0_f64; j_cnt];
        let mut n_vals = [0.0_f64; 6];
        for (r, &xv) in x.iter().enumerate() {
            if !xv.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: format!("BSplineBasis::eval_col_sums at row {r}"),
                });
            }
            if xv < self.lower_bound {
                match self.extrapolation {
                    SplineExtrapolation::LinearBoundary => {
                        let dx = xv - self.lower_bound;
                        for j in 0..j_cnt {
                            neumaier_add_step(&mut sums[j], &mut comp[j], b_lo[j] + d_lo[j] * dx);
                        }
                    }
                    SplineExtrapolation::Clamp => {
                        for j in 0..j_cnt {
                            neumaier_add_step(&mut sums[j], &mut comp[j], b_lo[j]);
                        }
                    }
                }
            } else if xv > self.upper_bound {
                match self.extrapolation {
                    SplineExtrapolation::LinearBoundary => {
                        let dx = xv - self.upper_bound;
                        for j in 0..j_cnt {
                            neumaier_add_step(&mut sums[j], &mut comp[j], b_hi[j] + d_hi[j] * dx);
                        }
                    }
                    SplineExtrapolation::Clamp => {
                        for j in 0..j_cnt {
                            neumaier_add_step(&mut sums[j], &mut comp[j], b_hi[j]);
                        }
                    }
                }
            } else {
                let base = self.eval_in_domain_local_basis(xv, &mut n_vals);
                for r_off in 0..=k {
                    neumaier_add_step(
                        &mut sums[base + r_off],
                        &mut comp[base + r_off],
                        n_vals[r_off],
                    );
                }
            }
        }
        for j in 0..j_cnt {
            sums[j] += comp[j];
        }
        Ok(sums)
    }

    /// Evaluates the constrained spline basis `B(x) * Z_c` directly via local support (`k + 1`
    /// nonzeros per row), eliminating the dense `n x J` intermediate allocation and full matmul.
    pub(crate) fn eval_constrained_matrix(&self, x: &[f64], zc: &Matrix) -> Result<Matrix> {
        let n = x.len();
        let j_cnt = self.n_basis;
        let jc = zc.cols();
        let k = self.degree;
        let z_data = zc.as_slice();
        let mut out = Matrix::zeros(n, jc)?;
        let out_data = out.as_mut_slice();

        let b_lo = self.eval_in_domain_derivatives(self.lower_bound, 0);
        let d_lo = self.eval_in_domain_derivatives(self.lower_bound, 1);
        let b_hi = self.eval_in_domain_derivatives(self.upper_bound, 0);
        let d_hi = self.eval_in_domain_derivatives(self.upper_bound, 1);
        let mut bz_lo = vec![0.0_f64; jc];
        let mut dz_lo = vec![0.0_f64; jc];
        let mut bz_hi = vec![0.0_f64; jc];
        let mut dz_hi = vec![0.0_f64; jc];
        for j in 0..j_cnt {
            let z_row = &z_data[j * jc..(j + 1) * jc];
            for c in 0..jc {
                bz_lo[c] += b_lo[j] * z_row[c];
                dz_lo[c] += d_lo[j] * z_row[c];
                bz_hi[c] += b_hi[j] * z_row[c];
                dz_hi[c] += d_hi[j] * z_row[c];
            }
        }

        let mut n_vals = [0.0_f64; 6];
        for (r, &xv) in x.iter().enumerate() {
            if !xv.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: format!("BSplineBasis::eval_constrained_matrix at row {r}"),
                });
            }
            let row = &mut out_data[r * jc..(r + 1) * jc];
            if xv < self.lower_bound {
                match self.extrapolation {
                    SplineExtrapolation::LinearBoundary => {
                        let dx = xv - self.lower_bound;
                        for c in 0..jc {
                            row[c] = bz_lo[c] + dz_lo[c] * dx;
                        }
                    }
                    SplineExtrapolation::Clamp => row.copy_from_slice(&bz_lo),
                }
            } else if xv > self.upper_bound {
                match self.extrapolation {
                    SplineExtrapolation::LinearBoundary => {
                        let dx = xv - self.upper_bound;
                        for c in 0..jc {
                            row[c] = bz_hi[c] + dz_hi[c] * dx;
                        }
                    }
                    SplineExtrapolation::Clamp => row.copy_from_slice(&bz_hi),
                }
            } else {
                let base = self.eval_in_domain_local_basis(xv, &mut n_vals);
                for (r_off, &bv) in n_vals.iter().enumerate().take(k + 1) {
                    if bv == 0.0 {
                        continue;
                    }
                    let z_row = &z_data[(base + r_off) * jc..(base + r_off + 1) * jc];
                    for c in 0..jc {
                        row[c] += bv * z_row[c];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Evaluates the `deriv_order`-th analytic derivative (`0..=degree`) of all `J` basis functions at `x`.
    pub fn eval_derivatives(&self, x: f64, deriv_order: usize) -> Result<Vec<f64>> {
        if !x.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "BSplineBasis::eval_derivatives".to_string(),
            });
        }
        if deriv_order > self.degree {
            return Err(LoadfcstError::InvalidParameter {
                name: "deriv_order".to_string(),
                reason: format!(
                    "deriv_order {deriv_order} exceeds spline degree {}",
                    self.degree
                ),
            });
        }
        if x < self.lower_bound {
            return Ok(match (self.extrapolation, deriv_order) {
                (SplineExtrapolation::LinearBoundary, 0) => {
                    let b = self.eval_in_domain_derivatives(self.lower_bound, 0);
                    let d = self.eval_in_domain_derivatives(self.lower_bound, 1);
                    let dx = x - self.lower_bound;
                    b.iter()
                        .zip(d.iter())
                        .map(|(&bi, &di)| bi + di * dx)
                        .collect()
                }
                (SplineExtrapolation::LinearBoundary, 1) => {
                    self.eval_in_domain_derivatives(self.lower_bound, 1)
                }
                (SplineExtrapolation::Clamp, 0) => {
                    self.eval_in_domain_derivatives(self.lower_bound, 0)
                }
                _ => vec![0.0; self.n_basis],
            });
        }
        if x > self.upper_bound {
            return Ok(match (self.extrapolation, deriv_order) {
                (SplineExtrapolation::LinearBoundary, 0) => {
                    let b = self.eval_in_domain_derivatives(self.upper_bound, 0);
                    let d = self.eval_in_domain_derivatives(self.upper_bound, 1);
                    let dx = x - self.upper_bound;
                    b.iter()
                        .zip(d.iter())
                        .map(|(&bi, &di)| bi + di * dx)
                        .collect()
                }
                (SplineExtrapolation::LinearBoundary, 1) => {
                    self.eval_in_domain_derivatives(self.upper_bound, 1)
                }
                (SplineExtrapolation::Clamp, 0) => {
                    self.eval_in_domain_derivatives(self.upper_bound, 0)
                }
                _ => vec![0.0; self.n_basis],
            });
        }
        Ok(self.eval_in_domain_derivatives(x, deriv_order))
    }

    fn eval_in_domain_derivatives(&self, x: f64, deriv_order: usize) -> Vec<f64> {
        let k = self.degree;
        let j_cnt = self.n_basis;
        let t = &self.knots;
        let target_deg = k - deriv_order;

        // Degree-0 indicators for all j in 0..(j_cnt + k).
        let n0 = j_cnt + k;
        let mut basis = vec![0.0_f64; n0];
        let at_upper = (x - self.upper_bound).abs() <= 1e-15 || x >= self.upper_bound;
        if at_upper {
            // Find the last non-degenerate interval [t_j, t_{j+1}].
            for j in (0..n0).rev() {
                if t[j] < t[j + 1] {
                    basis[j] = 1.0;
                    break;
                }
            }
        } else {
            for j in 0..n0 {
                if t[j] <= x && x < t[j + 1] {
                    basis[j] = 1.0;
                    break;
                }
            }
        }

        // Cox-de Boor upward recursion up to degree `k - deriv_order`.
        for d in 1..=target_deg {
            let cur_len = n0 - d;
            let mut next = vec![0.0_f64; cur_len];
            for j in 0..cur_len {
                let denom1 = t[j + d] - t[j];
                let left = if denom1 > 0.0 {
                    ((x - t[j]) / denom1) * basis[j]
                } else {
                    0.0
                };
                let denom2 = t[j + d + 1] - t[j + 1];
                let right = if denom2 > 0.0 {
                    ((t[j + d + 1] - x) / denom2) * basis[j + 1]
                } else {
                    0.0
                };
                next[j] = left + right;
            }
            basis = next;
        }

        // Analytic differentiation steps from degree `k - deriv_order + 1` to `k`.
        for step in 1..=deriv_order {
            let d = target_deg + step;
            let cur_len = n0 - d;
            let mut next = vec![0.0_f64; cur_len];
            let df = d as f64;
            for j in 0..cur_len {
                let denom1 = t[j + d] - t[j];
                let left = if denom1 > 0.0 {
                    df * basis[j] / denom1
                } else {
                    0.0
                };
                let denom2 = t[j + d + 1] - t[j + 1];
                let right = if denom2 > 0.0 {
                    df * basis[j + 1] / denom2
                } else {
                    0.0
                };
                next[j] = left - right;
            }
            basis = next;
        }

        basis
    }

    /// Builds the `J x J` roughness penalty matrix according to `penalty_type`.
    pub fn penalty_matrix(&self, penalty_type: PenaltyType) -> Result<Matrix> {
        let j_cnt = self.n_basis;
        match penalty_type {
            PenaltyType::SecondDifference => {
                if j_cnt < 3 {
                    return Matrix::zeros(j_cnt, j_cnt);
                }
                let r_rows = j_cnt - 2;
                let mut d2 = Matrix::zeros(r_rows, j_cnt)?;
                for r in 0..r_rows {
                    d2.set(r, r, 1.0)?;
                    d2.set(r, r + 1, -2.0)?;
                    d2.set(r, r + 2, 1.0)?;
                }
                let mut pen = d2.xtx(1)?;
                pen.symmetrize_in_place()?;
                Ok(pen)
            }
            PenaltyType::IntegratedSecondDerivative => {
                if self.degree < 2 {
                    return Matrix::zeros(j_cnt, j_cnt);
                }
                let mut omega = Matrix::zeros(j_cnt, j_cnt)?;
                let om_data = omega.as_mut_slice();

                // 2-point Gauss-Legendre is exact for degree <= 3 (integrand degree <= 2);
                // 4-point Gauss-Legendre is exact for degree 4-5 (integrand degree <= 6).
                let gl_2: [(f64, f64); 2] =
                    [(-1.0 / 3.0_f64.sqrt(), 1.0), (1.0 / 3.0_f64.sqrt(), 1.0)];
                let gl_4: [(f64, f64); 4] = [
                    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
                    (-0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
                    (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
                    (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
                ];
                let quad: &[(f64, f64)] = if self.degree <= 3 { &gl_2 } else { &gl_4 };

                for s in 0..(self.knots.len() - 1) {
                    let a = self.knots[s];
                    let b = self.knots[s + 1];
                    if b - a <= 1e-15 {
                        continue;
                    }
                    let mid = 0.5 * (a + b);
                    let half = 0.5 * (b - a);
                    for &(xi, w) in quad {
                        let u = mid + half * xi;
                        let d2 = self.eval_in_domain_derivatives(u, 2);
                        let wt = half * w;
                        for i in 0..j_cnt {
                            let di = wt * d2[i];
                            if di == 0.0 {
                                continue;
                            }
                            let row = &mut om_data[i * j_cnt..(i + 1) * j_cnt];
                            for j in i..j_cnt {
                                row[j] += di * d2[j];
                            }
                        }
                    }
                }
                for i in 0..j_cnt {
                    for j in 0..i {
                        om_data[i * j_cnt + j] = om_data[j * j_cnt + i];
                    }
                }
                Ok(omega)
            }
        }
    }
}

/// Configuration for penalized cubic B-spline temperature-response estimation.
#[derive(Debug, Clone)]
pub struct PenalizedSplineConfig {
    /// Spline degree (default: `3` = cubic).
    pub degree: usize,
    /// Interior knot placement (default: `KnotPlacement::Quantile(8)`).
    pub knots: KnotPlacement,
    /// Extrapolation mode beyond historical temperature bounds.
    pub extrapolation: SplineExtrapolation,
    /// Identifiability constraint when combined with intercept/controls.
    pub identifiability: SplineIdentifiability,
    /// Penalty matrix formulation.
    pub penalty_type: PenaltyType,
    /// Smoothing parameter selector (`Gcv`, `Reml`, or `Fixed`).
    pub smoothing: SmoothingSelection,
    /// Comfort reference temperature `T_ref` (degrees Celsius) for relative curve evaluation.
    pub reference_temp_c: f64,
    /// Optional Newey-West HAC configuration for autocorrelation-robust spline bands.
    pub hac_config: Option<NeweyWestConfig>,
}

impl Default for PenalizedSplineConfig {
    fn default() -> Self {
        Self {
            degree: 3,
            knots: KnotPlacement::Quantile(8),
            extrapolation: SplineExtrapolation::LinearBoundary,
            identifiability: SplineIdentifiability::SumToZero,
            penalty_type: PenaltyType::IntegratedSecondDerivative,
            smoothing: SmoothingSelection::Reml,
            reference_temp_c: 18.0,
            hac_config: Some(NeweyWestConfig::default()),
        }
    }
}

/// Single evaluated point on a temperature-response curve relative to `T_ref`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseCurvePoint {
    /// Evaluation temperature in degrees Celsius.
    pub temp_c: f64,
    /// Relative response `f(T) - f(T_ref)`.
    pub response: f64,
    /// Pointwise standard error (HAC or Bayesian posterior).
    pub std_error: f64,
    /// Lower 95% confidence band.
    pub ci_lower_95: f64,
    /// Upper 95% confidence band.
    pub ci_upper_95: f64,
}

/// Fitted penalized cubic B-spline temperature-response model.
#[derive(Debug, Clone)]
pub struct PenalizedSplineFit {
    /// Configuration used.
    pub config: PenalizedSplineConfig,
    /// Constructed B-spline basis.
    pub basis: BSplineBasis,
    /// Optional identifiability constraint matrix `Z_c` (`J x J_c`).
    pub constraint_matrix: Option<Matrix>,
    /// Selected smoothing parameter `lambda*`.
    pub lambda: f64,
    /// Total effective degrees of freedom `edf(lambda*) = tr(S_lambda)`.
    pub edf_total: f64,
    /// Spline-block effective degrees of freedom `edf_spline`.
    pub edf_spline: f64,
    /// Criterion value at `lambda*` (GCV score or negative REML).
    pub criterion_value: f64,
    /// Number of leading unpenalized control columns `q`.
    pub n_controls: usize,
    /// Estimated full parameter vector `[gamma_controls; alpha_spline]`.
    pub coefficients: Vec<f64>,
    /// Fitted values `y_hat`.
    pub fitted: Vec<f64>,
    /// Residuals `e_hat = y - y_hat`.
    pub residuals: Vec<f64>,
    /// Residual sum of squares.
    pub rss: f64,
    /// Scale estimate `sigma^2 = RSS / (n - edf_total)`.
    pub sigma2: f64,
    /// Frequentist classical covariance `sigma^2 H_lambda (X'X) H_lambda`.
    pub cov_frequentist: Matrix,
    /// Bayesian posterior covariance `sigma^2 (X'X + lambda P)^{-1}` (Marra & Wood 2012).
    pub cov_bayesian: Matrix,
    /// Optional Newey-West HAC penalized sandwich covariance.
    pub cov_hac: Option<CovarianceEstimate>,
}

/// Fixed-effects absorption specification for panel / time-series climate-damage regressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedEffectsSpec {
    /// No fixed effects (include standard intercept).
    None,
    /// One-way unit fixed effects `mu_i`.
    UnitOnly,
    /// Two-way unit and time fixed effects `mu_i + lambda_t`.
    TwoWay,
}

/// Configuration for the Deschenes & Greenstone (2011) temperature-bin response model.
#[derive(Debug, Clone)]
pub struct TemperatureBinConfig {
    /// Strictly increasing interior bin cutoff temperatures in degrees Celsius.
    /// Produces `edges.len() + 1` bins: `(-inf, e_0), [e_0, e_1), ..., [e_{k-1}, +inf)`.
    pub bin_edges_c: Vec<f64>,
    /// Zero-based index of the omitted comfort reference bin `b*`.
    pub reference_bin: usize,
    /// Fixed-effects absorption mode.
    pub fixed_effects: FixedEffectsSpec,
    /// Optional Newey-West HAC configuration (for single time series).
    pub hac_config: Option<NeweyWestConfig>,
    /// Optional Driscoll-Kraay configuration (for spatial-temporal panel data).
    pub driscoll_kraay_config: Option<DriscollKraayConfig>,
}

impl Default for TemperatureBinConfig {
    fn default() -> Self {
        Self {
            bin_edges_c: vec![0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
            reference_bin: 4, // [15°C, 20°C) comfort reference bin
            fixed_effects: FixedEffectsSpec::None,
            hac_config: Some(NeweyWestConfig::default()),
            driscoll_kraay_config: None,
        }
    }
}

/// Estimated effect for a single temperature bin relative to the omitted comfort bin `b*`.
#[derive(Debug, Clone)]
pub struct BinEstimate {
    /// Zero-based bin index.
    pub bin_index: usize,
    /// Human-readable bin interval label (e.g., `"[30.0, 35.0) C"`).
    pub label: String,
    /// Lower temperature bound (`f64::NEG_INFINITY` for lowest open bin).
    pub lower_c: f64,
    /// Upper temperature bound (`f64::INFINITY` for highest open bin).
    pub upper_c: f64,
    /// Number of observations falling in this bin.
    pub obs_count: usize,
    /// Whether this bin is the omitted reference bin (`estimate == 0.0`).
    pub is_reference: bool,
    /// Estimated bin coefficient `theta_b`.
    pub estimate: f64,
    /// Robust standard error (Driscoll-Kraay, Newey-West HAC, or classical OLS).
    pub std_error: f64,
    /// Two-sided `p`-value.
    pub p_value: f64,
}

/// Fitted Deschenes & Greenstone (2011) temperature-bin climate-damage regression.
#[derive(Debug, Clone)]
pub struct TemperatureBinFit {
    /// Configuration used.
    pub config: TemperatureBinConfig,
    /// Estimated response for every temperature bin (including reference bin at `0.0`).
    pub bin_estimates: Vec<BinEstimate>,
    /// Underlying OLS solution on (optionally demeaned) data.
    pub ols: OlsSolution,
    /// Absorbed fixed-effects degrees of freedom `p_fe`.
    pub absorbed_fe_dof: usize,
    /// Optional Newey-West HAC covariance.
    pub cov_hac: Option<CovarianceEstimate>,
    /// Optional Driscoll-Kraay panel covariance.
    pub cov_driscoll_kraay: Option<CovarianceEstimate>,
}

/// Configuration for piecewise-linear or quadratic-tail HDD/CDD response models.
#[derive(Debug, Clone)]
pub struct HddCddConfig {
    /// Heating degree base temperature `T_heat` in degrees Celsius (default: `18.3333°C = 65°F`).
    pub base_heat_c: f64,
    /// Cooling degree base temperature `T_cool` in degrees Celsius (default: `18.3333°C = 65°F`).
    pub base_cool_c: f64,
    /// Whether to include quadratic tail terms `HDD^2` and `CDD^2` (nonlinear curvature).
    pub include_quadratic_tails: bool,
    /// Whether to search for optimal thresholds `(T_heat*, T_cool*)` via profile OLS.
    pub estimate_thresholds: bool,
    /// Optional Newey-West HAC configuration.
    pub hac_config: Option<NeweyWestConfig>,
}

impl Default for HddCddConfig {
    fn default() -> Self {
        let base = crate::calendar::STANDARD_DEGREE_DAY_BASE_C;
        Self {
            base_heat_c: base,
            base_cool_c: base,
            include_quadratic_tails: true,
            estimate_thresholds: false,
            hac_config: Some(NeweyWestConfig::default()),
        }
    }
}

/// Fitted piecewise-linear or nonlinear HDD/CDD temperature-response model.
#[derive(Debug, Clone)]
pub struct HddCddFit {
    /// Configuration used (with estimated thresholds populated if `estimate_thresholds` was true).
    pub config: HddCddConfig,
    /// Estimated linear heating slope `beta_H`.
    pub hdd_slope: f64,
    /// Optional quadratic heating curvature `beta_H2`.
    pub hdd_quad: Option<f64>,
    /// Estimated linear cooling slope `beta_C`.
    pub cdd_slope: f64,
    /// Optional quadratic cooling curvature `beta_C2`.
    pub cdd_quad: Option<f64>,
    /// Core OLS solution.
    pub ols: OlsSolution,
    /// Optional Newey-West HAC covariance.
    pub cov_hac: Option<CovarianceEstimate>,
}

/// Constructs an orthonormal Householder nullspace `Z_c` (`J x (J - 1)`) orthogonal to `c`.
fn householder_nullspace(c: &[f64]) -> Result<Matrix> {
    let j = c.len();
    if j < 2 {
        return Err(LoadfcstError::InvalidParameter {
            name: "constraint_vector".to_string(),
            reason: "basis dimension must be >= 2 for identifiability constraint".to_string(),
        });
    }
    let norm = c.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm <= F64_EPS {
        return Err(LoadfcstError::SingularMatrix {
            context: "householder_nullspace(zero constraint vector)".to_string(),
        });
    }
    let mut v = c.to_vec();
    let alpha = if v[0] >= 0.0 { -norm } else { norm };
    v[0] -= alpha;
    let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
    let beta = if v_norm_sq > 0.0 {
        2.0 / v_norm_sq
    } else {
        0.0
    };

    // Columns 1..j of H = I - beta * v * v^T.
    let mut zc = Matrix::zeros(j, j - 1)?;
    let z_data = zc.as_mut_slice();
    for col_out in 0..(j - 1) {
        let orig_col = col_out + 1;
        let factor = beta * v[orig_col];
        for row in 0..j {
            let eye = if row == orig_col { 1.0 } else { 0.0 };
            z_data[row * (j - 1) + col_out] = eye - factor * v[row];
        }
    }
    Ok(zc)
}

/// Evaluates GCV or REML criterion and solution components in `O(p^3)` via stacked Householder QR
/// on `[R_X; sqrt(lambda) * R_P]` without squaring the condition number `kappa(X)`.
struct LambdaEval {
    theta: Vec<f64>,
    edf_total: f64,
    edf_spline: f64,
    criterion: f64,
    h_lambda: Matrix,
}

#[allow(clippy::too_many_arguments)]
fn eval_penalized_lambda(
    n: usize,
    q: usize,
    r_x: &Matrix,
    xtx: &Matrix,
    qty: &[f64],
    rss_orth: f64,
    r_p_padded: &Matrix,
    pos_evals: &[f64],
    lambda: f64,
    selection: SmoothingSelection,
    need_inverse: bool,
) -> Result<LambdaEval> {
    let p = r_x.cols();
    let r_rows = r_p_padded.rows();

    let m_stack = if lambda > 0.0 && r_rows > 0 {
        let scaled_rp = r_p_padded.scale(lambda.sqrt())?;
        r_x.vstack(&scaled_rp)?
    } else {
        r_x.clone()
    };
    let mut b_stack = Vec::with_capacity(m_stack.rows());
    b_stack.extend_from_slice(qty);
    b_stack.resize(m_stack.rows(), 0.0);

    let qr = qr_pivoted(&m_stack)?;
    let theta = qr.solve_least_squares(&b_stack)?;

    // RSS = rss_orth + ||qty - R_X * theta||_2^2.
    let rx_theta = r_x.matvec(&theta)?;
    let mut diff_s = 0.0_f64;
    let mut diff_c = 0.0_f64;
    for (&a_v, &b_v) in qty.iter().zip(rx_theta.iter()) {
        let d = a_v - b_v;
        neumaier_add_step(&mut diff_s, &mut diff_c, d * d);
    }
    let rss = (rss_orth + diff_s + diff_c).max(0.0);

    // edf_total = tr((M'M)^{-1} R_X^T R_X) = || (R_X * Pi) R_{11}^{-1} ||_F^2 via forward solve on R_{11}^T.
    let r_act = qr.rank;
    let r_fac = qr.r_factor.as_slice();
    let rx_data = r_x.as_slice();
    let mut edf_total = 0.0_f64;
    let mut z = vec![0.0_f64; r_act];
    for row_i in 0..p {
        let rx_row = &rx_data[row_i * p..(row_i + 1) * p];
        for j in 0..r_act {
            let mut sum = rx_row[qr.perm[j]];
            for k in 0..j {
                sum -= r_fac[k * p + j] * z[k];
            }
            let diag = r_fac[j * p + j];
            z[j] = if diag.abs() > F64_EPS {
                sum / diag
            } else {
                0.0
            };
        }
        for &zv in &z {
            edf_total += zv * zv;
        }
    }

    let criterion = match selection {
        SmoothingSelection::Fixed(_) => rss,
        SmoothingSelection::Gcv { gamma } => {
            let denom = (n as f64) - gamma * edf_total;
            if denom <= 1e-6 {
                f64::INFINITY
            } else {
                (n as f64) * rss / (denom * denom)
            }
        }
        SmoothingSelection::Reml => {
            let r_p = pos_evals.len();
            let m0 = p.saturating_sub(r_p);
            let n_minus_m0 = (n as f64) - (m0 as f64);
            if n_minus_m0 <= 1.0 || lambda <= 0.0 || r_act < p {
                f64::INFINITY
            } else {
                let rp_theta = r_p_padded.matvec(&theta)?;
                let rss_pen = (rss + lambda * fast_norm_sq_4x(&rp_theta)).max(f64::MIN_POSITIVE);
                let mut ln_s = 0.0_f64;
                let mut ln_c = 0.0_f64;
                for j in 0..p {
                    neumaier_add_step(&mut ln_s, &mut ln_c, r_fac[j * p + j].abs().ln());
                }
                let log_det_a = 2.0 * (ln_s + ln_c);
                let sum_ln_mu: f64 = pos_evals.iter().map(|&mu| (lambda * mu).ln()).sum();
                0.5 * n_minus_m0 * (rss_pen / n_minus_m0).ln() + 0.5 * log_det_a - 0.5 * sum_ln_mu
            }
        }
    };

    let (h_lambda, edf_spline) = if need_inverse {
        let h_inv = qr.gram_inverse()?;
        let h_xtx = h_inv.matmul(xtx)?;
        let mut spl_edf = 0.0_f64;
        for j in q..p {
            spl_edf += h_xtx.get(j, j)?;
        }
        (h_inv, spl_edf)
    } else {
        (Matrix::zeros(0, 0)?, 0.0)
    };

    Ok(LambdaEval {
        theta,
        edf_total,
        edf_spline,
        criterion,
        h_lambda,
    })
}

/// Fits a penalized cubic B-spline temperature-response model with GCV or REML smoothing.
pub fn fit_penalized_spline(
    y: &[f64],
    temps_c: &[f64],
    controls: Option<&Matrix>,
    config: &PenalizedSplineConfig,
) -> Result<PenalizedSplineFit> {
    let n = y.len();
    if n != temps_c.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "fit_penalized_spline".to_string(),
            expected: format!("temps_c length {n}"),
            actual: format!("temps_c length {}", temps_c.len()),
        });
    }
    if n < 10 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 10,
            actual: n,
        });
    }
    if y.iter().any(|v| !v.is_finite()) || temps_c.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "fit_penalized_spline".to_string(),
        });
    }
    if let Some(z) = controls {
        if z.rows() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "fit_penalized_spline(controls)".to_string(),
                expected: format!("{n} rows"),
                actual: format!("{} rows", z.rows()),
            });
        }
        z.validate_finite("fit_penalized_spline(controls)")?;
    }
    if let SmoothingSelection::Fixed(lam) = config.smoothing {
        if !lam.is_finite() || lam < 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "lambda".to_string(),
                reason: format!("fixed lambda must be finite and >= 0, got {lam}"),
            });
        }
    }
    if let SmoothingSelection::Gcv { gamma } = config.smoothing {
        if !gamma.is_finite() || gamma < 1.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "gamma".to_string(),
                reason: format!("GCV inflation gamma must be >= 1.0, got {gamma}"),
            });
        }
    }

    let basis = BSplineBasis::from_temperatures(
        temps_c,
        config.degree,
        &config.knots,
        config.extrapolation,
    )?;
    let raw_p = basis.penalty_matrix(config.penalty_type)?;

    let (constraint_matrix, b_eff, p_b) = match config.identifiability {
        SplineIdentifiability::Unconstrained => {
            let raw_b = basis.eval_matrix(temps_c)?;
            (None, raw_b, raw_p)
        }
        SplineIdentifiability::SumToZero => {
            let c_vec = basis.eval_col_sums(temps_c)?;
            let zc = householder_nullspace(&c_vec)?;
            let b_red = basis.eval_constrained_matrix(temps_c, &zc)?;
            let p_red = zc.transpose()?.matmul(&raw_p)?.matmul(&zc)?;
            (Some(zc), b_red, p_red)
        }
        SplineIdentifiability::AnchorReference(t_ref) => {
            let ref_mat = basis.eval_matrix(&[t_ref])?;
            let c_vec = ref_mat.row(0)?.to_vec();
            let zc = householder_nullspace(&c_vec)?;
            let b_red = basis.eval_constrained_matrix(temps_c, &zc)?;
            let p_red = zc.transpose()?.matmul(&raw_p)?.matmul(&zc)?;
            (Some(zc), b_red, p_red)
        }
    };

    // Build full design matrix X = [Z, B_eff].
    // If no controls are supplied and spline is constrained, prepend an intercept column.
    let (x, n_controls) = match controls {
        Some(z) => (z.hstack(&b_eff)?, z.cols()),
        None => {
            if config.identifiability == SplineIdentifiability::Unconstrained {
                (b_eff, 0)
            } else {
                let intercept = Matrix::from_row_major(n, 1, vec![1.0; n])?;
                (intercept.hstack(&b_eff)?, 1)
            }
        }
    };

    let p = x.cols();
    if n <= p {
        return Err(LoadfcstError::InsufficientObservations {
            required: p + 1,
            actual: n,
        });
    }

    // Build padded penalty square-root factor R_P_padded = [0_{r_P x q}, R_P] (r_P x p).
    let j_c = p - n_controls;
    let (r_p, pos_evals) = symmetric_psd_sqrt_factor(&p_b, 1e-12)?;
    let r_p_padded = if n_controls == 0 {
        r_p
    } else {
        let zeros_q = Matrix::zeros(r_p.rows(), n_controls)?;
        zeros_q.hstack(&r_p)?
    };
    let _ = j_c;
    let n_threads = config.hac_config.as_ref().map(|h| h.n_threads).unwrap_or(1);
    let (r_x, qty, rss_orth) = thin_qr_factor_and_qty_with_threads(&x, y, n_threads)?;
    let xtx = r_x.xtx(1)?;

    let best_lambda = match config.smoothing {
        SmoothingSelection::Fixed(lam) => lam,
        SmoothingSelection::Gcv { .. } | SmoothingSelection::Reml => {
            // Coarse grid over log10(lambda) in [-6, 10] (33 points).
            let mut best_log10 = 0.0_f64;
            let mut best_crit = f64::INFINITY;
            for step in 0..=32 {
                let log10_lam = -6.0 + 0.5 * (step as f64);
                let lam = 10.0_f64.powf(log10_lam);
                if let Ok(ev) = eval_penalized_lambda(
                    n,
                    n_controls,
                    &r_x,
                    &xtx,
                    &qty,
                    rss_orth,
                    &r_p_padded,
                    &pos_evals,
                    lam,
                    config.smoothing,
                    false,
                ) {
                    if ev.criterion < best_crit {
                        best_crit = ev.criterion;
                        best_log10 = log10_lam;
                    }
                }
            }
            let lo = (best_log10 - 1.0).max(-8.0);
            let hi = (best_log10 + 1.0).min(12.0);
            let (opt_log10, _) = brent_minimize(
                |log10_lam| {
                    let lam = 10.0_f64.powf(log10_lam);
                    let ev = eval_penalized_lambda(
                        n,
                        n_controls,
                        &r_x,
                        &xtx,
                        &qty,
                        rss_orth,
                        &r_p_padded,
                        &pos_evals,
                        lam,
                        config.smoothing,
                        false,
                    )?;
                    Ok(ev.criterion)
                },
                lo,
                hi,
                1e-8,
                80,
            )?;
            10.0_f64.powf(opt_log10)
        }
    };

    let final_eval = eval_penalized_lambda(
        n,
        n_controls,
        &r_x,
        &xtx,
        &qty,
        rss_orth,
        &r_p_padded,
        &pos_evals,
        best_lambda,
        config.smoothing,
        true,
    )?;

    let mut fitted = vec![0.0_f64; n];
    x.matvec_fast_into(&final_eval.theta, &mut fitted)?;
    let mut residuals = vec![0.0_f64; n];
    let mut rss_s = 0.0_f64;
    let mut rss_c = 0.0_f64;
    for i in 0..n {
        let e = y[i] - fitted[i];
        residuals[i] = e;
        neumaier_add_step(&mut rss_s, &mut rss_c, e * e);
    }
    let rss = rss_s + rss_c;
    let df_eff = ((n as f64) - final_eval.edf_total).max(1.0);
    let sigma2 = rss / df_eff;
    let cov_bayesian = final_eval.h_lambda.scale(sigma2)?;
    let mut cov_frequentist = final_eval
        .h_lambda
        .matmul(&xtx)?
        .matmul(&final_eval.h_lambda)?
        .scale(sigma2)?;
    cov_frequentist.symmetrize_in_place()?;

    let cov_hac = if let Some(hac_cfg) = &config.hac_config {
        Some(newey_west_hac(
            &x,
            &residuals,
            &final_eval.theta,
            &final_eval.h_lambda,
            final_eval.edf_total,
            hac_cfg,
        )?)
    } else {
        None
    };

    Ok(PenalizedSplineFit {
        config: config.clone(),
        basis,
        constraint_matrix,
        lambda: best_lambda,
        edf_total: final_eval.edf_total,
        edf_spline: final_eval.edf_spline,
        criterion_value: final_eval.criterion,
        n_controls,
        coefficients: final_eval.theta,
        fitted,
        residuals,
        rss,
        sigma2,
        cov_frequentist,
        cov_bayesian,
        cov_hac,
    })
}

/// Evaluates the constrained spline design rows `B_tilde(temps)` matching `fit`.
pub(crate) fn eval_constrained_spline_basis(
    fit: &PenalizedSplineFit,
    temps_c: &[f64],
) -> Result<Matrix> {
    match &fit.constraint_matrix {
        Some(zc) => fit.basis.eval_constrained_matrix(temps_c, zc),
        None => fit.basis.eval_matrix(temps_c),
    }
}

/// Evaluates the relative temperature-response curve `f(T) - f(T_ref)` and 95% confidence bands
/// over an evaluation temperature grid.
pub fn evaluate_spline_response_curve(
    fit: &PenalizedSplineFit,
    temp_grid_c: &[f64],
    use_hac: bool,
) -> Result<Vec<ResponseCurvePoint>> {
    if temp_grid_c.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    let b_grid = eval_constrained_spline_basis(fit, temp_grid_c)?;
    let b_ref_mat = eval_constrained_spline_basis(fit, &[fit.config.reference_temp_c])?;
    let b_ref = b_ref_mat.row(0)?;

    let q = fit.n_controls;
    let j_c = b_grid.cols();
    let alpha = &fit.coefficients[q..];
    let vcov_full = if use_hac {
        fit.cov_hac
            .as_ref()
            .map(|c| &c.vcov)
            .unwrap_or(&fit.cov_bayesian)
    } else {
        &fit.cov_bayesian
    };

    let df_eff = ((fit.fitted.len() as f64) - fit.edf_total).max(1.0);
    let t_crit = student_t_inv_cdf(0.975, df_eff)?;

    let mut points = Vec::with_capacity(temp_grid_c.len());
    for (idx, &t_c) in temp_grid_c.iter().enumerate() {
        let b_row = b_grid.row(idx)?;
        let mut diff = Vec::with_capacity(j_c);
        for j in 0..j_c {
            diff.push(b_row[j] - b_ref[j]);
        }
        let mut resp = 0.0_f64;
        for (&dj, &aj) in diff.iter().zip(alpha.iter()) {
            resp += dj * aj;
        }
        let mut var = 0.0_f64;
        for (i, &di) in diff.iter().enumerate().take(j_c) {
            for (j, &dj) in diff.iter().enumerate().take(j_c) {
                var += di * vcov_full.get(q + i, q + j)? * dj;
            }
        }
        let se = if var > 0.0 { var.sqrt() } else { 0.0 };
        points.push(ResponseCurvePoint {
            temp_c: t_c,
            response: resp,
            std_error: se,
            ci_lower_95: resp - t_crit * se,
            ci_upper_95: resp + t_crit * se,
        });
    }
    Ok(points)
}

/// Maps a temperature `temp_c` to its zero-based bin index given strictly increasing `edges`.
pub(crate) fn assign_temp_bin(temp_c: f64, edges: &[f64]) -> usize {
    for (i, &edge) in edges.iter().enumerate() {
        if temp_c < edge {
            return i;
        }
    }
    edges.len()
}

fn format_bin_label(bin_idx: usize, edges: &[f64]) -> (String, f64, f64) {
    let n_bins = edges.len() + 1;
    if bin_idx == 0 {
        (
            format!("(-inf, {:.1}) C", edges[0]),
            f64::NEG_INFINITY,
            edges[0],
        )
    } else if bin_idx == n_bins - 1 {
        let lo = edges[edges.len() - 1];
        (format!("[{lo:.1}, +inf) C"), lo, f64::INFINITY)
    } else {
        let lo = edges[bin_idx - 1];
        let hi = edges[bin_idx];
        (format!("[{lo:.1}, {hi:.1}) C"), lo, hi)
    }
}

/// Counts connected components of the bipartite `(unit, time)` incidence graph via BFS.
fn count_bipartite_components(u_idx: &[usize], t_idx: &[usize], g1: usize, g2: usize) -> usize {
    let total = g1 + g2;
    let mut adj = vec![Vec::<usize>::new(); total];
    for (&u, &t) in u_idx.iter().zip(t_idx.iter()) {
        let t_node = g1 + t;
        adj[u].push(t_node);
        adj[t_node].push(u);
    }
    let mut visited = vec![false; total];
    let mut components = 0_usize;
    let mut queue = VecDeque::new();
    for start in 0..total {
        if visited[start] || adj[start].is_empty() {
            continue;
        }
        components += 1;
        visited[start] = true;
        queue.push_back(start);
        while let Some(node) = queue.pop_front() {
            for &nbr in &adj[node] {
                if !visited[nbr] {
                    visited[nbr] = true;
                    queue.push_back(nbr);
                }
            }
        }
    }
    components.max(1)
}

/// Absorbs one-way or two-way fixed effects from `y` and every column of `x`, returning
/// `(x_demeaned, y_demeaned, absorbed_fe_dof)`.
fn absorb_fixed_effects(
    x: &Matrix,
    y: &[f64],
    panel: &PanelIndex,
    spec: FixedEffectsSpec,
) -> Result<(Matrix, Vec<f64>, usize)> {
    let n = x.rows();
    let p = x.cols();
    if panel.unit_ids.len() != n || panel.time_ids.len() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: "absorb_fixed_effects".to_string(),
            expected: format!("panel length {n}"),
            actual: format!(
                "unit_ids {}, time_ids {}",
                panel.unit_ids.len(),
                panel.time_ids.len()
            ),
        });
    }

    let mut u_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut u_idx = Vec::with_capacity(n);
    for &uid in &panel.unit_ids {
        let next_id = u_map.len();
        let idx = *u_map.entry(uid).or_insert(next_id);
        u_idx.push(idx);
    }
    let g1 = u_map.len();

    let mut t_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut t_idx = Vec::with_capacity(n);
    for &tid in &panel.time_ids {
        let next_id = t_map.len();
        let idx = *t_map.entry(tid).or_insert(next_id);
        t_idx.push(idx);
    }
    let g2 = t_map.len();

    let mut u_counts = vec![0_usize; g1];
    let mut t_counts = vec![0_usize; g2];
    for i in 0..n {
        u_counts[u_idx[i]] += 1;
        t_counts[t_idx[i]] += 1;
    }

    let mut u_sums = vec![0.0_f64; g1];
    let mut u_comp = vec![0.0_f64; g1];
    let mut t_sums = vec![0.0_f64; g2];
    let mut t_comp = vec![0.0_f64; g2];
    let is_balanced = if n == g1.saturating_mul(g2)
        && u_counts.iter().all(|&c| c == g2)
        && t_counts.iter().all(|&c| c == g1)
    {
        // Verify each (unit, time) cell occurs at most once; duplicate cells violate
        // the closed-form balanced two-way projection identity w - w_i. - w_.t + w_..
        let mut seen = vec![false; n];
        let mut all_unique = true;
        for i in 0..n {
            let cell = u_idx[i] * g2 + t_idx[i];
            if seen[cell] {
                all_unique = false;
                break;
            }
            seen[cell] = true;
        }
        all_unique
    } else {
        false
    };

    let mut demean_in_place = |w: &mut [f64]| -> Result<()> {
        match spec {
            FixedEffectsSpec::None => {}
            FixedEffectsSpec::UnitOnly => {
                u_sums.fill(0.0);
                u_comp.fill(0.0);
                for i in 0..n {
                    let g = u_idx[i];
                    neumaier_add_step(&mut u_sums[g], &mut u_comp[g], w[i]);
                }
                for g in 0..g1 {
                    u_sums[g] = (u_sums[g] + u_comp[g]) / (u_counts[g] as f64);
                }
                for i in 0..n {
                    w[i] -= u_sums[u_idx[i]];
                }
            }
            FixedEffectsSpec::TwoWay => {
                if is_balanced {
                    u_sums.fill(0.0);
                    u_comp.fill(0.0);
                    t_sums.fill(0.0);
                    t_comp.fill(0.0);
                    for i in 0..n {
                        let gu = u_idx[i];
                        let gt = t_idx[i];
                        neumaier_add_step(&mut u_sums[gu], &mut u_comp[gu], w[i]);
                        neumaier_add_step(&mut t_sums[gt], &mut t_comp[gt], w[i]);
                    }
                    let inv_g2 = 1.0 / (g2 as f64);
                    let inv_g1 = 1.0 / (g1 as f64);
                    for g in 0..g1 {
                        u_sums[g] = (u_sums[g] + u_comp[g]) * inv_g2;
                    }
                    for g in 0..g2 {
                        t_sums[g] = (t_sums[g] + t_comp[g]) * inv_g1;
                    }
                    let grand = neumaier_sum(w) / (n as f64);
                    for i in 0..n {
                        w[i] = w[i] - u_sums[u_idx[i]] - t_sums[t_idx[i]] + grand;
                    }
                } else {
                    let col_scale = w.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                    let conv_tol = 1e-12 * col_scale;
                    let fail_tol = 1e-9 * col_scale;
                    let mut converged = false;
                    let mut max_delta = 0.0_f64;
                    for _iter in 0..500 {
                        u_sums.fill(0.0);
                        u_comp.fill(0.0);
                        for i in 0..n {
                            let g = u_idx[i];
                            neumaier_add_step(&mut u_sums[g], &mut u_comp[g], w[i]);
                        }
                        max_delta = 0.0;
                        for g in 0..g1 {
                            let mean = (u_sums[g] + u_comp[g]) / (u_counts[g] as f64);
                            u_sums[g] = mean;
                            max_delta = max_delta.max(mean.abs());
                        }
                        for i in 0..n {
                            w[i] -= u_sums[u_idx[i]];
                        }

                        t_sums.fill(0.0);
                        t_comp.fill(0.0);
                        for i in 0..n {
                            let g = t_idx[i];
                            neumaier_add_step(&mut t_sums[g], &mut t_comp[g], w[i]);
                        }
                        for g in 0..g2 {
                            let mean = (t_sums[g] + t_comp[g]) / (t_counts[g] as f64);
                            t_sums[g] = mean;
                            max_delta = max_delta.max(mean.abs());
                        }
                        for i in 0..n {
                            w[i] -= t_sums[t_idx[i]];
                        }
                        if max_delta < conv_tol {
                            converged = true;
                            break;
                        }
                    }
                    if !converged && max_delta > fail_tol {
                        return Err(LoadfcstError::ConvergenceFailure {
                            solver: "absorb_fixed_effects(TwoWay)".to_string(),
                            iterations: 500,
                            residual: max_delta,
                        });
                    }
                }
            }
        }
        Ok(())
    };

    let mut y_dem = y.to_vec();
    demean_in_place(&mut y_dem)?;
    let mut x_dem = Matrix::zeros(n, p)?;
    let x_src = x.as_slice();
    let x_dst = x_dem.as_mut_slice();
    let mut col_buf = vec![0.0_f64; n];
    for c in 0..p {
        for r in 0..n {
            col_buf[r] = x_src[r * p + c];
        }
        demean_in_place(&mut col_buf)?;
        for r in 0..n {
            x_dst[r * p + c] = col_buf[r];
        }
    }

    let absorbed_fe_dof = match spec {
        FixedEffectsSpec::None => 0,
        FixedEffectsSpec::UnitOnly => g1,
        FixedEffectsSpec::TwoWay => {
            let c_conn = count_bipartite_components(&u_idx, &t_idx, g1, g2);
            g1 + g2 - c_conn
        }
    };

    Ok((x_dem, y_dem, absorbed_fe_dof))
}

/// Fits a Deschenes & Greenstone (2011) temperature-bin response model with optional TWFE,
/// Newey-West HAC, and Driscoll-Kraay panel standard errors.
pub fn fit_temperature_bins(
    y: &[f64],
    temps_c: &[f64],
    controls: Option<&Matrix>,
    panel: Option<&PanelIndex>,
    config: &TemperatureBinConfig,
) -> Result<TemperatureBinFit> {
    let n = y.len();
    if n != temps_c.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "fit_temperature_bins".to_string(),
            expected: format!("temps_c length {n}"),
            actual: format!("temps_c length {}", temps_c.len()),
        });
    }
    if config.bin_edges_c.is_empty() {
        return Err(LoadfcstError::InvalidParameter {
            name: "bin_edges_c".to_string(),
            reason: "must supply at least one bin edge".to_string(),
        });
    }
    for w in config.bin_edges_c.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] >= w[1] {
            return Err(LoadfcstError::InvalidParameter {
                name: "bin_edges_c".to_string(),
                reason: "bin_edges_c must be finite and strictly increasing".to_string(),
            });
        }
    }
    let n_bins = config.bin_edges_c.len() + 1;
    if config.reference_bin >= n_bins {
        return Err(LoadfcstError::InvalidParameter {
            name: "reference_bin".to_string(),
            reason: format!("reference_bin {} >= n_bins {n_bins}", config.reference_bin),
        });
    }
    if config.fixed_effects != FixedEffectsSpec::None && panel.is_none() {
        return Err(LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex is required when fixed_effects is enabled".to_string(),
        });
    }
    if config.driscoll_kraay_config.is_some() && panel.is_none() {
        return Err(LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex is required when driscoll_kraay_config is enabled".to_string(),
        });
    }
    if y.iter().any(|v| !v.is_finite()) || temps_c.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "fit_temperature_bins".to_string(),
        });
    }
    if let Some(z) = controls {
        if z.rows() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "fit_temperature_bins(controls)".to_string(),
                expected: format!("{n} rows"),
                actual: format!("{} rows", z.rows()),
            });
        }
        z.validate_finite("fit_temperature_bins(controls)")?;
    }

    let include_intercept = config.fixed_effects == FixedEffectsSpec::None;
    let n_bin_cols = n_bins - 1;
    let n_ctrl = controls.map(Matrix::cols).unwrap_or(0);
    let p = usize::from(include_intercept) + n_bin_cols + n_ctrl;
    if n <= p {
        return Err(LoadfcstError::InsufficientObservations {
            required: p + 1,
            actual: n,
        });
    }

    let mut bin_counts = vec![0_usize; n_bins];
    let mut x_raw = Matrix::zeros(n, p)?;
    let x_data = x_raw.as_mut_slice();
    let bin_offset = usize::from(include_intercept);
    let ctrl_offset = bin_offset + n_bin_cols;

    for r in 0..n {
        let row = &mut x_data[r * p..(r + 1) * p];
        if include_intercept {
            row[0] = 1.0;
        }
        let b = assign_temp_bin(temps_c[r], &config.bin_edges_c);
        bin_counts[b] += 1;
        if b != config.reference_bin {
            let col_idx = if b < config.reference_bin { b } else { b - 1 };
            row[bin_offset + col_idx] = 1.0;
        }
        if let Some(z) = controls {
            let z_row = z.row(r)?;
            row[ctrl_offset..ctrl_offset + n_ctrl].copy_from_slice(z_row);
        }
    }

    let (x_est, y_est, absorbed_fe_dof) = if config.fixed_effects != FixedEffectsSpec::None {
        let pnl = panel.ok_or_else(|| LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex required for fixed effects".to_string(),
        })?;
        absorb_fixed_effects(&x_raw, y, pnl, config.fixed_effects)?
    } else {
        (x_raw, y.to_vec(), 0)
    };

    let mut ols = solve_ols_qr(&x_est, &y_est)?;
    if absorbed_fe_dof > 0 {
        let total_params = ols.rank + absorbed_fe_dof;
        if n <= total_params {
            return Err(LoadfcstError::InsufficientObservations {
                required: total_params + 1,
                actual: n,
            });
        }
        ols.df_resid = n - total_params;
        ols.sigma2 = ols.rss / (ols.df_resid as f64);
        if ols.r_squared.is_finite() && n > absorbed_fe_dof {
            ols.adj_r_squared = 1.0
                - (1.0 - ols.r_squared) * ((n - absorbed_fe_dof) as f64) / (ols.df_resid as f64);
        }
    }

    let cov_hac = if let Some(hac_cfg) = &config.hac_config {
        let mut eff_cfg = *hac_cfg;
        if !include_intercept {
            eff_cfg.intercept_col = None;
        }
        Some(newey_west_hac(
            &x_est,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            (ols.rank + absorbed_fe_dof) as f64,
            &eff_cfg,
        )?)
    } else {
        None
    };

    let cov_driscoll_kraay = if let Some(dk_cfg) = &config.driscoll_kraay_config {
        let pnl = panel.ok_or_else(|| LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex required for Driscoll-Kraay SEs".to_string(),
        })?;
        let mut eff_dk = *dk_cfg;
        if eff_dk.absorbed_fe_dof == 0 && absorbed_fe_dof > 0 {
            eff_dk.absorbed_fe_dof = absorbed_fe_dof;
        }
        Some(driscoll_kraay_se(
            &x_est,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            pnl,
            ols.rank as f64,
            &eff_dk,
        )?)
    } else {
        None
    };

    let mut bin_estimates = Vec::with_capacity(n_bins);
    for (b, &obs_count) in bin_counts.iter().enumerate().take(n_bins) {
        let (label, lower_c, upper_c) = format_bin_label(b, &config.bin_edges_c);
        if b == config.reference_bin {
            bin_estimates.push(BinEstimate {
                bin_index: b,
                label,
                lower_c,
                upper_c,
                obs_count,
                is_reference: true,
                estimate: 0.0,
                std_error: 0.0,
                p_value: 1.0,
            });
        } else {
            let col_idx = bin_offset + if b < config.reference_bin { b } else { b - 1 };
            let est = ols.coefficients[col_idx];
            let (se, p_val) = if let Some(dk) = &cov_driscoll_kraay {
                (dk.std_errors[col_idx], dk.p_values[col_idx])
            } else if let Some(hac) = &cov_hac {
                (hac.std_errors[col_idx], hac.p_values[col_idx])
            } else {
                let diag = ols.xtx_inv.get(col_idx, col_idx)?;
                let se_cls = (ols.sigma2 * diag).max(0.0).sqrt();
                let pv = if se_cls > F64_EPS {
                    student_t_two_sided_p_value(est / se_cls, ols.df_resid as f64)?
                } else {
                    1.0
                };
                (se_cls, pv)
            };
            bin_estimates.push(BinEstimate {
                bin_index: b,
                label,
                lower_c,
                upper_c,
                obs_count,
                is_reference: false,
                estimate: est,
                std_error: se,
                p_value: p_val,
            });
        }
    }

    Ok(TemperatureBinFit {
        config: config.clone(),
        bin_estimates,
        ols,
        absorbed_fe_dof,
        cov_hac,
        cov_driscoll_kraay,
    })
}

/// Aggregates sub-period (e.g., daily or hourly) temperatures into period-level exposure-count
/// vectors `D_{ip,b} = sum_{d in p} I(T_{id} in B_b)` (`n_periods x B`) for Deschenes & Greenstone
/// (2011) eq. (2) monthly/annual climate-damage regressions.
pub fn aggregate_temperatures_to_bin_counts(
    period_temps: &[Vec<f64>],
    bin_edges_c: &[f64],
) -> Result<Matrix> {
    if period_temps.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if bin_edges_c.is_empty() {
        return Err(LoadfcstError::InvalidParameter {
            name: "bin_edges_c".to_string(),
            reason: "must supply at least one bin edge".to_string(),
        });
    }
    let n_bins = bin_edges_c.len() + 1;
    let mut counts = Matrix::zeros(period_temps.len(), n_bins)?;
    let data = counts.as_mut_slice();
    for (r, temps) in period_temps.iter().enumerate() {
        for &t in temps {
            if !t.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "aggregate_temperatures_to_bin_counts".to_string(),
                });
            }
            let b = assign_temp_bin(t, bin_edges_c);
            data[r * n_bins + b] += 1.0;
        }
    }
    Ok(counts)
}

/// Fits the Deschenes & Greenstone (2011) eq. (2) aggregated period exposure-count temperature-bin
/// model `Y_{ip} = sum_{b != b*} theta_b D_{ip,b} + Z_{ip}' gamma + mu_i + lambda_p + eps_{ip}`.
pub fn fit_temperature_bin_counts(
    y: &[f64],
    exposure_counts: &Matrix,
    controls: Option<&Matrix>,
    panel: Option<&PanelIndex>,
    config: &TemperatureBinConfig,
) -> Result<TemperatureBinFit> {
    let n = y.len();
    let n_bins = config.bin_edges_c.len() + 1;
    if exposure_counts.rows() != n || exposure_counts.cols() != n_bins {
        return Err(LoadfcstError::DimensionMismatch {
            context: "fit_temperature_bin_counts".to_string(),
            expected: format!("{n}x{n_bins} exposure_counts"),
            actual: format!("{}x{}", exposure_counts.rows(), exposure_counts.cols()),
        });
    }
    if config.reference_bin >= n_bins {
        return Err(LoadfcstError::InvalidParameter {
            name: "reference_bin".to_string(),
            reason: format!("reference_bin {} >= n_bins {n_bins}", config.reference_bin),
        });
    }
    if config.fixed_effects != FixedEffectsSpec::None && panel.is_none() {
        return Err(LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex is required when fixed_effects is enabled".to_string(),
        });
    }
    if config.driscoll_kraay_config.is_some() && panel.is_none() {
        return Err(LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex is required when driscoll_kraay_config is enabled".to_string(),
        });
    }
    exposure_counts.validate_finite("fit_temperature_bin_counts(exposure_counts)")?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "fit_temperature_bin_counts(y)".to_string(),
        });
    }

    let include_intercept = config.fixed_effects == FixedEffectsSpec::None;
    let n_bin_cols = n_bins - 1;
    let n_ctrl = controls.map(Matrix::cols).unwrap_or(0);
    let p = usize::from(include_intercept) + n_bin_cols + n_ctrl;
    if n <= p {
        return Err(LoadfcstError::InsufficientObservations {
            required: p + 1,
            actual: n,
        });
    }

    let mut total_exposure = vec![0_usize; n_bins];
    let mut x_raw = Matrix::zeros(n, p)?;
    let x_data = x_raw.as_mut_slice();
    let exp_data = exposure_counts.as_slice();
    let bin_offset = usize::from(include_intercept);
    let ctrl_offset = bin_offset + n_bin_cols;

    for r in 0..n {
        let row = &mut x_data[r * p..(r + 1) * p];
        if include_intercept {
            row[0] = 1.0;
        }
        for b in 0..n_bins {
            let cnt = exp_data[r * n_bins + b];
            total_exposure[b] += cnt.round().max(0.0) as usize;
            if b != config.reference_bin {
                let col_idx = if b < config.reference_bin { b } else { b - 1 };
                row[bin_offset + col_idx] = cnt;
            }
        }
        if let Some(z) = controls {
            row[ctrl_offset..ctrl_offset + n_ctrl].copy_from_slice(z.row(r)?);
        }
    }

    let (x_est, y_est, absorbed_fe_dof) = if config.fixed_effects != FixedEffectsSpec::None {
        let pnl = panel.ok_or_else(|| LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex required for fixed effects".to_string(),
        })?;
        absorb_fixed_effects(&x_raw, y, pnl, config.fixed_effects)?
    } else {
        (x_raw, y.to_vec(), 0)
    };

    let mut ols = solve_ols_qr(&x_est, &y_est)?;
    if absorbed_fe_dof > 0 {
        let total_params = ols.rank + absorbed_fe_dof;
        if n <= total_params {
            return Err(LoadfcstError::InsufficientObservations {
                required: total_params + 1,
                actual: n,
            });
        }
        ols.df_resid = n - total_params;
        ols.sigma2 = ols.rss / (ols.df_resid as f64);
        if ols.r_squared.is_finite() && n > absorbed_fe_dof {
            ols.adj_r_squared = 1.0
                - (1.0 - ols.r_squared) * ((n - absorbed_fe_dof) as f64) / (ols.df_resid as f64);
        }
    }

    let cov_hac = if let Some(hac_cfg) = &config.hac_config {
        let mut eff_cfg = *hac_cfg;
        if !include_intercept {
            eff_cfg.intercept_col = None;
        }
        Some(newey_west_hac(
            &x_est,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            (ols.rank + absorbed_fe_dof) as f64,
            &eff_cfg,
        )?)
    } else {
        None
    };

    let cov_driscoll_kraay = if let Some(dk_cfg) = &config.driscoll_kraay_config {
        let pnl = panel.ok_or_else(|| LoadfcstError::InvalidParameter {
            name: "panel".to_string(),
            reason: "PanelIndex required for Driscoll-Kraay SEs".to_string(),
        })?;
        let mut eff_dk = *dk_cfg;
        if eff_dk.absorbed_fe_dof == 0 && absorbed_fe_dof > 0 {
            eff_dk.absorbed_fe_dof = absorbed_fe_dof;
        }
        Some(driscoll_kraay_se(
            &x_est,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            pnl,
            ols.rank as f64,
            &eff_dk,
        )?)
    } else {
        None
    };

    let mut bin_estimates = Vec::with_capacity(n_bins);
    for (b, &obs_count) in total_exposure.iter().enumerate().take(n_bins) {
        let (label, lower_c, upper_c) = format_bin_label(b, &config.bin_edges_c);
        if b == config.reference_bin {
            bin_estimates.push(BinEstimate {
                bin_index: b,
                label,
                lower_c,
                upper_c,
                obs_count,
                is_reference: true,
                estimate: 0.0,
                std_error: 0.0,
                p_value: 1.0,
            });
        } else {
            let col_idx = bin_offset + if b < config.reference_bin { b } else { b - 1 };
            let est = ols.coefficients[col_idx];
            let (se, p_val) = if let Some(dk) = &cov_driscoll_kraay {
                (dk.std_errors[col_idx], dk.p_values[col_idx])
            } else if let Some(hac) = &cov_hac {
                (hac.std_errors[col_idx], hac.p_values[col_idx])
            } else {
                let diag = ols.xtx_inv.get(col_idx, col_idx)?;
                let se_cls = (ols.sigma2 * diag).max(0.0).sqrt();
                let pv = if se_cls > F64_EPS {
                    student_t_two_sided_p_value(est / se_cls, ols.df_resid as f64)?
                } else {
                    1.0
                };
                (se_cls, pv)
            };
            bin_estimates.push(BinEstimate {
                bin_index: b,
                label,
                lower_c,
                upper_c,
                obs_count,
                is_reference: false,
                estimate: est,
                std_error: se,
                p_value: p_val,
            });
        }
    }

    Ok(TemperatureBinFit {
        config: config.clone(),
        bin_estimates,
        ols,
        absorbed_fe_dof,
        cov_hac,
        cov_driscoll_kraay,
    })
}

fn build_hdd_cdd_design(
    temps_c: &[f64],
    controls: Option<&Matrix>,
    base_heat_c: f64,
    base_cool_c: f64,
    include_quad: bool,
) -> Result<Matrix> {
    let n = temps_c.len();
    let n_ctrl = controls.map(Matrix::cols).unwrap_or(0);
    let n_deg_cols = if include_quad { 4 } else { 2 };
    let p = 1 + n_deg_cols + n_ctrl;
    let mut x = Matrix::zeros(n, p)?;
    let x_data = x.as_mut_slice();
    for (r, &t) in temps_c.iter().enumerate() {
        let row = &mut x_data[r * p..(r + 1) * p];
        let h = hdd(t, base_heat_c);
        let c = cdd(t, base_cool_c);
        row[0] = 1.0;
        if include_quad {
            row[1] = h;
            row[2] = h * h;
            row[3] = c;
            row[4] = c * c;
        } else {
            row[1] = h;
            row[2] = c;
        }
        if let Some(z) = controls {
            let z_row = z.row(r)?;
            row[(1 + n_deg_cols)..(1 + n_deg_cols + n_ctrl)].copy_from_slice(z_row);
        }
    }
    Ok(x)
}

/// Fits a piecewise-linear or quadratic-tail HDD/CDD temperature-response model.
pub fn fit_hdd_cdd(
    y: &[f64],
    temps_c: &[f64],
    controls: Option<&Matrix>,
    config: &HddCddConfig,
) -> Result<HddCddFit> {
    let n = y.len();
    if n != temps_c.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "fit_hdd_cdd".to_string(),
            expected: format!("temps_c length {n}"),
            actual: format!("temps_c length {}", temps_c.len()),
        });
    }
    if n < 6 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 6,
            actual: n,
        });
    }
    if !config.base_heat_c.is_finite() || !config.base_cool_c.is_finite() {
        return Err(LoadfcstError::NonFiniteValue {
            context: "fit_hdd_cdd(thresholds)".to_string(),
        });
    }
    if config.base_heat_c > config.base_cool_c {
        return Err(LoadfcstError::InvalidParameter {
            name: "base_heat_c".to_string(),
            reason: format!(
                "base_heat_c ({}) must be <= base_cool_c ({})",
                config.base_heat_c, config.base_cool_c
            ),
        });
    }
    if y.iter().any(|v| !v.is_finite()) || temps_c.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "fit_hdd_cdd".to_string(),
        });
    }
    if let Some(z) = controls {
        if z.rows() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "fit_hdd_cdd(controls)".to_string(),
                expected: format!("{n} rows"),
                actual: format!("{} rows", z.rows()),
            });
        }
        z.validate_finite("fit_hdd_cdd(controls)")?;
    }

    let mut eff_config = config.clone();
    if config.estimate_thresholds {
        let q15 = empirical_quantile_type7(temps_c, 0.15)?;
        let q85 = empirical_quantile_type7(temps_c, 0.85)?;
        let n_grid = 15_usize;
        let mut grid = Vec::with_capacity(n_grid);
        for i in 0..n_grid {
            grid.push(q15 + ((i as f64) / ((n_grid - 1) as f64)) * (q85 - q15));
        }
        let mut best_rss = f64::INFINITY;
        let mut best_h = config.base_heat_c;
        let mut best_c = config.base_cool_c;
        for (ih, &th) in grid.iter().enumerate() {
            for &tc in grid.iter().skip(ih) {
                let x_cand = build_hdd_cdd_design(
                    temps_c,
                    controls,
                    th,
                    tc,
                    config.include_quadratic_tails,
                )?;
                if let Ok(sol) = solve_ols_qr(&x_cand, y) {
                    if sol.rss < best_rss {
                        best_rss = sol.rss;
                        best_h = th;
                        best_c = tc;
                    }
                }
            }
        }
        eff_config.base_heat_c = best_h;
        eff_config.base_cool_c = best_c;
    }

    let x = build_hdd_cdd_design(
        temps_c,
        controls,
        eff_config.base_heat_c,
        eff_config.base_cool_c,
        eff_config.include_quadratic_tails,
    )?;
    let ols = solve_ols_qr(&x, y)?;

    let (hdd_slope, hdd_quad, cdd_slope, cdd_quad) = if eff_config.include_quadratic_tails {
        (
            ols.coefficients[1],
            Some(ols.coefficients[2]),
            ols.coefficients[3],
            Some(ols.coefficients[4]),
        )
    } else {
        (ols.coefficients[1], None, ols.coefficients[2], None)
    };

    let cov_hac = if let Some(hac_cfg) = &eff_config.hac_config {
        Some(newey_west_hac(
            &x,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            ols.rank as f64,
            hac_cfg,
        )?)
    } else {
        None
    };

    Ok(HddCddFit {
        config: eff_config,
        hdd_slope,
        hdd_quad,
        cdd_slope,
        cdd_quad,
        ols,
        cov_hac,
    })
}
