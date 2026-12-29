//! Heteroskedasticity, Autocorrelation, and Cross-Sectional Dependence covariance estimators:
//! Newey-West (1987, 1994) HAC, Driscoll-Kraay (1998) / Hoechle (2007) panel SEs, and White HC0–HC3.

use std::collections::BTreeMap;

use crate::error::{LoadfcstError, Result};
use crate::linalg::{
    chi2_sf, cholesky_into, dot_product, erfc_exact, f_sf, fast_axpy_4x, fast_dot_4x,
    fast_dual_axpy_4x, fast_norm_sq_4x, fast_two_sum_axpy_4x, fast_two_sum_axpy_split_4x,
    jacobi_eigen_symmetric, lu_decompose, neumaier_add_step, neumaier_sum, qr_pivoted,
    resolve_thread_count, solve_ols_qr, student_t_two_sided_p, two_sum_step, Matrix, OlsSolution,
    SparseCsrRows, F64_EPS,
};
use crate::rng::Xoshiro256StarStar;

/// Spectral kernel weighting function for HAC covariance estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType {
    /// Bartlett linear kernel `1 - l / (L + 1)` (Newey & West 1987; guaranteed PSD).
    Bartlett,
    /// Parzen kernel (higher-order MSE convergence; guaranteed PSD).
    Parzen,
    /// Quadratic Spectral kernel (Andrews 1991; optimal asymptotic MSE).
    QuadraticSpectral,
}

/// Lag-truncation / bandwidth selection strategy for HAC and Driscoll-Kraay covariance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandwidthSelection {
    /// Fixed integer maximum lag `L >= 0`.
    Fixed(usize),
    /// Newey & West (1994) nonparametric automatic bandwidth selector.
    NeweyWest1994Auto,
    /// Andrews (1991) parametric AR(1) plug-in bandwidth selector.
    Andrews1991Ar1,
    /// Classic rule-of-thumb `floor(4 * (T / 100)^(2/9))`.
    RuleOfThumb,
}

/// Small-sample degrees-of-freedom scaling applied to sandwich covariance matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallSampleCorrection {
    /// Asymptotic scaling (`c = 1.0`, matches R `plm::vcovSCC` asymptotic / statsmodels `use_correction=False`).
    None,
    /// Finite-sample DOF correction (`T / (T - r_eff)` for NW; Hoechle 2007 factor for Driscoll-Kraay).
    FiniteSampleDof,
}

/// White heteroskedasticity-consistent covariance variant (no autocorrelation adjustment).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhiteHcType {
    /// Unadjusted White (1980) `HC0`.
    Hc0,
    /// Degrees-of-freedom adjusted `HC1` (`n / (n - r)`).
    Hc1,
    /// Leverage-adjusted `HC2` (`e_i^2 / (1 - h_ii)`).
    Hc2,
    /// Jackknife-like `HC3` (`e_i^2 / (1 - h_ii)^2`).
    Hc3,
}

/// Configuration for Newey-West (1987, 1994) HAC covariance estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeweyWestConfig {
    /// Spectral kernel (default: [`KernelType::Bartlett`]).
    pub kernel: KernelType,
    /// Bandwidth selection rule (default: [`BandwidthSelection::NeweyWest1994Auto`]).
    pub bandwidth: BandwidthSelection,
    /// Small-sample DOF scaling (default: [`SmallSampleCorrection::FiniteSampleDof`]).
    pub small_sample: SmallSampleCorrection,
    /// Optional index of the intercept column excluded during NW94 automatic lag selection.
    pub intercept_col: Option<usize>,
    /// Number of parallel worker threads (`std::thread::scope`) for lag accumulation.
    pub n_threads: usize,
}

impl Default for NeweyWestConfig {
    fn default() -> Self {
        Self {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::NeweyWest1994Auto,
            small_sample: SmallSampleCorrection::FiniteSampleDof,
            intercept_col: Some(0),
            n_threads: 1,
        }
    }
}

/// Configuration for Driscoll-Kraay (1998) spatial-and-temporal panel covariance estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriscollKraayConfig {
    /// Bandwidth selection rule across the time dimension `T` (default: [`BandwidthSelection::RuleOfThumb`]).
    pub bandwidth: BandwidthSelection,
    /// Small-sample adjustment (default: [`SmallSampleCorrection::FiniteSampleDof`] per Hoechle 2007).
    pub small_sample: SmallSampleCorrection,
    /// Number of additional absorbed fixed-effects degrees of freedom (`p_fe`).
    pub absorbed_fe_dof: usize,
}

impl Default for DriscollKraayConfig {
    fn default() -> Self {
        Self {
            bandwidth: BandwidthSelection::RuleOfThumb,
            small_sample: SmallSampleCorrection::FiniteSampleDof,
            absorbed_fe_dof: 0,
        }
    }
}

/// Panel indexing metadata aligning rows of `X` and `residuals` to `(unit_id, time_id)` pairs.
#[derive(Debug, Clone)]
pub struct PanelIndex {
    /// Cross-sectional unit identifier for each row (`len == n`).
    pub unit_ids: Vec<usize>,
    /// Discrete time period identifier for each row (`len == n`).
    pub time_ids: Vec<usize>,
}

/// Estimated parameter covariance matrix and associated inference vectors.
#[derive(Debug, Clone)]
pub struct CovarianceEstimate {
    /// Estimated symmetric covariance matrix `V_hat` (`p x p`).
    pub vcov: Matrix,
    /// Parameter standard errors `sqrt(diag(V_hat))` (`len == p`).
    pub std_errors: Vec<f64>,
    /// Student-`t` (or asymptotic `z`) statistics `beta_j / SE_j` (`len == p`).
    pub t_stats: Vec<f64>,
    /// Two-sided `p`-values (`len == p`).
    pub p_values: Vec<f64>,
    /// Selected lag bandwidth `L` (`0` for White HC).
    pub bandwidth_used: usize,
    /// Effective inference degrees of freedom `nu` used for `p`-values.
    pub df_inference: f64,
    /// Whether the meat/sandwich matrix passed PSD eigenvalue check without clamping.
    pub is_psd: bool,
}

/// Evaluates the two-sided Student-`t` `p`-value `P(|T_nu| >= |t|)` via regularized incomplete beta.
pub fn student_t_two_sided_p_value(t_stat: f64, df: f64) -> Result<f64> {
    student_t_two_sided_p(t_stat, df)
}

/// Evaluates the two-sided standard normal `p`-value `erfc(|z| / sqrt(2))`.
pub fn normal_two_sided_p_value(z_stat: f64) -> Result<f64> {
    if !z_stat.is_finite() {
        return Err(LoadfcstError::NonFiniteValue {
            context: "normal_two_sided_p_value".to_string(),
        });
    }
    Ok(erfc_exact(z_stat.abs() * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0))
}

/// Evaluates kernel weight `w(lag, bandwidth)` for Bartlett, Parzen, or Quadratic Spectral kernels.
pub fn kernel_weight(kernel: KernelType, lag: usize, bandwidth: f64) -> f64 {
    if lag == 0 {
        return 1.0;
    }
    match kernel {
        KernelType::Bartlett => {
            let denom = bandwidth + 1.0;
            let z = (lag as f64) / denom;
            if z < 1.0 {
                1.0 - z
            } else {
                0.0
            }
        }
        KernelType::Parzen => {
            let denom = bandwidth + 1.0;
            let z = (lag as f64) / denom;
            if z <= 0.5 {
                1.0 - 6.0 * z * z + 6.0 * z * z * z
            } else if z <= 1.0 {
                let u = 1.0 - z;
                2.0 * u * u * u
            } else {
                0.0
            }
        }
        KernelType::QuadraticSpectral => {
            if bandwidth <= 0.0 {
                return 0.0;
            }
            let z = (lag as f64) / bandwidth;
            let x = 6.0 * std::f64::consts::PI * z / 5.0;
            if x.abs() < 1e-2 {
                let x2 = x * x;
                let x4 = x2 * x2;
                let x6 = x4 * x2;
                1.0 - x2 / 10.0 + x4 / 280.0 - x6 / 15_120.0
            } else {
                (3.0 / (x * x)) * (x.sin() / x - x.cos())
            }
        }
    }
}

/// Computes the rule-of-thumb Newey-West / Hoechle bandwidth `floor(4 * (T / 100)^(2/9))`.
#[inline]
pub fn rule_of_thumb_bandwidth(t_len: usize) -> usize {
    if t_len <= 1 {
        return 0;
    }
    let raw = (4.0 * ((t_len as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
    raw.min(t_len - 1)
}

/// Selects automatic lag bandwidth from time-ordered score vectors `scores` (`T x p`).
fn select_bandwidth(
    scores: &[f64],
    t_len: usize,
    p: usize,
    kernel: KernelType,
    rule: BandwidthSelection,
    intercept_col: Option<usize>,
) -> usize {
    if t_len <= 1 {
        return 0;
    }
    match rule {
        BandwidthSelection::Fixed(l) => l.min(t_len - 1),
        BandwidthSelection::RuleOfThumb => rule_of_thumb_bandwidth(t_len),
        BandwidthSelection::NeweyWest1994Auto => {
            let mut active_cols: Vec<usize> =
                (0..p).filter(|&j| Some(j) != intercept_col).collect();
            if active_cols.is_empty() {
                active_cols.push(0);
            }
            let mut v = vec![0.0_f64; t_len];
            for (t, vt) in v.iter_mut().enumerate() {
                let row = &scores[t * p..(t + 1) * p];
                let mut sum = 0.0_f64;
                for &j in &active_cols {
                    sum += row[j];
                }
                *vt = sum;
            }
            let tf = t_len as f64;
            let n_t = match kernel {
                KernelType::Bartlett => (4.0 * (tf / 100.0).powf(2.0 / 9.0)).floor() as usize,
                KernelType::Parzen => (4.0 * (tf / 100.0).powf(4.0 / 25.0)).floor() as usize,
                KernelType::QuadraticSpectral => {
                    (4.0 * (tf / 100.0).powf(2.0 / 25.0)).floor() as usize
                }
            }
            .min(t_len - 1);

            let mut sigma = vec![0.0_f64; n_t + 1];
            for (j, slot) in sigma.iter_mut().enumerate() {
                let sum = dot_product(&v[j..t_len], &v[..t_len - j]).unwrap_or(0.0);
                *slot = sum / tf;
            }
            let mut s0 = sigma[0];
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            for (j, &sj) in sigma.iter().enumerate().skip(1) {
                let jf = j as f64;
                s0 += 2.0 * sj;
                s1 += 2.0 * jf * sj;
                s2 += 2.0 * jf * jf * sj;
            }
            if s0.abs() <= 1e-14 * sigma[0].abs().max(f64::MIN_POSITIVE) {
                return n_t;
            }
            let l_star = match kernel {
                KernelType::Bartlett => {
                    let gamma_hat = 1.1447 * (s1 / s0).abs().powf(2.0 / 3.0);
                    (gamma_hat * tf.powf(1.0 / 3.0)).floor()
                }
                KernelType::Parzen => {
                    let gamma_hat = 2.6614 * (s2 / s0).abs().powf(2.0 / 5.0);
                    (gamma_hat * tf.powf(1.0 / 5.0)).floor()
                }
                KernelType::QuadraticSpectral => {
                    let gamma_hat = 1.3221 * (s2 / s0).abs().powf(2.0 / 5.0);
                    (gamma_hat * tf.powf(1.0 / 5.0)).floor()
                }
            };
            if !l_star.is_finite() || l_star < 0.0 {
                n_t
            } else {
                (l_star as usize).min(t_len - 1)
            }
        }
        BandwidthSelection::Andrews1991Ar1 => {
            let mut active_cols: Vec<usize> =
                (0..p).filter(|&j| Some(j) != intercept_col).collect();
            if active_cols.is_empty() {
                active_cols.push(0);
            }
            let mut num1 = 0.0_f64;
            let mut num2 = 0.0_f64;
            let mut den = 0.0_f64;
            for &j in &active_cols {
                let mut s_xy = 0.0_f64;
                let mut s_xx = 0.0_f64;
                for t in 1..t_len {
                    let prev = scores[(t - 1) * p + j];
                    let curr = scores[t * p + j];
                    s_xy += curr * prev;
                    s_xx += prev * prev;
                }
                if s_xx <= f64::MIN_POSITIVE {
                    continue;
                }
                let rho = (s_xy / s_xx).clamp(-0.97, 0.97);
                let mut sse = 0.0_f64;
                for t in 1..t_len {
                    let u = scores[t * p + j] - rho * scores[(t - 1) * p + j];
                    sse += u * u;
                }
                let sig2 = sse / ((t_len - 1) as f64);
                let sig4 = sig2 * sig2;
                let one_minus_rho = 1.0 - rho;
                let one_plus_rho = 1.0 + rho;
                num1 +=
                    4.0 * rho * rho * sig4 / (one_minus_rho.powi(6) * one_plus_rho * one_plus_rho);
                num2 += 4.0 * rho * rho * sig4 / one_minus_rho.powi(8);
                den += sig4 / one_minus_rho.powi(4);
            }
            if den <= f64::MIN_POSITIVE || !den.is_finite() {
                return rule_of_thumb_bandwidth(t_len);
            }
            let tf = t_len as f64;
            let b_star = match kernel {
                KernelType::Bartlett => 1.1447 * ((num1 / den) * tf).powf(1.0 / 3.0),
                KernelType::Parzen => 2.6614 * ((num2 / den) * tf).powf(1.0 / 5.0),
                KernelType::QuadraticSpectral => 1.3221 * ((num2 / den) * tf).powf(1.0 / 5.0),
            };
            if !b_star.is_finite() || b_star < 0.0 {
                rule_of_thumb_bandwidth(t_len)
            } else {
                (b_star.floor() as usize).min(t_len - 1)
            }
        }
    }
}

/// Computes Newey-West (1987, 1994) HAC covariance and inference given design `X`, residuals `e`,
/// parameter estimates `beta`, bread matrix `H = (X'X + lambda P)^{-1}`, and effective DOF `r_eff`.
pub fn newey_west_hac(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    effective_rank: f64,
    config: &NeweyWestConfig,
) -> Result<CovarianceEstimate> {
    validate_sandwich_inputs(x, residuals, beta, bread, "newey_west_hac")?;
    let t_len = x.rows();
    let p = x.cols();
    if effective_rank <= 0.0 || effective_rank >= t_len as f64 {
        return Err(LoadfcstError::InvalidParameter {
            name: "effective_rank".to_string(),
            reason: format!(
                "effective_rank must lie in (0, {}), got {effective_rank}",
                t_len
            ),
        });
    }

    // Symmetric diagonal equilibration: H_eq = S^{-1} H S^{-1}, scores_eq = scores * S,
    // so H * M * H = S * (H_eq * M_eq * H_eq) * S with unit-diagonal bread and balanced meat.
    let bread_data = bread.as_slice();
    let mut eq_scale = vec![1.0_f64; p];
    for j in 0..p {
        let diag = bread_data[j * p + j];
        if diag > 0.0 && diag.is_finite() {
            eq_scale[j] = diag.sqrt();
        }
    }
    let mut bread_eq = Matrix::zeros(p, p)?;
    let bread_eq_data = bread_eq.as_mut_slice();
    for i in 0..p {
        let inv_si = 1.0 / eq_scale[i];
        let src_row = &bread_data[i * p..(i + 1) * p];
        let dst_row = &mut bread_eq_data[i * p..(i + 1) * p];
        for j in 0..p {
            dst_row[j] = src_row[j] * inv_si / eq_scale[j];
        }
    }

    let x_data = x.as_slice();
    let use_direct_sparse = p >= 8
        && !matches!(config.bandwidth, BandwidthSelection::Andrews1991Ar1)
        && estimate_design_sparse(x_data, t_len, p);

    let (l_bw, sparse_scores, dense_scores) = if use_direct_sparse {
        let need_nw94_v = matches!(config.bandwidth, BandwidthSelection::NeweyWest1994Auto);
        let (sp, v_unscaled) = build_direct_sparse_scores(
            x_data,
            residuals,
            &eq_scale,
            t_len,
            p,
            need_nw94_v,
            config.intercept_col,
        );
        let bw = match config.bandwidth {
            BandwidthSelection::Fixed(l) => l.min(t_len.saturating_sub(1)),
            BandwidthSelection::RuleOfThumb => rule_of_thumb_bandwidth(t_len),
            BandwidthSelection::NeweyWest1994Auto => {
                select_nw94_bandwidth_from_v(&v_unscaled, config.kernel)
            }
            BandwidthSelection::Andrews1991Ar1 => unreachable!(),
        };
        (bw, Some(sp), Vec::new())
    } else {
        // Dense scores s_t = x_t * e_t stored as row-major T x p.
        let mut scores = vec![0.0_f64; t_len * p];
        for (t, &et) in residuals.iter().enumerate() {
            let x_row = &x_data[t * p..(t + 1) * p];
            let s_row = &mut scores[t * p..(t + 1) * p];
            for j in 0..p {
                s_row[j] = x_row[j] * et;
            }
        }
        let bw = select_bandwidth(
            &scores,
            t_len,
            p,
            config.kernel,
            config.bandwidth,
            config.intercept_col,
        );
        for t in 0..t_len {
            let s_row = &mut scores[t * p..(t + 1) * p];
            for j in 0..p {
                s_row[j] *= eq_scale[j];
            }
        }
        let sp = build_flat_sparse_scores(&scores, t_len, p);
        if sp.is_some() {
            (bw, sp, Vec::new())
        } else {
            (bw, None, scores)
        }
    };

    let max_lag = match config.kernel {
        KernelType::Bartlett | KernelType::Parzen => l_bw,
        KernelType::QuadraticSpectral => {
            if l_bw == 0 {
                0
            } else {
                t_len - 1
            }
        }
    };

    let active_lags: Vec<(usize, f64)> = (1..=max_lag)
        .filter_map(|lag| {
            let w = kernel_weight(config.kernel, lag, l_bw as f64);
            if w.abs() > 1e-15 {
                Some((lag, w))
            } else {
                None
            }
        })
        .collect();

    let n_workers = resolve_thread_count(config.n_threads);
    let p2 = p * p;
    let mut meat = vec![0.0_f64; p2];
    let mut meat_comp = vec![0.0_f64; p2];

    if let Some(ref sp) = sparse_scores {
        // Fused time-chunked sparse accumulation:
        // G = sum_t s_t * (0.5 * s_t + sum_{l=1..L} w_l * s_{t-l})^T,
        // then S_T = G + G^T exactly! Keeps s_{t-L..t} L1-hot and uses O(1) Bartlett sliding window.
        if active_lags.len() <= 128 {
            let use_bartlett_window = config.kernel == KernelType::Bartlett && l_bw >= 2;
            let workers = n_workers.min((t_len / 512).max(1)).max(1);
            let mut g_hi = vec![0.0_f64; p2];
            let mut g_lo = vec![0.0_f64; p2];
            if workers <= 1 {
                if use_bartlett_window {
                    accumulate_bartlett_sparse_sliding(sp, 0, t_len, p, l_bw, &mut g_hi, &mut g_lo);
                } else {
                    let mut scratch = HacSparseScratch::new(p);
                    accumulate_fused_sparse_range(
                        sp,
                        0,
                        t_len,
                        p,
                        &active_lags,
                        &mut scratch,
                        &mut g_hi,
                        &mut g_lo,
                    );
                }
            } else {
                let chunk_t = t_len.div_ceil(workers);
                let n_chunks = t_len.div_ceil(chunk_t);
                let mut partials_hi = vec![0.0_f64; n_chunks * p2];
                let mut partials_lo = vec![0.0_f64; n_chunks * p2];
                std::thread::scope(|s| {
                    for (c_idx, (l_hi, l_lo)) in partials_hi
                        .chunks_exact_mut(p2)
                        .zip(partials_lo.chunks_exact_mut(p2))
                        .enumerate()
                    {
                        let t0 = c_idx * chunk_t;
                        let t1 = (t0 + chunk_t).min(t_len);
                        let lags_ref = &active_lags;
                        s.spawn(move || {
                            if use_bartlett_window {
                                accumulate_bartlett_sparse_sliding(sp, t0, t1, p, l_bw, l_hi, l_lo);
                            } else {
                                let mut scratch = HacSparseScratch::new(p);
                                accumulate_fused_sparse_range(
                                    sp,
                                    t0,
                                    t1,
                                    p,
                                    lags_ref,
                                    &mut scratch,
                                    l_hi,
                                    l_lo,
                                );
                            }
                        });
                    }
                });
                for (phi, plo) in partials_hi
                    .chunks_exact(p2)
                    .zip(partials_lo.chunks_exact(p2))
                {
                    for idx in 0..p2 {
                        two_sum_step(&mut g_hi[idx], &mut g_lo[idx], phi[idx]);
                        g_lo[idx] += plo[idx];
                    }
                }
            }
            // Symmetrize: S_T = G + G^T in double-double precision.
            for i in 0..p {
                for j in i..p {
                    let ij = i * p + j;
                    let ji = j * p + i;
                    let mut s_val = g_hi[ij];
                    let mut c_val = g_lo[ij];
                    two_sum_step(&mut s_val, &mut c_val, g_hi[ji]);
                    c_val += g_lo[ji];
                    meat[ij] = s_val;
                    meat_comp[ij] = c_val;
                    meat[ji] = s_val;
                    meat_comp[ji] = c_val;
                }
            }
        } else {
            // Long-bandwidth sparse path (e.g. Quadratic Spectral): lag-0 + single-write G + G^T.
            for t in 0..t_len {
                let start = sp.row_ptr[t];
                let end = sp.row_ptr[t + 1];
                for a in start..end {
                    let i = sp.col_ind[a];
                    let si = sp.values[a];
                    let row_off = i * p;
                    for b in a..end {
                        let idx = row_off + sp.col_ind[b];
                        two_sum_step(&mut meat[idx], &mut meat_comp[idx], si * sp.values[b]);
                    }
                }
            }
            for i in 0..p {
                for j in 0..i {
                    let src = j * p + i;
                    let dst = i * p + j;
                    meat[dst] = meat[src];
                    meat_comp[dst] = meat_comp[src];
                }
            }
            let mut g_hi = vec![0.0_f64; p2];
            let mut g_lo = vec![0.0_f64; p2];
            let workers = n_workers.min(active_lags.len().max(1));
            if workers <= 1 || active_lags.len() < 2 {
                accumulate_lag_g_sparse(sp, t_len, p, &active_lags, &mut g_hi, &mut g_lo);
            } else {
                let chunk = active_lags.len().div_ceil(workers);
                let n_chunks = active_lags.len().div_ceil(chunk);
                let mut partials = vec![0.0_f64; n_chunks * p2];
                let mut partial_comps = vec![0.0_f64; n_chunks * p2];
                std::thread::scope(|s| {
                    for ((slice, local), local_comp) in active_lags
                        .chunks(chunk)
                        .zip(partials.chunks_exact_mut(p2))
                        .zip(partial_comps.chunks_exact_mut(p2))
                    {
                        s.spawn(move || {
                            accumulate_lag_g_sparse(sp, t_len, p, slice, local, local_comp);
                        });
                    }
                });
                for (part, pcomp) in partials
                    .chunks_exact(p2)
                    .zip(partial_comps.chunks_exact(p2))
                {
                    for idx in 0..p2 {
                        two_sum_step(&mut g_hi[idx], &mut g_lo[idx], part[idx]);
                        g_lo[idx] += pcomp[idx];
                    }
                }
            }
            for i in 0..p {
                for j in i..p {
                    let ij = i * p + j;
                    let ji = j * p + i;
                    let mut s_val = meat[ij];
                    let mut c_val = meat_comp[ij];
                    two_sum_step(&mut s_val, &mut c_val, g_hi[ij]);
                    c_val += g_lo[ij];
                    two_sum_step(&mut s_val, &mut c_val, g_hi[ji]);
                    c_val += g_lo[ji];
                    meat[ij] = s_val;
                    meat_comp[ij] = c_val;
                    meat[ji] = s_val;
                    meat_comp[ji] = c_val;
                }
            }
        }
    } else if config.kernel == KernelType::Bartlett && l_bw >= 1 && p <= 64 {
        // Dense O(1)-per-row Bartlett sliding-window fused accumulation:
        // G = sum_t s_t * (0.5 * s_t + W_t / (L + 1))^T, then S_T = G + G^T in TwoSum precision.
        // Cuts dense lag passes from L passes to 1 cache-hot pass.
        let workers = n_workers.min((t_len / 1024).max(1)).max(1);
        let mut g_hi = vec![0.0_f64; p2];
        let mut g_lo = vec![0.0_f64; p2];
        if workers <= 1 {
            accumulate_bartlett_dense_sliding(
                &dense_scores,
                0,
                t_len,
                p,
                l_bw,
                &mut g_hi,
                &mut g_lo,
            );
        } else {
            let chunk_t = t_len.div_ceil(workers);
            let n_chunks = t_len.div_ceil(chunk_t);
            let mut partials_hi = vec![0.0_f64; n_chunks * p2];
            let mut partials_lo = vec![0.0_f64; n_chunks * p2];
            std::thread::scope(|s| {
                for (c_idx, (l_hi, l_lo)) in partials_hi
                    .chunks_exact_mut(p2)
                    .zip(partials_lo.chunks_exact_mut(p2))
                    .enumerate()
                {
                    let t0 = c_idx * chunk_t;
                    let t1 = (t0 + chunk_t).min(t_len);
                    let sc_ref = &dense_scores;
                    s.spawn(move || {
                        accumulate_bartlett_dense_sliding(sc_ref, t0, t1, p, l_bw, l_hi, l_lo);
                    });
                }
            });
            for (phi, plo) in partials_hi
                .chunks_exact(p2)
                .zip(partials_lo.chunks_exact(p2))
            {
                for idx in 0..p2 {
                    two_sum_step(&mut g_hi[idx], &mut g_lo[idx], phi[idx]);
                    g_lo[idx] += plo[idx];
                }
            }
        }
        for i in 0..p {
            for j in i..p {
                let ij = i * p + j;
                let ji = j * p + i;
                let mut s_val = g_hi[ij];
                let mut c_val = g_lo[ij];
                two_sum_step(&mut s_val, &mut c_val, g_hi[ji]);
                c_val += g_lo[ji];
                meat[ij] = s_val;
                meat_comp[ij] = c_val;
                meat[ji] = s_val;
                meat_comp[ji] = c_val;
            }
        }
    } else {
        // Dense path: Lag 0 symmetric accumulation.
        for t in 0..t_len {
            let st = &dense_scores[t * p..(t + 1) * p];
            for i in 0..p {
                let si = st[i];
                if si == 0.0 {
                    continue;
                }
                let row_off = i * p;
                for (j, &sj) in st.iter().enumerate().take(p).skip(i) {
                    let idx = row_off + j;
                    two_sum_step(&mut meat[idx], &mut meat_comp[idx], si * sj);
                }
            }
        }
        for i in 0..p {
            for j in 0..i {
                let src = j * p + i;
                let dst = i * p + j;
                meat[dst] = meat[src];
                meat_comp[dst] = meat_comp[src];
            }
        }

        let workers = n_workers.min(active_lags.len().max(1));
        if workers <= 1 || active_lags.len() < 2 {
            accumulate_lag_meat_compensated(
                &dense_scores,
                t_len,
                p,
                &active_lags,
                &mut meat,
                &mut meat_comp,
            );
        } else {
            let chunk = active_lags.len().div_ceil(workers);
            let n_chunks = active_lags.len().div_ceil(chunk);
            let mut partials = vec![0.0_f64; n_chunks * p2];
            let mut partial_comps = vec![0.0_f64; n_chunks * p2];
            std::thread::scope(|s| {
                for ((slice, local), local_comp) in active_lags
                    .chunks(chunk)
                    .zip(partials.chunks_exact_mut(p2))
                    .zip(partial_comps.chunks_exact_mut(p2))
                {
                    let sc_ref = &dense_scores;
                    s.spawn(move || {
                        accumulate_lag_meat_compensated(sc_ref, t_len, p, slice, local, local_comp);
                    });
                }
            });
            for (part, pcomp) in partials
                .chunks_exact(p2)
                .zip(partial_comps.chunks_exact(p2))
            {
                for idx in 0..p2 {
                    two_sum_step(&mut meat[idx], &mut meat_comp[idx], part[idx]);
                    meat_comp[idx] += pcomp[idx];
                }
            }
        }
    }

    let c_dof = match config.small_sample {
        SmallSampleCorrection::None => 1.0,
        SmallSampleCorrection::FiniteSampleDof => {
            (t_len as f64) / ((t_len as f64) - effective_rank)
        }
    };
    let meat_mat = Matrix::from_row_major(p, p, meat)?;
    let meat_comp_mat = Matrix::from_row_major(p, p, meat_comp)?;
    let bm = matmul_compensated_split_threads(&bread_eq, &meat_mat, &meat_comp_mat, n_workers)?;
    let mut vcov = matmul_compensated_threads(&bm, &bread_eq, n_workers)?;
    let vcov_data = vcov.as_mut_slice();
    for i in 0..p {
        let scale_i = c_dof * eq_scale[i];
        let row = &mut vcov_data[i * p..(i + 1) * p];
        for j in 0..p {
            row[j] *= scale_i * eq_scale[j];
        }
    }
    vcov.symmetrize_in_place()?;

    let df_inf = ((t_len as f64) - effective_rank).max(1.0);
    finalize_covariance_estimate(vcov, beta, l_bw, df_inf, config.small_sample)
}

/// Computes Newey-West (1987, 1994) HAC covariance directly from a compact [`SparseCsrRows`]
/// design matrix without allocating or scanning a dense `T x p` matrix.
pub(crate) fn newey_west_hac_sparse(
    x_csr: &SparseCsrRows,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    effective_rank: f64,
    config: &NeweyWestConfig,
) -> Result<CovarianceEstimate> {
    let t_len = x_csr.rows;
    let p = x_csr.cols;
    if residuals.len() != t_len || beta.len() != p || bread.rows() != p || bread.cols() != p {
        return Err(LoadfcstError::DimensionMismatch {
            context: "newey_west_hac_sparse".to_string(),
            expected: format!("residuals {t_len}, beta {p}, bread {p}x{p}"),
            actual: format!(
                "residuals {}, beta {}, bread {}x{}",
                residuals.len(),
                beta.len(),
                bread.rows(),
                bread.cols()
            ),
        });
    }
    if effective_rank <= 0.0 || effective_rank >= t_len as f64 {
        return Err(LoadfcstError::InvalidParameter {
            name: "effective_rank".to_string(),
            reason: format!(
                "effective_rank must lie in (0, {}), got {effective_rank}",
                t_len
            ),
        });
    }

    let bread_data = bread.as_slice();
    let mut eq_scale = vec![1.0_f64; p];
    for j in 0..p {
        let diag = bread_data[j * p + j];
        if diag > 0.0 && diag.is_finite() {
            eq_scale[j] = diag.sqrt();
        }
    }
    let mut bread_eq = Matrix::zeros(p, p)?;
    let bread_eq_data = bread_eq.as_mut_slice();
    for i in 0..p {
        let inv_si = 1.0 / eq_scale[i];
        let src_row = &bread_data[i * p..(i + 1) * p];
        let dst_row = &mut bread_eq_data[i * p..(i + 1) * p];
        for j in 0..p {
            dst_row[j] = src_row[j] * inv_si / eq_scale[j];
        }
    }

    // Build equilibrated CSR scores directly from CSR design (O(nnz), zero dense allocation).
    let nnz = x_csr.values.len();
    let mut values = Vec::with_capacity(nnz);
    let mut col_ind = Vec::with_capacity(nnz);
    let mut row_ptr = Vec::with_capacity(t_len + 1);
    let need_nw94_v = matches!(config.bandwidth, BandwidthSelection::NeweyWest1994Auto);
    let mut v_nw = if need_nw94_v {
        vec![0.0_f64; t_len]
    } else {
        Vec::new()
    };
    let single_intercept_only = p == 1 && config.intercept_col == Some(0);
    row_ptr.push(0);
    for (t, &et) in residuals.iter().enumerate() {
        let st = x_csr.row_ptr[t];
        let en = x_csr.row_ptr[t + 1];
        if et != 0.0 {
            if need_nw94_v {
                let mut v_sum = 0.0_f64;
                for k in st..en {
                    let j = x_csr.col_ind[k];
                    let s_raw = x_csr.values[k] * et;
                    if single_intercept_only || Some(j) != config.intercept_col {
                        v_sum += s_raw;
                    }
                    let s_eq = s_raw * eq_scale[j];
                    if s_eq != 0.0 {
                        col_ind.push(j);
                        values.push(s_eq);
                    }
                }
                v_nw[t] = v_sum;
            } else {
                for k in st..en {
                    let j = x_csr.col_ind[k];
                    let s_eq = x_csr.values[k] * et * eq_scale[j];
                    if s_eq != 0.0 {
                        col_ind.push(j);
                        values.push(s_eq);
                    }
                }
            }
        }
        row_ptr.push(values.len());
    }
    let sp = FlatSparseScores {
        row_ptr,
        col_ind,
        values,
    };

    let l_bw = match config.bandwidth {
        BandwidthSelection::Fixed(l) => l.min(t_len.saturating_sub(1)),
        BandwidthSelection::RuleOfThumb => rule_of_thumb_bandwidth(t_len),
        BandwidthSelection::NeweyWest1994Auto => select_nw94_bandwidth_from_v(&v_nw, config.kernel),
        BandwidthSelection::Andrews1991Ar1 => {
            return newey_west_hac(
                &x_csr.to_dense_matrix()?,
                residuals,
                beta,
                bread,
                effective_rank,
                config,
            );
        }
    };

    let max_lag = match config.kernel {
        KernelType::Bartlett | KernelType::Parzen => l_bw,
        KernelType::QuadraticSpectral => {
            if l_bw == 0 {
                0
            } else {
                t_len - 1
            }
        }
    };
    let active_lags: Vec<(usize, f64)> = (1..=max_lag)
        .filter_map(|lag| {
            let w = kernel_weight(config.kernel, lag, l_bw as f64);
            if w.abs() > 1e-15 {
                Some((lag, w))
            } else {
                None
            }
        })
        .collect();

    let n_workers = resolve_thread_count(config.n_threads);
    let p2 = p * p;
    let mut meat = vec![0.0_f64; p2];
    let mut meat_comp = vec![0.0_f64; p2];

    if active_lags.len() <= 128 {
        let use_bartlett_window = config.kernel == KernelType::Bartlett && l_bw >= 2;
        let workers = n_workers.min((t_len / 512).max(1)).max(1);
        let mut g_hi = vec![0.0_f64; p2];
        let mut g_lo = vec![0.0_f64; p2];
        if workers <= 1 {
            if use_bartlett_window {
                accumulate_bartlett_sparse_sliding(&sp, 0, t_len, p, l_bw, &mut g_hi, &mut g_lo);
            } else {
                let mut scratch = HacSparseScratch::new(p);
                accumulate_fused_sparse_range(
                    &sp,
                    0,
                    t_len,
                    p,
                    &active_lags,
                    &mut scratch,
                    &mut g_hi,
                    &mut g_lo,
                );
            }
        } else {
            let chunk_t = t_len.div_ceil(workers);
            let n_chunks = t_len.div_ceil(chunk_t);
            let mut partials_hi = vec![0.0_f64; n_chunks * p2];
            let mut partials_lo = vec![0.0_f64; n_chunks * p2];
            std::thread::scope(|s| {
                for (c_idx, (l_hi, l_lo)) in partials_hi
                    .chunks_exact_mut(p2)
                    .zip(partials_lo.chunks_exact_mut(p2))
                    .enumerate()
                {
                    let t0 = c_idx * chunk_t;
                    let t1 = (t0 + chunk_t).min(t_len);
                    let lags_ref = &active_lags;
                    let sp_ref = &sp;
                    s.spawn(move || {
                        if use_bartlett_window {
                            accumulate_bartlett_sparse_sliding(sp_ref, t0, t1, p, l_bw, l_hi, l_lo);
                        } else {
                            let mut scratch = HacSparseScratch::new(p);
                            accumulate_fused_sparse_range(
                                sp_ref,
                                t0,
                                t1,
                                p,
                                lags_ref,
                                &mut scratch,
                                l_hi,
                                l_lo,
                            );
                        }
                    });
                }
            });
            for (phi, plo) in partials_hi
                .chunks_exact(p2)
                .zip(partials_lo.chunks_exact(p2))
            {
                for idx in 0..p2 {
                    two_sum_step(&mut g_hi[idx], &mut g_lo[idx], phi[idx]);
                    g_lo[idx] += plo[idx];
                }
            }
        }
        for i in 0..p {
            for j in i..p {
                let ij = i * p + j;
                let ji = j * p + i;
                let mut s_val = g_hi[ij];
                let mut c_val = g_lo[ij];
                two_sum_step(&mut s_val, &mut c_val, g_hi[ji]);
                c_val += g_lo[ji];
                meat[ij] = s_val;
                meat_comp[ij] = c_val;
                meat[ji] = s_val;
                meat_comp[ji] = c_val;
            }
        }
    } else {
        for t in 0..t_len {
            let start = sp.row_ptr[t];
            let end = sp.row_ptr[t + 1];
            for a in start..end {
                let i = sp.col_ind[a];
                let si = sp.values[a];
                let row_off = i * p;
                for b in a..end {
                    let idx = row_off + sp.col_ind[b];
                    two_sum_step(&mut meat[idx], &mut meat_comp[idx], si * sp.values[b]);
                }
            }
        }
        for i in 0..p {
            for j in 0..i {
                let src = j * p + i;
                let dst = i * p + j;
                meat[dst] = meat[src];
                meat_comp[dst] = meat_comp[src];
            }
        }
        let mut g_hi = vec![0.0_f64; p2];
        let mut g_lo = vec![0.0_f64; p2];
        accumulate_lag_g_sparse(&sp, t_len, p, &active_lags, &mut g_hi, &mut g_lo);
        for i in 0..p {
            for j in i..p {
                let ij = i * p + j;
                let ji = j * p + i;
                let mut s_val = meat[ij];
                let mut c_val = meat_comp[ij];
                two_sum_step(&mut s_val, &mut c_val, g_hi[ij]);
                c_val += g_lo[ij];
                two_sum_step(&mut s_val, &mut c_val, g_hi[ji]);
                c_val += g_lo[ji];
                meat[ij] = s_val;
                meat_comp[ij] = c_val;
                meat[ji] = s_val;
                meat_comp[ji] = c_val;
            }
        }
    }

    let c_dof = match config.small_sample {
        SmallSampleCorrection::None => 1.0,
        SmallSampleCorrection::FiniteSampleDof => {
            (t_len as f64) / ((t_len as f64) - effective_rank)
        }
    };
    let meat_mat = Matrix::from_row_major(p, p, meat)?;
    let meat_comp_mat = Matrix::from_row_major(p, p, meat_comp)?;
    let bm = matmul_compensated_split_threads(&bread_eq, &meat_mat, &meat_comp_mat, n_workers)?;
    let mut vcov = matmul_compensated_threads(&bm, &bread_eq, n_workers)?;
    let vcov_data = vcov.as_mut_slice();
    for i in 0..p {
        let scale_i = c_dof * eq_scale[i];
        let row = &mut vcov_data[i * p..(i + 1) * p];
        for j in 0..p {
            row[j] *= scale_i * eq_scale[j];
        }
    }
    vcov.symmetrize_in_place()?;

    let df_inf = ((t_len as f64) - effective_rank).max(1.0);
    finalize_covariance_estimate(vcov, beta, l_bw, df_inf, config.small_sample)
}

/// Fast strided sparsity estimator avoiding full dense `scores` allocation on sparse designs.
fn estimate_design_sparse(x_data: &[f64], t_len: usize, p: usize) -> bool {
    if p < 8 || t_len == 0 {
        return false;
    }
    let step = (t_len / 256).max(1);
    let mut sampled_rows = 0_usize;
    let mut nnz = 0_usize;
    let mut t = 0_usize;
    while t < t_len {
        let row = &x_data[t * p..(t + 1) * p];
        for &v in row {
            if v != 0.0 {
                nnz += 1;
            }
        }
        sampled_rows += 1;
        t += step;
    }
    nnz.saturating_mul(100) <= sampled_rows.saturating_mul(p).saturating_mul(35)
}

/// Builds equilibrated [`FlatSparseScores`] directly from `X`, `residuals`, and `eq_scale` in one
/// pass without allocating a dense `T x p` scores matrix. Optionally accumulates unscaled NW94 `v_t`.
fn build_direct_sparse_scores(
    x_data: &[f64],
    residuals: &[f64],
    eq_scale: &[f64],
    t_len: usize,
    p: usize,
    need_nw94_v: bool,
    intercept_col: Option<usize>,
) -> (FlatSparseScores, Vec<f64>) {
    let est_nnz = (t_len * p) / 8;
    let mut row_ptr = Vec::with_capacity(t_len + 1);
    let mut col_ind = Vec::with_capacity(est_nnz);
    let mut values = Vec::with_capacity(est_nnz);
    let mut v_nw = if need_nw94_v {
        vec![0.0_f64; t_len]
    } else {
        Vec::new()
    };
    let single_intercept_only = p == 1 && intercept_col == Some(0);
    row_ptr.push(0);
    for (t, &et) in residuals.iter().enumerate() {
        let x_row = &x_data[t * p..(t + 1) * p];
        if et != 0.0 {
            if need_nw94_v {
                let mut v_sum = 0.0_f64;
                for (j, &xv) in x_row.iter().enumerate() {
                    if xv != 0.0 {
                        let s_raw = xv * et;
                        if single_intercept_only || Some(j) != intercept_col {
                            v_sum += s_raw;
                        }
                        let s_eq = s_raw * eq_scale[j];
                        if s_eq != 0.0 {
                            col_ind.push(j);
                            values.push(s_eq);
                        }
                    }
                }
                v_nw[t] = v_sum;
            } else {
                for (j, &xv) in x_row.iter().enumerate() {
                    if xv != 0.0 {
                        let s_eq = xv * et * eq_scale[j];
                        if s_eq != 0.0 {
                            col_ind.push(j);
                            values.push(s_eq);
                        }
                    }
                }
            }
        }
        row_ptr.push(values.len());
    }
    (
        FlatSparseScores {
            row_ptr,
            col_ind,
            values,
        },
        v_nw,
    )
}

fn select_nw94_bandwidth_from_v(v: &[f64], kernel: KernelType) -> usize {
    let t_len = v.len();
    if t_len <= 1 {
        return 0;
    }
    let tf = t_len as f64;
    let n_t = match kernel {
        KernelType::Bartlett => (4.0 * (tf / 100.0).powf(2.0 / 9.0)).floor() as usize,
        KernelType::Parzen => (4.0 * (tf / 100.0).powf(4.0 / 25.0)).floor() as usize,
        KernelType::QuadraticSpectral => (4.0 * (tf / 100.0).powf(2.0 / 25.0)).floor() as usize,
    }
    .min(t_len - 1);

    let mut sigma = vec![0.0_f64; n_t + 1];
    for (j, slot) in sigma.iter_mut().enumerate() {
        let sum = dot_product(&v[j..t_len], &v[..t_len - j]).unwrap_or(0.0);
        *slot = sum / tf;
    }
    let mut s0 = sigma[0];
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    for (j, &sj) in sigma.iter().enumerate().skip(1) {
        let jf = j as f64;
        s0 += 2.0 * sj;
        s1 += 2.0 * jf * sj;
        s2 += 2.0 * jf * jf * sj;
    }
    if s0.abs() <= 1e-14 * sigma[0].abs().max(f64::MIN_POSITIVE) {
        return n_t;
    }
    let l_star = match kernel {
        KernelType::Bartlett => {
            let gamma_hat = 1.1447 * (s1 / s0).abs().powf(2.0 / 3.0);
            (gamma_hat * tf.powf(1.0 / 3.0)).floor()
        }
        KernelType::Parzen => {
            let gamma_hat = 2.6614 * (s2 / s0).abs().powf(2.0 / 5.0);
            (gamma_hat * tf.powf(1.0 / 5.0)).floor()
        }
        KernelType::QuadraticSpectral => {
            let gamma_hat = 1.3221 * (s2 / s0).abs().powf(2.0 / 5.0);
            (gamma_hat * tf.powf(1.0 / 5.0)).floor()
        }
    };
    if !l_star.is_finite() || l_star < 0.0 {
        n_t
    } else {
        (l_star as usize).min(t_len - 1)
    }
}

/// Pre-allocated per-worker scratch workspace for fused sparse HAC accumulation
/// (O(1) epoch-stamped active-column tracking; zero heap allocations inside time loop).
struct HacSparseScratch {
    z_hi: Vec<f64>,
    z_lo: Vec<f64>,
    z_mark: Vec<u32>,
    z_nz_cols: Vec<usize>,
    epoch: u32,
}

impl HacSparseScratch {
    fn new(p: usize) -> Self {
        Self {
            z_hi: vec![0.0_f64; p],
            z_lo: vec![0.0_f64; p],
            z_mark: vec![0_u32; p],
            z_nz_cols: Vec::with_capacity(p),
            epoch: 0,
        }
    }

    #[inline]
    fn reset_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.z_mark.fill(0);
            self.epoch = 1;
        }
        self.z_nz_cols.clear();
    }

    #[inline]
    fn add_entry(&mut self, col: usize, val: f64) {
        if self.z_mark[col] != self.epoch {
            self.z_mark[col] = self.epoch;
            self.z_hi[col] = val;
            self.z_lo[col] = 0.0;
            self.z_nz_cols.push(col);
        } else {
            two_sum_step(&mut self.z_hi[col], &mut self.z_lo[col], val);
        }
    }
}

/// O(1)-per-row Bartlett kernel sliding-window accumulator for sparse score rows:
/// maintains `U_t = sum_{l=1..L} s_{t-l}` and `W_t = sum_{l=1..L} (L + 1 - l) * s_{t-l}` in
/// double-double precision, recomputed cleanly every 128 rows so drift is zero.
/// Accumulates `G += s_t * (0.5 * s_t + W_t / (L + 1))^T` using 4x-unrolled contiguous AVX2 TwoSum.
fn accumulate_bartlett_sparse_sliding(
    sp: &FlatSparseScores,
    t_start: usize,
    t_end: usize,
    p: usize,
    l_bw: usize,
    g_hi: &mut [f64],
    g_lo: &mut [f64],
) {
    let row_ptr = &sp.row_ptr;
    let col_ind = &sp.col_ind;
    let values = &sp.values;
    let l_f = l_bw as f64;
    let inv_lp1 = 1.0 / ((l_bw + 1) as f64);

    let mut u_hi = vec![0.0_f64; p];
    let mut u_lo = vec![0.0_f64; p];
    let mut w_hi = vec![0.0_f64; p];
    let mut w_lo = vec![0.0_f64; p];
    let mut z_hi = vec![0.0_f64; p];
    let mut z_lo = vec![0.0_f64; p];
    let mut active_mask = vec![0_u8; p];
    let mut active_cols: Vec<usize> = Vec::with_capacity(p);

    let refresh_window = |t_cur: usize,
                          u_h: &mut [f64],
                          u_l: &mut [f64],
                          w_h: &mut [f64],
                          w_l: &mut [f64],
                          mask: &mut [u8],
                          cols: &mut Vec<usize>| {
        for &c in cols.iter() {
            u_h[c] = 0.0;
            u_l[c] = 0.0;
            w_h[c] = 0.0;
            w_l[c] = 0.0;
            mask[c] = 0;
        }
        cols.clear();
        let max_l = l_bw.min(t_cur);
        for lag in 1..=max_l {
            let coeff = (l_bw + 1 - lag) as f64;
            let st = row_ptr[t_cur - lag];
            let en = row_ptr[t_cur - lag + 1];
            for k in st..en {
                let c = col_ind[k];
                let v = values[k];
                if mask[c] == 0 {
                    mask[c] = 1;
                    cols.push(c);
                }
                two_sum_step(&mut u_h[c], &mut u_l[c], v);
                two_sum_step(&mut w_h[c], &mut w_l[c], coeff * v);
            }
        }
    };

    for t in t_start..t_end {
        if (t - t_start).is_multiple_of(128) {
            refresh_window(
                t,
                &mut u_hi,
                &mut u_lo,
                &mut w_hi,
                &mut w_lo,
                &mut active_mask,
                &mut active_cols,
            );
        }

        let st_start = row_ptr[t];
        let st_end = row_ptr[t + 1];
        if st_start < st_end {
            for c in 0..p {
                z_hi[c] = w_hi[c] * inv_lp1;
                z_lo[c] = w_lo[c] * inv_lp1;
            }
            for a in st_start..st_end {
                let c = col_ind[a];
                two_sum_step(&mut z_hi[c], &mut z_lo[c], 0.5 * values[a]);
            }
            for a in st_start..st_end {
                let i = col_ind[a];
                let si = values[a];
                let off = i * p;
                fast_two_sum_axpy_split_4x(
                    &mut g_hi[off..off + p],
                    &mut g_lo[off..off + p],
                    si,
                    &z_hi,
                    &z_lo,
                );
            }
        }

        // Advance recurrence for t + 1:
        //   W_{t+1} = W_t + L * s_t - U_t
        //   U_{t+1} = U_t + s_t - s_{t-L}
        if t + 1 < t_end {
            for &c in &active_cols {
                let neg_u_h = -u_hi[c];
                let neg_u_l = -u_lo[c];
                two_sum_step(&mut w_hi[c], &mut w_lo[c], neg_u_h);
                w_lo[c] += neg_u_l;
            }
            for a in st_start..st_end {
                let c = col_ind[a];
                let v = values[a];
                if active_mask[c] == 0 {
                    active_mask[c] = 1;
                    active_cols.push(c);
                }
                two_sum_step(&mut w_hi[c], &mut w_lo[c], l_f * v);
                two_sum_step(&mut u_hi[c], &mut u_lo[c], v);
            }
            if t >= l_bw {
                let old_st = row_ptr[t - l_bw];
                let old_en = row_ptr[t - l_bw + 1];
                for b in old_st..old_en {
                    let c = col_ind[b];
                    if active_mask[c] == 0 {
                        active_mask[c] = 1;
                        active_cols.push(c);
                    }
                    two_sum_step(&mut u_hi[c], &mut u_lo[c], -values[b]);
                }
            }
        }
    }
}

/// O(1)-per-row Bartlett kernel sliding-window accumulator for dense score rows (`p <= 64`).
/// Keeps `U_t`, `W_t`, `z_t`, and `G` completely L1d-resident and eliminates `L - 1` DRAM passes.
fn accumulate_bartlett_dense_sliding(
    scores: &[f64],
    t_start: usize,
    t_end: usize,
    p: usize,
    l_bw: usize,
    g_hi: &mut [f64],
    g_lo: &mut [f64],
) {
    let l_f = l_bw as f64;
    let inv_lp1 = 1.0 / ((l_bw + 1) as f64);
    let mut u_hi = [0.0_f64; 64];
    let mut u_lo = [0.0_f64; 64];
    let mut w_hi = [0.0_f64; 64];
    let mut w_lo = [0.0_f64; 64];
    let mut z_hi = [0.0_f64; 64];
    let mut z_lo = [0.0_f64; 64];

    for t in t_start..t_end {
        if (t - t_start).is_multiple_of(128) {
            u_hi[..p].fill(0.0);
            u_lo[..p].fill(0.0);
            w_hi[..p].fill(0.0);
            w_lo[..p].fill(0.0);
            let max_l = l_bw.min(t);
            for lag in 1..=max_l {
                let coeff = (l_bw + 1 - lag) as f64;
                let row = &scores[(t - lag) * p..(t - lag + 1) * p];
                for c in 0..p {
                    let v = row[c];
                    two_sum_step(&mut u_hi[c], &mut u_lo[c], v);
                    two_sum_step(&mut w_hi[c], &mut w_lo[c], coeff * v);
                }
            }
        }

        let st = &scores[t * p..(t + 1) * p];
        for c in 0..p {
            let mut zh = w_hi[c] * inv_lp1;
            let mut zl = w_lo[c] * inv_lp1;
            two_sum_step(&mut zh, &mut zl, 0.5 * st[c]);
            z_hi[c] = zh;
            z_lo[c] = zl;
        }
        let z_h_slice = &z_hi[..p];
        let z_l_slice = &z_lo[..p];
        for (i, &si) in st.iter().enumerate().take(p) {
            if si == 0.0 {
                continue;
            }
            let off = i * p;
            fast_two_sum_axpy_split_4x(
                &mut g_hi[off..off + p],
                &mut g_lo[off..off + p],
                si,
                z_h_slice,
                z_l_slice,
            );
        }

        if t + 1 < t_end {
            for c in 0..p {
                let neg_uh = -u_hi[c];
                let neg_ul = -u_lo[c];
                two_sum_step(&mut w_hi[c], &mut w_lo[c], neg_uh);
                w_lo[c] += neg_ul;
                let v = st[c];
                two_sum_step(&mut w_hi[c], &mut w_lo[c], l_f * v);
                two_sum_step(&mut u_hi[c], &mut u_lo[c], v);
            }
            if t >= l_bw {
                let old = &scores[(t - l_bw) * p..(t - l_bw + 1) * p];
                for c in 0..p {
                    two_sum_step(&mut u_hi[c], &mut u_lo[c], -old[c]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_fused_sparse_range(
    sp: &FlatSparseScores,
    t_start: usize,
    t_end: usize,
    p: usize,
    active_lags: &[(usize, f64)],
    ws: &mut HacSparseScratch,
    g_hi: &mut [f64],
    g_lo: &mut [f64],
) {
    let row_ptr = &sp.row_ptr;
    let col_ind = &sp.col_ind;
    let values = &sp.values;

    for t in t_start..t_end {
        let st_start = row_ptr[t];
        let st_end = row_ptr[t + 1];
        if st_start == st_end {
            continue;
        }
        ws.reset_epoch();

        // 0.5 * s_t contributes lag-0 once G + G^T is formed.
        for a in st_start..st_end {
            ws.add_entry(col_ind[a], 0.5 * values[a]);
        }
        // Weighted lag vector z_t = sum_{l} w_l * s_{t-l}.
        for &(lag, weight) in active_lags {
            if t < lag {
                break;
            }
            let sl_start = row_ptr[t - lag];
            let sl_end = row_ptr[t - lag + 1];
            for b in sl_start..sl_end {
                ws.add_entry(col_ind[b], weight * values[b]);
            }
        }

        // Accumulate outer product G += s_t * z_t^T (single-write, row-contiguous).
        let nz_cols = &ws.z_nz_cols;
        let z_hi = &ws.z_hi;
        let z_lo = &ws.z_lo;
        for a in st_start..st_end {
            let i = col_ind[a];
            let si = values[a];
            let row_off = i * p;
            for &j in nz_cols {
                let idx = row_off + j;
                two_sum_step(&mut g_hi[idx], &mut g_lo[idx], si * z_hi[j]);
                g_lo[idx] += si * z_lo[j];
            }
        }
    }
}

/// Flat contiguous CSR representation of sparse HAC score rows (zero nested `Vec`s).
struct FlatSparseScores {
    row_ptr: Vec<usize>,
    col_ind: Vec<usize>,
    values: Vec<f64>,
}

fn build_flat_sparse_scores(scores: &[f64], t_len: usize, p: usize) -> Option<FlatSparseScores> {
    if p < 8 || t_len == 0 {
        return None;
    }
    let total_entries = t_len.saturating_mul(p);
    let mut nnz = 0_usize;
    for &v in scores {
        if v != 0.0 {
            nnz += 1;
        }
    }
    if nnz.saturating_mul(100) > total_entries.saturating_mul(35) {
        return None;
    }
    let mut row_ptr = Vec::with_capacity(t_len + 1);
    let mut col_ind = Vec::with_capacity(nnz);
    let mut values = Vec::with_capacity(nnz);
    row_ptr.push(0);
    for t in 0..t_len {
        let row = &scores[t * p..(t + 1) * p];
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                col_ind.push(j);
                values.push(v);
            }
        }
        row_ptr.push(values.len());
    }
    Some(FlatSparseScores {
        row_ptr,
        col_ind,
        values,
    })
}

fn accumulate_lag_g_sparse(
    sp: &FlatSparseScores,
    t_len: usize,
    p: usize,
    lags: &[(usize, f64)],
    g_hi: &mut [f64],
    g_lo: &mut [f64],
) {
    let row_ptr = &sp.row_ptr;
    let col_ind = &sp.col_ind;
    let values = &sp.values;
    for &(lag, weight) in lags {
        for t in lag..t_len {
            let st_start = row_ptr[t];
            let st_end = row_ptr[t + 1];
            let sl_start = row_ptr[t - lag];
            let sl_end = row_ptr[t - lag + 1];
            if st_start == st_end || sl_start == sl_end {
                continue;
            }
            for a in st_start..st_end {
                let i = col_ind[a];
                let w_sti = weight * values[a];
                let row_i = i * p;
                for b in sl_start..sl_end {
                    let idx_ij = row_i + col_ind[b];
                    two_sum_step(&mut g_hi[idx_ij], &mut g_lo[idx_ij], w_sti * values[b]);
                }
            }
        }
    }
}

fn accumulate_lag_meat_compensated(
    scores: &[f64],
    t_len: usize,
    p: usize,
    lags: &[(usize, f64)],
    meat: &mut [f64],
    meat_comp: &mut [f64],
) {
    for &(lag, weight) in lags {
        for t in lag..t_len {
            let st = &scores[t * p..(t + 1) * p];
            let sl = &scores[(t - lag) * p..(t - lag + 1) * p];
            for i in 0..p {
                let sti = weight * st[i];
                let sli = weight * sl[i];
                if sti == 0.0 && sli == 0.0 {
                    continue;
                }
                let row_off = i * p;
                for j in i..p {
                    let idx = row_off + j;
                    two_sum_step(
                        &mut meat[idx],
                        &mut meat_comp[idx],
                        sti * sl[j] + sli * st[j],
                    );
                }
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            let src = j * p + i;
            let dst = i * p + j;
            meat[dst] = meat[src];
            meat_comp[dst] = meat_comp[src];
        }
    }
}

fn matmul_compensated_split_threads(
    a: &Matrix,
    b_hi: &Matrix,
    b_lo: &Matrix,
    workers: usize,
) -> Result<Matrix> {
    let m = a.rows();
    let k = a.cols();
    let n = b_hi.cols();
    let ad = a.as_slice();
    let bhi = b_hi.as_slice();
    let blo = b_lo.as_slice();
    let mut sum = vec![0.0_f64; m * n];

    let compute_rows = |i_start: usize, out_rows: &mut [f64]| {
        const JB: usize = 64;
        const KB: usize = 64;
        let n_local = out_rows.len() / n;
        if n >= 64 {
            let mut s_tile = [0.0_f64; JB];
            let mut c_tile = [0.0_f64; JB];
            for local_i in 0..n_local {
                let i = i_start + local_i;
                let a_row = &ad[i * k..(i + 1) * k];
                let s_row = &mut out_rows[local_i * n..(local_i + 1) * n];
                for j0 in (0..n).step_by(JB) {
                    let jb = (n - j0).min(JB);
                    s_tile[..jb].fill(0.0);
                    c_tile[..jb].fill(0.0);
                    for k0 in (0..k).step_by(KB) {
                        let kb = (k - k0).min(KB);
                        for (off_l, &ail) in a_row[k0..k0 + kb].iter().enumerate() {
                            if ail == 0.0 {
                                continue;
                            }
                            let l = k0 + off_l;
                            fast_two_sum_axpy_split_4x(
                                &mut s_tile[..jb],
                                &mut c_tile[..jb],
                                ail,
                                &bhi[l * n + j0..l * n + j0 + jb],
                                &blo[l * n + j0..l * n + j0 + jb],
                            );
                        }
                    }
                    for l in 0..jb {
                        s_row[j0 + l] = s_tile[l] + c_tile[l];
                    }
                }
            }
        } else {
            let mut comp_row = vec![0.0_f64; n];
            for local_i in 0..n_local {
                let i = i_start + local_i;
                let a_row = &ad[i * k..(i + 1) * k];
                let s_row = &mut out_rows[local_i * n..(local_i + 1) * n];
                comp_row.fill(0.0);
                for (l, &ail) in a_row.iter().enumerate() {
                    if ail == 0.0 {
                        continue;
                    }
                    let bh_row = &bhi[l * n..(l + 1) * n];
                    let bl_row = &blo[l * n..(l + 1) * n];
                    fast_two_sum_axpy_split_4x(s_row, &mut comp_row, ail, bh_row, bl_row);
                }
                for j in 0..n {
                    s_row[j] += comp_row[j];
                }
            }
        }
    };

    if workers >= 2 && m >= 64 && n >= 64 {
        let chunk_r = m.div_ceil(workers);
        std::thread::scope(|s| {
            for (c_idx, out_chunk) in sum.chunks_mut(chunk_r * n).enumerate() {
                let i_start = c_idx * chunk_r;
                let fn_ref = &compute_rows;
                s.spawn(move || fn_ref(i_start, out_chunk));
            }
        });
    } else {
        compute_rows(0, &mut sum);
    }
    Matrix::from_row_major(m, n, sum)
}

fn matmul_compensated_threads(a: &Matrix, b: &Matrix, workers: usize) -> Result<Matrix> {
    let m = a.rows();
    let k = a.cols();
    let n = b.cols();
    let ad = a.as_slice();
    let bd = b.as_slice();
    let mut sum = vec![0.0_f64; m * n];

    let compute_rows = |i_start: usize, out_rows: &mut [f64]| {
        const JB: usize = 64;
        const KB: usize = 64;
        let n_local = out_rows.len() / n;
        if n >= 64 {
            let mut s_tile = [0.0_f64; JB];
            let mut c_tile = [0.0_f64; JB];
            for local_i in 0..n_local {
                let i = i_start + local_i;
                let a_row = &ad[i * k..(i + 1) * k];
                let s_row = &mut out_rows[local_i * n..(local_i + 1) * n];
                for j0 in (0..n).step_by(JB) {
                    let jb = (n - j0).min(JB);
                    s_tile[..jb].fill(0.0);
                    c_tile[..jb].fill(0.0);
                    for k0 in (0..k).step_by(KB) {
                        let kb = (k - k0).min(KB);
                        for (off_l, &ail) in a_row[k0..k0 + kb].iter().enumerate() {
                            if ail == 0.0 {
                                continue;
                            }
                            let l = k0 + off_l;
                            fast_two_sum_axpy_4x(
                                &mut s_tile[..jb],
                                &mut c_tile[..jb],
                                ail,
                                &bd[l * n + j0..l * n + j0 + jb],
                            );
                        }
                    }
                    for l in 0..jb {
                        s_row[j0 + l] = s_tile[l] + c_tile[l];
                    }
                }
            }
        } else {
            let mut comp_row = vec![0.0_f64; n];
            for local_i in 0..n_local {
                let i = i_start + local_i;
                let a_row = &ad[i * k..(i + 1) * k];
                let s_row = &mut out_rows[local_i * n..(local_i + 1) * n];
                comp_row.fill(0.0);
                for (l, &ail) in a_row.iter().enumerate() {
                    if ail == 0.0 {
                        continue;
                    }
                    let b_row = &bd[l * n..(l + 1) * n];
                    fast_two_sum_axpy_4x(s_row, &mut comp_row, ail, b_row);
                }
                for j in 0..n {
                    s_row[j] += comp_row[j];
                }
            }
        }
    };

    if workers >= 2 && m >= 64 && n >= 64 {
        let chunk_r = m.div_ceil(workers);
        std::thread::scope(|s| {
            for (c_idx, out_chunk) in sum.chunks_mut(chunk_r * n).enumerate() {
                let i_start = c_idx * chunk_r;
                let fn_ref = &compute_rows;
                s.spawn(move || fn_ref(i_start, out_chunk));
            }
        });
    } else {
        compute_rows(0, &mut sum);
    }
    Matrix::from_row_major(m, n, sum)
}

fn accumulate_lag_meat(
    scores: &[f64],
    t_len: usize,
    p: usize,
    lags: &[(usize, f64)],
    meat: &mut [f64],
) {
    for &(lag, weight) in lags {
        for t in lag..t_len {
            let st = &scores[t * p..(t + 1) * p];
            let sl = &scores[(t - lag) * p..(t - lag + 1) * p];
            for i in 0..p {
                let sti = weight * st[i];
                let sli = weight * sl[i];
                if sti == 0.0 && sli == 0.0 {
                    continue;
                }
                fast_dual_axpy_4x(
                    &mut meat[i * p + i..(i + 1) * p],
                    sti,
                    &sl[i..p],
                    sli,
                    &st[i..p],
                );
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            meat[i * p + j] = meat[j * p + i];
        }
    }
}

/// Computes Driscoll-Kraay (1998) / Hoechle (2007) spatial-and-temporal panel covariance.
pub fn driscoll_kraay_se(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    panel: &PanelIndex,
    effective_rank: f64,
    config: &DriscollKraayConfig,
) -> Result<CovarianceEstimate> {
    validate_sandwich_inputs(x, residuals, beta, bread, "driscoll_kraay_se")?;
    let n = x.rows();
    let p = x.cols();
    if panel.unit_ids.len() != n || panel.time_ids.len() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: "driscoll_kraay_se(panel)".to_string(),
            expected: format!("unit_ids and time_ids length {n}"),
            actual: format!(
                "unit_ids {}, time_ids {}",
                panel.unit_ids.len(),
                panel.time_ids.len()
            ),
        });
    }
    if effective_rank <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "effective_rank".to_string(),
            reason: "effective_rank must be strictly positive".to_string(),
        });
    }

    // Aggregate cross-sectional scores h_t = sum_{i in I_t} x_{it} * e_{it} per time_id.
    let mut grouped: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let x_data = x.as_slice();
    for row_idx in 0..n {
        let tid = panel.time_ids[row_idx];
        let et = residuals[row_idx];
        let x_row = &x_data[row_idx * p..(row_idx + 1) * p];
        let h_vec = grouped.entry(tid).or_insert_with(|| vec![0.0_f64; p]);
        for j in 0..p {
            h_vec[j] += x_row[j] * et;
        }
    }

    let t_unique = grouped.len();
    if t_unique < 2 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 2,
            actual: t_unique,
        });
    }

    // Build time-indexed dense score buffer preserving calendar gaps when span is reasonable.
    let first_t = grouped.keys().next().copied().unwrap_or(0);
    let last_t = grouped.keys().next_back().copied().unwrap_or(0);
    let span = last_t.saturating_sub(first_t).saturating_add(1);
    let (t_len, h_scores) = if span <= 50_000 && span <= t_unique.saturating_mul(10).max(t_unique) {
        let mut buf = vec![0.0_f64; span * p];
        for (tid, h_vec) in &grouped {
            let pos = tid - first_t;
            buf[pos * p..(pos + 1) * p].copy_from_slice(h_vec);
        }
        (span, buf)
    } else {
        let mut buf = vec![0.0_f64; t_unique * p];
        for (pos, h_vec) in grouped.values().enumerate() {
            buf[pos * p..(pos + 1) * p].copy_from_slice(h_vec);
        }
        (t_unique, buf)
    };

    let l_bw = match config.bandwidth {
        BandwidthSelection::RuleOfThumb => rule_of_thumb_bandwidth(t_unique).min(t_len - 1),
        other => select_bandwidth(&h_scores, t_len, p, KernelType::Bartlett, other, None),
    };

    let mut meat = vec![0.0_f64; p * p];
    // Lag 0.
    for t in 0..t_len {
        let ht = &h_scores[t * p..(t + 1) * p];
        for i in 0..p {
            let hi = ht[i];
            if hi == 0.0 {
                continue;
            }
            fast_axpy_4x(&mut meat[i * p + i..(i + 1) * p], hi, &ht[i..p]);
        }
    }
    let lags: Vec<(usize, f64)> = (1..=l_bw)
        .map(|l| (l, kernel_weight(KernelType::Bartlett, l, l_bw as f64)))
        .collect();
    accumulate_lag_meat(&h_scores, t_len, p, &lags, &mut meat);

    let total_rank = effective_rank + (config.absorbed_fe_dof as f64);
    let c_dk = match config.small_sample {
        SmallSampleCorrection::None => 1.0,
        SmallSampleCorrection::FiniteSampleDof => {
            if (n as f64) <= total_rank {
                return Err(LoadfcstError::InsufficientObservations {
                    required: (total_rank.ceil() as usize) + 1,
                    actual: n,
                });
            }
            (((n - 1) as f64) / ((n as f64) - total_rank))
                * ((t_unique as f64) / ((t_unique - 1) as f64))
        }
    };

    let meat_mat = Matrix::from_row_major(p, p, meat)?;
    let mut vcov = bread.matmul(&meat_mat)?.matmul(bread)?.scale(c_dk)?;
    vcov.symmetrize_in_place()?;

    let df_inf = (t_unique - 1) as f64;
    finalize_covariance_estimate(vcov, beta, l_bw, df_inf, config.small_sample)
}

/// Computes White heteroskedasticity-consistent covariance (`HC0`, `HC1`, `HC2`, `HC3`).
pub fn white_hc(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    effective_rank: f64,
    hc_type: WhiteHcType,
) -> Result<CovarianceEstimate> {
    validate_sandwich_inputs(x, residuals, beta, bread, "white_hc")?;
    let n = x.rows();
    let p = x.cols();
    if effective_rank <= 0.0 || effective_rank >= n as f64 {
        return Err(LoadfcstError::InvalidParameter {
            name: "effective_rank".to_string(),
            reason: format!(
                "effective_rank must lie in (0, {}), got {effective_rank}",
                n
            ),
        });
    }

    let x_data = x.as_slice();
    let h_data = bread.as_slice();
    let hc1_factor = (n as f64) / ((n as f64) - effective_rank);
    let mut weights = Vec::with_capacity(n);

    for (t, &et) in residuals.iter().enumerate() {
        let e2 = et * et;
        let w = match hc_type {
            WhiteHcType::Hc0 => e2,
            WhiteHcType::Hc1 => hc1_factor * e2,
            WhiteHcType::Hc2 | WhiteHcType::Hc3 => {
                let x_row = &x_data[t * p..(t + 1) * p];
                let mut h_tt = 0.0_f64;
                for (i, &xi) in x_row.iter().enumerate() {
                    if xi == 0.0 {
                        continue;
                    }
                    let h_row = &h_data[i * p..(i + 1) * p];
                    h_tt += xi * fast_dot_4x(h_row, x_row);
                }
                let one_minus_h = 1.0 - h_tt;
                if one_minus_h <= F64_EPS {
                    return Err(LoadfcstError::DivisionByZero {
                        context: format!("white_hc leverage 1 - h_tt == 0 at row {t}"),
                    });
                }
                match hc_type {
                    WhiteHcType::Hc2 => e2 / one_minus_h,
                    WhiteHcType::Hc3 => e2 / (one_minus_h * one_minus_h),
                    _ => e2,
                }
            }
        };
        weights.push(w);
    }

    // Symmetric diagonal equilibration + TwoSum compensated meat/sandwich for full IEEE-754 parity.
    let bread_data = bread.as_slice();
    let mut eq_scale = vec![1.0_f64; p];
    for j in 0..p {
        let diag = bread_data[j * p + j];
        if diag > 0.0 && diag.is_finite() {
            eq_scale[j] = diag.sqrt();
        }
    }
    let mut bread_eq = Matrix::zeros(p, p)?;
    let bread_eq_data = bread_eq.as_mut_slice();
    for i in 0..p {
        let inv_si = 1.0 / eq_scale[i];
        let src_row = &bread_data[i * p..(i + 1) * p];
        let dst_row = &mut bread_eq_data[i * p..(i + 1) * p];
        for j in 0..p {
            dst_row[j] = src_row[j] * inv_si / eq_scale[j];
        }
    }

    let p2 = p * p;
    let mut meat = vec![0.0_f64; p2];
    let mut meat_comp = vec![0.0_f64; p2];
    let mut scaled_row = vec![0.0_f64; p];
    for (t, &wt) in weights.iter().enumerate() {
        if wt == 0.0 {
            continue;
        }
        let xr = &x_data[t * p..(t + 1) * p];
        let mut nz_cols: [usize; 64] = [0; 64];
        if p >= 8 {
            let mut count = 0_usize;
            for j in 0..p {
                let v = xr[j];
                if v != 0.0 {
                    scaled_row[j] = v * eq_scale[j];
                    if count < 64 {
                        nz_cols[count] = j;
                    }
                    count += 1;
                } else {
                    scaled_row[j] = 0.0;
                }
            }
            if count <= 64 {
                for a in 0..count {
                    let i = nz_cols[a];
                    let wsi = wt * scaled_row[i];
                    let row_off = i * p;
                    for &j in &nz_cols[a..count] {
                        let idx = row_off + j;
                        two_sum_step(&mut meat[idx], &mut meat_comp[idx], wsi * scaled_row[j]);
                    }
                }
                continue;
            }
        } else {
            for j in 0..p {
                scaled_row[j] = xr[j] * eq_scale[j];
            }
        }
        for i in 0..p {
            let wsi = wt * scaled_row[i];
            if wsi == 0.0 {
                continue;
            }
            let row_off = i * p;
            for (j, &sj) in scaled_row.iter().enumerate().take(p).skip(i) {
                let idx = row_off + j;
                two_sum_step(&mut meat[idx], &mut meat_comp[idx], wsi * sj);
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            let src = j * p + i;
            let dst = i * p + j;
            meat[dst] = meat[src];
            meat_comp[dst] = meat_comp[src];
        }
    }

    let meat_mat = Matrix::from_row_major(p, p, meat)?;
    let meat_comp_mat = Matrix::from_row_major(p, p, meat_comp)?;
    let workers = resolve_thread_count(0);
    let bm = matmul_compensated_split_threads(&bread_eq, &meat_mat, &meat_comp_mat, workers)?;
    let mut vcov = matmul_compensated_threads(&bm, &bread_eq, workers)?;
    let vcov_data = vcov.as_mut_slice();
    for i in 0..p {
        let si = eq_scale[i];
        let row = &mut vcov_data[i * p..(i + 1) * p];
        for j in 0..p {
            row[j] *= si * eq_scale[j];
        }
    }
    vcov.symmetrize_in_place()?;

    let df_inf = ((n as f64) - effective_rank).max(1.0);
    let corr = match hc_type {
        WhiteHcType::Hc0 => SmallSampleCorrection::None,
        _ => SmallSampleCorrection::FiniteSampleDof,
    };
    finalize_covariance_estimate(vcov, beta, 0, df_inf, corr)
}

pub(crate) fn is_symmetric_psd(vcov: &Matrix) -> bool {
    let p = vcov.rows();
    if p == 0 {
        return true;
    }
    let data = vcov.as_slice();
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        let d = data[i * p + i];
        if !d.is_finite() {
            return false;
        }
        max_diag = max_diag.max(d.abs());
    }
    if max_diag == 0.0 {
        return data.iter().all(|&v| v == 0.0);
    }
    let shift = 1e-9 * max_diag;
    for i in 0..p {
        if data[i * p + i] < -shift {
            return false;
        }
    }
    let mut shifted = vcov.clone();
    let s_data = shifted.as_mut_slice();
    for i in 0..p {
        s_data[i * p + i] += shift;
    }
    let mut lower = match Matrix::zeros(p, p) {
        Ok(m) => m,
        Err(_) => return false,
    };
    cholesky_into(&shifted, &mut lower).is_ok()
}

fn finalize_covariance_estimate(
    vcov: Matrix,
    beta: &[f64],
    bandwidth_used: usize,
    df_inference: f64,
    small_sample: SmallSampleCorrection,
) -> Result<CovarianceEstimate> {
    let p = beta.len();
    // Exact O(p^3/3) PSD verification via shifted Cholesky (vcov + eps*I SPD iff lambda_min > -eps).
    let is_psd = is_symmetric_psd(&vcov);

    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);

    for (j, &bj) in beta.iter().enumerate() {
        let diag = vcov.get(j, j)?;
        let se = if diag > 0.0 { diag.sqrt() } else { 0.0 };
        let t_val = if se > f64::MIN_POSITIVE && (bj / se).is_finite() {
            bj / se
        } else {
            0.0
        };
        let p_val = if !(se > f64::MIN_POSITIVE && (bj / se).is_finite()) {
            if bj == 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            match small_sample {
                SmallSampleCorrection::FiniteSampleDof => {
                    student_t_two_sided_p_value(t_val, df_inference)?
                }
                SmallSampleCorrection::None => normal_two_sided_p_value(t_val)?,
            }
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
        bandwidth_used,
        df_inference,
        is_psd,
    })
}

fn validate_sandwich_inputs(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    context: &str,
) -> Result<()> {
    let (n, p) = (x.rows(), x.cols());
    if residuals.len() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: format!("{context}(residuals)"),
            expected: format!("length {n}"),
            actual: format!("length {}", residuals.len()),
        });
    }
    if beta.len() != p {
        return Err(LoadfcstError::DimensionMismatch {
            context: format!("{context}(beta)"),
            expected: format!("length {p}"),
            actual: format!("length {}", beta.len()),
        });
    }
    if bread.rows() != p || bread.cols() != p {
        return Err(LoadfcstError::DimensionMismatch {
            context: format!("{context}(bread)"),
            expected: format!("{p}x{p}"),
            actual: format!("{}x{}", bread.rows(), bread.cols()),
        });
    }
    x.validate_finite(context)?;
    bread.validate_finite(context)?;
    if residuals.iter().any(|v| !v.is_finite()) || beta.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: context.to_string(),
        });
    }
    Ok(())
}

/// Computes classical homoskedastic analytic OLS covariance `sigma^2 * (X'X)^{-1}`,
/// Student-`t` statistics, and exact finite-sample two-sided `p`-values.
pub fn analytic_ols_cov(ols: &OlsSolution) -> Result<CovarianceEstimate> {
    if ols.df_resid == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: ols.rank + 1,
            actual: ols.rank,
        });
    }
    let mut vcov = ols.xtx_inv.scale(ols.sigma2)?;
    vcov.symmetrize_in_place()?;
    finalize_covariance_estimate(
        vcov,
        &ols.coefficients,
        0,
        ols.df_resid as f64,
        SmallSampleCorrection::FiniteSampleDof,
    )
}

/// Computes one-way cluster-robust covariance (Liang & Zeger 1986; Cameron, Gelbach & Miller 2011)
/// with exact Stata/sandwich finite-sample scaling `(G / (G - 1)) * ((n - 1) / (n - r_eff))`
/// and `G - 1` inference degrees of freedom.
pub fn cluster_robust_cov(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    cluster_ids: &[usize],
    effective_rank: f64,
) -> Result<CovarianceEstimate> {
    validate_sandwich_inputs(x, residuals, beta, bread, "cluster_robust_cov")?;
    let n = x.rows();
    let p = x.cols();
    if cluster_ids.len() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: "cluster_robust_cov(cluster_ids)".to_string(),
            expected: format!("length {n}"),
            actual: format!("length {}", cluster_ids.len()),
        });
    }
    if effective_rank <= 0.0 || effective_rank >= n as f64 {
        return Err(LoadfcstError::InvalidParameter {
            name: "effective_rank".to_string(),
            reason: format!("effective_rank must lie in (0, {n}), got {effective_rank}"),
        });
    }

    let mut id_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut dense_cids = Vec::with_capacity(n);
    for &cid in cluster_ids {
        let next = id_map.len();
        let d_id = *id_map.entry(cid).or_insert(next);
        dense_cids.push(d_id);
    }
    let g = id_map.len();
    if g < 2 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 2,
            actual: g,
        });
    }

    let mut cluster_scores = vec![0.0_f64; g * p];
    let x_data = x.as_slice();
    for i in 0..n {
        let ei = residuals[i];
        if ei == 0.0 {
            continue;
        }
        let cid = dense_cids[i];
        fast_axpy_4x(
            &mut cluster_scores[cid * p..(cid + 1) * p],
            ei,
            &x_data[i * p..(i + 1) * p],
        );
    }

    let mut meat = vec![0.0_f64; p * p];
    for u_g in cluster_scores.chunks_exact(p) {
        for r in 0..p {
            let ur = u_g[r];
            if ur == 0.0 {
                continue;
            }
            fast_axpy_4x(&mut meat[r * p + r..(r + 1) * p], ur, &u_g[r..p]);
        }
    }
    for r in 0..p {
        for c in 0..r {
            meat[r * p + c] = meat[c * p + r];
        }
    }

    let scale =
        ((g as f64) / ((g - 1) as f64)) * (((n - 1) as f64) / ((n as f64) - effective_rank));
    let meat_mat = Matrix::from_row_major(p, p, meat)?;
    let mut vcov = bread.matmul(&meat_mat)?.matmul(bread)?.scale(scale)?;
    vcov.symmetrize_in_place()?;
    finalize_covariance_estimate(
        vcov,
        beta,
        0,
        (g - 1) as f64,
        SmallSampleCorrection::FiniteSampleDof,
    )
}

/// Computes two-way cluster-robust covariance `V_1 + V_2 - V_{1 cap 2}` (Cameron, Gelbach & Miller 2011)
/// with eigenvalue PSD projection if finite-sample subtraction produces slight negative eigenvalues.
pub fn two_way_cluster_cov(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    cluster1: &[usize],
    cluster2: &[usize],
    effective_rank: f64,
) -> Result<CovarianceEstimate> {
    let n = x.rows();
    if cluster1.len() != n || cluster2.len() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: "two_way_cluster_cov".to_string(),
            expected: format!("cluster arrays length {n}"),
            actual: format!("c1={}, c2={}", cluster1.len(), cluster2.len()),
        });
    }
    let v1 = cluster_robust_cov(x, residuals, beta, bread, cluster1, effective_rank)?;
    let v2 = cluster_robust_cov(x, residuals, beta, bread, cluster2, effective_rank)?;

    let mut pair_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut c12 = Vec::with_capacity(n);
    for i in 0..n {
        let key = (cluster1[i], cluster2[i]);
        let next_id = pair_map.len();
        let id = *pair_map.entry(key).or_insert(next_id);
        c12.push(id);
    }
    let v12 = cluster_robust_cov(x, residuals, beta, bread, &c12, effective_rank)?;

    let p = x.cols();
    let mut raw = v1.vcov.add(&v2.vcov)?.add(&v12.vcov.scale(-1.0)?)?;
    raw.symmetrize_in_place()?;

    // Project onto the PSD cone if V_1 + V_2 - V_12 has any negative eigenvalues (CGM 2011 §2.3).
    let vcov = if p <= 400 {
        let eig = jacobi_eigen_symmetric(&raw, 1e-12, 80)?;
        if eig.eigenvalues.last().copied().unwrap_or(0.0) < 0.0 {
            let v = eig.eigenvectors.as_slice();
            let mut fixed = vec![0.0_f64; p * p];
            for (k, &ev) in eig.eigenvalues.iter().enumerate() {
                let lam = ev.max(0.0);
                if lam == 0.0 {
                    continue;
                }
                for i in 0..p {
                    let l_vi = lam * v[i * p + k];
                    for j in i..p {
                        fixed[i * p + j] += l_vi * v[j * p + k];
                    }
                }
            }
            for i in 0..p {
                for j in 0..i {
                    fixed[i * p + j] = fixed[j * p + i];
                }
            }
            Matrix::from_row_major(p, p, fixed)?
        } else {
            raw
        }
    } else {
        raw
    };

    let df_min = v1.df_inference.min(v2.df_inference).max(1.0);
    finalize_covariance_estimate(
        vcov,
        beta,
        0,
        df_min,
        SmallSampleCorrection::FiniteSampleDof,
    )
}

/// Computes wild Rademacher bootstrap covariance and standard errors (`e*_t = +- e_t`,
/// Davidson & Flachaire 2008) parallelized across CPU cores via `std::thread::scope` with
/// flat contiguous buffers and zero inner-loop heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn wild_bootstrap_cov_with_threads(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    effective_rank: f64,
    n_boot: usize,
    seed: u64,
    n_threads: usize,
) -> Result<CovarianceEstimate> {
    validate_sandwich_inputs(x, residuals, beta, bread, "wild_bootstrap_cov")?;
    if n_boot < 10 {
        return Err(LoadfcstError::InvalidParameter {
            name: "n_boot".to_string(),
            reason: format!("n_boot must be >= 10, got {n_boot}"),
        });
    }
    let n = x.rows();
    let p = x.cols();
    if effective_rank <= 0.0 || effective_rank >= n as f64 {
        return Err(LoadfcstError::InvalidParameter {
            name: "effective_rank".to_string(),
            reason: format!("effective_rank must lie in (0, {n}), got {effective_rank}"),
        });
    }
    let hc1_root = ((n as f64) / ((n as f64) - effective_rank)).sqrt();
    let base_rng = Xoshiro256StarStar::seed_from_u64(seed);
    let workers = resolve_thread_count(n_threads).min(n_boot);

    let mut deltas = vec![0.0_f64; n_boot * p];

    /// Pre-allocated per-worker scratch workspace for wild Rademacher bootstrap (zero inner allocs).
    struct WildBootstrapScratch {
        e_star: Vec<f64>,
        xt_estar: Vec<f64>,
    }

    let run_range = |start_b: usize, out_flat: &mut [f64]| -> Result<()> {
        let mut ws = WildBootstrapScratch {
            e_star: vec![0.0_f64; n],
            xt_estar: vec![0.0_f64; p],
        };
        for (local_b, slot) in out_flat.chunks_exact_mut(p).enumerate() {
            let mut rng = base_rng.split_stream((start_b + local_b) as u64 + 1);
            for (dst, &resid) in ws.e_star.iter_mut().zip(residuals.iter()) {
                let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                *dst = sign * hc1_root * resid;
            }
            x.xty_into(&ws.e_star, &mut ws.xt_estar)?;
            bread.matvec_fast_into(&ws.xt_estar, slot)?;
        }
        Ok(())
    };

    if workers <= 1 || n_boot < 32 {
        run_range(0, &mut deltas)?;
    } else {
        let chunk = n_boot.div_ceil(workers);
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for (c_idx, out_chunk) in deltas.chunks_mut(chunk * p).enumerate() {
                let start_b = c_idx * chunk;
                let fn_ref = &run_range;
                handles.push(s.spawn(move || fn_ref(start_b, out_chunk)));
            }
            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(r) => collected.push(r),
                    Err(_) => collected.push(Err(LoadfcstError::InvalidParameter {
                        name: "n_threads".to_string(),
                        reason: "worker thread panicked in wild_bootstrap_cov".to_string(),
                    })),
                }
            }
            collected
        });
        for r in results {
            r?;
        }
    }

    let mut mean_delta = vec![0.0_f64; p];
    for d in deltas.chunks_exact(p) {
        fast_axpy_4x(&mut mean_delta, 1.0, d);
    }
    let inv_b = 1.0 / (n_boot as f64);
    for m in &mut mean_delta {
        *m *= inv_b;
    }

    let mut vcov_data = vec![0.0_f64; p * p];
    let mut centered = vec![0.0_f64; p];
    for d in deltas.chunks_exact(p) {
        for j in 0..p {
            centered[j] = d[j] - mean_delta[j];
        }
        for i in 0..p {
            fast_axpy_4x(
                &mut vcov_data[i * p + i..(i + 1) * p],
                centered[i],
                &centered[i..p],
            );
        }
    }
    let inv_denom = 1.0 / ((n_boot - 1) as f64);
    for i in 0..p {
        for j in i..p {
            vcov_data[i * p + j] *= inv_denom;
        }
        for j in 0..i {
            vcov_data[i * p + j] = vcov_data[j * p + i];
        }
    }

    let vcov = Matrix::from_row_major(p, p, vcov_data)?;
    let df_inf = ((n as f64) - effective_rank).max(1.0);
    finalize_covariance_estimate(
        vcov,
        beta,
        0,
        df_inf,
        SmallSampleCorrection::FiniteSampleDof,
    )
}

/// Computes wild Rademacher bootstrap covariance and standard errors (`e*_t = +- e_t`,
/// Davidson & Flachaire 2008) using deterministic [`Xoshiro256StarStar`].
pub fn wild_bootstrap_cov(
    x: &Matrix,
    residuals: &[f64],
    beta: &[f64],
    bread: &Matrix,
    effective_rank: f64,
    n_boot: usize,
    seed: u64,
) -> Result<CovarianceEstimate> {
    wild_bootstrap_cov_with_threads(x, residuals, beta, bread, effective_rank, n_boot, seed, 0)
}

/// Result of a Freedman-Lane (1983) partial regression permutation test for `H_0: beta_j = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct PermutationTestResult {
    /// Zero-based index of the tested predictor column.
    pub tested_col: usize,
    /// Point estimate `beta_hat_j`.
    pub estimate: f64,
    /// Observed Student-`t` statistic from the full regression.
    pub observed_t_stat: f64,
    /// Exact finite-sample randomization two-sided `p`-value `(1 + #{|t*| >= |t_obs|}) / (B + 1)`.
    pub p_value: f64,
    /// Number of random permutations evaluated.
    pub n_permutations: usize,
}

/// Executes the Freedman-Lane (1983) residual permutation test for `H_0: beta_{tested_col} = 0`
/// controlling for all remaining nuisance columns in `X`, parallelized across CPU cores via
/// `std::thread::scope`.
pub fn permutation_test_freedman_lane_with_threads(
    x: &Matrix,
    y: &[f64],
    tested_col: usize,
    n_perms: usize,
    seed: u64,
    n_threads: usize,
) -> Result<PermutationTestResult> {
    let n = x.rows();
    let p = x.cols();
    if tested_col >= p {
        return Err(LoadfcstError::InvalidParameter {
            name: "tested_col".to_string(),
            reason: format!("tested_col {tested_col} >= cols {p}"),
        });
    }
    if n_perms == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "n_perms".to_string(),
            reason: "n_perms must be >= 1".to_string(),
        });
    }
    let full_ols = solve_ols_qr(x, y)?;
    let full_cov = analytic_ols_cov(&full_ols)?;
    let estimate = full_ols.coefficients[tested_col];
    let obs_t = full_cov.t_stats[tested_col];

    // Residualize both y and x_j with respect to nuisance covariates Z (Frisch-Waugh-Lovell),
    // and retain the orthonormal basis Q_Z^T (r_Z x n) of col(Z) so each Freedman-Lane (1983)
    // permutation computes the EXACT full-regression residual sum of squares:
    //   RSS* = ||M_Z (P_pi e_0)||_2^2 - b* (x_j_tilde^T P_pi e_0)
    //        = ||e_0||_2^2 - ||Q_Z^T (P_pi e_0)||_2^2 - b* s_xy.
    let (y_resid, xj_resid, qz_t, df_full) = if p == 1 {
        let xj: Vec<f64> = (0..n).map(|r| x.as_slice()[r]).collect();
        (y.to_vec(), xj, Vec::new(), (n - 1) as f64)
    } else {
        let mut z = Matrix::zeros(n, p - 1)?;
        let z_data = z.as_mut_slice();
        let x_data = x.as_slice();
        for r in 0..n {
            let mut dst_c = 0_usize;
            for c in 0..p {
                if c != tested_col {
                    z_data[r * (p - 1) + dst_c] = x_data[r * p + c];
                    dst_c += 1;
                }
            }
        }
        let qr_z = qr_pivoted(&z)?;
        let qz_basis_t = qr_z.thin_q_transpose();
        let gamma_y = qr_z.solve_least_squares(y)?;
        let zy = z.matvec(&gamma_y)?;
        let y_r: Vec<f64> = y
            .iter()
            .zip(zy.iter())
            .map(|(&yi, &zyi)| yi - zyi)
            .collect();

        let xj: Vec<f64> = (0..n).map(|r| x_data[r * p + tested_col]).collect();
        let gamma_x = qr_z.solve_least_squares(&xj)?;
        let zx = z.matvec(&gamma_x)?;
        let x_r: Vec<f64> = xj
            .iter()
            .zip(zx.iter())
            .map(|(&xi, &zxi)| xi - zxi)
            .collect();
        (y_r, x_r, qz_basis_t, full_ols.df_resid as f64)
    };

    let s_xx = fast_norm_sq_4x(&xj_resid);
    if s_xx <= f64::MIN_POSITIVE {
        return Err(LoadfcstError::SingularMatrix {
            context: "permutation_test_freedman_lane(tested_col collinear with controls)"
                .to_string(),
        });
    }
    // ||perm_y||_2^2 is strictly invariant under any permutation of y_resid.
    let s_yy = fast_norm_sq_4x(&y_resid);
    let abs_obs = obs_t.abs();
    let base_rng = Xoshiro256StarStar::seed_from_u64(seed);
    let workers = resolve_thread_count(n_threads).min(n_perms);

    let run_chunk = |start_id: usize, count: usize| -> Result<usize> {
        let mut perm_y = y_resid.clone();
        let mut local_exceed = 0_usize;
        for local_i in 0..count {
            let mut rng = base_rng.split_stream((start_id + local_i) as u64 + 1);
            perm_y.copy_from_slice(&y_resid);
            rng.shuffle(&mut perm_y)?;
            let s_xy = fast_dot_4x(&xj_resid, &perm_y);
            let b_perm = s_xy / s_xx;
            let mut proj_z_sq = 0.0_f64;
            for q_row in qz_t.chunks_exact(n) {
                let d = fast_dot_4x(q_row, &perm_y);
                proj_z_sq += d * d;
            }
            let rss_perm = (s_yy - proj_z_sq - b_perm * s_xy).max(0.0);
            let se_perm = ((rss_perm / df_full) / s_xx).sqrt();
            let t_perm = if se_perm > f64::MIN_POSITIVE && (b_perm / se_perm).is_finite() {
                (b_perm / se_perm).abs()
            } else if b_perm == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            if t_perm + 1e-13 >= abs_obs {
                local_exceed += 1;
            }
        }
        Ok(local_exceed)
    };

    let exceed = if workers <= 1 || n_perms < 64 {
        run_chunk(0, n_perms)?
    } else {
        let chunk = n_perms.div_ceil(workers);
        let results: Vec<Result<usize>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let mut start = 0_usize;
            while start < n_perms {
                let count = chunk.min(n_perms - start);
                let fn_ref = &run_chunk;
                handles.push(s.spawn(move || fn_ref(start, count)));
                start += count;
            }
            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(r) => collected.push(r),
                    Err(_) => collected.push(Err(LoadfcstError::InvalidParameter {
                        name: "n_threads".to_string(),
                        reason: "worker thread panicked in permutation_test_freedman_lane"
                            .to_string(),
                    })),
                }
            }
            collected
        });
        let mut total = 0_usize;
        for r in results {
            total += r?;
        }
        total
    };

    let p_value = ((exceed + 1) as f64) / ((n_perms + 1) as f64);
    Ok(PermutationTestResult {
        tested_col,
        estimate,
        observed_t_stat: obs_t,
        p_value,
        n_permutations: n_perms,
    })
}

/// Executes the Freedman-Lane (1983) residual permutation test for `H_0: beta_{tested_col} = 0`
/// controlling for all remaining nuisance columns in `X`.
pub fn permutation_test_freedman_lane(
    x: &Matrix,
    y: &[f64],
    tested_col: usize,
    n_perms: usize,
    seed: u64,
) -> Result<PermutationTestResult> {
    permutation_test_freedman_lane_with_threads(x, y, tested_col, n_perms, seed, 0)
}

/// Result of a joint linear Wald hypothesis test `H_0: R * beta = q`.
#[derive(Debug, Clone, PartialEq)]
pub struct WaldTestResult {
    /// Number of linear restrictions `m = rows(R)`.
    pub num_restrictions: usize,
    /// Asymptotic chi-square Wald statistic `(R*beta - q)' (R*V*R')^{-1} (R*beta - q)`.
    pub chi2_stat: f64,
    /// Asymptotic `p`-value from `chi2(m)`.
    pub p_value_chi2: f64,
    /// Finite-sample `F` statistic `chi2_stat / m`.
    pub f_stat: f64,
    /// Denominator degrees of freedom `df_resid`.
    pub df_denom: f64,
    /// Finite-sample `p`-value from `F(m, df_resid)`.
    pub p_value_f: f64,
}

/// Tests joint linear restrictions `H_0: R * beta = q` using any parameter covariance `vcov`
/// (analytic, White HC, Newey-West HAC, Driscoll-Kraay, cluster, or bootstrap).
pub fn wald_joint_test(
    beta: &[f64],
    vcov: &Matrix,
    r_matrix: &Matrix,
    q_vec: &[f64],
    df_resid: f64,
) -> Result<WaldTestResult> {
    let m = r_matrix.rows();
    let p = beta.len();
    if m == 0 || r_matrix.cols() != p || q_vec.len() != m {
        return Err(LoadfcstError::DimensionMismatch {
            context: "wald_joint_test".to_string(),
            expected: format!("R ({m}x{p}), q ({m})"),
            actual: format!(
                "R ({}x{}), q ({}), beta ({p})",
                r_matrix.rows(),
                r_matrix.cols(),
                q_vec.len()
            ),
        });
    }
    if vcov.rows() != p || vcov.cols() != p {
        return Err(LoadfcstError::DimensionMismatch {
            context: "wald_joint_test(vcov)".to_string(),
            expected: format!("{p}x{p}"),
            actual: format!("{}x{}", vcov.rows(), vcov.cols()),
        });
    }
    if !df_resid.is_finite() || df_resid <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "df_resid".to_string(),
            reason: format!("df_resid must be > 0, got {df_resid}"),
        });
    }

    let rb = r_matrix.matvec(beta)?;
    let diff: Vec<f64> = rb.iter().zip(q_vec.iter()).map(|(&a, &b)| a - b).collect();
    let r_vcov_rt = r_matrix.matmul(vcov)?.matmul(&r_matrix.transpose()?)?;
    let lu = lu_decompose(&r_vcov_rt)?;
    let v_inv_diff = lu.solve(&diff)?;
    let chi2_stat = dot_product(&diff, &v_inv_diff)?.max(0.0);
    let mf = m as f64;
    let f_stat = chi2_stat / mf;
    let p_value_chi2 = chi2_sf(chi2_stat, mf)?;
    let p_value_f = f_sf(f_stat, mf, df_resid)?;

    Ok(WaldTestResult {
        num_restrictions: m,
        chi2_stat,
        p_value_chi2,
        f_stat,
        df_denom: df_resid,
        p_value_f,
    })
}

/// Comprehensive econometric regression diagnostics for linear and time-series load models.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionDiagnostics {
    /// Gaussian log-likelihood `-n/2 * (ln(2*pi) + ln(RSS/n) + 1)`.
    pub log_likelihood: f64,
    /// Akaike Information Criterion `2*k - 2*logL` (`k = rank + 1` including variance parameter, or `2*rank` standard econometric convention `-2*logL + 2*rank`).
    pub aic: f64,
    /// Schwarz Bayesian Information Criterion `-2*logL + rank * ln(n)`.
    pub bic: f64,
    /// Overall model `F`-statistic testing all non-intercept slopes jointly zero.
    pub f_statistic: f64,
    /// Two-sided `p`-value for overall `F`-statistic.
    pub f_p_value: f64,
    /// Durbin-Watson serial correlation statistic `sum((e_t - e_{t-1})^2) / sum(e_t^2)`.
    pub durbin_watson: f64,
    /// First-order residual autocorrelation `corr(e_t, e_{t-1})`.
    pub resid_ar1: f64,
    /// Residual sample skewness.
    pub resid_skewness: f64,
    /// Residual excess kurtosis (`kurtosis - 3`).
    pub resid_excess_kurtosis: f64,
    /// Jarque-Bera residual normality test statistic `(n/6) * (S^2 + K_excess^2 / 4)`.
    pub jarque_bera_stat: f64,
    /// Jarque-Bera `p`-value under `chi2(2)`.
    pub jarque_bera_p_value: f64,
}

/// Computes comprehensive specification, autocorrelation, information-criteria, and normality
/// diagnostics from a fitted [`OlsSolution`].
pub fn compute_regression_diagnostics(ols: &OlsSolution) -> Result<RegressionDiagnostics> {
    let n = ols.residuals.len();
    if n < 3 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 3,
            actual: n,
        });
    }
    let nf = n as f64;
    let rss = ols.rss.max(f64::MIN_POSITIVE);
    let sigma2_mle = rss / nf;
    let log_likelihood = -0.5 * nf * ((2.0 * std::f64::consts::PI).ln() + sigma2_mle.ln() + 1.0);
    let k = ols.rank as f64;
    let aic = -2.0 * log_likelihood + 2.0 * k;
    let bic = -2.0 * log_likelihood + k * nf.ln();

    let (f_statistic, f_p_value) = if ols.rank > 1 && ols.df_resid > 0 && ols.r_squared.is_finite()
    {
        let df1 = (ols.rank - 1) as f64;
        let df2 = ols.df_resid as f64;
        let denom = (1.0 - ols.r_squared).max(F64_EPS);
        let f_val = ((ols.r_squared.max(0.0)) / df1) / (denom / df2);
        (f_val, f_sf(f_val, df1, df2)?)
    } else {
        (0.0, 1.0)
    };

    let mut dw_sum = 0.0_f64;
    let mut dw_comp = 0.0_f64;
    let mut cross_sum = 0.0_f64;
    let mut cross_comp = 0.0_f64;
    for t in 1..n {
        let e_curr = ols.residuals[t];
        let e_prev = ols.residuals[t - 1];
        let diff = e_curr - e_prev;
        neumaier_add_step(&mut dw_sum, &mut dw_comp, diff * diff);
        neumaier_add_step(&mut cross_sum, &mut cross_comp, e_curr * e_prev);
    }
    let durbin_watson = if ols.rss > f64::MIN_POSITIVE {
        (dw_sum + dw_comp) / ols.rss
    } else {
        2.0
    };
    let resid_ar1 = if ols.rss > f64::MIN_POSITIVE {
        ((cross_sum + cross_comp) / ols.rss).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let e_mean = neumaier_sum(&ols.residuals) / nf;
    let mut m2_sum = 0.0_f64;
    let mut m2_comp = 0.0_f64;
    let mut m3_sum = 0.0_f64;
    let mut m3_comp = 0.0_f64;
    let mut m4_sum = 0.0_f64;
    let mut m4_comp = 0.0_f64;
    for &e in &ols.residuals {
        let d = e - e_mean;
        let d2 = d * d;
        neumaier_add_step(&mut m2_sum, &mut m2_comp, d2);
        neumaier_add_step(&mut m3_sum, &mut m3_comp, d2 * d);
        neumaier_add_step(&mut m4_sum, &mut m4_comp, d2 * d2);
    }
    let m2 = (m2_sum + m2_comp) / nf;
    let (resid_skewness, resid_excess_kurtosis, jarque_bera_stat, jarque_bera_p_value) =
        if m2 > f64::MIN_POSITIVE {
            let m3 = (m3_sum + m3_comp) / nf;
            let m4 = (m4_sum + m4_comp) / nf;
            let skew = m3 / m2.powf(1.5);
            let ex_kurt = (m4 / (m2 * m2)) - 3.0;
            let jb = (nf / 6.0) * (skew * skew + 0.25 * ex_kurt * ex_kurt);
            (skew, ex_kurt, jb, chi2_sf(jb, 2.0)?)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };

    Ok(RegressionDiagnostics {
        log_likelihood,
        aic,
        bic,
        f_statistic,
        f_p_value,
        durbin_watson,
        resid_ar1,
        resid_skewness,
        resid_excess_kurtosis,
        jarque_bera_stat,
        jarque_bera_p_value,
    })
}
