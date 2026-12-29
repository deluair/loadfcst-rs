//! Double-Seasonal Holt-Winters (DSHW) exponential smoothing with intraday (24h) and
//! intraweek (168h) seasonal cycles plus AR(1) error adjustment (Taylor 2003, 2007).

use crate::error::{LoadfcstError, Result};
use crate::linalg::{
    brent_minimize, nelder_mead_minimize, neumaier_add_step, neumaier_sum, normal_inv_cdf,
    resolve_thread_count,
};
use crate::metrics::{compute_forecast_metrics, ForecastMetrics};

/// Seasonality structure for Double-Seasonal Holt-Winters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DshwSeasonality {
    /// Additive seasonal components (`y_hat = S + T + D + W + phi * e`).
    Additive,
    /// Multiplicative seasonal components (`y_hat = (S + T) * D * W + phi * e`; requires `y > 0`).
    Multiplicative,
}

/// Smoothing and AR(1) adjustment parameters for DSHW.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DshwParams {
    /// Level smoothing parameter `alpha in [0, 1]`.
    pub alpha: f64,
    /// Trend smoothing parameter `gamma in [0, 1]` (`0.0` when trend is disabled).
    pub gamma: f64,
    /// Intraday (`s1 = 24`) seasonal smoothing parameter `delta in [0, 1]`.
    pub delta: f64,
    /// Intraweek (`s2 = 168`) seasonal smoothing parameter `omega in [0, 1]`.
    pub omega: f64,
    /// First-order residual autocorrelation adjustment `phi in (-1, 1)`.
    pub phi: f64,
}

impl Default for DshwParams {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            gamma: 0.0,
            delta: 0.20,
            omega: 0.25,
            phi: 0.85,
        }
    }
}

impl DshwParams {
    /// Validates parameter bounds for stability.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("alpha", self.alpha),
            ("gamma", self.gamma),
            ("delta", self.delta),
            ("omega", self.omega),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(LoadfcstError::InvalidParameter {
                    name: name.to_string(),
                    reason: format!("{name} must lie in [0, 1], got {val}"),
                });
            }
        }
        if !self.phi.is_finite() || self.phi.abs() >= 1.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "phi".to_string(),
                reason: format!(
                    "AR(1) parameter phi must satisfy |phi| < 1, got {}",
                    self.phi
                ),
            });
        }
        Ok(())
    }
}

/// Configuration for Double-Seasonal Holt-Winters estimation and forecasting.
#[derive(Debug, Clone)]
pub struct DshwConfig {
    /// Additive or multiplicative seasonal formulation (default: `Multiplicative` per Taylor 2003).
    pub seasonality: DshwSeasonality,
    /// Short intraday seasonal period `s1` (default: `24` hours).
    pub period_short: usize,
    /// Long intraweek seasonal period `s2` (default: `168` hours; must be a multiple of `s1`).
    pub period_long: usize,
    /// Whether to include a local linear trend state `T_t` (default: `false` for short-term load).
    pub include_trend: bool,
    /// Whether to estimate the AR(1) residual adjustment `phi` (default: `true`).
    pub include_ar1: bool,
    /// Optional fixed parameters (if `None`, optimize SSE via multi-start Nelder-Mead).
    pub fixed_params: Option<DshwParams>,
    /// Maximum optimizer iterations per starting point.
    pub max_iter: usize,
    /// Relative SSE convergence tolerance.
    pub tol: f64,
    /// Number of parallel worker threads for multi-start optimization (`std::thread::scope`).
    pub n_threads: usize,
}

impl Default for DshwConfig {
    fn default() -> Self {
        Self {
            seasonality: DshwSeasonality::Multiplicative,
            period_short: 24,
            period_long: 168,
            include_trend: false,
            include_ar1: true,
            fixed_params: None,
            max_iter: 400,
            tol: 1e-10,
            n_threads: 1,
        }
    }
}

impl DshwConfig {
    /// Validates seasonal period geometry and optimizer tolerances.
    pub fn validate(&self) -> Result<()> {
        if self.period_short < 2 {
            return Err(LoadfcstError::InvalidParameter {
                name: "period_short".to_string(),
                reason: "period_short must be >= 2".to_string(),
            });
        }
        if self.period_long <= self.period_short
            || !self.period_long.is_multiple_of(self.period_short)
        {
            return Err(LoadfcstError::InvalidParameter {
                name: "period_long".to_string(),
                reason: format!(
                    "period_long ({}) must be a strict integer multiple of period_short ({})",
                    self.period_long, self.period_short
                ),
            });
        }
        if let Some(p) = &self.fixed_params {
            p.validate()?;
        }
        if self.tol <= 0.0 || !self.tol.is_finite() {
            return Err(LoadfcstError::InvalidParameter {
                name: "tol".to_string(),
                reason: "tol must be finite and > 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Terminal state vector of a fitted DSHW filter at time `t = n`.
#[derive(Debug, Clone)]
pub struct DshwState {
    /// Terminal smoothed level `S_n`.
    pub level: f64,
    /// Terminal smoothed trend `T_n`.
    pub trend: f64,
    /// Most recent `s1` intraday seasonal factors `[D_{n-s1+1}, ..., D_n]`.
    pub intraday: Vec<f64>,
    /// Most recent `s2` intraweek seasonal factors `[W_{n-s2+1}, ..., W_n]`.
    pub intraweek: Vec<f64>,
    /// Last one-step raw error `e_n^{raw} = y_n - y_tilde_{n|n-1}` for AR(1) forecasting.
    pub last_raw_error: f64,
}

/// Fitted Double-Seasonal Holt-Winters model.
#[derive(Debug, Clone)]
pub struct DshwFit {
    /// Configuration used.
    pub config: DshwConfig,
    /// Optimal (or user-fixed) smoothing and AR(1) parameters.
    pub params: DshwParams,
    /// Terminal state for multi-step forecasting.
    pub terminal_state: DshwState,
    /// One-step-ahead fitted values `y_hat_{t|t-1}`.
    pub fitted: Vec<f64>,
    /// One-step-ahead forecast residuals `y_t - y_hat_{t|t-1}`.
    pub residuals: Vec<f64>,
    /// In-sample one-step sum of squared errors.
    pub sse: f64,
    /// In-sample accuracy metrics.
    pub in_sample_metrics: ForecastMetrics,
    /// Number of optimizer evaluations performed (`1` if `fixed_params` was supplied).
    pub n_evals: usize,
}

/// Multi-step forecast produced by a fitted DSHW model.
#[derive(Debug, Clone)]
pub struct DshwForecast {
    /// Point forecasts `y_hat_{n+1|n}, ..., y_hat_{n+h|n}`.
    pub point: Vec<f64>,
    /// Empirical 95% lower prediction interval bounds.
    pub lower_95: Vec<f64>,
    /// Empirical 95% upper prediction interval bounds.
    pub upper_95: Vec<f64>,
}

/// Stateless namespace for Taylor (2003) Double-Seasonal Holt-Winters estimation and forecasting.
pub struct DshwModel;

impl DshwModel {
    /// Fits the Double-Seasonal Holt-Winters model to an evenly spaced hourly load series `y`.
    pub fn fit(y: &[f64], config: &DshwConfig) -> Result<DshwFit> {
        config.validate()?;
        validate_series(y, config)?;

        let init = initialize_state(y, config)?;
        let (best_params, n_evals) = if let Some(fixed) = config.fixed_params {
            let mut p = fixed;
            if !config.include_trend {
                p.gamma = 0.0;
            }
            if !config.include_ar1 {
                p.phi = 0.0;
            }
            (p, 1_usize)
        } else {
            optimize_dshw_params(y, config, &init)?
        };

        let run = run_filter_full(y, config, &init, &best_params).ok_or_else(|| {
            LoadfcstError::ConvergenceFailure {
                solver: "DshwModel::fit".to_string(),
                iterations: n_evals,
                residual: f64::INFINITY,
            }
        })?;

        let in_sample_metrics = compute_forecast_metrics(y, &run.fitted)?;
        Ok(DshwFit {
            config: config.clone(),
            params: best_params,
            terminal_state: run.terminal_state,
            fitted: run.fitted,
            residuals: run.residuals,
            sse: run.sse,
            in_sample_metrics,
            n_evals,
        })
    }

    /// Evaluates one-step-ahead SSE for a fixed parameter vector (useful for profiling and parity).
    pub fn evaluate_sse(y: &[f64], config: &DshwConfig, params: &DshwParams) -> Result<f64> {
        config.validate()?;
        params.validate()?;
        validate_series(y, config)?;
        let init = initialize_state(y, config)?;
        let mut eff_params = *params;
        if !config.include_trend {
            eff_params.gamma = 0.0;
        }
        if !config.include_ar1 {
            eff_params.phi = 0.0;
        }
        run_filter_sse(y, config, &init, &eff_params).ok_or_else(|| {
            LoadfcstError::NonPositiveValues {
                context: "DshwModel::evaluate_sse(unstable state)".to_string(),
                min_value: 0.0,
            }
        })
    }

    /// Generates `horizon`-step-ahead forecasts from a fitted DSHW model.
    pub fn forecast(fit: &DshwFit, horizon: usize) -> Result<DshwForecast> {
        if horizon == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "horizon".to_string(),
                reason: "forecast horizon must be >= 1".to_string(),
            });
        }
        let s1 = fit.config.period_short;
        let s2 = fit.config.period_long;
        let state = &fit.terminal_state;
        let p = &fit.params;

        let n_res = fit.residuals.len();
        let sigma1 = if n_res > 1 {
            let sq: Vec<f64> = fit.residuals.iter().map(|&e| e * e).collect();
            (neumaier_sum(&sq) / (n_res as f64)).sqrt()
        } else {
            0.0
        };
        let z95 = normal_inv_cdf(0.975)?;

        let mut point = Vec::with_capacity(horizon);
        let mut lower_95 = Vec::with_capacity(horizon);
        let mut upper_95 = Vec::with_capacity(horizon);

        let mut phi_pow = 1.0_f64;
        let mut var_mult_acc = 0.0_f64;
        for k in 1..=horizon {
            phi_pow *= p.phi;
            let kf = k as f64;
            let d_idx = (k - 1) % s1;
            let w_idx = (k - 1) % s2;
            let base = match fit.config.seasonality {
                DshwSeasonality::Multiplicative => {
                    (state.level + kf * state.trend)
                        * state.intraday[d_idx]
                        * state.intraweek[w_idx]
                }
                DshwSeasonality::Additive => {
                    state.level + kf * state.trend + state.intraday[d_idx] + state.intraweek[w_idx]
                }
            };
            let yhat = base + phi_pow * state.last_raw_error;

            // Multi-step error variance growth combining innovation AR(1) and smoothing persistence.
            let step_weight = if k == 1 {
                1.0
            } else {
                let ar_part = p.phi.powi((k - 1) as i32);
                let state_part = p.alpha + kf * p.alpha * p.gamma;
                (ar_part + state_part).clamp(0.0, 2.0)
            };
            var_mult_acc += step_weight * step_weight;
            let half_width = z95 * sigma1 * var_mult_acc.sqrt();

            point.push(yhat);
            lower_95.push(yhat - half_width);
            upper_95.push(yhat + half_width);
        }

        Ok(DshwForecast {
            point,
            lower_95,
            upper_95,
        })
    }
}

fn validate_series(y: &[f64], config: &DshwConfig) -> Result<()> {
    let min_len = 2 * config.period_long;
    if y.len() < min_len {
        return Err(LoadfcstError::InsufficientObservations {
            required: min_len,
            actual: y.len(),
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "DshwModel".to_string(),
        });
    }
    if config.seasonality == DshwSeasonality::Multiplicative {
        let mut min_val = f64::INFINITY;
        for &val in y {
            if val < min_val {
                min_val = val;
            }
        }
        if min_val <= 0.0 {
            return Err(LoadfcstError::NonPositiveValues {
                context: "DshwModel(Multiplicative)".to_string(),
                min_value: min_val,
            });
        }
    }
    Ok(())
}

/// Taylor (2003) §2 initialization from the first two full weekly cycles (`2 * s2` observations).
fn initialize_state(y: &[f64], config: &DshwConfig) -> Result<DshwState> {
    let s1 = config.period_short;
    let s2 = config.period_long;

    let trend0 = if config.include_trend {
        let diffs: Vec<f64> = (0..s2).map(|j| y[s2 + j] - y[j]).collect();
        neumaier_sum(&diffs) / ((s2 * s2) as f64)
    } else {
        0.0
    };

    let mean_week1 = neumaier_sum(&y[..s2]) / (s2 as f64);
    let level0 = mean_week1 - 0.5 * ((s2 + 1) as f64) * trend0;

    // Intraday indices from daily block means across the first 2 * s2 hours.
    let n_days = (2 * s2) / s1;
    let mut intraday = vec![0.0_f64; s1];
    for d in 0..n_days {
        let slice = &y[d * s1..(d + 1) * s1];
        let day_mean = neumaier_sum(slice) / (s1 as f64);
        match config.seasonality {
            DshwSeasonality::Multiplicative => {
                if day_mean <= 1e-12 {
                    return Err(LoadfcstError::NonPositiveValues {
                        context: "initialize_state(day_mean)".to_string(),
                        min_value: day_mean,
                    });
                }
                for h in 0..s1 {
                    intraday[h] += slice[h] / day_mean;
                }
            }
            DshwSeasonality::Additive => {
                for h in 0..s1 {
                    intraday[h] += slice[h] - day_mean;
                }
            }
        }
    }
    for v in &mut intraday {
        *v /= n_days as f64;
    }
    match config.seasonality {
        DshwSeasonality::Multiplicative => {
            let mean_d = neumaier_sum(&intraday) / (s1 as f64);
            if mean_d <= 1e-12 {
                return Err(LoadfcstError::NonPositiveValues {
                    context: "initialize_state(intraday_mean)".to_string(),
                    min_value: mean_d,
                });
            }
            for v in &mut intraday {
                *v /= mean_d;
            }
        }
        DshwSeasonality::Additive => {
            let mean_d = neumaier_sum(&intraday) / (s1 as f64);
            for v in &mut intraday {
                *v -= mean_d;
            }
        }
    }

    // Intraweek indices from 2-week average at each hour-of-week removing level & intraday factor.
    let mut intraweek = vec![0.0_f64; s2];
    for j in 0..s2 {
        let y_bar = 0.5 * (y[j] + y[j + s2]);
        let adj_level = level0 + ((j as f64) + 1.0 + 0.5 * (s2 as f64)) * trend0;
        let d_fac = intraday[j % s1];
        intraweek[j] = match config.seasonality {
            DshwSeasonality::Multiplicative => {
                let denom = adj_level * d_fac;
                if denom <= 1e-12 {
                    1.0
                } else {
                    y_bar / denom
                }
            }
            DshwSeasonality::Additive => y_bar - adj_level - d_fac,
        };
    }
    match config.seasonality {
        DshwSeasonality::Multiplicative => {
            let mean_w = neumaier_sum(&intraweek) / (s2 as f64);
            if mean_w <= 1e-12 {
                return Err(LoadfcstError::NonPositiveValues {
                    context: "initialize_state(intraweek_mean)".to_string(),
                    min_value: mean_w,
                });
            }
            for v in &mut intraweek {
                *v /= mean_w;
            }
        }
        DshwSeasonality::Additive => {
            let mean_w = neumaier_sum(&intraweek) / (s2 as f64);
            for v in &mut intraweek {
                *v -= mean_w;
            }
        }
    }

    Ok(DshwState {
        level: level0,
        trend: trend0,
        intraday,
        intraweek,
        last_raw_error: 0.0,
    })
}

struct FilterRun {
    sse: f64,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    terminal_state: DshwState,
}

fn run_filter_sse_with_ws(
    y: &[f64],
    config: &DshwConfig,
    init: &DshwState,
    params: &DshwParams,
    d_buf: &mut [f64],
    w_buf: &mut [f64],
) -> Option<f64> {
    let s1 = config.period_short;
    let s2 = config.period_long;
    let mut level = init.level;
    let mut trend = init.trend;
    d_buf.copy_from_slice(&init.intraday);
    w_buf.copy_from_slice(&init.intraweek);
    let mut e_raw_prev = 0.0_f64;

    let alpha = params.alpha;
    let one_m_alpha = 1.0 - alpha;
    let gamma = if config.include_trend {
        params.gamma
    } else {
        0.0
    };
    let one_m_gamma = 1.0 - gamma;
    let delta = params.delta;
    let one_m_delta = 1.0 - delta;
    let omega = params.omega;
    let one_m_omega = 1.0 - omega;
    let phi = if config.include_ar1 { params.phi } else { 0.0 };
    let has_trend = config.include_trend;

    let mut sse = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut i1 = 0_usize;
    let mut i2 = 0_usize;

    match config.seasonality {
        DshwSeasonality::Multiplicative => {
            for &yt in y {
                let d_prev = d_buf[i1];
                let w_prev = w_buf[i2];
                let dw = d_prev * w_prev;
                if dw <= 1e-12 || !dw.is_finite() {
                    return None;
                }
                let lt = level + trend;
                let base_pred = lt * dw;
                let yhat = base_pred + phi * e_raw_prev;
                let err = yt - yhat;
                neumaier_add_step(&mut sse, &mut comp, err * err);

                e_raw_prev = yt - base_pred;
                let level_new = alpha * (yt / dw) + one_m_alpha * lt;
                if level_new <= 1e-12 || !level_new.is_finite() {
                    return None;
                }
                let trend_new = if has_trend {
                    gamma * (level_new - level) + one_m_gamma * trend
                } else {
                    0.0
                };
                let d_new = delta * (yt / (level_new * w_prev)) + one_m_delta * d_prev;
                let w_new = omega * (yt / (level_new * d_prev)) + one_m_omega * w_prev;
                if d_new <= 1e-12 || w_new <= 1e-12 || !d_new.is_finite() || !w_new.is_finite() {
                    return None;
                }
                level = level_new;
                trend = trend_new;
                d_buf[i1] = d_new;
                w_buf[i2] = w_new;

                i1 += 1;
                if i1 == s1 {
                    i1 = 0;
                }
                i2 += 1;
                if i2 == s2 {
                    i2 = 0;
                }
            }
        }
        DshwSeasonality::Additive => {
            for &yt in y {
                let d_prev = d_buf[i1];
                let w_prev = w_buf[i2];
                let lt = level + trend;
                let base_pred = lt + d_prev + w_prev;
                let yhat = base_pred + phi * e_raw_prev;
                let err = yt - yhat;
                neumaier_add_step(&mut sse, &mut comp, err * err);

                e_raw_prev = yt - base_pred;
                let level_new = alpha * (yt - d_prev - w_prev) + one_m_alpha * lt;
                let trend_new = if has_trend {
                    gamma * (level_new - level) + one_m_gamma * trend
                } else {
                    0.0
                };
                let d_new = delta * (yt - level_new - w_prev) + one_m_delta * d_prev;
                let w_new = omega * (yt - level_new - d_prev) + one_m_omega * w_prev;
                if !level_new.is_finite() || !d_new.is_finite() || !w_new.is_finite() {
                    return None;
                }
                level = level_new;
                trend = trend_new;
                d_buf[i1] = d_new;
                w_buf[i2] = w_new;

                i1 += 1;
                if i1 == s1 {
                    i1 = 0;
                }
                i2 += 1;
                if i2 == s2 {
                    i2 = 0;
                }
            }
        }
    }

    let total_sse = sse + comp;
    if total_sse.is_finite() {
        Some(total_sse)
    } else {
        None
    }
}

fn run_filter_sse(
    y: &[f64],
    config: &DshwConfig,
    init: &DshwState,
    params: &DshwParams,
) -> Option<f64> {
    let mut d_buf = vec![0.0_f64; config.period_short];
    let mut w_buf = vec![0.0_f64; config.period_long];
    run_filter_sse_with_ws(y, config, init, params, &mut d_buf, &mut w_buf)
}

fn run_filter_full(
    y: &[f64],
    config: &DshwConfig,
    init: &DshwState,
    params: &DshwParams,
) -> Option<FilterRun> {
    let n = y.len();
    let s1 = config.period_short;
    let s2 = config.period_long;
    let mut level = init.level;
    let mut trend = init.trend;
    let mut d_buf = init.intraday.clone();
    let mut w_buf = init.intraweek.clone();
    let mut e_raw_prev = 0.0_f64;

    let alpha = params.alpha;
    let gamma = if config.include_trend {
        params.gamma
    } else {
        0.0
    };
    let delta = params.delta;
    let omega = params.omega;
    let phi = if config.include_ar1 { params.phi } else { 0.0 };

    let mut fitted = Vec::with_capacity(n);
    let mut residuals = Vec::with_capacity(n);
    let mut sq_errs = Vec::with_capacity(n);

    match config.seasonality {
        DshwSeasonality::Multiplicative => {
            for (t, &yt) in y.iter().enumerate() {
                let i1 = t % s1;
                let i2 = t % s2;
                let d_prev = d_buf[i1];
                let w_prev = w_buf[i2];
                let dw = d_prev * w_prev;
                if dw <= 1e-12 || !dw.is_finite() {
                    return None;
                }
                let base_pred = (level + trend) * dw;
                let yhat = base_pred + phi * e_raw_prev;
                let err = yt - yhat;
                fitted.push(yhat);
                residuals.push(err);
                sq_errs.push(err * err);

                e_raw_prev = yt - base_pred;
                let level_new = alpha * (yt / dw) + (1.0 - alpha) * (level + trend);
                if level_new <= 1e-12 || !level_new.is_finite() {
                    return None;
                }
                let trend_new = if config.include_trend {
                    gamma * (level_new - level) + (1.0 - gamma) * trend
                } else {
                    0.0
                };
                let d_new = delta * (yt / (level_new * w_prev)) + (1.0 - delta) * d_prev;
                let w_new = omega * (yt / (level_new * d_prev)) + (1.0 - omega) * w_prev;
                if d_new <= 1e-12 || w_new <= 1e-12 || !d_new.is_finite() || !w_new.is_finite() {
                    return None;
                }
                level = level_new;
                trend = trend_new;
                d_buf[i1] = d_new;
                w_buf[i2] = w_new;
            }
        }
        DshwSeasonality::Additive => {
            for (t, &yt) in y.iter().enumerate() {
                let i1 = t % s1;
                let i2 = t % s2;
                let d_prev = d_buf[i1];
                let w_prev = w_buf[i2];
                let base_pred = level + trend + d_prev + w_prev;
                let yhat = base_pred + phi * e_raw_prev;
                let err = yt - yhat;
                fitted.push(yhat);
                residuals.push(err);
                sq_errs.push(err * err);

                e_raw_prev = yt - base_pred;
                let level_new = alpha * (yt - d_prev - w_prev) + (1.0 - alpha) * (level + trend);
                let trend_new = if config.include_trend {
                    gamma * (level_new - level) + (1.0 - gamma) * trend
                } else {
                    0.0
                };
                let d_new = delta * (yt - level_new - w_prev) + (1.0 - delta) * d_prev;
                let w_new = omega * (yt - level_new - d_prev) + (1.0 - omega) * w_prev;
                if !level_new.is_finite() || !d_new.is_finite() || !w_new.is_finite() {
                    return None;
                }
                level = level_new;
                trend = trend_new;
                d_buf[i1] = d_new;
                w_buf[i2] = w_new;
            }
        }
    }

    // Reorder circular buffers into chronological [D_{n-s1+1}, ..., D_n] and [W_{n-s2+1}, ..., W_n].
    let mut intraday = Vec::with_capacity(s1);
    for i in 0..s1 {
        intraday.push(d_buf[(n + i) % s1]);
    }
    let mut intraweek = Vec::with_capacity(s2);
    for i in 0..s2 {
        intraweek.push(w_buf[(n + i) % s2]);
    }

    let sse = neumaier_sum(&sq_errs);
    if !sse.is_finite() {
        return None;
    }

    Some(FilterRun {
        sse,
        fitted,
        residuals,
        terminal_state: DshwState {
            level,
            trend,
            intraday,
            intraweek,
            last_raw_error: e_raw_prev,
        },
    })
}

#[inline]
fn sigmoid_map(eta: f64, lo: f64, hi: f64) -> f64 {
    let clamped = eta.clamp(-30.0, 30.0);
    lo + (hi - lo) / (1.0 + (-clamped).exp())
}

#[inline]
fn inv_sigmoid_map(val: f64, lo: f64, hi: f64) -> f64 {
    let p = ((val - lo) / (hi - lo)).clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

fn unpack_params(eta: &[f64], config: &DshwConfig) -> DshwParams {
    let mut idx = 0_usize;
    let alpha = sigmoid_map(eta[idx], 1e-5, 0.999);
    idx += 1;
    let gamma = if config.include_trend {
        let g = sigmoid_map(eta[idx], 1e-6, 0.50);
        idx += 1;
        g
    } else {
        0.0
    };
    let delta = sigmoid_map(eta[idx], 1e-5, 0.999);
    idx += 1;
    let omega = sigmoid_map(eta[idx], 1e-5, 0.999);
    idx += 1;
    let phi = if config.include_ar1 {
        sigmoid_map(eta[idx], -0.995, 0.995)
    } else {
        0.0
    };
    DshwParams {
        alpha,
        gamma,
        delta,
        omega,
        phi,
    }
}

fn pack_params(p: &DshwParams, config: &DshwConfig) -> Vec<f64> {
    let mut v = Vec::with_capacity(5);
    v.push(inv_sigmoid_map(p.alpha, 1e-5, 0.999));
    if config.include_trend {
        v.push(inv_sigmoid_map(p.gamma, 1e-6, 0.50));
    }
    v.push(inv_sigmoid_map(p.delta, 1e-5, 0.999));
    v.push(inv_sigmoid_map(p.omega, 1e-5, 0.999));
    if config.include_ar1 {
        v.push(inv_sigmoid_map(p.phi, -0.995, 0.995));
    }
    v
}

fn optimize_dshw_params(
    y: &[f64],
    config: &DshwConfig,
    init: &DshwState,
) -> Result<(DshwParams, usize)> {
    // Structured multi-start grid centered on Taylor (2003) power-load optima.
    let starts: Vec<DshwParams> = vec![
        DshwParams {
            alpha: 0.05,
            gamma: 0.01,
            delta: 0.20,
            omega: 0.25,
            phi: 0.85,
        },
        DshwParams {
            alpha: 0.10,
            gamma: 0.02,
            delta: 0.15,
            omega: 0.15,
            phi: 0.70,
        },
        DshwParams {
            alpha: 0.02,
            gamma: 0.005,
            delta: 0.30,
            omega: 0.30,
            phi: 0.92,
        },
        DshwParams {
            alpha: 0.20,
            gamma: 0.05,
            delta: 0.10,
            omega: 0.10,
            phi: 0.40,
        },
    ];

    let workers = resolve_thread_count(config.n_threads).min(starts.len());
    let run_one = |start: &DshwParams| -> Result<(DshwParams, f64, usize)> {
        let eta0 = pack_params(start, config);
        let mut d_buf = vec![0.0_f64; config.period_short];
        let mut w_buf = vec![0.0_f64; config.period_long];
        let obj = |eta: &[f64]| -> f64 {
            let p = unpack_params(eta, config);
            run_filter_sse_with_ws(y, config, init, &p, &mut d_buf, &mut w_buf)
                .unwrap_or(f64::INFINITY)
        };
        let (best_eta, best_sse, evals) =
            nelder_mead_minimize(obj, &eta0, 0.65, config.max_iter, config.tol)?;
        Ok((unpack_params(&best_eta, config), best_sse, evals))
    };

    let outcomes: Vec<(DshwParams, f64, usize)> = if workers <= 1 {
        let mut out = Vec::with_capacity(starts.len());
        for s in &starts {
            out.push(run_one(s)?);
        }
        out
    } else {
        let results: Vec<Result<(DshwParams, f64, usize)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(starts.len());
            for start in &starts {
                let run_ref = &run_one;
                handles.push(scope.spawn(move || run_ref(start)));
            }
            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => collected.push(res),
                    Err(_) => collected.push(Err(LoadfcstError::InvalidParameter {
                        name: "n_threads".to_string(),
                        reason: "worker thread panicked in DSHW multi-start".to_string(),
                    })),
                }
            }
            collected
        });
        let mut out = Vec::with_capacity(results.len());
        for res in results {
            out.push(res?);
        }
        out
    };

    let mut total_evals = 0_usize;
    let mut best_params = DshwParams::default();
    let mut best_sse = f64::INFINITY;
    for (p, sse, ev) in outcomes {
        total_evals += ev;
        if sse < best_sse {
            best_sse = sse;
            best_params = p;
        }
    }

    if !best_sse.is_finite() {
        return Err(LoadfcstError::ConvergenceFailure {
            solver: "DshwModel::optimize_dshw_params".to_string(),
            iterations: total_evals,
            residual: best_sse,
        });
    }

    // Bounded coordinate-wise Brent polish around the multi-start Nelder-Mead winner (MATH_SPEC §5.4).
    let mut best_eta = pack_params(&best_params, config);
    let mut d_buf = vec![0.0_f64; config.period_short];
    let mut w_buf = vec![0.0_f64; config.period_long];
    for coord in 0..best_eta.len() {
        let center = best_eta[coord];
        let lo = (center - 1.0).max(-12.0);
        let hi = (center + 1.0).min(12.0);
        let mut trial_eta = best_eta.clone();
        if let Ok((opt_c, opt_sse)) = brent_minimize(
            |val| {
                trial_eta[coord] = val;
                total_evals += 1;
                let p = unpack_params(&trial_eta, config);
                Ok(
                    run_filter_sse_with_ws(y, config, init, &p, &mut d_buf, &mut w_buf)
                        .unwrap_or(f64::INFINITY),
                )
            },
            lo,
            hi,
            config.tol.sqrt().max(1e-7),
            25,
        ) {
            if opt_sse < best_sse {
                best_sse = opt_sse;
                best_eta[coord] = opt_c;
            }
        }
    }
    best_params = unpack_params(&best_eta, config);

    Ok((best_params, total_evals))
}
