//! CMIP6 extreme-heat peak-demand stress projections (`+1.5°C / +2.5°C / +4.0°C` and
//! 20-scenario warming grids) with HAC delta-method and circular moving-block bootstrap CIs.

use crate::calendar::{cdd, hdd, Season};
use crate::error::{LoadfcstError, Result};
use crate::io::HourlyLoadRecord;
use crate::linalg::{
    empirical_quantile_type7, fast_axpy_4x, fast_dot_4x, neumaier_sum, normal_inv_cdf,
    resolve_thread_count, symmetric_psd_sqrt_factor, Matrix, WelfordAccumulator, F64_EPS,
};
use crate::quantile::{MultiQuantileFit, QuantileConfig, QuantileModel};
use crate::rng::Xoshiro256PlusPlus;
use crate::spline::{
    assign_temp_bin, eval_constrained_spline_basis, fit_hdd_cdd, fit_penalized_spline,
    fit_temperature_bins, HddCddFit, PenalizedSplineFit, SmoothingSelection, TemperatureBinFit,
};
use crate::tao_hong::{TaoHongConfig, TaoHongFit, TaoHongModel};

/// Functional transformation mapping baseline ambient temperature `T_t` to counterfactual `T_t^(s)`.
#[derive(Debug, Clone, PartialEq)]
pub enum WarmingTransform {
    /// Uniform location shift `T_t^(s) = T_t + delta_c`.
    UniformShift {
        /// Global/regional mean warming increment in degrees Celsius.
        delta_c: f64,
    },
    /// Seasonally and diurnally differentiated warming transform.
    SeasonalDiurnalShift {
        /// Winter (DJF) warming shift in degrees Celsius.
        winter_c: f64,
        /// Spring (MAM) warming shift in degrees Celsius.
        spring_c: f64,
        /// Summer (JJA) warming shift in degrees Celsius.
        summer_c: f64,
        /// Autumn (SON) warming shift in degrees Celsius.
        autumn_c: f64,
        /// Diurnal peak-afternoon cosine amplification in degrees Celsius.
        peak_hour_amp_c: f64,
        /// Peak local warming hour (`0..=23`, typically `15` = 3 PM).
        peak_hour: u8,
    },
    /// Location shift plus right-tail heatwave amplification above threshold `hot_threshold_c`.
    LocationScaleExtreme {
        /// Mean warming increment `delta_c` in degrees Celsius.
        mean_shift_c: f64,
        /// Upper-tail stretch factor `kappa >= 1.0` applied to `max(0, T_t - hot_threshold_c)`.
        upper_tail_scale: f64,
        /// Hot-tail threshold in degrees Celsius (e.g., empirical 90th percentile temperature).
        hot_threshold_c: f64,
    },
}

/// Named CMIP6 climate warming scenario specification.
#[derive(Debug, Clone)]
pub struct Cmip6Scenario {
    /// Scenario identifier (e.g., `"SSP1-2.6 (+1.5C)"`, `"SSP2-4.5 (+2.5C)"`, `"SSP5-8.5 (+4.0C)"`).
    pub name: String,
    /// Shared Socioeconomic Pathway code (e.g., `"SSP1-2.6"`, `"SSP2-4.5"`, `"SSP5-8.5"`).
    pub ssp_code: String,
    /// Nominal global warming level in degrees Celsius.
    pub nominal_delta_c: f64,
    /// Temperature transformation applied to baseline observations.
    pub transform: WarmingTransform,
}

impl Cmip6Scenario {
    /// Returns the three core IPCC AR6 / CMIP6 milestone scenarios (`+1.5°C`, `+2.5°C`, `+4.0°C`).
    pub fn core_three_scenarios() -> Vec<Self> {
        vec![
            Self {
                name: "SSP1-2.6 (+1.5C)".to_string(),
                ssp_code: "SSP1-2.6".to_string(),
                nominal_delta_c: 1.5,
                transform: WarmingTransform::UniformShift { delta_c: 1.5 },
            },
            Self {
                name: "SSP2-4.5 (+2.5C)".to_string(),
                ssp_code: "SSP2-4.5".to_string(),
                nominal_delta_c: 2.5,
                transform: WarmingTransform::UniformShift { delta_c: 2.5 },
            },
            Self {
                name: "SSP5-8.5 (+4.0C)".to_string(),
                ssp_code: "SSP5-8.5".to_string(),
                nominal_delta_c: 4.0,
                transform: WarmingTransform::UniformShift { delta_c: 4.0 },
            },
        ]
    }

    /// Returns a 20-scenario CMIP6 warming & extreme-heat stress grid (`+0.5°C` to `+5.0°C`,
    /// combining uniform shifts, summer-amplified pathways, and right-tail heatwave stretches).
    pub fn standard_twenty_scenarios(hot_threshold_c: f64) -> Vec<Self> {
        let mut scenarios = Vec::with_capacity(20);
        // 10 uniform mean-warming steps: +0.5C to +5.0C in 0.5C increments.
        for step in 1..=10 {
            let delta = (step as f64) * 0.5;
            let ssp = if delta <= 1.5 {
                "SSP1-2.6"
            } else if delta <= 3.0 {
                "SSP2-4.5"
            } else {
                "SSP5-8.5"
            };
            scenarios.push(Self {
                name: format!("Uniform +{delta:.1}C"),
                ssp_code: ssp.to_string(),
                nominal_delta_c: delta,
                transform: WarmingTransform::UniformShift { delta_c: delta },
            });
        }
        // 5 summer-amplified diurnal scenarios (+1.5C, +2.0C, +2.5C, +3.5C, +4.0C).
        for &(delta, ssp) in &[
            (1.5, "SSP1-2.6"),
            (2.0, "SSP2-4.5"),
            (2.5, "SSP2-4.5"),
            (3.5, "SSP3-7.0"),
            (4.0, "SSP5-8.5"),
        ] {
            scenarios.push(Self {
                name: format!("Summer-Peak +{delta:.1}C"),
                ssp_code: ssp.to_string(),
                nominal_delta_c: delta,
                transform: WarmingTransform::SeasonalDiurnalShift {
                    winter_c: 0.85 * delta,
                    spring_c: 0.95 * delta,
                    summer_c: 1.25 * delta,
                    autumn_c: 0.95 * delta,
                    peak_hour_amp_c: 0.20 * delta,
                    peak_hour: 15,
                },
            });
        }
        // 5 extreme-heat right-tail amplification scenarios (+1.5C to +4.5C).
        for &(delta, scale, ssp) in &[
            (1.5, 1.15, "SSP1-2.6"),
            (2.5, 1.25, "SSP2-4.5"),
            (3.0, 1.30, "SSP3-7.0"),
            (4.0, 1.40, "SSP5-8.5"),
            (4.5, 1.50, "SSP5-8.5"),
        ] {
            scenarios.push(Self {
                name: format!("Extreme-Heat +{delta:.1}C (x{scale:.2} tail)"),
                ssp_code: ssp.to_string(),
                nominal_delta_c: delta,
                transform: WarmingTransform::LocationScaleExtreme {
                    mean_shift_c: delta,
                    upper_tail_scale: scale,
                    hot_threshold_c,
                },
            });
        }
        scenarios
    }
}

/// Method for quantifying parameter & sampling uncertainty on climate stress projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UncertaintyMethod {
    /// Point projection only (fastest).
    PointOnly,
    /// Analytical HAC delta method for energy totals + parametric Krinsky-Robb simulation for peaks.
    ParametricHacDraws {
        /// Number of multivariate normal parameter draws `B`.
        n_draws: usize,
    },
    /// Nonparametric circular moving-block bootstrap (Politis & Romano 1992).
    CircularBlockBootstrap {
        /// Number of bootstrap replications `B`.
        n_replications: usize,
        /// Block length in observations (e.g., `168` hours = 1 week).
        block_len: usize,
    },
}

/// Configuration for running CMIP6 peak-demand and energy stress projections.
#[derive(Debug, Clone)]
pub struct StressTestConfig {
    /// Warming scenarios to evaluate.
    pub scenarios: Vec<Cmip6Scenario>,
    /// Uncertainty quantification method.
    pub uncertainty: UncertaintyMethod,
    /// Confidence level for intervals (default: `0.95`).
    pub confidence_level: f64,
    /// Deterministic seed for parametric/bootstrap draws.
    pub seed: u64,
    /// Optional explicit system capacity threshold (MW); defaults to baseline empirical 99th percentile.
    pub capacity_threshold_mw: Option<f64>,
    /// Number of parallel worker threads (`std::thread::scope`).
    pub n_threads: usize,
}

impl Default for StressTestConfig {
    fn default() -> Self {
        Self {
            scenarios: Cmip6Scenario::core_three_scenarios(),
            uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 500 },
            confidence_level: 0.95,
            seed: 2026_1228,
            capacity_threshold_mw: None,
            n_threads: 1,
        }
    }
}

/// Scalar stress-test metric paired with standard error and confidence bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricWithCi {
    /// Point estimate.
    pub estimate: f64,
    /// Estimated standard error (`0.0` if `UncertaintyMethod::PointOnly`).
    pub std_error: f64,
    /// Lower confidence interval bound.
    pub ci_lower: f64,
    /// Upper confidence interval bound.
    pub ci_upper: f64,
}

impl MetricWithCi {
    fn point_only(estimate: f64) -> Self {
        Self {
            estimate,
            std_error: 0.0,
            ci_lower: estimate,
            ci_upper: estimate,
        }
    }

    fn from_normal_se(estimate: f64, std_error: f64, z_crit: f64) -> Self {
        let se = std_error.max(0.0);
        Self {
            estimate,
            std_error: se,
            ci_lower: estimate - z_crit * se,
            ci_upper: estimate + z_crit * se,
        }
    }

    fn from_draws(estimate: f64, draws: &[f64], alpha: f64) -> Result<Self> {
        if draws.is_empty() {
            return Ok(Self::point_only(estimate));
        }
        let mut wf = WelfordAccumulator::new();
        for &d in draws {
            wf.push(d)?;
        }
        let sd = wf.sample_std().unwrap_or(0.0);
        let lo = empirical_quantile_type7(draws, 0.5 * alpha)?;
        let hi = empirical_quantile_type7(draws, 1.0 - 0.5 * alpha)?;
        Ok(Self {
            estimate,
            std_error: sd,
            ci_lower: lo,
            ci_upper: hi,
        })
    }
}

/// Projected electricity demand impact for one CMIP6 scenario.
#[derive(Debug, Clone)]
pub struct ScenarioImpact {
    /// Scenario name.
    pub scenario_name: String,
    /// SSP pathway label.
    pub ssp_code: String,
    /// Realized mean temperature increase across the sample in degrees Celsius.
    pub realized_mean_delta_c: f64,
    /// Realized maximum temperature increase at the hottest hour in degrees Celsius.
    pub realized_max_delta_c: f64,
    /// Total energy change `sum(Delta L_t)` in MWh.
    pub delta_energy_mwh: MetricWithCi,
    /// Percentage total energy change `100 * Delta E / E_0`.
    pub delta_energy_pct: MetricWithCi,
    /// Peak load change `max(L_hat^(s)) - max(L_hat^(0))` in MW.
    pub delta_peak_mw: MetricWithCi,
    /// Percentage peak load change.
    pub delta_peak_pct: MetricWithCi,
    /// Change in empirical 95th-percentile load in MW.
    pub delta_q95_mw: MetricWithCi,
    /// Change in empirical 99th-percentile load in MW.
    pub delta_q99_mw: MetricWithCi,
    /// Hours exceeding `capacity_threshold_mw` under the stressed scenario.
    pub exceedance_hours: usize,
    /// Additional exceedance hours above baseline `N_exc^(s) - N_exc^(0)`.
    pub delta_exceedance_hours: i64,
}

/// Full multi-scenario CMIP6 stress projection report.
#[derive(Debug, Clone)]
pub struct ClimateStressReport {
    /// Number of baseline observations evaluated.
    pub n_obs: usize,
    /// Baseline total fitted energy (MWh).
    pub baseline_energy_mwh: f64,
    /// Baseline maximum fitted peak load (MW).
    pub baseline_peak_mw: f64,
    /// Capacity threshold used for exceedance counts (MW).
    pub capacity_threshold_mw: f64,
    /// Baseline hours exceeding `capacity_threshold_mw`.
    pub baseline_exceedance_hours: usize,
    /// Per-scenario projected impacts.
    pub impacts: Vec<ScenarioImpact>,
}

/// Supported fitted temperature-response models for CMIP6 stress projection.
#[derive(Debug, Clone, Copy)]
pub enum StressResponseModel<'a> {
    /// Tao Hong vanilla or recency-effect hourly load model.
    TaoHong(&'a TaoHongFit),
    /// Penalized cubic B-spline temperature-response model.
    PenalizedSpline(&'a PenalizedSplineFit),
    /// Deschenes & Greenstone temperature-bin model.
    TemperatureBins(&'a TemperatureBinFit),
    /// Piecewise-linear or quadratic HDD/CDD model.
    HddCdd(&'a HddCddFit),
    /// Multi-quantile Pinball-Loss regression model (evaluates median + upper-tail `q = 0.95`).
    MultiQuantile(&'a MultiQuantileFit),
}

/// Applies a [`WarmingTransform`] to an hourly record slice, producing a counterfactual series.
pub fn apply_warming_transform(
    baseline: &[HourlyLoadRecord],
    transform: &WarmingTransform,
) -> Result<Vec<HourlyLoadRecord>> {
    if baseline.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    match transform {
        WarmingTransform::UniformShift { delta_c } => {
            if !delta_c.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "apply_warming_transform(delta_c)".to_string(),
                });
            }
        }
        WarmingTransform::SeasonalDiurnalShift {
            winter_c,
            spring_c,
            summer_c,
            autumn_c,
            peak_hour_amp_c,
            peak_hour,
        } => {
            if ![*winter_c, *spring_c, *summer_c, *autumn_c, *peak_hour_amp_c]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "apply_warming_transform(SeasonalDiurnalShift)".to_string(),
                });
            }
            if *peak_hour > 23 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "peak_hour".to_string(),
                    reason: format!("peak_hour must be in 0..=23, got {peak_hour}"),
                });
            }
        }
        WarmingTransform::LocationScaleExtreme {
            mean_shift_c,
            upper_tail_scale,
            hot_threshold_c,
        } => {
            if !mean_shift_c.is_finite()
                || !upper_tail_scale.is_finite()
                || !hot_threshold_c.is_finite()
            {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "apply_warming_transform(LocationScaleExtreme)".to_string(),
                });
            }
            if *upper_tail_scale < 1.0 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "upper_tail_scale".to_string(),
                    reason: format!("upper_tail_scale must be >= 1.0, got {upper_tail_scale}"),
                });
            }
        }
    }

    let mut out = Vec::with_capacity(baseline.len());
    for rec in baseline {
        if !rec.temp_c.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "apply_warming_transform(temp_c)".to_string(),
            });
        }
        let mut copy = rec.clone();
        copy.temp_c = match transform {
            WarmingTransform::UniformShift { delta_c } => rec.temp_c + *delta_c,
            WarmingTransform::SeasonalDiurnalShift {
                winter_c,
                spring_c,
                summer_c,
                autumn_c,
                peak_hour_amp_c,
                peak_hour,
            } => {
                let season_shift = match Season::from_month(rec.month)? {
                    Season::Winter => *winter_c,
                    Season::Spring => *spring_c,
                    Season::Summer => *summer_c,
                    Season::Autumn => *autumn_c,
                };
                let angle =
                    2.0 * std::f64::consts::PI * ((rec.hour as f64) - (*peak_hour as f64)) / 24.0;
                rec.temp_c + season_shift + peak_hour_amp_c * angle.cos()
            }
            WarmingTransform::LocationScaleExtreme {
                mean_shift_c,
                upper_tail_scale,
                hot_threshold_c,
            } => {
                let tail = (rec.temp_c - *hot_threshold_c).max(0.0);
                rec.temp_c + *mean_shift_c + (*upper_tail_scale - 1.0) * tail
            }
        };
        out.push(copy);
    }
    Ok(out)
}

/// Validates a [`WarmingTransform`] and evaluates transformed temperatures in a single pass
/// (zero `HourlyLoadRecord` clones and zero duplicate scan over `baseline`).
fn validate_and_apply_warming_temps(
    baseline: &[HourlyLoadRecord],
    transform: &WarmingTransform,
) -> Result<Vec<f64>> {
    validate_warming_transform_params(baseline, transform)?;
    let mut out = Vec::with_capacity(baseline.len());
    for rec in baseline {
        if !rec.temp_c.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "apply_warming_transform(temp_c)".to_string(),
            });
        }
        let t = match transform {
            WarmingTransform::UniformShift { delta_c } => rec.temp_c + *delta_c,
            WarmingTransform::SeasonalDiurnalShift {
                winter_c,
                spring_c,
                summer_c,
                autumn_c,
                peak_hour_amp_c,
                peak_hour,
            } => {
                let season_shift = match Season::from_month(rec.month)? {
                    Season::Winter => *winter_c,
                    Season::Spring => *spring_c,
                    Season::Summer => *summer_c,
                    Season::Autumn => *autumn_c,
                };
                let angle =
                    2.0 * std::f64::consts::PI * ((rec.hour as f64) - (*peak_hour as f64)) / 24.0;
                rec.temp_c + season_shift + peak_hour_amp_c * angle.cos()
            }
            WarmingTransform::LocationScaleExtreme {
                mean_shift_c,
                upper_tail_scale,
                hot_threshold_c,
            } => {
                let tail = (rec.temp_c - *hot_threshold_c).max(0.0);
                rec.temp_c + *mean_shift_c + (*upper_tail_scale - 1.0) * tail
            }
        };
        out.push(t);
    }
    Ok(out)
}

/// Validates [`WarmingTransform`] parameters without scanning all records.
fn validate_warming_transform_params(
    baseline: &[HourlyLoadRecord],
    transform: &WarmingTransform,
) -> Result<()> {
    if baseline.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    match transform {
        WarmingTransform::UniformShift { delta_c } => {
            if !delta_c.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "apply_warming_transform(delta_c)".to_string(),
                });
            }
        }
        WarmingTransform::SeasonalDiurnalShift {
            winter_c,
            spring_c,
            summer_c,
            autumn_c,
            peak_hour_amp_c,
            peak_hour,
        } => {
            if ![*winter_c, *spring_c, *summer_c, *autumn_c, *peak_hour_amp_c]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "apply_warming_transform(SeasonalDiurnalShift)".to_string(),
                });
            }
            if *peak_hour > 23 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "peak_hour".to_string(),
                    reason: format!("peak_hour must be in 0..=23, got {peak_hour}"),
                });
            }
        }
        WarmingTransform::LocationScaleExtreme {
            mean_shift_c,
            upper_tail_scale,
            hot_threshold_c,
        } => {
            if !mean_shift_c.is_finite()
                || !upper_tail_scale.is_finite()
                || !hot_threshold_c.is_finite()
            {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "apply_warming_transform(LocationScaleExtreme)".to_string(),
                });
            }
            if *upper_tail_scale < 1.0 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "upper_tail_scale".to_string(),
                    reason: format!("upper_tail_scale must be >= 1.0, got {upper_tail_scale}"),
                });
            }
        }
    }
    Ok(())
}

/// Baseline design, fitted predictions, cached baseline additive response `b_eff`, and covariance
/// shared across all CMIP6 scenarios (computed once rather than rebuilt per scenario).
struct BaselineStressContext {
    base_pred: Vec<f64>,
    b_eff: Vec<f64>,
    x_base: Matrix,
    vcov: Option<Matrix>,
}

/// Evaluates baseline design and predictions once for a response model.
fn prepare_baseline_context(
    baseline: &[HourlyLoadRecord],
    model: StressResponseModel<'_>,
) -> Result<BaselineStressContext> {
    match model {
        StressResponseModel::TaoHong(fit) => {
            let (x_base, _, _) = TaoHongModel::build_design_matrix(baseline, &fit.config)?;
            let mut base_pred = vec![0.0_f64; x_base.rows()];
            x_base.matvec_fast_into(&fit.ols.coefficients, &mut base_pred)?;
            let vcov = match &fit.hac_cov {
                Some(h) => Some(h.vcov.clone()),
                None => Some(fit.ols.xtx_inv.scale(fit.ols.sigma2)?),
            };
            Ok(BaselineStressContext {
                base_pred,
                b_eff: Vec::new(),
                x_base,
                vcov,
            })
        }
        StressResponseModel::PenalizedSpline(fit) => {
            let t_base: Vec<f64> = baseline.iter().map(|r| r.temp_c).collect();
            let x_base = eval_constrained_spline_basis(fit, &t_base)?;
            let q = fit.n_controls;
            let k = x_base.cols();
            let alpha = &fit.coefficients[q..q + k];
            let mut b_eff = vec![0.0_f64; x_base.rows()];
            x_base.matvec_fast_into(alpha, &mut b_eff)?;
            let base_pred = if baseline.len() == fit.fitted.len() {
                fit.fitted.clone()
            } else {
                let intercept = if q > 0 { fit.coefficients[0] } else { 0.0 };
                b_eff.iter().map(|&v| intercept + v).collect()
            };
            let full_vcov = fit
                .cov_hac
                .as_ref()
                .map(|c| &c.vcov)
                .unwrap_or(&fit.cov_bayesian);
            let vcov = Some(submatrix(full_vcov, q, k)?);
            Ok(BaselineStressContext {
                base_pred,
                b_eff,
                x_base,
                vcov,
            })
        }
        StressResponseModel::TemperatureBins(fit) => {
            let t_base: Vec<f64> = baseline.iter().map(|r| r.temp_c).collect();
            let x_base = build_temp_bin_matrix(&t_base, fit)?;
            let k = x_base.cols();
            let offset =
                usize::from(fit.config.fixed_effects == crate::spline::FixedEffectsSpec::None);
            let theta = &fit.ols.coefficients[offset..offset + k];
            let mut b_eff = vec![0.0_f64; x_base.rows()];
            x_base.matvec_fast_into(theta, &mut b_eff)?;
            let base_pred = if baseline.len() == fit.ols.fitted.len() && offset == 1 {
                fit.ols.fitted.clone()
            } else {
                let mean_load =
                    neumaier_sum(&baseline.iter().map(|r| r.load_mw).collect::<Vec<f64>>())
                        / (baseline.len() as f64);
                let intercept = if offset == 1 {
                    fit.ols.coefficients[0]
                } else {
                    mean_load - neumaier_sum(&b_eff) / (b_eff.len() as f64)
                };
                b_eff.iter().map(|&v| intercept + v).collect()
            };
            let full_vcov = if let Some(dk) = &fit.cov_driscoll_kraay {
                dk.vcov.clone()
            } else if let Some(hac) = &fit.cov_hac {
                hac.vcov.clone()
            } else {
                fit.ols.xtx_inv.scale(fit.ols.sigma2)?
            };
            let vcov = Some(submatrix(&full_vcov, offset, k)?);
            Ok(BaselineStressContext {
                base_pred,
                b_eff,
                x_base,
                vcov,
            })
        }
        StressResponseModel::HddCdd(fit) => {
            let t_base: Vec<f64> = baseline.iter().map(|r| r.temp_c).collect();
            let x_base = build_hdd_cdd_temp_block(&t_base, fit)?;
            let k = x_base.cols();
            let theta = &fit.ols.coefficients[1..1 + k];
            let mut b_eff = vec![0.0_f64; x_base.rows()];
            x_base.matvec_fast_into(theta, &mut b_eff)?;
            let base_pred = if baseline.len() == fit.ols.fitted.len() {
                fit.ols.fitted.clone()
            } else {
                let intercept = fit.ols.coefficients[0];
                b_eff.iter().map(|&v| intercept + v).collect()
            };
            let full_vcov = match &fit.cov_hac {
                Some(h) => h.vcov.clone(),
                None => fit.ols.xtx_inv.scale(fit.ols.sigma2)?,
            };
            let vcov = Some(submatrix(&full_vcov, 1, k)?);
            Ok(BaselineStressContext {
                base_pred,
                b_eff,
                x_base,
                vcov,
            })
        }
        StressResponseModel::MultiQuantile(fit) => {
            if fit.fits.is_empty() {
                return Err(LoadfcstError::InvalidParameter {
                    name: "MultiQuantileFit".to_string(),
                    reason: "MultiQuantileFit has no quantile fits".to_string(),
                });
            }
            let mut med_idx = 0_usize;
            let mut best_dist = f64::INFINITY;
            for (idx, qf) in fit.fits.iter().enumerate() {
                let d = (qf.quantile - 0.5).abs();
                if d < best_dist {
                    best_dist = d;
                    med_idx = idx;
                }
            }
            let p_expected = fit.fits[med_idx].coefficients.len();
            let x_base = build_quantile_design_from_records(baseline, p_expected)?;
            let mut base_pred = vec![0.0_f64; x_base.rows()];
            x_base.matvec_fast_into(&fit.fits[med_idx].coefficients, &mut base_pred)?;
            Ok(BaselineStressContext {
                base_pred,
                b_eff: Vec::new(),
                x_base,
                vcov: None,
            })
        }
    }
}

/// Evaluates only the stressed design matrix and counterfactual predictions for one scenario,
/// reusing the precomputed baseline design, predictions, and cached `b_eff`.
fn evaluate_stressed_temps(
    base_ctx: &BaselineStressContext,
    t_stress: &[f64],
    model: StressResponseModel<'_>,
) -> Result<(Matrix, Vec<f64>)> {
    match model {
        StressResponseModel::PenalizedSpline(fit) => {
            let x_stress = eval_constrained_spline_basis(fit, t_stress)?;
            let q = fit.n_controls;
            let k = x_stress.cols();
            let alpha = &fit.coefficients[q..q + k];
            let mut s_eff = vec![0.0_f64; x_stress.rows()];
            x_stress.matvec_fast_into(alpha, &mut s_eff)?;
            let stress_pred: Vec<f64> = base_ctx
                .base_pred
                .iter()
                .zip(s_eff.iter().zip(base_ctx.b_eff.iter()))
                .map(|(&bp, (&se, &be))| bp + (se - be))
                .collect();
            Ok((x_stress, stress_pred))
        }
        StressResponseModel::TemperatureBins(fit) => {
            let x_stress = build_temp_bin_matrix(t_stress, fit)?;
            let k = x_stress.cols();
            let offset =
                usize::from(fit.config.fixed_effects == crate::spline::FixedEffectsSpec::None);
            let theta = &fit.ols.coefficients[offset..offset + k];
            let mut s_eff = vec![0.0_f64; x_stress.rows()];
            x_stress.matvec_fast_into(theta, &mut s_eff)?;
            let stress_pred: Vec<f64> = base_ctx
                .base_pred
                .iter()
                .zip(s_eff.iter().zip(base_ctx.b_eff.iter()))
                .map(|(&bp, (&se, &be))| bp + (se - be))
                .collect();
            Ok((x_stress, stress_pred))
        }
        StressResponseModel::HddCdd(fit) => {
            let x_stress = build_hdd_cdd_temp_block(t_stress, fit)?;
            let k = x_stress.cols();
            let theta = &fit.ols.coefficients[1..1 + k];
            let mut s_eff = vec![0.0_f64; x_stress.rows()];
            x_stress.matvec_fast_into(theta, &mut s_eff)?;
            let stress_pred: Vec<f64> = base_ctx
                .base_pred
                .iter()
                .zip(s_eff.iter().zip(base_ctx.b_eff.iter()))
                .map(|(&bp, (&se, &be))| bp + (se - be))
                .collect();
            Ok((x_stress, stress_pred))
        }
        _ => Err(LoadfcstError::InvalidParameter {
            name: "model".to_string(),
            reason: "temperature-only evaluation requires additive temp model".to_string(),
        }),
    }
}

/// Reusable scratch workspace for [`eval_kr_peak_q95_q99`] (zero repeated heap allocations
/// across scenarios when workers run multiple CMIP6 projections).
struct KrWorkspace {
    lb_buf: Vec<f64>,
    ub_buf: Vec<f64>,
    active_indices: Vec<usize>,
    packed_x: Vec<f64>,
    packed_p: Vec<f64>,
    b0: Vec<f64>,
    b1: Vec<f64>,
    b2: Vec<f64>,
    b3: Vec<f64>,
}

impl KrWorkspace {
    fn new(max_rows: usize, k: usize) -> Self {
        Self {
            lb_buf: Vec::with_capacity(max_rows),
            ub_buf: Vec::with_capacity(max_rows),
            active_indices: Vec::with_capacity(max_rows / 4 + 16),
            packed_x: Vec::with_capacity((max_rows / 4 + 16) * k),
            packed_p: Vec::with_capacity(max_rows / 4 + 16),
            b0: Vec::with_capacity(max_rows),
            b1: Vec::with_capacity(max_rows),
            b2: Vec::with_capacity(max_rows),
            b3: Vec::with_capacity(max_rows),
        }
    }
}

/// Exact bit-identical Krinsky-Robb `(peak, q95, q99)` across all `n_draws` parameter draws:
/// computes per-column `[db_lo, db_hi]` box bounds across all draws, safely prunes rows
/// mathematically guaranteed below `q95` (with conservative floating-point guard), packs the
/// surviving top-tail candidate rows into L2-resident memory, and evaluates 4 draws per pass.
#[allow(clippy::too_many_arguments)]
fn eval_kr_peak_q95_q99(
    x_mat: &Matrix,
    pred: &[f64],
    db_flat: &[f64],
    db_lo: &[f64],
    db_hi: &[f64],
    n_draws: usize,
    k: usize,
    ws: &mut KrWorkspace,
    peak_out: &mut [f64],
    q95_out: &mut [f64],
    q99_out: &mut [f64],
) {
    let n_rows = pred.len();
    if n_rows == 0 || n_draws == 0 {
        return;
    }
    if n_rows == 1 {
        let xs = &x_mat.as_slice()[..k];
        for d in 0..n_draws {
            let v = pred[0] + fast_dot_4x(xs, &db_flat[d * k..(d + 1) * k]);
            peak_out[d] = v;
            q95_out[d] = v;
            q99_out[d] = v;
        }
        return;
    }

    let pos95 = 0.95 * ((n_rows - 1) as f64);
    let lo95 = (pos95.floor() as usize).min(n_rows - 1);
    let hi95 = (pos95.ceil() as usize).min(n_rows - 1);
    let frac95 = pos95 - (lo95 as f64);

    let pos99 = 0.99 * ((n_rows - 1) as f64);
    let lo99 = (pos99.floor() as usize).min(n_rows - 1);
    let hi99 = (pos99.ceil() as usize).min(n_rows - 1);
    let frac99 = pos99 - (lo99 as f64);

    let x_data = x_mat.as_slice();
    ws.lb_buf.clear();
    ws.ub_buf.clear();
    ws.lb_buf.resize(n_rows, 0.0);
    ws.ub_buf.resize(n_rows, 0.0);
    for r in 0..n_rows {
        let row = &x_data[r * k..(r + 1) * k];
        let mut lo_dot = 0.0_f64;
        let mut hi_dot = 0.0_f64;
        let mut mag = pred[r].abs() + 1.0;
        for j in 0..k {
            let xj = row[j];
            let a = xj * db_lo[j];
            let b = xj * db_hi[j];
            if a <= b {
                lo_dot += a;
                hi_dot += b;
            } else {
                lo_dot += b;
                hi_dot += a;
            }
            mag += a.abs() + b.abs();
        }
        let guard = 1e-11 * mag;
        ws.lb_buf[r] = pred[r] + lo_dot - guard;
        ws.ub_buf[r] = pred[r] + hi_dot + guard;
    }

    let (_, lb_cut_ref, _) = ws.lb_buf.select_nth_unstable_by(lo95, fast_finite_cmp);
    let lb_cut = *lb_cut_ref;
    ws.active_indices.clear();
    let mut n_below = 0_usize;
    for (r, &ub_r) in ws.ub_buf.iter().enumerate() {
        if ub_r >= lb_cut {
            ws.active_indices.push(r);
        } else {
            n_below += 1;
        }
    }

    let use_packed = n_below <= lo95 && ws.active_indices.len() * 4 < n_rows * 3;
    let (eff_n, off) = if use_packed {
        let m = ws.active_indices.len();
        ws.packed_x.clear();
        ws.packed_x.resize(m * k, 0.0);
        ws.packed_p.clear();
        ws.packed_p.reserve(m);
        for (dst_i, &src_i) in ws.active_indices.iter().enumerate() {
            ws.packed_x[dst_i * k..(dst_i + 1) * k]
                .copy_from_slice(&x_data[src_i * k..(src_i + 1) * k]);
            ws.packed_p.push(pred[src_i]);
        }
        (m, n_below)
    } else {
        (n_rows, 0_usize)
    };

    let xs = if use_packed {
        ws.packed_x.as_slice()
    } else {
        x_data
    };
    let ps = if use_packed {
        ws.packed_p.as_slice()
    } else {
        pred
    };
    let r_lo95 = lo95 - off;
    let r_hi95 = hi95 - off;
    let r_lo99 = lo99 - off;
    let r_hi99 = hi99 - off;

    ws.b0.resize(eff_n, 0.0);
    ws.b1.resize(eff_n, 0.0);
    ws.b2.resize(eff_n, 0.0);
    ws.b3.resize(eff_n, 0.0);
    let b0 = &mut ws.b0[..eff_n];
    let b1 = &mut ws.b1[..eff_n];
    let b2 = &mut ws.b2[..eff_n];
    let b3 = &mut ws.b3[..eff_n];

    let extract = |buf: &mut [f64]| -> (f64, f64, f64) {
        let (_, v_lo95_ref, right95) = buf.select_nth_unstable_by(r_lo95, fast_finite_cmp);
        let val_lo95 = *v_lo95_ref;
        let val_hi95 = if r_hi95 == r_lo95 {
            val_lo95
        } else {
            right95.iter().copied().fold(f64::INFINITY, f64::min)
        };
        let q95 = val_lo95 + frac95 * (val_hi95 - val_lo95);
        let (q99, peak) = if r_lo99 <= r_lo95 {
            let val_hi99 = if r_hi99 == r_lo99 {
                val_lo95
            } else {
                right95.iter().copied().fold(f64::INFINITY, f64::min)
            };
            let p = right95.iter().copied().fold(val_lo95, f64::max);
            (val_lo95 + frac99 * (val_hi99 - val_lo95), p)
        } else {
            let rel_lo99 = r_lo99 - r_lo95 - 1;
            let (_, v_lo99_ref, right99) =
                right95.select_nth_unstable_by(rel_lo99, fast_finite_cmp);
            let val_lo99 = *v_lo99_ref;
            let val_hi99 = if r_hi99 == r_lo99 {
                val_lo99
            } else {
                right99.iter().copied().fold(f64::INFINITY, f64::min)
            };
            let p = right99.iter().copied().fold(val_lo99, f64::max);
            (val_lo99 + frac99 * (val_hi99 - val_lo99), p)
        };
        (peak, q95, q99)
    };

    let mut d = 0_usize;
    while d + 4 <= n_draws {
        let d0 = &db_flat[d * k..(d + 1) * k];
        let d1 = &db_flat[(d + 1) * k..(d + 2) * k];
        let d2 = &db_flat[(d + 2) * k..(d + 3) * k];
        let d3 = &db_flat[(d + 3) * k..(d + 4) * k];
        for r in 0..eff_n {
            let row = &xs[r * k..(r + 1) * k];
            let pr = ps[r];
            let mut s0 = pr;
            let mut s1 = pr;
            let mut s2 = pr;
            let mut s3 = pr;
            for j in 0..k {
                let xj = row[j];
                s0 += xj * d0[j];
                s1 += xj * d1[j];
                s2 += xj * d2[j];
                s3 += xj * d3[j];
            }
            b0[r] = s0;
            b1[r] = s1;
            b2[r] = s2;
            b3[r] = s3;
        }
        let (p0, q950, q990) = extract(b0);
        let (p1, q951, q991) = extract(b1);
        let (p2, q952, q992) = extract(b2);
        let (p3, q953, q993) = extract(b3);
        peak_out[d] = p0;
        q95_out[d] = q950;
        q99_out[d] = q990;
        peak_out[d + 1] = p1;
        q95_out[d + 1] = q951;
        q99_out[d + 1] = q991;
        peak_out[d + 2] = p2;
        q95_out[d + 2] = q952;
        q99_out[d + 2] = q992;
        peak_out[d + 3] = p3;
        q95_out[d + 3] = q953;
        q99_out[d + 3] = q993;
        d += 4;
    }
    while d < n_draws {
        let db = &db_flat[d * k..(d + 1) * k];
        for r in 0..eff_n {
            b0[r] = ps[r] + fast_dot_4x(&xs[r * k..(r + 1) * k], db);
        }
        let (pk, q95, q99) = extract(b0);
        peak_out[d] = pk;
        q95_out[d] = q95;
        q99_out[d] = q99;
        d += 1;
    }
}

/// Evaluates only the stressed design matrix and counterfactual predictions for one scenario,
/// reusing the precomputed baseline design and predictions.
fn evaluate_stressed_only(
    base_ctx: &BaselineStressContext,
    stressed: &[HourlyLoadRecord],
    model: StressResponseModel<'_>,
) -> Result<(Matrix, Vec<f64>)> {
    match model {
        StressResponseModel::TaoHong(fit) => {
            let (x_stress, _, _) = TaoHongModel::build_design_matrix(stressed, &fit.config)?;
            let mut stress_pred = vec![0.0_f64; x_stress.rows()];
            x_stress.matvec_fast_into(&fit.ols.coefficients, &mut stress_pred)?;
            Ok((x_stress, stress_pred))
        }
        StressResponseModel::PenalizedSpline(fit) => {
            let t_stress: Vec<f64> = stressed.iter().map(|r| r.temp_c).collect();
            let x_stress = eval_constrained_spline_basis(fit, &t_stress)?;
            let q = fit.n_controls;
            let k = x_stress.cols();
            let alpha = &fit.coefficients[q..q + k];
            let mut b_eff = vec![0.0_f64; base_ctx.x_base.rows()];
            let mut s_eff = vec![0.0_f64; x_stress.rows()];
            base_ctx.x_base.matvec_fast_into(alpha, &mut b_eff)?;
            x_stress.matvec_fast_into(alpha, &mut s_eff)?;
            let stress_pred: Vec<f64> = base_ctx
                .base_pred
                .iter()
                .zip(s_eff.iter().zip(b_eff.iter()))
                .map(|(&bp, (&se, &be))| bp + (se - be))
                .collect();
            Ok((x_stress, stress_pred))
        }
        StressResponseModel::TemperatureBins(fit) => {
            let t_stress: Vec<f64> = stressed.iter().map(|r| r.temp_c).collect();
            let x_stress = build_temp_bin_matrix(&t_stress, fit)?;
            let k = x_stress.cols();
            let offset =
                usize::from(fit.config.fixed_effects == crate::spline::FixedEffectsSpec::None);
            let theta = &fit.ols.coefficients[offset..offset + k];
            let mut b_eff = vec![0.0_f64; base_ctx.x_base.rows()];
            let mut s_eff = vec![0.0_f64; x_stress.rows()];
            base_ctx.x_base.matvec_fast_into(theta, &mut b_eff)?;
            x_stress.matvec_fast_into(theta, &mut s_eff)?;
            let stress_pred: Vec<f64> = base_ctx
                .base_pred
                .iter()
                .zip(s_eff.iter().zip(b_eff.iter()))
                .map(|(&bp, (&se, &be))| bp + (se - be))
                .collect();
            Ok((x_stress, stress_pred))
        }
        StressResponseModel::HddCdd(fit) => {
            let t_stress: Vec<f64> = stressed.iter().map(|r| r.temp_c).collect();
            let x_stress = build_hdd_cdd_temp_block(&t_stress, fit)?;
            let k = x_stress.cols();
            let theta = &fit.ols.coefficients[1..1 + k];
            let mut b_eff = vec![0.0_f64; base_ctx.x_base.rows()];
            let mut s_eff = vec![0.0_f64; x_stress.rows()];
            base_ctx.x_base.matvec_fast_into(theta, &mut b_eff)?;
            x_stress.matvec_fast_into(theta, &mut s_eff)?;
            let stress_pred: Vec<f64> = base_ctx
                .base_pred
                .iter()
                .zip(s_eff.iter().zip(b_eff.iter()))
                .map(|(&bp, (&se, &be))| bp + (se - be))
                .collect();
            Ok((x_stress, stress_pred))
        }
        StressResponseModel::MultiQuantile(fit) => {
            let mut med_idx = 0_usize;
            let mut best_dist = f64::INFINITY;
            for (idx, qf) in fit.fits.iter().enumerate() {
                let d = (qf.quantile - 0.5).abs();
                if d < best_dist {
                    best_dist = d;
                    med_idx = idx;
                }
            }
            let p_expected = fit.fits[med_idx].coefficients.len();
            let x_stress = build_quantile_design_from_records(stressed, p_expected)?;
            let mut stress_pred = vec![0.0_f64; x_stress.rows()];
            x_stress.matvec_fast_into(&fit.fits[med_idx].coefficients, &mut stress_pred)?;
            Ok((x_stress, stress_pred))
        }
    }
}

#[inline]
fn fast_finite_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
    if *a < *b {
        std::cmp::Ordering::Less
    } else if *a > *b {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

/// Exact Hyndman-Fan Type 7 quantiles `(q95, q99)` and maximum in `O(n)` via `select_nth_unstable_by`
/// directly on a mutable scratch slice (zero heap allocations, bit-identical to full sort).
#[inline]
fn peak_and_q95_q99_in_place(buf: &mut [f64]) -> (f64, f64, f64) {
    let n = buf.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    if n == 1 {
        return (buf[0], buf[0], buf[0]);
    }
    let pos95 = 0.95 * ((n - 1) as f64);
    let lo95 = (pos95.floor() as usize).min(n - 1);
    let hi95 = (pos95.ceil() as usize).min(n - 1);
    let frac95 = pos95 - (lo95 as f64);

    let pos99 = 0.99 * ((n - 1) as f64);
    let lo99 = (pos99.floor() as usize).min(n - 1);
    let hi99 = (pos99.ceil() as usize).min(n - 1);
    let frac99 = pos99 - (lo99 as f64);

    // Partition at lo95 first; everything to the right is >= buf[lo95].
    let (_, val_lo95_ref, right95) = buf.select_nth_unstable_by(lo95, fast_finite_cmp);
    let val_lo95 = *val_lo95_ref;
    let val_hi95 = if hi95 == lo95 {
        val_lo95
    } else {
        right95.iter().copied().fold(f64::INFINITY, f64::min)
    };
    let q95 = val_lo95 + frac95 * (val_hi95 - val_lo95);

    // Now partition the upper 5% slice (`right95`) at lo99 - lo95 - 1!
    let (q99, peak) = if lo99 <= lo95 {
        let val_hi99 = if hi99 == lo99 {
            val_lo95
        } else {
            right95.iter().copied().fold(f64::INFINITY, f64::min)
        };
        let q99_val = val_lo95 + frac99 * (val_hi99 - val_lo95);
        let p = right95.iter().copied().fold(val_lo95, f64::max);
        (q99_val, p)
    } else {
        let rel_lo99 = lo99 - lo95 - 1;
        let (_, val_lo99_ref, right99) = right95.select_nth_unstable_by(rel_lo99, fast_finite_cmp);
        let val_lo99 = *val_lo99_ref;
        let val_hi99 = if hi99 == lo99 {
            val_lo99
        } else {
            right99.iter().copied().fold(f64::INFINITY, f64::min)
        };
        let p = right99.iter().copied().fold(val_lo99, f64::max);
        (val_lo99 + frac99 * (val_hi99 - val_lo99), p)
    };
    (peak, q95, q99)
}

fn submatrix(mat: &Matrix, start: usize, len: usize) -> Result<Matrix> {
    let mut out = Matrix::zeros(len, len)?;
    for i in 0..len {
        for j in 0..len {
            out.set(i, j, mat.get(start + i, start + j)?)?;
        }
    }
    Ok(out)
}

fn build_temp_bin_matrix(temps: &[f64], fit: &TemperatureBinFit) -> Result<Matrix> {
    let n = temps.len();
    let n_bins = fit.config.bin_edges_c.len() + 1;
    let k = n_bins - 1;
    let mut x = Matrix::zeros(n, k)?;
    let data = x.as_mut_slice();
    for (r, &t) in temps.iter().enumerate() {
        let b = assign_temp_bin(t, &fit.config.bin_edges_c);
        if b != fit.config.reference_bin {
            let col = if b < fit.config.reference_bin {
                b
            } else {
                b - 1
            };
            data[r * k + col] = 1.0;
        }
    }
    Ok(x)
}

fn build_hdd_cdd_temp_block(temps: &[f64], fit: &HddCddFit) -> Result<Matrix> {
    let n = temps.len();
    let k = if fit.config.include_quadratic_tails {
        4
    } else {
        2
    };
    let mut x = Matrix::zeros(n, k)?;
    let data = x.as_mut_slice();
    for (r, &t) in temps.iter().enumerate() {
        let h = hdd(t, fit.config.base_heat_c);
        let c = cdd(t, fit.config.base_cool_c);
        let row = &mut data[r * k..(r + 1) * k];
        if fit.config.include_quadratic_tails {
            row[0] = h;
            row[1] = h * h;
            row[2] = c;
            row[3] = c * c;
        } else {
            row[0] = h;
            row[1] = c;
        }
    }
    Ok(x)
}

fn build_quantile_design_from_records(
    records: &[HourlyLoadRecord],
    p_expected: usize,
) -> Result<Matrix> {
    let n = records.len();
    let vanilla_cfg = TaoHongConfig::default();
    if p_expected == vanilla_cfg.expected_feature_count() {
        let (x, _, _) = TaoHongModel::build_design_matrix(records, &vanilla_cfg)?;
        return Ok(x);
    }
    match p_expected {
        2 => {
            let mut x = Matrix::zeros(n, 2)?;
            for (r, rec) in records.iter().enumerate() {
                x.set(r, 0, 1.0)?;
                x.set(r, 1, rec.temp_c)?;
            }
            Ok(x)
        }
        3 => {
            let mut x = Matrix::zeros(n, 3)?;
            let base = crate::calendar::STANDARD_DEGREE_DAY_BASE_C;
            for (r, rec) in records.iter().enumerate() {
                x.set(r, 0, 1.0)?;
                x.set(r, 1, hdd(rec.temp_c, base))?;
                x.set(r, 2, cdd(rec.temp_c, base))?;
            }
            Ok(x)
        }
        4 => {
            let mut x = Matrix::zeros(n, 4)?;
            for (r, rec) in records.iter().enumerate() {
                let t = rec.temp_c;
                x.set(r, 0, 1.0)?;
                x.set(r, 1, t)?;
                x.set(r, 2, t * t)?;
                x.set(r, 3, t * t * t)?;
            }
            Ok(x)
        }
        5 => {
            let mut x = Matrix::zeros(n, 5)?;
            let base = crate::calendar::STANDARD_DEGREE_DAY_BASE_C;
            for (r, rec) in records.iter().enumerate() {
                let h = hdd(rec.temp_c, base);
                let c = cdd(rec.temp_c, base);
                x.set(r, 0, 1.0)?;
                x.set(r, 1, h)?;
                x.set(r, 2, h * h)?;
                x.set(r, 3, c)?;
                x.set(r, 4, c * c)?;
            }
            Ok(x)
        }
        _ => Err(LoadfcstError::DimensionMismatch {
            context: "climate::MultiQuantile design matching".to_string(),
            expected: "p in {2, 3, 4, 5, 285}".to_string(),
            actual: format!("p = {p_expected}"),
        }),
    }
}

fn evaluate_linear_block(
    baseline: &[HourlyLoadRecord],
    stressed: &[HourlyLoadRecord],
    model: StressResponseModel<'_>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let base_ctx = prepare_baseline_context(baseline, model)?;
    let (_, stress_pred) = evaluate_stressed_only(&base_ctx, stressed, model)?;
    Ok((base_ctx.base_pred, stress_pred))
}

struct ScalarImpactPoints {
    delta_energy: f64,
    delta_energy_pct: f64,
    delta_peak: f64,
    delta_peak_pct: f64,
    delta_q95: f64,
    delta_q99: f64,
    exceedance_hours: usize,
}

fn compute_scalar_impacts(
    base_pred: &[f64],
    stress_pred: &[f64],
    cap_threshold: f64,
) -> Result<ScalarImpactPoints> {
    let base_energy = neumaier_sum(base_pred);
    let stress_energy = neumaier_sum(stress_pred);
    let delta_energy = stress_energy - base_energy;
    let delta_energy_pct = if base_energy.abs() > F64_EPS {
        100.0 * delta_energy / base_energy
    } else {
        0.0
    };

    let mut base_buf = base_pred.to_vec();
    let mut stress_buf = stress_pred.to_vec();
    let (base_peak, base_q95, base_q99) = peak_and_q95_q99_in_place(&mut base_buf);
    let (stress_peak, stress_q95, stress_q99) = peak_and_q95_q99_in_place(&mut stress_buf);
    let delta_peak = stress_peak - base_peak;
    let delta_peak_pct = if base_peak.abs() > F64_EPS {
        100.0 * delta_peak / base_peak
    } else {
        0.0
    };
    let exceedance_hours = stress_pred.iter().filter(|&&v| v > cap_threshold).count();

    Ok(ScalarImpactPoints {
        delta_energy,
        delta_energy_pct,
        delta_peak,
        delta_peak_pct,
        delta_q95: stress_q95 - base_q95,
        delta_q99: stress_q99 - base_q99,
        exceedance_hours,
    })
}

/// Evaluates one bootstrap refit and predicts scenario deltas across all scenarios.
fn bootstrap_refit_deltas(
    resampled: &[HourlyLoadRecord],
    baseline: &[HourlyLoadRecord],
    stressed_all: &[Vec<HourlyLoadRecord>],
    model: StressResponseModel<'_>,
    cap_threshold: f64,
) -> Result<Vec<ScalarImpactPoints>> {
    match model {
        StressResponseModel::TaoHong(fit) => {
            let mut cfg = fit.config.clone();
            cfg.hac_config = None;
            let boot_fit = TaoHongModel::fit(resampled, &cfg)?;
            let mut out = Vec::with_capacity(stressed_all.len());
            for stressed in stressed_all {
                let (bp, sp) = evaluate_linear_block(
                    baseline,
                    stressed,
                    StressResponseModel::TaoHong(&boot_fit),
                )?;
                out.push(compute_scalar_impacts(&bp, &sp, cap_threshold)?);
            }
            Ok(out)
        }
        StressResponseModel::PenalizedSpline(fit) => {
            let mut cfg = fit.config.clone();
            cfg.hac_config = None;
            cfg.smoothing = SmoothingSelection::Fixed(fit.lambda);
            let y: Vec<f64> = resampled.iter().map(|r| r.load_mw).collect();
            let t: Vec<f64> = resampled.iter().map(|r| r.temp_c).collect();
            let boot_fit = fit_penalized_spline(&y, &t, None, &cfg)?;
            let mut out = Vec::with_capacity(stressed_all.len());
            for stressed in stressed_all {
                let (bp, sp) = evaluate_linear_block(
                    baseline,
                    stressed,
                    StressResponseModel::PenalizedSpline(&boot_fit),
                )?;
                out.push(compute_scalar_impacts(&bp, &sp, cap_threshold)?);
            }
            Ok(out)
        }
        StressResponseModel::TemperatureBins(fit) => {
            let mut cfg = fit.config.clone();
            cfg.hac_config = None;
            cfg.driscoll_kraay_config = None;
            cfg.fixed_effects = crate::spline::FixedEffectsSpec::None;
            let y: Vec<f64> = resampled.iter().map(|r| r.load_mw).collect();
            let t: Vec<f64> = resampled.iter().map(|r| r.temp_c).collect();
            let boot_fit = fit_temperature_bins(&y, &t, None, None, &cfg)?;
            let mut out = Vec::with_capacity(stressed_all.len());
            for stressed in stressed_all {
                let (bp, sp) = evaluate_linear_block(
                    baseline,
                    stressed,
                    StressResponseModel::TemperatureBins(&boot_fit),
                )?;
                out.push(compute_scalar_impacts(&bp, &sp, cap_threshold)?);
            }
            Ok(out)
        }
        StressResponseModel::HddCdd(fit) => {
            let mut cfg = fit.config.clone();
            cfg.hac_config = None;
            cfg.estimate_thresholds = false;
            let y: Vec<f64> = resampled.iter().map(|r| r.load_mw).collect();
            let t: Vec<f64> = resampled.iter().map(|r| r.temp_c).collect();
            let boot_fit = fit_hdd_cdd(&y, &t, None, &cfg)?;
            let mut out = Vec::with_capacity(stressed_all.len());
            for stressed in stressed_all {
                let (bp, sp) = evaluate_linear_block(
                    baseline,
                    stressed,
                    StressResponseModel::HddCdd(&boot_fit),
                )?;
                out.push(compute_scalar_impacts(&bp, &sp, cap_threshold)?);
            }
            Ok(out)
        }
        StressResponseModel::MultiQuantile(fit) => {
            let p_expected = fit.fits[0].coefficients.len();
            let x_res = build_quantile_design_from_records(resampled, p_expected)?;
            let y_res: Vec<f64> = resampled.iter().map(|r| r.load_mw).collect();
            let qcfg = QuantileConfig {
                quantiles: vec![0.5],
                solver: fit.config.solver,
                non_crossing: fit.config.non_crossing,
                penalty_lambda: fit.config.penalty_lambda,
                tol: fit.config.tol,
                max_iter: fit.config.max_iter,
                n_threads: 1,
            };
            qcfg.validate()?;
            let boot_fit = QuantileModel::fit_multi(&x_res, &y_res, None, &qcfg)?;
            let mut out = Vec::with_capacity(stressed_all.len());
            for stressed in stressed_all {
                let (bp, sp) = evaluate_linear_block(
                    baseline,
                    stressed,
                    StressResponseModel::MultiQuantile(&boot_fit),
                )?;
                out.push(compute_scalar_impacts(&bp, &sp, cap_threshold)?);
            }
            Ok(out)
        }
    }
}

/// Executes CMIP6 extreme-heat peak-demand stress projections across all configured scenarios
/// (parallelized via `std::thread::scope`).
pub fn run_climate_stress_test(
    baseline: &[HourlyLoadRecord],
    model: StressResponseModel<'_>,
    config: &StressTestConfig,
) -> Result<ClimateStressReport> {
    if baseline.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if config.scenarios.is_empty() {
        return Err(LoadfcstError::InvalidParameter {
            name: "scenarios".to_string(),
            reason: "at least one CMIP6 scenario is required".to_string(),
        });
    }
    if !(config.confidence_level > 0.0 && config.confidence_level < 1.0)
        || !config.confidence_level.is_finite()
    {
        return Err(LoadfcstError::InvalidParameter {
            name: "confidence_level".to_string(),
            reason: format!(
                "confidence_level must lie in (0, 1), got {}",
                config.confidence_level
            ),
        });
    }

    let alpha = 1.0 - config.confidence_level;
    let z_crit = normal_inv_cdf(1.0 - 0.5 * alpha)?;

    // Evaluate baseline design & metrics ONCE and reuse across every scenario.
    let base_ctx = prepare_baseline_context(baseline, model)?;
    let n_eff = base_ctx.base_pred.len();
    let baseline_energy_mwh = neumaier_sum(&base_ctx.base_pred);
    let mut base_sort_buf = base_ctx.base_pred.clone();
    let (baseline_peak_mw, baseline_q95_mw, baseline_q99_mw) =
        peak_and_q95_q99_in_place(&mut base_sort_buf);
    drop(base_sort_buf);
    let capacity_threshold_mw = match config.capacity_threshold_mw {
        Some(cap) => {
            if !cap.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "capacity_threshold_mw".to_string(),
                });
            }
            cap
        }
        None => baseline_q99_mw,
    };
    let baseline_exceedance_hours = base_ctx
        .base_pred
        .iter()
        .filter(|&&v| v > capacity_threshold_mw)
        .count();

    let is_temp_only_model = matches!(
        model,
        StressResponseModel::PenalizedSpline(_)
            | StressResponseModel::TemperatureBins(_)
            | StressResponseModel::HddCdd(_)
    );
    let need_full_records = !is_temp_only_model
        || matches!(
            config.uncertainty,
            UncertaintyMethod::CircularBlockBootstrap { .. }
        );

    let mut stressed_temps_all: Vec<Vec<f64>> = Vec::new();
    let mut stressed_all: Vec<Vec<HourlyLoadRecord>> = Vec::new();
    if need_full_records {
        stressed_all.reserve(config.scenarios.len());
        for scen in &config.scenarios {
            stressed_all.push(apply_warming_transform(baseline, &scen.transform)?);
        }
    } else {
        stressed_temps_all.reserve(config.scenarios.len());
        for scen in &config.scenarios {
            stressed_temps_all.push(validate_and_apply_warming_temps(baseline, &scen.transform)?);
        }
    }

    // Precompute bootstrap distributions if CircularBlockBootstrap is selected.
    let bootstrap_samples: Option<Vec<Vec<ScalarImpactPoints>>> = match config.uncertainty {
        UncertaintyMethod::CircularBlockBootstrap {
            n_replications,
            block_len,
        } => {
            if n_replications == 0 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "n_replications".to_string(),
                    reason: "bootstrap n_replications must be >= 1".to_string(),
                });
            }
            let base_rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);
            let workers = resolve_thread_count(config.n_threads).min(n_replications);
            let run_rep = |rep_id: usize| -> Result<Vec<ScalarImpactPoints>> {
                let mut rng = base_rng.split_stream((rep_id as u64) + 1);
                let idx = rng.circular_block_bootstrap_indices(baseline.len(), block_len)?;
                let mut resampled = Vec::with_capacity(baseline.len());
                for &old_i in &idx {
                    resampled.push(baseline[old_i].clone());
                }
                bootstrap_refit_deltas(
                    &resampled,
                    baseline,
                    &stressed_all,
                    model,
                    capacity_threshold_mw,
                )
            };

            let rep_results: Vec<Vec<ScalarImpactPoints>> = if workers <= 1 {
                let mut out = Vec::with_capacity(n_replications);
                for rep in 0..n_replications {
                    out.push(run_rep(rep)?);
                }
                out
            } else {
                let ids: Vec<usize> = (0..n_replications).collect();
                let chunk = ids.len().div_ceil(workers);
                let chunks: Vec<Result<Vec<Vec<ScalarImpactPoints>>>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(workers);
                    for slice in ids.chunks(chunk) {
                        let ref_fn = &run_rep;
                        handles.push(s.spawn(move || {
                            let mut local = Vec::with_capacity(slice.len());
                            for &rep in slice {
                                local.push(ref_fn(rep)?);
                            }
                            Ok(local)
                        }));
                    }
                    let mut collected = Vec::with_capacity(handles.len());
                    for h in handles {
                        match h.join() {
                            Ok(res) => collected.push(res),
                            Err(_) => collected.push(Err(LoadfcstError::InvalidParameter {
                                name: "n_threads".to_string(),
                                reason: "worker thread panicked in climate bootstrap".to_string(),
                            })),
                        }
                    }
                    collected
                });
                let mut flat = Vec::with_capacity(n_replications);
                for res in chunks {
                    flat.extend(res?);
                }
                flat
            };

            // Transpose [rep][scenario] -> [scenario][rep].
            let n_scen = config.scenarios.len();
            let mut by_scen: Vec<Vec<ScalarImpactPoints>> = (0..n_scen)
                .map(|_| Vec::with_capacity(n_replications))
                .collect();
            for rep_vec in rep_results {
                for (s_idx, item) in rep_vec.into_iter().enumerate() {
                    by_scen[s_idx].push(item);
                }
            }
            Some(by_scen)
        }
        _ => None,
    };

    // Precompute Common-Random-Number (CRN) Krinsky-Robb parameter perturbation draws and
    // baseline draw quantiles ONCE before evaluating all scenarios (eliminates redundant
    // per-scenario baseline O(n * n_draws) work and reduces cross-scenario Monte Carlo noise).
    struct PrecomputedKrBase {
        db_flat: Vec<f64>,
        db_lo: Vec<f64>,
        db_hi: Vec<f64>,
        k: usize,
        base_peak: Vec<f64>,
        base_q95: Vec<f64>,
        base_q99: Vec<f64>,
    }

    let kr_base: Option<PrecomputedKrBase> = match config.uncertainty {
        UncertaintyMethod::ParametricHacDraws { n_draws } if n_draws > 0 => {
            if let Some(vc) = &base_ctx.vcov {
                let (l_factor, _) = symmetric_psd_sqrt_factor(vc, 1e-12)?;
                let r_pos = l_factor.rows();
                let k = base_ctx.x_base.cols();
                let l_data = l_factor.as_slice();

                let mut rng = Xoshiro256PlusPlus::seed_from_u64(config.seed).split_stream(101);
                let mut db_flat = vec![0.0_f64; n_draws * k];
                let mut db_lo = vec![f64::INFINITY; k];
                let mut db_hi = vec![f64::NEG_INFINITY; k];
                let mut z = vec![0.0_f64; r_pos];
                for draw_i in 0..n_draws {
                    for zi in &mut z {
                        *zi = rng.standard_normal();
                    }
                    let db = &mut db_flat[draw_i * k..(draw_i + 1) * k];
                    for ri in 0..r_pos {
                        fast_axpy_4x(db, z[ri], &l_data[ri * k..(ri + 1) * k]);
                    }
                    for j in 0..k {
                        db_lo[j] = db_lo[j].min(db[j]);
                        db_hi[j] = db_hi[j].max(db[j]);
                    }
                }

                let mut base_peak = vec![0.0_f64; n_draws];
                let mut base_q95 = vec![0.0_f64; n_draws];
                let mut base_q99 = vec![0.0_f64; n_draws];
                let mut base_ws = KrWorkspace::new(base_ctx.base_pred.len(), k);
                eval_kr_peak_q95_q99(
                    &base_ctx.x_base,
                    &base_ctx.base_pred,
                    &db_flat,
                    &db_lo,
                    &db_hi,
                    n_draws,
                    k,
                    &mut base_ws,
                    &mut base_peak,
                    &mut base_q95,
                    &mut base_q99,
                );
                Some(PrecomputedKrBase {
                    db_flat,
                    db_lo,
                    db_hi,
                    k,
                    base_peak,
                    base_q95,
                    base_q99,
                })
            } else {
                None
            }
        }
        _ => None,
    };

    let eval_scenario = |s_idx: usize, kr_ws: &mut Option<KrWorkspace>| -> Result<ScenarioImpact> {
        let scen = &config.scenarios[s_idx];
        let (realized_mean_delta_c, realized_max_delta_c, x_stress, stress_pred) =
            if need_full_records {
                let stressed = &stressed_all[s_idx];
                let mut sum_dt = 0.0_f64;
                let mut comp_dt = 0.0_f64;
                let mut max_dt = f64::NEG_INFINITY;
                for (st, ba) in stressed.iter().zip(baseline.iter()) {
                    let dt = st.temp_c - ba.temp_c;
                    crate::linalg::neumaier_add_step(&mut sum_dt, &mut comp_dt, dt);
                    max_dt = max_dt.max(dt);
                }
                let (xs, sp) = evaluate_stressed_only(&base_ctx, stressed, model)?;
                ((sum_dt + comp_dt) / (stressed.len() as f64), max_dt, xs, sp)
            } else {
                let t_stress = &stressed_temps_all[s_idx];
                let mut sum_dt = 0.0_f64;
                let mut comp_dt = 0.0_f64;
                let mut max_dt = f64::NEG_INFINITY;
                for (&st, ba) in t_stress.iter().zip(baseline.iter()) {
                    let dt = st - ba.temp_c;
                    crate::linalg::neumaier_add_step(&mut sum_dt, &mut comp_dt, dt);
                    max_dt = max_dt.max(dt);
                }
                let (xs, sp) = evaluate_stressed_temps(&base_ctx, t_stress, model)?;
                ((sum_dt + comp_dt) / (t_stress.len() as f64), max_dt, xs, sp)
            };

        let stress_energy = neumaier_sum(&stress_pred);
        let delta_energy = stress_energy - baseline_energy_mwh;
        let delta_energy_pct = if baseline_energy_mwh.abs() > F64_EPS {
            100.0 * delta_energy / baseline_energy_mwh
        } else {
            0.0
        };
        let mut stress_buf = stress_pred.clone();
        let (stress_peak, stress_q95, stress_q99) = peak_and_q95_q99_in_place(&mut stress_buf);
        let delta_peak = stress_peak - baseline_peak_mw;
        let delta_peak_pct = if baseline_peak_mw.abs() > F64_EPS {
            100.0 * delta_peak / baseline_peak_mw
        } else {
            0.0
        };
        let exceedance_hours = stress_pred
            .iter()
            .filter(|&&v| v > capacity_threshold_mw)
            .count();
        let pt = ScalarImpactPoints {
            delta_energy,
            delta_energy_pct,
            delta_peak,
            delta_peak_pct,
            delta_q95: stress_q95 - baseline_q95_mw,
            delta_q99: stress_q99 - baseline_q99_mw,
            exceedance_hours,
        };

        let (
            delta_energy_mwh,
            delta_energy_pct,
            delta_peak_mw,
            delta_peak_pct,
            delta_q95_mw,
            delta_q99_mw,
        ) = match config.uncertainty {
            UncertaintyMethod::PointOnly => (
                MetricWithCi::point_only(pt.delta_energy),
                MetricWithCi::point_only(pt.delta_energy_pct),
                MetricWithCi::point_only(pt.delta_peak),
                MetricWithCi::point_only(pt.delta_peak_pct),
                MetricWithCi::point_only(pt.delta_q95),
                MetricWithCi::point_only(pt.delta_q99),
            ),
            UncertaintyMethod::ParametricHacDraws { n_draws } => {
                if let (Some(vcov), Some(kr)) = (&base_ctx.vcov, &kr_base) {
                    // Exact analytical HAC delta method for aggregate energy change.
                    let k = kr.k;
                    let n_rows = base_ctx.x_base.rows();
                    let xb_data = base_ctx.x_base.as_slice();
                    let xs_data = x_stress.as_slice();
                    let mut sum_d = vec![0.0_f64; k];
                    for r in 0..n_rows {
                        let rb = &xb_data[r * k..(r + 1) * k];
                        let rs = &xs_data[r * k..(r + 1) * k];
                        for j in 0..k {
                            sum_d[j] += rs[j] - rb[j];
                        }
                    }
                    let v_sum_d = vcov.matvec(&sum_d)?;
                    let var_e = fast_dot_4x(&sum_d, &v_sum_d);
                    let se_e = if var_e > 0.0 { var_e.sqrt() } else { 0.0 };
                    let se_e_pct = if baseline_energy_mwh.abs() > F64_EPS {
                        100.0 * se_e / baseline_energy_mwh.abs()
                    } else {
                        0.0
                    };

                    // Exact active-row-pruned 4-draw-tiled Krinsky-Robb simulation.
                    let mut s_peak_all = vec![0.0_f64; n_draws];
                    let mut s_q95_all = vec![0.0_f64; n_draws];
                    let mut s_q99_all = vec![0.0_f64; n_draws];
                    let ws_ref = kr_ws.get_or_insert_with(|| KrWorkspace::new(n_eff, k));
                    eval_kr_peak_q95_q99(
                        &x_stress,
                        &stress_pred,
                        &kr.db_flat,
                        &kr.db_lo,
                        &kr.db_hi,
                        n_draws,
                        k,
                        ws_ref,
                        &mut s_peak_all,
                        &mut s_q95_all,
                        &mut s_q99_all,
                    );
                    let mut peak_draws = Vec::with_capacity(n_draws);
                    let mut peak_pct_draws = Vec::with_capacity(n_draws);
                    let mut q95_draws = Vec::with_capacity(n_draws);
                    let mut q99_draws = Vec::with_capacity(n_draws);
                    for draw_i in 0..n_draws {
                        let b_peak = kr.base_peak[draw_i];
                        let dp = s_peak_all[draw_i] - b_peak;
                        let dp_pct = if b_peak.abs() > F64_EPS {
                            100.0 * dp / b_peak
                        } else {
                            0.0
                        };
                        peak_draws.push(dp);
                        peak_pct_draws.push(dp_pct);
                        q95_draws.push(s_q95_all[draw_i] - kr.base_q95[draw_i]);
                        q99_draws.push(s_q99_all[draw_i] - kr.base_q99[draw_i]);
                    }

                    (
                        MetricWithCi::from_normal_se(pt.delta_energy, se_e, z_crit),
                        MetricWithCi::from_normal_se(pt.delta_energy_pct, se_e_pct, z_crit),
                        MetricWithCi::from_draws(pt.delta_peak, &peak_draws, alpha)?,
                        MetricWithCi::from_draws(pt.delta_peak_pct, &peak_pct_draws, alpha)?,
                        MetricWithCi::from_draws(pt.delta_q95, &q95_draws, alpha)?,
                        MetricWithCi::from_draws(pt.delta_q99, &q99_draws, alpha)?,
                    )
                } else {
                    (
                        MetricWithCi::point_only(pt.delta_energy),
                        MetricWithCi::point_only(pt.delta_energy_pct),
                        MetricWithCi::point_only(pt.delta_peak),
                        MetricWithCi::point_only(pt.delta_peak_pct),
                        MetricWithCi::point_only(pt.delta_q95),
                        MetricWithCi::point_only(pt.delta_q99),
                    )
                }
            }
            UncertaintyMethod::CircularBlockBootstrap { .. } => {
                if let Some(all_boot) = &bootstrap_samples {
                    let s_boot = &all_boot[s_idx];
                    let e_d: Vec<f64> = s_boot.iter().map(|x| x.delta_energy).collect();
                    let ep_d: Vec<f64> = s_boot.iter().map(|x| x.delta_energy_pct).collect();
                    let p_d: Vec<f64> = s_boot.iter().map(|x| x.delta_peak).collect();
                    let pp_d: Vec<f64> = s_boot.iter().map(|x| x.delta_peak_pct).collect();
                    let q95_d: Vec<f64> = s_boot.iter().map(|x| x.delta_q95).collect();
                    let q99_d: Vec<f64> = s_boot.iter().map(|x| x.delta_q99).collect();
                    (
                        MetricWithCi::from_draws(pt.delta_energy, &e_d, alpha)?,
                        MetricWithCi::from_draws(pt.delta_energy_pct, &ep_d, alpha)?,
                        MetricWithCi::from_draws(pt.delta_peak, &p_d, alpha)?,
                        MetricWithCi::from_draws(pt.delta_peak_pct, &pp_d, alpha)?,
                        MetricWithCi::from_draws(pt.delta_q95, &q95_d, alpha)?,
                        MetricWithCi::from_draws(pt.delta_q99, &q99_d, alpha)?,
                    )
                } else {
                    (
                        MetricWithCi::point_only(pt.delta_energy),
                        MetricWithCi::point_only(pt.delta_energy_pct),
                        MetricWithCi::point_only(pt.delta_peak),
                        MetricWithCi::point_only(pt.delta_peak_pct),
                        MetricWithCi::point_only(pt.delta_q95),
                        MetricWithCi::point_only(pt.delta_q99),
                    )
                }
            }
        };

        Ok(ScenarioImpact {
            scenario_name: scen.name.clone(),
            ssp_code: scen.ssp_code.clone(),
            realized_mean_delta_c,
            realized_max_delta_c,
            delta_energy_mwh,
            delta_energy_pct,
            delta_peak_mw,
            delta_peak_pct,
            delta_q95_mw,
            delta_q99_mw,
            exceedance_hours: pt.exceedance_hours,
            delta_exceedance_hours: (pt.exceedance_hours as i64)
                - (baseline_exceedance_hours as i64),
        })
    };

    let n_scen = config.scenarios.len();
    let workers = resolve_thread_count(config.n_threads).min(n_scen);
    let impacts: Vec<ScenarioImpact> = if workers <= 1 {
        let mut out = Vec::with_capacity(n_scen);
        let mut local_ws: Option<KrWorkspace> = None;
        for s_idx in 0..n_scen {
            out.push(eval_scenario(s_idx, &mut local_ws)?);
        }
        out
    } else {
        // Dynamic AtomicUsize scheduling keeps all workers busy (static chunks(2) left 6 idle on 16t).
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let mut slots: Vec<std::sync::Mutex<Option<Result<ScenarioImpact>>>> =
            (0..n_scen).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let eval_ref = &eval_scenario;
                let next_ref = &next_idx;
                let slots_ref = &slots;
                handles.push(s.spawn(move || {
                    let mut local_ws: Option<KrWorkspace> = None;
                    loop {
                        let s_idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if s_idx >= n_scen {
                            break;
                        }
                        let res = eval_ref(s_idx, &mut local_ws);
                        if let Ok(mut guard) = slots_ref[s_idx].lock() {
                            *guard = Some(res);
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        let mut out = Vec::with_capacity(n_scen);
        for (idx, slot) in slots.iter_mut().enumerate() {
            let maybe = slot.get_mut().map(Option::take).unwrap_or(None);
            match maybe {
                Some(res) => out.push(res?),
                None => {
                    return Err(LoadfcstError::InvalidParameter {
                        name: "n_threads".to_string(),
                        reason: format!(
                            "worker thread panicked in run_climate_stress_test at scenario {idx}"
                        ),
                    });
                }
            }
        }
        out
    };

    Ok(ClimateStressReport {
        n_obs: n_eff,
        baseline_energy_mwh,
        baseline_peak_mw,
        capacity_threshold_mw,
        baseline_exceedance_hours,
        impacts,
    })
}

/// Probabilistic multi-quantile peak-demand shift for one CMIP6 scenario (`MATH_SPEC.md` §7.2).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantilePeakStressImpact {
    /// Scenario identifier.
    pub scenario_name: String,
    /// SSP pathway label.
    pub ssp_code: String,
    /// Shift in maximum predicted median (`q = 0.50`) demand in MW.
    pub delta_median_peak_mw: f64,
    /// Shift in maximum predicted upper-tail (`q = 0.95`) demand `Delta q_hat_{0.95, max}` in MW.
    pub delta_q95_peak_mw: f64,
    /// Percentage shift in maximum predicted upper-tail (`q = 0.95`) demand.
    pub delta_q95_peak_pct: f64,
    /// Hours where stressed `q = 0.95` demand exceeds baseline maximum `q = 0.95` demand.
    pub q95_exceedance_hours: usize,
}

/// Evaluates probabilistic median (`q = 0.50`) and extreme upper-tail (`q = 0.95`) peak-demand
/// shifts across CMIP6 scenarios for any Tao Hong (vanilla or recency) multi-quantile fit.
pub fn run_quantile_peak_stress_test(
    baseline: &[HourlyLoadRecord],
    th_config: &TaoHongConfig,
    q_fit: &MultiQuantileFit,
    scenarios: &[Cmip6Scenario],
) -> Result<Vec<QuantilePeakStressImpact>> {
    if baseline.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if q_fit.fits.is_empty() || scenarios.is_empty() {
        return Err(LoadfcstError::InvalidParameter {
            name: "quantile_stress".to_string(),
            reason: "MultiQuantileFit and scenarios must both be non-empty".to_string(),
        });
    }

    let find_closest_q = |target: f64| -> usize {
        let mut best_i = 0_usize;
        let mut best_d = f64::INFINITY;
        for (i, f) in q_fit.fits.iter().enumerate() {
            let d = (f.quantile - target).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i
    };
    let idx_50 = find_closest_q(0.50);
    let idx_95 = find_closest_q(0.95);

    let (x_base, _, _) = TaoHongModel::build_design_matrix(baseline, th_config)?;
    let fc_base = QuantileModel::predict(q_fit, &x_base)?;
    let base_med_max = fc_base
        .predictions
        .iter()
        .map(|row| row[idx_50])
        .fold(f64::NEG_INFINITY, f64::max);
    let base_q95_max = fc_base
        .predictions
        .iter()
        .map(|row| row[idx_95])
        .fold(f64::NEG_INFINITY, f64::max);

    let mut results = Vec::with_capacity(scenarios.len());
    for scen in scenarios {
        let stressed = apply_warming_transform(baseline, &scen.transform)?;
        let (x_st, _, _) = TaoHongModel::build_design_matrix(&stressed, th_config)?;
        let fc_st = QuantileModel::predict(q_fit, &x_st)?;
        let st_med_max = fc_st
            .predictions
            .iter()
            .map(|row| row[idx_50])
            .fold(f64::NEG_INFINITY, f64::max);
        let st_q95_max = fc_st
            .predictions
            .iter()
            .map(|row| row[idx_95])
            .fold(f64::NEG_INFINITY, f64::max);
        let delta_q95 = st_q95_max - base_q95_max;
        let delta_q95_pct = if base_q95_max.abs() > F64_EPS {
            100.0 * delta_q95 / base_q95_max
        } else {
            0.0
        };
        let exc = fc_st
            .predictions
            .iter()
            .filter(|row| row[idx_95] > base_q95_max)
            .count();

        results.push(QuantilePeakStressImpact {
            scenario_name: scen.name.clone(),
            ssp_code: scen.ssp_code.clone(),
            delta_median_peak_mw: st_med_max - base_med_max,
            delta_q95_peak_mw: delta_q95,
            delta_q95_peak_pct: delta_q95_pct,
            q95_exceedance_hours: exc,
        });
    }
    Ok(results)
}
