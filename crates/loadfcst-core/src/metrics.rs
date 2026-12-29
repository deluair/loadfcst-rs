//! Point and probabilistic electricity load forecast evaluation metrics and Diebold-Mariano tests.

use crate::cov::{rule_of_thumb_bandwidth, student_t_two_sided_p_value};
use crate::error::{LoadfcstError, Result};
use crate::linalg::{dot_product, neumaier_add_step, neumaier_sum, F64_EPS};

/// Point-forecast accuracy summary.
#[derive(Debug, Clone, PartialEq)]
pub struct ForecastMetrics {
    /// Number of evaluated observations.
    pub n_obs: usize,
    /// Root Mean Squared Error (`sqrt(mean((y - y_hat)^2))`).
    pub rmse: f64,
    /// Mean Absolute Error (`mean(|y - y_hat|)`).
    pub mae: f64,
    /// Mean Absolute Percentage Error in percent (`100 * mean(|(y - y_hat) / y|)`).
    pub mape_pct: f64,
    /// Symmetric Mean Absolute Percentage Error in percent.
    pub smape_pct: f64,
    /// Mean Bias Error (`mean(y_hat - y)`).
    pub mbe: f64,
    /// Out-of-sample coefficient of determination `1 - SSE / SST`.
    pub r_squared: f64,
    /// Maximum absolute error across the sample.
    pub max_abs_error: f64,
    /// Signed error on system peak load (`max(y_hat) - max(y)`).
    pub peak_load_error: f64,
}

/// Multi-quantile probabilistic pinball-loss evaluation summary.
#[derive(Debug, Clone, PartialEq)]
pub struct PinballSummary {
    /// Evaluated quantile levels `q_1 < ... < q_M`.
    pub quantiles: Vec<f64>,
    /// Per-quantile average pinball loss `PL(q_m)`.
    pub per_quantile_loss: Vec<f64>,
    /// Mean pinball loss averaged across all quantiles `mean_m PL(q_m)`.
    pub mean_pinball_loss: f64,
    /// Discrete CRPS approximation (`2 * mean_pinball_loss` on uniform grids).
    pub crps_approx: f64,
    /// Empirical marginal coverage `mean(y <= q_hat_m)` for each quantile `q_m`.
    pub empirical_cdf: Vec<f64>,
}

/// Central prediction interval evaluation via Winkler score, coverage, and sharpness.
#[derive(Debug, Clone, PartialEq)]
pub struct WinklerSummary {
    /// Significance level `alpha` (nominal coverage `1 - alpha`).
    pub alpha: f64,
    /// Nominal coverage `1 - alpha`.
    pub nominal_coverage: f64,
    /// Observed empirical coverage fraction in `[0, 1]`.
    pub empirical_coverage: f64,
    /// Average interval width (sharpness) `mean(upper - lower)`.
    pub mean_width: f64,
    /// Mean Winkler interval score (lower is better).
    pub winkler_score: f64,
}

/// Loss function for the Diebold-Mariano (1995) equal predictive accuracy test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DieboldMarianoLoss {
    /// Squared forecast error `e^2`.
    SquaredError,
    /// Absolute forecast error `|e|`.
    AbsoluteError,
    /// Asymmetric pinball check loss `rho_q(e)` at quantile `q`.
    Pinball(f64),
}

/// Result of a Diebold-Mariano (1995) / Harvey-Leybourne-Newbold (1997) test.
#[derive(Debug, Clone, PartialEq)]
pub struct DieboldMarianoResult {
    /// Number of evaluated forecast pairs.
    pub n_obs: usize,
    /// Forecast horizon `h >= 1`.
    pub horizon: usize,
    /// Bartlett HAC bandwidth `L` used for long-run variance of loss differentials.
    pub bandwidth: usize,
    /// Mean loss differential `mean(g(e_1) - g(e_2))` (negative favors Model 1).
    pub mean_diff: f64,
    /// Long-run standard error of `mean_diff`.
    pub hac_se: f64,
    /// Unadjusted Diebold-Mariano statistic.
    pub dm_stat: f64,
    /// Harvey-Leybourne-Newbold (1997) finite-sample adjusted statistic (`t_{n-1}`).
    pub hln_stat: f64,
    /// Two-sided `p`-value from Student-`t` with `n - 1` degrees of freedom.
    pub p_value: f64,
}

/// Evaluates point-wise pinball (check) loss `rho_q(u) = u * (q - I(u < 0))`.
#[inline]
pub fn pinball_loss_scalar(residual: f64, quantile: f64) -> f64 {
    if residual >= 0.0 {
        quantile * residual
    } else {
        (quantile - 1.0) * residual
    }
}

/// Computes exact point-forecast accuracy metrics using Neumaier compensated sums.
pub fn compute_forecast_metrics(actual: &[f64], predicted: &[f64]) -> Result<ForecastMetrics> {
    if actual.len() != predicted.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "compute_forecast_metrics".to_string(),
            expected: format!("predicted length {}", actual.len()),
            actual: format!("predicted length {}", predicted.len()),
        });
    }
    if actual.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    let n = actual.len();
    let mut sq_s = 0.0_f64;
    let mut sq_c = 0.0_f64;
    let mut abs_s = 0.0_f64;
    let mut abs_c = 0.0_f64;
    let mut ape_s = 0.0_f64;
    let mut ape_c = 0.0_f64;
    let mut smape_s = 0.0_f64;
    let mut smape_c = 0.0_f64;
    let mut bias_s = 0.0_f64;
    let mut bias_c = 0.0_f64;

    let mut max_abs = 0.0_f64;
    let mut max_act = f64::NEG_INFINITY;
    let mut max_pred = f64::NEG_INFINITY;

    for (&y, &yh) in actual.iter().zip(predicted.iter()) {
        if !y.is_finite() || !yh.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "compute_forecast_metrics".to_string(),
            });
        }
        if y.abs() <= F64_EPS {
            return Err(LoadfcstError::DivisionByZero {
                context: "compute_forecast_metrics(MAPE actual == 0)".to_string(),
            });
        }
        let err = y - yh;
        let abs_err = err.abs();
        neumaier_add_step(&mut sq_s, &mut sq_c, err * err);
        neumaier_add_step(&mut abs_s, &mut abs_c, abs_err);
        neumaier_add_step(&mut ape_s, &mut ape_c, abs_err / y.abs());
        let denom = y.abs() + yh.abs();
        if denom > 0.0 {
            neumaier_add_step(&mut smape_s, &mut smape_c, 2.0 * abs_err / denom);
        }
        neumaier_add_step(&mut bias_s, &mut bias_c, yh - y);
        if abs_err > max_abs {
            max_abs = abs_err;
        }
        if y > max_act {
            max_act = y;
        }
        if yh > max_pred {
            max_pred = yh;
        }
    }

    let nf = n as f64;
    let sse = sq_s + sq_c;
    let y_mean = neumaier_sum(actual) / nf;
    let mut sst_s = 0.0_f64;
    let mut sst_c = 0.0_f64;
    for &y in actual {
        let d = y - y_mean;
        neumaier_add_step(&mut sst_s, &mut sst_c, d * d);
    }
    let sst = sst_s + sst_c;
    let r_squared = if sst > F64_EPS {
        1.0 - sse / sst
    } else {
        f64::NAN
    };

    Ok(ForecastMetrics {
        n_obs: n,
        rmse: (sse / nf).sqrt(),
        mae: (abs_s + abs_c) / nf,
        mape_pct: 100.0 * (ape_s + ape_c) / nf,
        smape_pct: 100.0 * (smape_s + smape_c) / nf,
        mbe: (bias_s + bias_c) / nf,
        r_squared,
        max_abs_error: max_abs,
        peak_load_error: max_pred - max_act,
    })
}

/// Flat row-major (`n x M`) variant of [`compute_pinball_summary`] avoiding nested `Vec` allocs.
pub(crate) fn compute_pinball_summary_flat(
    actual: &[f64],
    quantiles: &[f64],
    flat_preds: &[f64],
) -> Result<PinballSummary> {
    let n = actual.len();
    let m_q = quantiles.len();
    if n == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if m_q == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "quantiles".to_string(),
            reason: "quantile grid cannot be empty".to_string(),
        });
    }
    if flat_preds.len() != n * m_q {
        return Err(LoadfcstError::DimensionMismatch {
            context: "compute_pinball_summary_flat".to_string(),
            expected: format!("{} elements", n * m_q),
            actual: format!("{} elements", flat_preds.len()),
        });
    }
    let mut per_quantile_loss = Vec::with_capacity(m_q);
    let mut empirical_cdf = Vec::with_capacity(m_q);
    for (m, &q) in quantiles.iter().enumerate() {
        let mut loss_s = 0.0_f64;
        let mut loss_c = 0.0_f64;
        let mut covered = 0_usize;
        for (t, &y) in actual.iter().enumerate() {
            let qhat = flat_preds[t * m_q + m];
            if !y.is_finite() || !qhat.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "compute_pinball_summary".to_string(),
                });
            }
            neumaier_add_step(&mut loss_s, &mut loss_c, pinball_loss_scalar(y - qhat, q));
            if y <= qhat {
                covered += 1;
            }
        }
        per_quantile_loss.push((loss_s + loss_c) / (n as f64));
        empirical_cdf.push((covered as f64) / (n as f64));
    }
    let mean_pinball_loss = neumaier_sum(&per_quantile_loss) / (m_q as f64);
    Ok(PinballSummary {
        quantiles: quantiles.to_vec(),
        per_quantile_loss,
        mean_pinball_loss,
        crps_approx: 2.0 * mean_pinball_loss,
        empirical_cdf,
    })
}

/// Evaluates multi-quantile pinball loss across `quantiles` (`predictions[t][m]` = quantile `m` at `t`).
pub fn compute_pinball_summary(
    actual: &[f64],
    quantiles: &[f64],
    predictions: &[Vec<f64>],
) -> Result<PinballSummary> {
    if actual.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if quantiles.is_empty() {
        return Err(LoadfcstError::InvalidParameter {
            name: "quantiles".to_string(),
            reason: "quantile grid cannot be empty".to_string(),
        });
    }
    for &q in quantiles {
        if !(q > 0.0 && q < 1.0) || !q.is_finite() {
            return Err(LoadfcstError::InvalidQuantile { value: q });
        }
    }
    if predictions.len() != actual.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "compute_pinball_summary".to_string(),
            expected: format!("{} forecast rows", actual.len()),
            actual: format!("{} forecast rows", predictions.len()),
        });
    }
    let m_q = quantiles.len();
    let n = actual.len();
    let mut per_quantile_loss = Vec::with_capacity(m_q);
    let mut empirical_cdf = Vec::with_capacity(m_q);
    for (m, &q) in quantiles.iter().enumerate() {
        let mut loss_s = 0.0_f64;
        let mut loss_c = 0.0_f64;
        let mut covered = 0_usize;
        for (t, &y) in actual.iter().enumerate() {
            let row = &predictions[t];
            if row.len() != m_q {
                return Err(LoadfcstError::DimensionMismatch {
                    context: format!("compute_pinball_summary(row {t})"),
                    expected: format!("{m_q} quantiles"),
                    actual: format!("{} quantiles", row.len()),
                });
            }
            let qhat = row[m];
            if !y.is_finite() || !qhat.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "compute_pinball_summary".to_string(),
                });
            }
            neumaier_add_step(&mut loss_s, &mut loss_c, pinball_loss_scalar(y - qhat, q));
            if y <= qhat {
                covered += 1;
            }
        }
        per_quantile_loss.push((loss_s + loss_c) / (n as f64));
        empirical_cdf.push((covered as f64) / (n as f64));
    }
    let mean_pinball_loss = neumaier_sum(&per_quantile_loss) / (m_q as f64);
    Ok(PinballSummary {
        quantiles: quantiles.to_vec(),
        per_quantile_loss,
        mean_pinball_loss,
        crps_approx: 2.0 * mean_pinball_loss,
        empirical_cdf,
    })
}

/// Computes the Winkler interval score, empirical coverage, and sharpness for `[lower, upper]`.
pub fn compute_winkler_summary(
    actual: &[f64],
    lower: &[f64],
    upper: &[f64],
    alpha: f64,
) -> Result<WinklerSummary> {
    if !(alpha > 0.0 && alpha < 1.0) || !alpha.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "alpha".to_string(),
            reason: format!("alpha must lie in (0, 1), got {alpha}"),
        });
    }
    if actual.len() != lower.len() || actual.len() != upper.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "compute_winkler_summary".to_string(),
            expected: format!("lower/upper length {}", actual.len()),
            actual: format!("lower {}, upper {}", lower.len(), upper.len()),
        });
    }
    if actual.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    let n = actual.len();
    let penalty_factor = 2.0 / alpha;
    let mut width_s = 0.0_f64;
    let mut width_c = 0.0_f64;
    let mut score_s = 0.0_f64;
    let mut score_c = 0.0_f64;
    let mut covered = 0_usize;
    for i in 0..n {
        let (y, l, u) = (actual[i], lower[i], upper[i]);
        if !y.is_finite() || !l.is_finite() || !u.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "compute_winkler_summary".to_string(),
            });
        }
        if l > u {
            return Err(LoadfcstError::InvalidParameter {
                name: "interval".to_string(),
                reason: format!("crossed interval at index {i}: lower {l} > upper {u}"),
            });
        }
        let width = u - l;
        neumaier_add_step(&mut width_s, &mut width_c, width);
        let score = if y < l {
            width + penalty_factor * (l - y)
        } else if y > u {
            width + penalty_factor * (y - u)
        } else {
            covered += 1;
            width
        };
        neumaier_add_step(&mut score_s, &mut score_c, score);
    }
    let nf = n as f64;
    Ok(WinklerSummary {
        alpha,
        nominal_coverage: 1.0 - alpha,
        empirical_coverage: (covered as f64) / nf,
        mean_width: (width_s + width_c) / nf,
        winkler_score: (score_s + score_c) / nf,
    })
}

/// Runs the Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997) adjustment.
pub fn diebold_mariano_test(
    errors_model1: &[f64],
    errors_model2: &[f64],
    loss: DieboldMarianoLoss,
    horizon: usize,
    bandwidth: Option<usize>,
) -> Result<DieboldMarianoResult> {
    let m = errors_model1.len();
    if m != errors_model2.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "diebold_mariano_test".to_string(),
            expected: format!("length {m}"),
            actual: format!("length {}", errors_model2.len()),
        });
    }
    if m < 3 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 3,
            actual: m,
        });
    }
    if horizon == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "horizon".to_string(),
            reason: "horizon must be >= 1".to_string(),
        });
    }
    if let DieboldMarianoLoss::Pinball(q) = loss {
        if !(q > 0.0 && q < 1.0) || !q.is_finite() {
            return Err(LoadfcstError::InvalidQuantile { value: q });
        }
    }

    let mut d = Vec::with_capacity(m);
    for (&e1, &e2) in errors_model1.iter().zip(errors_model2.iter()) {
        if !e1.is_finite() || !e2.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "diebold_mariano_test".to_string(),
            });
        }
        let g1 = match loss {
            DieboldMarianoLoss::SquaredError => e1 * e1,
            DieboldMarianoLoss::AbsoluteError => e1.abs(),
            DieboldMarianoLoss::Pinball(q) => pinball_loss_scalar(e1, q),
        };
        let g2 = match loss {
            DieboldMarianoLoss::SquaredError => e2 * e2,
            DieboldMarianoLoss::AbsoluteError => e2.abs(),
            DieboldMarianoLoss::Pinball(q) => pinball_loss_scalar(e2, q),
        };
        d.push(g1 - g2);
    }

    let mf = m as f64;
    let mean_diff = neumaier_sum(&d) / mf;
    let centered: Vec<f64> = d.iter().map(|&v| v - mean_diff).collect();

    let bw = bandwidth
        .unwrap_or_else(|| (horizon - 1).max(rule_of_thumb_bandwidth(m)))
        .min(m - 1);

    let gamma0 = dot_product(&centered, &centered)? / mf;
    let mut omega_sq = gamma0;
    for lag in 1..=bw {
        let w = 1.0 - (lag as f64) / ((bw + 1) as f64);
        let gamma_l = dot_product(&centered[lag..m], &centered[..m - lag])? / mf;
        omega_sq += 2.0 * w * gamma_l;
    }

    if gamma0 <= 0.0 || !gamma0.is_finite() {
        return Ok(DieboldMarianoResult {
            n_obs: m,
            horizon,
            bandwidth: bw,
            mean_diff,
            hac_se: 0.0,
            dm_stat: 0.0,
            hln_stat: 0.0,
            p_value: 1.0,
        });
    }
    if omega_sq <= 1e-12 * gamma0 {
        // Fallback to sample variance if Bartlett HAC variance is numerically tiny relative to gamma0.
        omega_sq = gamma0;
    }

    let hac_se = (omega_sq / mf).sqrt();
    let dm_stat = mean_diff / hac_se;
    let hf = horizon as f64;
    let hln_num = mf + 1.0 - 2.0 * hf + hf * (hf - 1.0) / mf;
    let hln_factor = if hln_num > 0.0 {
        (hln_num / mf).sqrt()
    } else {
        1.0
    };
    let hln_stat = dm_stat * hln_factor;
    let p_value = student_t_two_sided_p_value(hln_stat, (m - 1) as f64)?;

    Ok(DieboldMarianoResult {
        n_obs: m,
        horizon,
        bandwidth: bw,
        mean_diff,
        hac_se,
        dm_stat,
        hln_stat,
        p_value,
    })
}
