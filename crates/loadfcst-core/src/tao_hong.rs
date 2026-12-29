//! Tao Hong (2014, GEFCom) vanilla multiple linear regression benchmark and Wang, Liu & Hong
//! (2016) recency-effect hourly electricity load forecasting models.

use crate::calendar::compute_recency_features;
use crate::cov::{
    analytic_ols_cov, compute_regression_diagnostics, newey_west_hac, newey_west_hac_sparse,
    CovarianceEstimate, NeweyWestConfig, RegressionDiagnostics,
};
use crate::error::{LoadfcstError, Result};
use crate::io::HourlyLoadRecord;
use crate::linalg::{
    resolve_thread_count, solve_ols_qr_with_threads, solve_ols_sparse_cholesky, solve_penalized_ls,
    Matrix, OlsSolution, SparseCsrRows,
};
use crate::metrics::{compute_forecast_metrics, ForecastMetrics};

/// Interaction structure applied to each lagged/moving-average recency temperature term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecencyInteractionScope {
    /// Full cubic + Month + Hour interactions (`105` columns per lag, Wang et al. 2016).
    FullHourMonth,
    /// Cubic + Hour interactions (`72` columns per lag).
    HourOnly,
    /// Cubic polynomial only (`3` columns per lag).
    CubicOnly,
}

/// How public holidays enter the Tao Hong hourly load design matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HolidayTreatment {
    /// Ignore holiday flag (pure calendar GEFCom2012 vanilla specification).
    Ignore,
    /// Remap holiday observations to Sunday (`day_of_week = 6`, adds `0` columns).
    MapToSunday,
    /// Add additive holiday indicator interacted with all 24 hours (adds `24` columns).
    AdditiveHourInteraction,
}

/// Configuration for the Tao Hong vanilla & recency-effect hourly load estimator.
#[derive(Debug, Clone)]
pub struct TaoHongConfig {
    /// Whether to include the linear hourly time trend `t` (default: `true`).
    pub include_trend: bool,
    /// Degree of temperature polynomial (default: `3` = cubic per Hong et al. 2014).
    pub temp_poly_degree: usize,
    /// Number of lagged hourly temperatures `H in 0..=24` (`0` = vanilla benchmark).
    pub lag_hours: usize,
    /// Number of lagged 24-hour moving-average temperatures `D in 0..=7` (`0` = vanilla benchmark).
    pub moving_avg_days: usize,
    /// Interaction scope for recency terms.
    pub recency_scope: RecencyInteractionScope,
    /// Holiday modeling convention.
    pub holiday_treatment: HolidayTreatment,
    /// Optional non-negative ridge stabilization penalty (`0.0` = exact unpenalized OLS).
    pub ridge_lambda: f64,
    /// Optional Newey-West HAC configuration for robust inference.
    pub hac_config: Option<NeweyWestConfig>,
}

impl Default for TaoHongConfig {
    fn default() -> Self {
        Self {
            include_trend: true,
            temp_poly_degree: 3,
            lag_hours: 0,
            moving_avg_days: 0,
            recency_scope: RecencyInteractionScope::FullHourMonth,
            holiday_treatment: HolidayTreatment::Ignore,
            ridge_lambda: 0.0,
            hac_config: Some(NeweyWestConfig::default()),
        }
    }
}

impl TaoHongConfig {
    /// Validates configuration parameters against mathematical and structural bounds.
    pub fn validate(&self) -> Result<()> {
        if self.temp_poly_degree == 0 || self.temp_poly_degree > 5 {
            return Err(LoadfcstError::InvalidParameter {
                name: "temp_poly_degree".to_string(),
                reason: format!(
                    "expected polynomial degree in 1..=5, got {}",
                    self.temp_poly_degree
                ),
            });
        }
        if self.lag_hours > 48 {
            return Err(LoadfcstError::InvalidParameter {
                name: "lag_hours".to_string(),
                reason: format!("lag_hours {} exceeds supported bound 48", self.lag_hours),
            });
        }
        if self.moving_avg_days > 14 {
            return Err(LoadfcstError::InvalidParameter {
                name: "moving_avg_days".to_string(),
                reason: format!(
                    "moving_avg_days {} exceeds supported bound 14",
                    self.moving_avg_days
                ),
            });
        }
        if self.ridge_lambda < 0.0 || !self.ridge_lambda.is_finite() {
            return Err(LoadfcstError::InvalidParameter {
                name: "ridge_lambda".to_string(),
                reason: "ridge_lambda must be finite and >= 0".to_string(),
            });
        }
        Ok(())
    }

    /// Computes the exact number of columns `p` produced by this specification.
    pub fn expected_feature_count(&self) -> usize {
        let base_cal = 1 + usize::from(self.include_trend) + 11 + 6 + 23 + (6 * 23);
        let temp_main = self.temp_poly_degree * (1 + 11 + 23);
        let holiday_cols = match self.holiday_treatment {
            HolidayTreatment::Ignore | HolidayTreatment::MapToSunday => 0,
            HolidayTreatment::AdditiveHourInteraction => 24,
        };
        let per_recency = match self.recency_scope {
            RecencyInteractionScope::FullHourMonth => self.temp_poly_degree * (1 + 11 + 23),
            RecencyInteractionScope::HourOnly => self.temp_poly_degree * (1 + 23),
            RecencyInteractionScope::CubicOnly => self.temp_poly_degree,
        };
        base_cal + temp_main + holiday_cols + (self.lag_hours + self.moving_avg_days) * per_recency
    }
}

/// Column layout metadata for a constructed Tao Hong design matrix.
#[derive(Debug, Clone)]
pub struct TaoHongDesignMetadata {
    /// Starting row index after recency lag truncation `t0 = max(H, 24*D)`.
    pub start_index: usize,
    /// Number of complete estimation rows `n_eff`.
    pub n_obs: usize,
    /// Number of columns `p` (`285` for standard vanilla model).
    pub n_features: usize,
    /// Ordered human-readable column names matching coefficients `0..p`.
    pub feature_names: Vec<String>,
}

/// Fitted Tao Hong hourly load regression model.
#[derive(Debug, Clone)]
pub struct TaoHongFit {
    /// Configuration used to fit the model.
    pub config: TaoHongConfig,
    /// Design matrix column names and dimensions.
    pub design: TaoHongDesignMetadata,
    /// Core OLS/QR parameter estimates, residuals, and bread matrix.
    pub ols: OlsSolution,
    /// In-sample accuracy summary.
    pub in_sample_metrics: ForecastMetrics,
    /// Analytic homoskedastic OLS covariance, SEs, `t`-statistics, and `p`-values.
    pub analytic_cov: CovarianceEstimate,
    /// Optional Newey-West HAC covariance and robust standard errors.
    pub hac_cov: Option<CovarianceEstimate>,
    /// Regression specification, autocorrelation, and normality diagnostics.
    pub diagnostics: RegressionDiagnostics,
}

/// Validation result for one `(H, D)` recency pair during Wang, Liu & Hong (2016) selection.
#[derive(Debug, Clone)]
pub struct RecencyCandidateScore {
    /// Lagged hourly temperature count `H`.
    pub lag_hours: usize,
    /// Lagged 24-hour moving-average day count `D`.
    pub moving_avg_days: usize,
    /// Total parameter count `p` for this candidate.
    pub n_features: usize,
    /// Holdout validation metrics.
    pub validation_metrics: ForecastMetrics,
}

/// Outcome of parallel recency-pair grid selection over `(H, D)`.
#[derive(Debug, Clone)]
pub struct RecencySelectionResult {
    /// Selected optimal `(H*, D*)` candidate minimizing validation MAPE.
    pub best: RecencyCandidateScore,
    /// All evaluated `(H, D)` candidates sorted by validation MAPE ascending.
    pub candidates: Vec<RecencyCandidateScore>,
}

/// Stateless namespace for Tao Hong (2014, 2016) design construction, fitting, and prediction.
pub struct TaoHongModel;

impl TaoHongModel {
    /// Builds the exact Tao Hong design matrix `X` and response vector `y` from hourly records.
    pub fn build_design_matrix(
        records: &[HourlyLoadRecord],
        config: &TaoHongConfig,
    ) -> Result<(Matrix, Vec<f64>, TaoHongDesignMetadata)> {
        config.validate()?;
        let start_index = config.lag_hours.max(24 * config.moving_avg_days);
        let min_rows = start_index + 1;
        if records.len() < min_rows {
            return Err(LoadfcstError::InsufficientObservations {
                required: min_rows,
                actual: records.len(),
            });
        }

        let mut temps = Vec::with_capacity(records.len());
        for (i, rec) in records.iter().enumerate() {
            if !rec.load_mw.is_finite() || !rec.temp_c.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: format!("TaoHongModel::build_design_matrix record {i}"),
                });
            }
            if !(1..=12).contains(&rec.month) || rec.day_of_week > 6 || rec.hour > 23 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "calendar".to_string(),
                    reason: format!(
                        "record {i} has invalid calendar (month={}, dow={}, hour={})",
                        rec.month, rec.day_of_week, rec.hour
                    ),
                });
            }
            temps.push(rec.temp_c);
        }

        let recency = compute_recency_features(&temps, config.lag_hours, config.moving_avg_days)?;
        let n_eff = recency.n_effective;
        let deg = config.temp_poly_degree;

        // Build deterministic column names matching docs/MATH_SPEC.md Section 2.1-2.2.
        let mut feature_names = Vec::with_capacity(config.expected_feature_count());
        feature_names.push("intercept".to_string());
        if config.include_trend {
            feature_names.push("trend".to_string());
        }
        for m in 2..=12 {
            feature_names.push(format!("month_{m}"));
        }
        for d in 1..=6 {
            feature_names.push(format!("dow_{d}"));
        }
        for h in 1..=23 {
            feature_names.push(format!("hour_{h}"));
        }
        for d in 1..=6 {
            for h in 1..=23 {
                feature_names.push(format!("dow_{d}_x_hour_{h}"));
            }
        }
        push_temp_block_names(
            &mut feature_names,
            "temp",
            deg,
            RecencyInteractionScope::FullHourMonth,
        );
        if config.holiday_treatment == HolidayTreatment::AdditiveHourInteraction {
            feature_names.push("holiday".to_string());
            for h in 1..=23 {
                feature_names.push(format!("holiday_x_hour_{h}"));
            }
        }
        for lag_h in 1..=config.lag_hours {
            push_temp_block_names(
                &mut feature_names,
                &format!("temp_lag_h{lag_h}"),
                deg,
                config.recency_scope,
            );
        }
        for lag_d in 1..=config.moving_avg_days {
            push_temp_block_names(
                &mut feature_names,
                &format!("temp_ma24_d{lag_d}"),
                deg,
                config.recency_scope,
            );
        }

        let p = feature_names.len();
        let mut x = Matrix::zeros(n_eff, p)?;
        let x_data = x.as_mut_slice();
        let mut y = Vec::with_capacity(n_eff);

        for row_idx in 0..n_eff {
            let rec = &records[start_index + row_idx];
            y.push(rec.load_mw);

            let month = rec.month as usize;
            let hour = rec.hour as usize;
            let dow = match config.holiday_treatment {
                HolidayTreatment::MapToSunday if rec.is_holiday => 6_usize,
                _ => rec.day_of_week as usize,
            };

            let row = &mut x_data[row_idx * p..(row_idx + 1) * p];
            let mut col = 0_usize;

            // Intercept.
            row[col] = 1.0;
            col += 1;

            // Linear time trend.
            if config.include_trend {
                row[col] = rec.time_index as f64;
                col += 1;
            }

            // Month main effects (m = 2..=12, reference = Jan).
            if month >= 2 {
                row[col + (month - 2)] = 1.0;
            }
            col += 11;

            // Day-of-week main effects (d = 1..=6, reference = Mon).
            if dow >= 1 {
                row[col + (dow - 1)] = 1.0;
            }
            col += 6;

            // Hour-of-day main effects (h = 1..=23, reference = hour 0).
            if hour >= 1 {
                row[col + (hour - 1)] = 1.0;
            }
            col += 23;

            // Day-of-week x Hour interactions (6 x 23 = 138).
            if dow >= 1 && hour >= 1 {
                row[col + (dow - 1) * 23 + (hour - 1)] = 1.0;
            }
            col += 6 * 23;

            // Concurrent temperature polynomial x Month x Hour.
            col = write_temp_block(
                row,
                col,
                rec.temp_c,
                deg,
                month,
                hour,
                RecencyInteractionScope::FullHourMonth,
            );

            // Optional additive holiday x Hour block.
            if config.holiday_treatment == HolidayTreatment::AdditiveHourInteraction {
                if rec.is_holiday {
                    row[col] = 1.0;
                    if hour >= 1 {
                        row[col + hour] = 1.0;
                    }
                }
                col += 24;
            }

            // Recency lagged hourly temperatures.
            for lag_col in &recency.lag_hourly {
                col = write_temp_block(
                    row,
                    col,
                    lag_col[row_idx],
                    deg,
                    month,
                    hour,
                    config.recency_scope,
                );
            }

            // Recency lagged 24h moving-average temperatures.
            for ma_col in &recency.lag_daily_ma {
                col = write_temp_block(
                    row,
                    col,
                    ma_col[row_idx],
                    deg,
                    month,
                    hour,
                    config.recency_scope,
                );
            }
            let _ = col;
        }

        let meta = TaoHongDesignMetadata {
            start_index,
            n_obs: n_eff,
            n_features: p,
            feature_names,
        };
        Ok((x, y, meta))
    }

    /// Builds a compact CSR sparse Tao Hong design matrix (`<= 15` nnz/row for vanilla),
    /// eliminating the ~100 MB zero-filled dense allocation on 5-year hourly datasets.
    pub(crate) fn build_design_matrix_sparse(
        records: &[HourlyLoadRecord],
        config: &TaoHongConfig,
    ) -> Result<(SparseCsrRows, Vec<f64>, TaoHongDesignMetadata)> {
        config.validate()?;
        let start_index = config.lag_hours.max(24 * config.moving_avg_days);
        let min_rows = start_index + 1;
        if records.len() < min_rows {
            return Err(LoadfcstError::InsufficientObservations {
                required: min_rows,
                actual: records.len(),
            });
        }

        let mut temps = Vec::with_capacity(records.len());
        for (i, rec) in records.iter().enumerate() {
            if !rec.load_mw.is_finite() || !rec.temp_c.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: format!("TaoHongModel::build_design_matrix record {i}"),
                });
            }
            if !(1..=12).contains(&rec.month) || rec.day_of_week > 6 || rec.hour > 23 {
                return Err(LoadfcstError::InvalidParameter {
                    name: "calendar".to_string(),
                    reason: format!(
                        "record {i} has invalid calendar (month={}, dow={}, hour={})",
                        rec.month, rec.day_of_week, rec.hour
                    ),
                });
            }
            temps.push(rec.temp_c);
        }

        let recency = compute_recency_features(&temps, config.lag_hours, config.moving_avg_days)?;
        let n_eff = recency.n_effective;
        let deg = config.temp_poly_degree;

        let mut feature_names = Vec::with_capacity(config.expected_feature_count());
        feature_names.push("intercept".to_string());
        if config.include_trend {
            feature_names.push("trend".to_string());
        }
        for m in 2..=12 {
            feature_names.push(format!("month_{m}"));
        }
        for d in 1..=6 {
            feature_names.push(format!("dow_{d}"));
        }
        for h in 1..=23 {
            feature_names.push(format!("hour_{h}"));
        }
        for d in 1..=6 {
            for h in 1..=23 {
                feature_names.push(format!("dow_{d}_x_hour_{h}"));
            }
        }
        push_temp_block_names(
            &mut feature_names,
            "temp",
            deg,
            RecencyInteractionScope::FullHourMonth,
        );
        if config.holiday_treatment == HolidayTreatment::AdditiveHourInteraction {
            feature_names.push("holiday".to_string());
            for h in 1..=23 {
                feature_names.push(format!("holiday_x_hour_{h}"));
            }
        }
        for lag_h in 1..=config.lag_hours {
            push_temp_block_names(
                &mut feature_names,
                &format!("temp_lag_h{lag_h}"),
                deg,
                config.recency_scope,
            );
        }
        for lag_d in 1..=config.moving_avg_days {
            push_temp_block_names(
                &mut feature_names,
                &format!("temp_ma24_d{lag_d}"),
                deg,
                config.recency_scope,
            );
        }

        let p = feature_names.len();
        let est_nnz_per_row = 6
            + 3 * deg
            + usize::from(config.holiday_treatment == HolidayTreatment::AdditiveHourInteraction)
                * 2
            + (config.lag_hours + config.moving_avg_days) * (3 * deg);
        let est_nnz = n_eff.saturating_mul(est_nnz_per_row);
        let mut row_ptr = Vec::with_capacity(n_eff + 1);
        let mut col_ind = Vec::with_capacity(est_nnz);
        let mut values = Vec::with_capacity(est_nnz);
        let mut y = Vec::with_capacity(n_eff);
        row_ptr.push(0);

        for row_idx in 0..n_eff {
            let rec = &records[start_index + row_idx];
            y.push(rec.load_mw);

            let month = rec.month as usize;
            let hour = rec.hour as usize;
            let dow = match config.holiday_treatment {
                HolidayTreatment::MapToSunday if rec.is_holiday => 6_usize,
                _ => rec.day_of_week as usize,
            };

            let mut col = 0_usize;
            col_ind.push(col);
            values.push(1.0);
            col += 1;

            if config.include_trend {
                let tv = rec.time_index as f64;
                if tv != 0.0 {
                    col_ind.push(col);
                    values.push(tv);
                }
                col += 1;
            }
            if month >= 2 {
                col_ind.push(col + (month - 2));
                values.push(1.0);
            }
            col += 11;
            if dow >= 1 {
                col_ind.push(col + (dow - 1));
                values.push(1.0);
            }
            col += 6;
            if hour >= 1 {
                col_ind.push(col + (hour - 1));
                values.push(1.0);
            }
            col += 23;
            if dow >= 1 && hour >= 1 {
                col_ind.push(col + (dow - 1) * 23 + (hour - 1));
                values.push(1.0);
            }
            col += 6 * 23;

            col = write_temp_block_sparse(
                &mut col_ind,
                &mut values,
                col,
                rec.temp_c,
                deg,
                month,
                hour,
                RecencyInteractionScope::FullHourMonth,
            );
            if config.holiday_treatment == HolidayTreatment::AdditiveHourInteraction {
                if rec.is_holiday {
                    col_ind.push(col);
                    values.push(1.0);
                    if hour >= 1 {
                        col_ind.push(col + hour);
                        values.push(1.0);
                    }
                }
                col += 24;
            }
            for lag_col in &recency.lag_hourly {
                col = write_temp_block_sparse(
                    &mut col_ind,
                    &mut values,
                    col,
                    lag_col[row_idx],
                    deg,
                    month,
                    hour,
                    config.recency_scope,
                );
            }
            for ma_col in &recency.lag_daily_ma {
                col = write_temp_block_sparse(
                    &mut col_ind,
                    &mut values,
                    col,
                    ma_col[row_idx],
                    deg,
                    month,
                    hour,
                    config.recency_scope,
                );
            }
            let _ = col;
            row_ptr.push(values.len());
        }

        let csr = SparseCsrRows {
            rows: n_eff,
            cols: p,
            row_ptr,
            col_ind,
            values,
        };
        let meta = TaoHongDesignMetadata {
            start_index,
            n_obs: n_eff,
            n_features: p,
            feature_names,
        };
        Ok((csr, y, meta))
    }

    /// Fits the Tao Hong vanilla or recency-effect hourly load model using `n_threads` CPU threads
    /// (`0` = auto-detect via `std::thread::available_parallelism`).
    pub fn fit_with_threads(
        records: &[HourlyLoadRecord],
        config: &TaoHongConfig,
        n_threads: usize,
    ) -> Result<TaoHongFit> {
        config.validate()?;
        if records.is_empty() {
            return Err(LoadfcstError::InsufficientObservations {
                required: 24,
                actual: 0,
            });
        }

        let workers = resolve_thread_count(n_threads);
        if config.ridge_lambda == 0.0 && records.len() >= 1024 {
            let (x_csr, y, design) = Self::build_design_matrix_sparse(records, config)?;
            if let Some(ols) = solve_ols_sparse_cholesky(&x_csr, &y, workers)? {
                let in_sample_metrics = compute_forecast_metrics(&y, &ols.fitted)?;
                let analytic_cov = analytic_ols_cov(&ols)?;
                let diagnostics = compute_regression_diagnostics(&ols)?;
                let hac_cov = if let Some(hac_cfg) = &config.hac_config {
                    let mut eff_hac = *hac_cfg;
                    if eff_hac.n_threads == 0 || (n_threads != 1 && eff_hac.n_threads == 1) {
                        eff_hac.n_threads = workers;
                    }
                    Some(newey_west_hac_sparse(
                        &x_csr,
                        &ols.residuals,
                        &ols.coefficients,
                        &ols.xtx_inv,
                        ols.rank as f64,
                        &eff_hac,
                    )?)
                } else {
                    None
                };
                return Ok(TaoHongFit {
                    config: config.clone(),
                    design,
                    ols,
                    in_sample_metrics,
                    analytic_cov,
                    hac_cov,
                    diagnostics,
                });
            }
            // Fallback to exact column-pivoted QR on rank-deficient or ill-conditioned designs.
            let x = x_csr.to_dense_matrix()?;
            let ols = solve_ols_qr_with_threads(&x, &y, workers)?;
            let in_sample_metrics = compute_forecast_metrics(&y, &ols.fitted)?;
            let analytic_cov = analytic_ols_cov(&ols)?;
            let diagnostics = compute_regression_diagnostics(&ols)?;
            let hac_cov = if let Some(hac_cfg) = &config.hac_config {
                let mut eff_hac = *hac_cfg;
                if eff_hac.n_threads == 0 || (n_threads != 1 && eff_hac.n_threads == 1) {
                    eff_hac.n_threads = workers;
                }
                Some(newey_west_hac(
                    &x,
                    &ols.residuals,
                    &ols.coefficients,
                    &ols.xtx_inv,
                    ols.rank as f64,
                    &eff_hac,
                )?)
            } else {
                None
            };
            return Ok(TaoHongFit {
                config: config.clone(),
                design,
                ols,
                in_sample_metrics,
                analytic_cov,
                hac_cov,
                diagnostics,
            });
        }

        let (x, y, design) = Self::build_design_matrix(records, config)?;
        let ols = if config.ridge_lambda > 0.0 {
            let p = x.cols();
            let mut penalty = Matrix::zeros(p, p)?;
            for j in 1..p {
                penalty.set(j, j, 1.0)?;
            }
            solve_penalized_ls(&x, &y, &penalty, config.ridge_lambda)?
        } else {
            solve_ols_qr_with_threads(&x, &y, workers)?
        };

        let in_sample_metrics = compute_forecast_metrics(&y, &ols.fitted)?;
        let analytic_cov = analytic_ols_cov(&ols)?;
        let diagnostics = compute_regression_diagnostics(&ols)?;
        let hac_cov = if let Some(hac_cfg) = &config.hac_config {
            let mut eff_hac = *hac_cfg;
            if eff_hac.n_threads == 0 || (n_threads != 1 && eff_hac.n_threads == 1) {
                eff_hac.n_threads = workers;
            }
            Some(newey_west_hac(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                ols.rank as f64,
                &eff_hac,
            )?)
        } else {
            None
        };

        Ok(TaoHongFit {
            config: config.clone(),
            design,
            ols,
            in_sample_metrics,
            analytic_cov,
            hac_cov,
            diagnostics,
        })
    }

    /// Fits the Tao Hong vanilla or recency-effect hourly load model.
    pub fn fit(records: &[HourlyLoadRecord], config: &TaoHongConfig) -> Result<TaoHongFit> {
        let threads = config.hac_config.as_ref().map(|h| h.n_threads).unwrap_or(1);
        Self::fit_with_threads(records, config, threads)
    }

    /// Predicts hourly load on target records, optionally prepending historical warm-up records
    /// so lagged recency features `T_{t-h}` and `T_tilde_{t,d}` are exact at the forecast boundary.
    pub fn predict(
        fit: &TaoHongFit,
        history_tail: &[HourlyLoadRecord],
        future_records: &[HourlyLoadRecord],
    ) -> Result<Vec<f64>> {
        if future_records.is_empty() {
            return Err(LoadfcstError::InsufficientObservations {
                required: 1,
                actual: 0,
            });
        }
        let required_hist = fit.config.lag_hours.max(24 * fit.config.moving_avg_days);
        if history_tail.len() < required_hist {
            return Err(LoadfcstError::InsufficientObservations {
                required: required_hist,
                actual: history_tail.len(),
            });
        }

        let (x_pred, _y_dummy, _meta) = if required_hist == 0 {
            Self::build_design_matrix(future_records, &fit.config)?
        } else {
            let mut combined = Vec::with_capacity(required_hist + future_records.len());
            combined.extend_from_slice(&history_tail[history_tail.len() - required_hist..]);
            combined.extend_from_slice(future_records);
            Self::build_design_matrix(&combined, &fit.config)?
        };

        let mut out = vec![0.0_f64; x_pred.rows()];
        x_pred.matvec_fast_into(&fit.ols.coefficients, &mut out)?;
        Ok(out)
    }

    /// Selects the optimal recency lag pair `(H*, D*)` via chronological validation holdout,
    /// parallelized across candidate pairs via `std::thread::scope`.
    pub fn select_recency_pair(
        train_records: &[HourlyLoadRecord],
        val_records: &[HourlyLoadRecord],
        base_config: &TaoHongConfig,
        lag_hours_grid: &[usize],
        moving_avg_days_grid: &[usize],
        n_threads: usize,
    ) -> Result<RecencySelectionResult> {
        base_config.validate()?;
        if train_records.is_empty() || val_records.is_empty() {
            return Err(LoadfcstError::InsufficientObservations {
                required: 24,
                actual: train_records.len().min(val_records.len()),
            });
        }
        if lag_hours_grid.is_empty() || moving_avg_days_grid.is_empty() {
            return Err(LoadfcstError::InvalidParameter {
                name: "recency_grid".to_string(),
                reason: "lag_hours_grid and moving_avg_days_grid must be non-empty".to_string(),
            });
        }

        let mut pairs = Vec::with_capacity(lag_hours_grid.len() * moving_avg_days_grid.len());
        for &h in lag_hours_grid {
            for &d in moving_avg_days_grid {
                pairs.push((h, d));
            }
        }
        let val_actual: Vec<f64> = val_records.iter().map(|r| r.load_mw).collect();
        let workers = resolve_thread_count(n_threads).min(pairs.len());

        let eval_pair = |(lag_h, ma_d): (usize, usize)| -> Result<RecencyCandidateScore> {
            let mut cfg = base_config.clone();
            cfg.lag_hours = lag_h;
            cfg.moving_avg_days = ma_d;
            cfg.hac_config = None; // Skip HAC during grid search for speed.
            let fit = Self::fit(train_records, &cfg)?;
            let req = lag_h.max(24 * ma_d);
            let hist_tail = if req > 0 {
                &train_records[train_records.len().saturating_sub(req)..]
            } else {
                &[]
            };
            let preds = Self::predict(&fit, hist_tail, val_records)?;
            let metrics = compute_forecast_metrics(&val_actual, &preds)?;
            Ok(RecencyCandidateScore {
                lag_hours: lag_h,
                moving_avg_days: ma_d,
                n_features: fit.design.n_features,
                validation_metrics: metrics,
            })
        };

        let mut candidates: Vec<RecencyCandidateScore> = if workers <= 1 {
            let mut out = Vec::with_capacity(pairs.len());
            for pair in pairs {
                out.push(eval_pair(pair)?);
            }
            out
        } else {
            let chunk = pairs.len().div_ceil(workers);
            let chunk_results: Vec<Result<Vec<RecencyCandidateScore>>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for slice in pairs.chunks(chunk) {
                    let eval_ref = &eval_pair;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(slice.len());
                        for &pair in slice {
                            local.push(eval_ref(pair)?);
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
                            reason: "worker thread panicked in select_recency_pair".to_string(),
                        })),
                    }
                }
                collected
            });
            let mut flat = Vec::with_capacity(pairs.len());
            for res in chunk_results {
                flat.extend(res?);
            }
            flat
        };

        candidates.sort_by(|a, b| {
            a.validation_metrics
                .mape_pct
                .total_cmp(&b.validation_metrics.mape_pct)
        });
        let best = candidates
            .first()
            .cloned()
            .ok_or_else(|| LoadfcstError::InvalidParameter {
                name: "recency_grid".to_string(),
                reason: "no recency candidates evaluated".to_string(),
            })?;

        Ok(RecencySelectionResult { best, candidates })
    }
}

fn push_temp_block_names(
    names: &mut Vec<String>,
    prefix: &str,
    deg: usize,
    scope: RecencyInteractionScope,
) {
    for k in 1..=deg {
        names.push(format!("{prefix}_p{k}"));
    }
    if scope == RecencyInteractionScope::FullHourMonth {
        for k in 1..=deg {
            for m in 2..=12 {
                names.push(format!("{prefix}_p{k}_x_month_{m}"));
            }
        }
    }
    if matches!(
        scope,
        RecencyInteractionScope::FullHourMonth | RecencyInteractionScope::HourOnly
    ) {
        for k in 1..=deg {
            for h in 1..=23 {
                names.push(format!("{prefix}_p{k}_x_hour_{h}"));
            }
        }
    }
}

fn write_temp_block(
    row: &mut [f64],
    mut col: usize,
    temp_c: f64,
    deg: usize,
    month: usize,
    hour: usize,
    scope: RecencyInteractionScope,
) -> usize {
    let mut powers = [0.0_f64; 5];
    let mut acc = 1.0_f64;
    for pwr in powers.iter_mut().take(deg) {
        acc *= temp_c;
        *pwr = acc;
    }

    // Main polynomial terms T^1 .. T^deg.
    for &tk in powers.iter().take(deg) {
        row[col] = tk;
        col += 1;
    }

    // T^k x Month (m = 2..=12).
    if scope == RecencyInteractionScope::FullHourMonth {
        if month >= 2 {
            let m_off = month - 2;
            for (k_idx, &tk) in powers.iter().take(deg).enumerate() {
                row[col + k_idx * 11 + m_off] = tk;
            }
        }
        col += deg * 11;
    }

    // T^k x Hour (h = 1..=23).
    if matches!(
        scope,
        RecencyInteractionScope::FullHourMonth | RecencyInteractionScope::HourOnly
    ) {
        if hour >= 1 {
            let h_off = hour - 1;
            for (k_idx, &tk) in powers.iter().take(deg).enumerate() {
                row[col + k_idx * 23 + h_off] = tk;
            }
        }
        col += deg * 23;
    }

    col
}

#[allow(clippy::too_many_arguments)]
fn write_temp_block_sparse(
    col_ind: &mut Vec<usize>,
    values: &mut Vec<f64>,
    mut col: usize,
    temp_c: f64,
    deg: usize,
    month: usize,
    hour: usize,
    scope: RecencyInteractionScope,
) -> usize {
    let mut powers = [0.0_f64; 5];
    let mut acc = 1.0_f64;
    for pwr in powers.iter_mut().take(deg) {
        acc *= temp_c;
        *pwr = acc;
    }

    for &tk in powers.iter().take(deg) {
        if tk != 0.0 {
            col_ind.push(col);
            values.push(tk);
        }
        col += 1;
    }

    if scope == RecencyInteractionScope::FullHourMonth {
        if month >= 2 {
            let m_off = month - 2;
            for (k_idx, &tk) in powers.iter().take(deg).enumerate() {
                if tk != 0.0 {
                    col_ind.push(col + k_idx * 11 + m_off);
                    values.push(tk);
                }
            }
        }
        col += deg * 11;
    }

    if matches!(
        scope,
        RecencyInteractionScope::FullHourMonth | RecencyInteractionScope::HourOnly
    ) {
        if hour >= 1 {
            let h_off = hour - 1;
            for (k_idx, &tk) in powers.iter().take(deg).enumerate() {
                if tk != 0.0 {
                    col_ind.push(col + k_idx * 23 + h_off);
                    values.push(tk);
                }
            }
        }
        col += deg * 23;
    }

    col
}
