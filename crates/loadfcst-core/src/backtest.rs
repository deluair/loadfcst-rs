//! Rolling 365-day origin backtest engine parallelized across folds with `std::thread::scope`.

use std::time::Instant;

use crate::error::{LoadfcstError, Result};
use crate::io::HourlyLoadRecord;
use crate::linalg::resolve_thread_count;
use crate::metrics::{compute_forecast_metrics, ForecastMetrics, PinballSummary};

/// Training window geometry for rolling-origin evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BacktestWindow {
    /// Expanding window `[0, origin)` incorporating all history up to each origin.
    Expanding,
    /// Fixed-length sliding window `[origin - train_hours, origin)`.
    Sliding {
        /// Exact training window size in hours (e.g., `35_040` = 4 years).
        train_hours: usize,
    },
}

/// Configuration for a rolling-origin multi-day hourly electricity load backtest.
#[derive(Debug, Clone)]
pub struct BacktestConfig {
    /// Window type (`Expanding` or `Sliding`).
    pub window: BacktestWindow,
    /// Index of the first forecast origin (default: `35_040` = start of year 5 in 5-year series).
    pub first_origin: usize,
    /// Number of rolling origins/folds (default: `365` daily origins).
    pub n_folds: usize,
    /// Step between consecutive origins in hours (default: `24` = daily origin step).
    pub step_hours: usize,
    /// Forecast horizon per origin in hours (default: `24` = day-ahead).
    pub horizon_hours: usize,
    /// Model refit cadence in folds (`1` = refit every day, `7` = refit weekly).
    pub refit_every_folds: usize,
    /// Number of parallel worker threads (`std::thread::scope`).
    pub n_threads: usize,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            window: BacktestWindow::Expanding,
            first_origin: 35_040,
            n_folds: 365,
            step_hours: 24,
            horizon_hours: 24,
            refit_every_folds: 1,
            n_threads: 1,
        }
    }
}

impl BacktestConfig {
    /// Validates rolling window geometry against dataset length `n_total`.
    pub fn validate(&self, n_total: usize) -> Result<()> {
        if self.n_folds == 0 || self.step_hours == 0 || self.horizon_hours == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "backtest_schedule".to_string(),
                reason: "n_folds, step_hours, and horizon_hours must all be >= 1".to_string(),
            });
        }
        if self.refit_every_folds == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "refit_every_folds".to_string(),
                reason: "refit_every_folds must be >= 1".to_string(),
            });
        }
        if let BacktestWindow::Sliding { train_hours } = self.window {
            if train_hours == 0 || train_hours > self.first_origin {
                return Err(LoadfcstError::InvalidParameter {
                    name: "train_hours".to_string(),
                    reason: format!(
                        "Sliding train_hours ({train_hours}) must satisfy 1 <= train_hours <= first_origin ({})",
                        self.first_origin
                    ),
                });
            }
        }
        let last_origin = self.first_origin + (self.n_folds - 1) * self.step_hours;
        let required = last_origin + self.horizon_hours;
        if n_total < required {
            return Err(LoadfcstError::InsufficientObservations {
                required,
                actual: n_total,
            });
        }
        Ok(())
    }
}

/// Evaluation results for a single rolling backtest origin.
#[derive(Debug, Clone)]
pub struct BacktestFoldResult {
    /// Zero-based fold index (`0..n_folds`).
    pub fold_index: usize,
    /// Starting training index (inclusive).
    pub train_start: usize,
    /// Forecast origin index (exclusive end of training, inclusive start of forecast).
    pub origin: usize,
    /// Actual load values across `[origin, origin + horizon)`.
    pub actual: Vec<f64>,
    /// Point forecasts across `[origin, origin + horizon)`.
    pub predicted: Vec<f64>,
    /// Fold-level accuracy metrics.
    pub metrics: ForecastMetrics,
    /// Wall-clock runtime of this fold in milliseconds.
    pub elapsed_ms: f64,
}

/// Aggregated summary across all rolling-origin folds.
#[derive(Debug, Clone)]
pub struct BacktestSummary {
    /// Name of the evaluated forecasting model.
    pub model_name: String,
    /// Backtest configuration used.
    pub config: BacktestConfig,
    /// Per-fold results sorted by `fold_index`.
    pub folds: Vec<BacktestFoldResult>,
    /// Pooled accuracy metrics computed across all out-of-sample hours concatenated.
    pub pooled_metrics: ForecastMetrics,
    /// Optional pooled probabilistic pinball summary (when probabilistic forecasts are produced).
    pub pooled_pinball: Option<PinballSummary>,
    /// Total wall-clock elapsed time in milliseconds.
    pub total_elapsed_ms: f64,
}

/// Executes a rolling-origin backtest given a thread-safe forecasting closure
/// `forecaster(train_slice, test_slice) -> Result<Vec<f64>>`.
pub fn run_rolling_backtest<F>(
    records: &[HourlyLoadRecord],
    model_name: &str,
    config: &BacktestConfig,
    forecaster: F,
) -> Result<BacktestSummary>
where
    F: Fn(&[HourlyLoadRecord], &[HourlyLoadRecord]) -> Result<Vec<f64>> + Sync,
{
    config.validate(records.len())?;
    let t_start = Instant::now();

    let eval_fold = |fold_index: usize| -> Result<BacktestFoldResult> {
        let fold_t0 = Instant::now();
        let origin = config.first_origin + fold_index * config.step_hours;
        let refit_fold = (fold_index / config.refit_every_folds) * config.refit_every_folds;
        let train_end = config.first_origin + refit_fold * config.step_hours;
        let train_start = match config.window {
            BacktestWindow::Expanding => 0,
            BacktestWindow::Sliding { train_hours } => train_end - train_hours,
        };
        let train_slice = &records[train_start..train_end];
        let test_slice = &records[origin..origin + config.horizon_hours];

        let predicted = forecaster(train_slice, test_slice)?;
        if predicted.len() != config.horizon_hours {
            return Err(LoadfcstError::DimensionMismatch {
                context: format!("run_rolling_backtest(fold {fold_index})"),
                expected: format!("{} predictions", config.horizon_hours),
                actual: format!("{} predictions", predicted.len()),
            });
        }
        let actual: Vec<f64> = test_slice.iter().map(|r| r.load_mw).collect();
        let metrics = compute_forecast_metrics(&actual, &predicted)?;
        let elapsed_ms = fold_t0.elapsed().as_secs_f64() * 1_000.0;

        Ok(BacktestFoldResult {
            fold_index,
            train_start,
            origin,
            actual,
            predicted,
            metrics,
            elapsed_ms,
        })
    };

    let fold_ids: Vec<usize> = (0..config.n_folds).collect();
    let workers = resolve_thread_count(config.n_threads).min(config.n_folds);

    let mut folds: Vec<BacktestFoldResult> = if workers <= 1 {
        let mut out = Vec::with_capacity(config.n_folds);
        for f in fold_ids {
            out.push(eval_fold(f)?);
        }
        out
    } else {
        let chunk = fold_ids.len().div_ceil(workers);
        let chunks: Vec<Result<Vec<BacktestFoldResult>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for slice in fold_ids.chunks(chunk) {
                let eval_ref = &eval_fold;
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(slice.len());
                    for &f in slice {
                        local.push(eval_ref(f)?);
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
                        reason: "worker thread panicked in run_rolling_backtest".to_string(),
                    })),
                }
            }
            collected
        });
        let mut flat = Vec::with_capacity(config.n_folds);
        for res in chunks {
            flat.extend(res?);
        }
        flat
    };

    folds.sort_by_key(|f| f.fold_index);

    let total_pts = config.n_folds * config.horizon_hours;
    let mut pooled_actual = Vec::with_capacity(total_pts);
    let mut pooled_pred = Vec::with_capacity(total_pts);
    for f in &folds {
        pooled_actual.extend_from_slice(&f.actual);
        pooled_pred.extend_from_slice(&f.predicted);
    }
    let pooled_metrics = compute_forecast_metrics(&pooled_actual, &pooled_pred)?;
    let total_elapsed_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    Ok(BacktestSummary {
        model_name: model_name.to_string(),
        config: config.clone(),
        folds,
        pooled_metrics,
        pooled_pinball: None,
        total_elapsed_ms,
    })
}
