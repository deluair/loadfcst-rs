//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Size/Power Study.
//!
//! Run from the repository root:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`, deterministic `Xoshiro256PlusPlus`
//! PRNG streams split cleanly across worker threads via `std::thread::scope`.
//!
//! Structure:
//! - Part 1A: Time-series Monte Carlo finite-sample bias, RMSE, 95% CI coverage & empirical size
//!   under AR(1) heteroskedastic errors (`analytic_ols_cov` vs `white_hc(Hc1)` vs `newey_west_hac`
//!   with Newey-West 1994 automatic bandwidth).
//! - Part 1B: Finite-sample power curve for detecting convex extreme-heat curvature
//!   (`H_0: beta_{C2} = 0`) across sample sizes and local alternatives.
//! - Part 1C: Cross-sectionally dependent climate panel Monte Carlo (`N = 50` states, synoptic
//!   weather/macro factor) comparing naive OLS, 1-way state-clustered SEs, and Driscoll-Kraay
//!   (1998) / Hoechle (2007) SEs.
//! - Part 2A: Real U.S. EIA Form 923 + Form 860 state-month panel (`N = 50, T = 5`): OLS with 5
//!   covariance estimators, joint Wald test, Freedman-Lane permutation test, and multi-quantile
//!   Pinball-Loss regression (`q = 0.10, 0.50, 0.90`).
//! - Part 2B: Hourly electricity demand modeling (`parity.csv`, `n = 8,760`): Tao Hong (2014)
//!   285-col benchmark, quadratic HDD/CDD, Deschenes-Greenstone (2011) temperature bins, penalized
//!   cubic B-spline (REML + exact `f''^2` penalty), 19-quantile Pinball fan + Winkler score,
//!   out-of-sample Diebold-Mariano / HLN test, and CMIP6 extreme-heat stress projections with 500
//!   Krinsky-Robb HAC draws.
//! - Part 3: Three publication-ready `booktabs` + `threeparttable` LaTeX tables.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use loadfcst_core::calendar::{cdd, hdd, STANDARD_DEGREE_DAY_BASE_C};
use loadfcst_core::climate::{
    run_climate_stress_test, Cmip6Scenario, StressResponseModel, StressTestConfig,
    UncertaintyMethod, WarmingTransform,
};
use loadfcst_core::cov::{
    analytic_ols_cov, cluster_robust_cov, compute_regression_diagnostics, driscoll_kraay_se,
    newey_west_hac, permutation_test_freedman_lane_with_threads, two_way_cluster_cov,
    wald_joint_test, white_hc, BandwidthSelection, DriscollKraayConfig, KernelType,
    NeweyWestConfig, PanelIndex, SmallSampleCorrection, WhiteHcType,
};
use loadfcst_core::io::{load_hourly_csv, read_csv_file, HourlyLoadRecord};
use loadfcst_core::linalg::{empirical_quantile_type7, solve_ols_qr, student_t_inv_cdf, Matrix};
use loadfcst_core::metrics::{compute_forecast_metrics, diebold_mariano_test, DieboldMarianoLoss};
use loadfcst_core::quantile::{
    quantile_sandwich_cov, NonCrossingMethod, QuantileConfig, QuantileModel, QuantileSolver,
};
use loadfcst_core::rng::{
    generate_synthetic_hourly_series, SyntheticLoadConfig, Xoshiro256PlusPlus,
};
use loadfcst_core::spline::{
    evaluate_spline_response_curve, fit_hdd_cdd, fit_penalized_spline, fit_temperature_bins,
    HddCddConfig, KnotPlacement, PenalizedSplineConfig, PenaltyType, SmoothingSelection,
    SplineExtrapolation, SplineIdentifiability, TemperatureBinConfig,
};
use loadfcst_core::tao_hong::{TaoHongConfig, TaoHongModel};
use loadfcst_core::{LoadfcstError, Result};

// ---------------------------------------------------------------------------
// Data structures for Monte Carlo aggregation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct EstimatorStats {
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_se_ols: f64,
    mean_se_hc1: f64,
    mean_se_nw: f64,
    cov_ols: f64,
    cov_hc1: f64,
    cov_nw: f64,
    size_ols: f64,
    size_hc1: f64,
    size_nw: f64,
    mean_nw_bw: f64,
}

#[derive(Debug, Clone)]
struct Study1aRow {
    t_len: usize,
    beta_c: EstimatorStats,
    beta_c2: EstimatorStats,
}

#[derive(Debug, Clone)]
struct Study1bRow {
    t_len: usize,
    rejection_rates: Vec<f64>,
}

#[derive(Debug, Clone)]
struct Study1cRow {
    t_len: usize,
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_se_ols: f64,
    mean_se_cluster: f64,
    mean_se_dk: f64,
    cov_ols: f64,
    cov_cluster: f64,
    cov_dk: f64,
    size_ols: f64,
    size_cluster: f64,
    size_dk: f64,
    mean_dk_bw: f64,
}

#[derive(Debug, Clone, Copy)]
struct ParamDraw {
    est: f64,
    se_ols: f64,
    se_hc1: f64,
    se_nw: f64,
    cov_ols: bool,
    cov_hc1: bool,
    cov_nw: bool,
}

#[derive(Debug, Clone, Copy)]
struct TsRepOutcome {
    beta_c: ParamDraw,
    beta_c2: ParamDraw,
    nw_bw: usize,
}

#[derive(Debug, Clone, Copy)]
struct PanelRepOutcome {
    est: f64,
    se_ols: f64,
    se_cluster: f64,
    se_dk: f64,
    cov_ols: bool,
    cov_cluster: bool,
    cov_dk: bool,
    dk_bw: usize,
}

#[derive(Debug, Clone)]
struct EiaSummary {
    n_obs: usize,
    n_units: usize,
    n_periods: usize,
    beta_ols: Vec<f64>,
    se_ols: Vec<f64>,
    se_hc3: Vec<f64>,
    se_cluster_state: Vec<f64>,
    se_cluster_2way: Vec<f64>,
    se_dk: Vec<f64>,
    p_cluster_state: Vec<f64>,
    p_dk: Vec<f64>,
    r_squared: f64,
    adj_r_squared: f64,
    durbin_watson: f64,
    jarque_bera_stat: f64,
    jarque_bera_p: f64,
    wald_f: f64,
    wald_p_f: f64,
    wald_chi2: f64,
    wald_p_chi2: f64,
    perm_t: f64,
    perm_p: f64,
    qr_quantiles: Vec<f64>,
    qr_betas: Vec<Vec<f64>>,
    qr_ses: Vec<Vec<f64>>,
    qr_losses: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Parallel execution helper
// ---------------------------------------------------------------------------

fn detect_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

fn parallel_map_reps<T, F>(n_reps: usize, n_threads: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let workers = n_threads.max(1).min(n_reps.max(1));
    if workers <= 1 {
        let mut out = Vec::with_capacity(n_reps);
        for r in 0..n_reps {
            out.push(f(r)?);
        }
        return Ok(out);
    }

    let chunk = n_reps.div_ceil(workers);
    let results: Vec<Result<Vec<T>>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for w in 0..workers {
            let start = w * chunk;
            if start >= n_reps {
                break;
            }
            let end = (start + chunk).min(n_reps);
            let f_ref = &f;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for r in start..end {
                    local.push(f_ref(r)?);
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| LoadfcstError::InvalidParameter {
                    name: "worker_thread".to_string(),
                    reason: "Monte Carlo worker panicked".to_string(),
                })?
            })
            .collect()
    });

    let mut out = Vec::with_capacity(n_reps);
    for chunk_res in results {
        out.extend(chunk_res?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Part 1A & 1B: Time-Series Climate-Damage Monte Carlo
// ---------------------------------------------------------------------------

fn simulate_ts_hdd_cdd(
    rng: &mut Xoshiro256PlusPlus,
    t_len: usize,
    beta_c2_true: f64,
) -> Result<(Matrix, Vec<f64>)> {
    const BURN_IN: usize = 100;
    const BASE_TEMP_C: f64 = STANDARD_DEGREE_DAY_BASE_C;
    const AR_W: f64 = 0.85;
    const SIG_W: f64 = 2.6;
    const AR_U: f64 = 0.75;
    const BETA_0: f64 = 10_000.0;
    const BETA_H: f64 = 90.0;
    const BETA_H2: f64 = 2.0;
    const BETA_C: f64 = 140.0;

    let u_base_scale = 180.0 * (1.0 - AR_U * AR_U).sqrt();
    let mut w = 0.0_f64;
    let mut u = 0.0_f64;

    let mut rows = Vec::with_capacity(t_len * 5);
    let mut y = Vec::with_capacity(t_len);

    for step in 0..(BURN_IN + t_len) {
        w = AR_W * w + SIG_W * rng.standard_normal();
        let hour = (step % 24) as f64;
        let diurnal = 5.5 * (2.0 * std::f64::consts::PI * (hour - 15.0) / 24.0).cos();
        let temp_c = BASE_TEMP_C + diurnal + w;
        let h = hdd(temp_c, BASE_TEMP_C);
        let c = cdd(temp_c, BASE_TEMP_C);

        let sigma_t = u_base_scale * (1.0 + 0.04 * c);
        u = AR_U * u + sigma_t * rng.standard_normal();

        if step >= BURN_IN {
            let load =
                BETA_0 + BETA_H * h + BETA_H2 * h * h + BETA_C * c + beta_c2_true * c * c + u;
            rows.extend_from_slice(&[1.0, h, h * h, c, c * c]);
            y.push(load);
        }
    }

    let x = Matrix::from_row_major(t_len, 5, rows)?;
    Ok((x, y))
}

fn summarize_ts_param(true_val: f64, draws: &[ParamDraw], nw_bws: &[usize]) -> EstimatorStats {
    let r = draws.len() as f64;
    let mean_est = draws.iter().map(|d| d.est).sum::<f64>() / r;
    let bias = mean_est - true_val;
    let mse = draws
        .iter()
        .map(|d| {
            let diff = d.est - true_val;
            diff * diff
        })
        .sum::<f64>()
        / r;
    let var_emp = draws
        .iter()
        .map(|d| {
            let diff = d.est - mean_est;
            diff * diff
        })
        .sum::<f64>()
        / (r - 1.0).max(1.0);

    let cov_ols_rate = draws.iter().filter(|d| d.cov_ols).count() as f64 / r;
    let cov_hc1_rate = draws.iter().filter(|d| d.cov_hc1).count() as f64 / r;
    let cov_nw_rate = draws.iter().filter(|d| d.cov_nw).count() as f64 / r;

    EstimatorStats {
        bias,
        rmse: mse.sqrt(),
        emp_sd: var_emp.sqrt(),
        mean_se_ols: draws.iter().map(|d| d.se_ols).sum::<f64>() / r,
        mean_se_hc1: draws.iter().map(|d| d.se_hc1).sum::<f64>() / r,
        mean_se_nw: draws.iter().map(|d| d.se_nw).sum::<f64>() / r,
        cov_ols: cov_ols_rate,
        cov_hc1: cov_hc1_rate,
        cov_nw: cov_nw_rate,
        size_ols: 1.0 - cov_ols_rate,
        size_hc1: 1.0 - cov_hc1_rate,
        size_nw: 1.0 - cov_nw_rate,
        mean_nw_bw: nw_bws.iter().map(|&b| b as f64).sum::<f64>() / r,
    }
}

fn run_study_1a(n_threads: usize) -> Result<Vec<Study1aRow>> {
    const TRUE_BETA_C: f64 = 140.0;
    const TRUE_BETA_C2: f64 = 8.5;
    const SAMPLE_SIZES: [usize; 4] = [168, 720, 2_160, 4_380];
    const N_REPS: usize = 300;
    const BASE_SEED: u64 = 2026_1101;

    let nw_cfg = NeweyWestConfig {
        kernel: KernelType::Bartlett,
        bandwidth: BandwidthSelection::NeweyWest1994Auto,
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        intercept_col: Some(0),
        n_threads: 1,
    };

    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (s_idx, &t_len) in SAMPLE_SIZES.iter().enumerate() {
        let base_rng = Xoshiro256PlusPlus::seed_from_u64(BASE_SEED + (s_idx as u64) * 100_003);
        let outcomes = parallel_map_reps(N_REPS, n_threads, |rep| {
            let mut rng = base_rng.split_stream(rep as u64);
            let (x, y) = simulate_ts_hdd_cdd(&mut rng, t_len, TRUE_BETA_C2)?;
            let ols = solve_ols_qr(&x, &y)?;
            let c_ols = analytic_ols_cov(&ols)?;
            let c_hc1 = white_hc(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                ols.rank as f64,
                WhiteHcType::Hc1,
            )?;
            let c_nw = newey_west_hac(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                ols.rank as f64,
                &nw_cfg,
            )?;

            let t_crit_ols = student_t_inv_cdf(0.975, c_ols.df_inference)?;
            let t_crit_hc1 = student_t_inv_cdf(0.975, c_hc1.df_inference)?;
            let t_crit_nw = student_t_inv_cdf(0.975, c_nw.df_inference)?;

            let est_c = ols.coefficients[3];
            let est_c2 = ols.coefficients[4];

            Ok(TsRepOutcome {
                beta_c: ParamDraw {
                    est: est_c,
                    se_ols: c_ols.std_errors[3],
                    se_hc1: c_hc1.std_errors[3],
                    se_nw: c_nw.std_errors[3],
                    cov_ols: (est_c - TRUE_BETA_C).abs() <= t_crit_ols * c_ols.std_errors[3],
                    cov_hc1: (est_c - TRUE_BETA_C).abs() <= t_crit_hc1 * c_hc1.std_errors[3],
                    cov_nw: (est_c - TRUE_BETA_C).abs() <= t_crit_nw * c_nw.std_errors[3],
                },
                beta_c2: ParamDraw {
                    est: est_c2,
                    se_ols: c_ols.std_errors[4],
                    se_hc1: c_hc1.std_errors[4],
                    se_nw: c_nw.std_errors[4],
                    cov_ols: (est_c2 - TRUE_BETA_C2).abs() <= t_crit_ols * c_ols.std_errors[4],
                    cov_hc1: (est_c2 - TRUE_BETA_C2).abs() <= t_crit_hc1 * c_hc1.std_errors[4],
                    cov_nw: (est_c2 - TRUE_BETA_C2).abs() <= t_crit_nw * c_nw.std_errors[4],
                },
                nw_bw: c_nw.bandwidth_used,
            })
        })?;

        let draws_c: Vec<ParamDraw> = outcomes.iter().map(|o| o.beta_c).collect();
        let draws_c2: Vec<ParamDraw> = outcomes.iter().map(|o| o.beta_c2).collect();
        let nw_bws: Vec<usize> = outcomes.iter().map(|o| o.nw_bw).collect();

        rows.push(Study1aRow {
            t_len,
            beta_c: summarize_ts_param(TRUE_BETA_C, &draws_c, &nw_bws),
            beta_c2: summarize_ts_param(TRUE_BETA_C2, &draws_c2, &nw_bws),
        });
    }

    Ok(rows)
}

fn run_study_1b(n_threads: usize) -> Result<Vec<Study1bRow>> {
    const SAMPLE_SIZES: [usize; 3] = [720, 2_160, 4_380];
    const ALTS: [f64; 6] = [0.0, 0.3, 0.6, 1.2, 2.5, 5.0];
    const N_REPS: usize = 200;
    const BASE_SEED: u64 = 2026_1207;

    let nw_cfg = NeweyWestConfig {
        kernel: KernelType::Bartlett,
        bandwidth: BandwidthSelection::NeweyWest1994Auto,
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        intercept_col: Some(0),
        n_threads: 1,
    };

    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (s_idx, &t_len) in SAMPLE_SIZES.iter().enumerate() {
        let mut rejection_rates = Vec::with_capacity(ALTS.len());
        for (a_idx, &alt_c2) in ALTS.iter().enumerate() {
            let cell_seed = BASE_SEED + (s_idx as u64) * 100_003 + (a_idx as u64) * 7_919;
            let base_rng = Xoshiro256PlusPlus::seed_from_u64(cell_seed);
            let rejects = parallel_map_reps(N_REPS, n_threads, |rep| {
                let mut rng = base_rng.split_stream(rep as u64);
                let (x, y) = simulate_ts_hdd_cdd(&mut rng, t_len, alt_c2)?;
                let ols = solve_ols_qr(&x, &y)?;
                let c_nw = newey_west_hac(
                    &x,
                    &ols.residuals,
                    &ols.coefficients,
                    &ols.xtx_inv,
                    ols.rank as f64,
                    &nw_cfg,
                )?;
                Ok(c_nw.p_values[4] < 0.05)
            })?;
            let rate = rejects.iter().filter(|&&r| r).count() as f64 / (N_REPS as f64);
            rejection_rates.push(rate);
        }
        rows.push(Study1bRow {
            t_len,
            rejection_rates,
        });
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Part 1C: Cross-Sectionally Dependent Climate Panel Monte Carlo
// ---------------------------------------------------------------------------

fn simulate_panel(
    rng: &mut Xoshiro256PlusPlus,
    n_units: usize,
    t_len: usize,
) -> Result<(Matrix, Vec<f64>, PanelIndex)> {
    const BURN_IN: usize = 20;
    const TRUE_INTERCEPT: f64 = 2.0;
    const TRUE_SLOPE: f64 = 1.5;

    let mut f_x = 0.0_f64;
    let mut f_u = 0.0_f64;
    let mut e_unit = vec![0.0_f64; n_units];

    let total_rows = n_units * t_len;
    let mut x_data = Vec::with_capacity(total_rows * 2);
    let mut y = Vec::with_capacity(total_rows);
    let mut unit_ids = Vec::with_capacity(total_rows);
    let mut time_ids = Vec::with_capacity(total_rows);

    for t in 0..(BURN_IN + t_len) {
        f_x = 0.50 * f_x + rng.standard_normal();
        f_u = 0.60 * f_u + rng.standard_normal();
        for (i, e_i) in e_unit.iter_mut().enumerate() {
            let x_it = 0.75 * f_x + 0.65 * rng.standard_normal();
            *e_i = 0.40 * (*e_i) + 0.50 * rng.standard_normal();
            let u_it = 1.20 * f_u + *e_i;
            if t >= BURN_IN {
                x_data.push(1.0);
                x_data.push(x_it);
                y.push(TRUE_INTERCEPT + TRUE_SLOPE * x_it + u_it);
                unit_ids.push(i);
                time_ids.push(t - BURN_IN + 1);
            }
        }
    }

    let x = Matrix::from_row_major(total_rows, 2, x_data)?;
    Ok((x, y, PanelIndex { unit_ids, time_ids }))
}

fn run_study_1c(n_threads: usize) -> Result<Vec<Study1cRow>> {
    const N_UNITS: usize = 50;
    const TRUE_SLOPE: f64 = 1.5;
    const TIME_LENGTHS: [usize; 3] = [12, 24, 60];
    const N_REPS: usize = 200;
    const BASE_SEED: u64 = 2026_1309;

    let dk_cfg = DriscollKraayConfig::default();

    let mut rows = Vec::with_capacity(TIME_LENGTHS.len());
    for (s_idx, &t_len) in TIME_LENGTHS.iter().enumerate() {
        let base_rng = Xoshiro256PlusPlus::seed_from_u64(BASE_SEED + (s_idx as u64) * 52_429);
        let outcomes = parallel_map_reps(N_REPS, n_threads, |rep| {
            let mut rng = base_rng.split_stream(rep as u64);
            let (x, y, panel) = simulate_panel(&mut rng, N_UNITS, t_len)?;
            let ols = solve_ols_qr(&x, &y)?;
            let c_ols = analytic_ols_cov(&ols)?;
            let c_cl = cluster_robust_cov(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel.unit_ids,
                ols.rank as f64,
            )?;
            let c_dk = driscoll_kraay_se(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel,
                ols.rank as f64,
                &dk_cfg,
            )?;

            let est = ols.coefficients[1];
            let t_ols = student_t_inv_cdf(0.975, c_ols.df_inference)?;
            let t_cl = student_t_inv_cdf(0.975, c_cl.df_inference)?;
            let t_dk = student_t_inv_cdf(0.975, c_dk.df_inference)?;

            Ok(PanelRepOutcome {
                est,
                se_ols: c_ols.std_errors[1],
                se_cluster: c_cl.std_errors[1],
                se_dk: c_dk.std_errors[1],
                cov_ols: (est - TRUE_SLOPE).abs() <= t_ols * c_ols.std_errors[1],
                cov_cluster: (est - TRUE_SLOPE).abs() <= t_cl * c_cl.std_errors[1],
                cov_dk: (est - TRUE_SLOPE).abs() <= t_dk * c_dk.std_errors[1],
                dk_bw: c_dk.bandwidth_used,
            })
        })?;

        let r = N_REPS as f64;
        let mean_est = outcomes.iter().map(|o| o.est).sum::<f64>() / r;
        let bias = mean_est - TRUE_SLOPE;
        let rmse = (outcomes
            .iter()
            .map(|o| {
                let d = o.est - TRUE_SLOPE;
                d * d
            })
            .sum::<f64>()
            / r)
            .sqrt();
        let emp_sd = (outcomes
            .iter()
            .map(|o| {
                let d = o.est - mean_est;
                d * d
            })
            .sum::<f64>()
            / (r - 1.0).max(1.0))
        .sqrt();
        let cov_ols = outcomes.iter().filter(|o| o.cov_ols).count() as f64 / r;
        let cov_cluster = outcomes.iter().filter(|o| o.cov_cluster).count() as f64 / r;
        let cov_dk = outcomes.iter().filter(|o| o.cov_dk).count() as f64 / r;

        rows.push(Study1cRow {
            t_len,
            bias,
            rmse,
            emp_sd,
            mean_se_ols: outcomes.iter().map(|o| o.se_ols).sum::<f64>() / r,
            mean_se_cluster: outcomes.iter().map(|o| o.se_cluster).sum::<f64>() / r,
            mean_se_dk: outcomes.iter().map(|o| o.se_dk).sum::<f64>() / r,
            cov_ols,
            cov_cluster,
            cov_dk,
            size_ols: 1.0 - cov_ols,
            size_cluster: 1.0 - cov_cluster,
            size_dk: 1.0 - cov_dk,
            mean_dk_bw: outcomes.iter().map(|o| o.dk_bw as f64).sum::<f64>() / r,
        });
    }

    Ok(rows)
}

// ---------------------------------------------------------------------------
// Part 2A: Real U.S. EIA Form 923 + Form 860 State-Month Panel
// ---------------------------------------------------------------------------

fn resolve_eia_panel_path() -> PathBuf {
    let cwd_candidate = PathBuf::from("benchmarks/data/eia_state_monthly_panel_real.csv");
    if cwd_candidate.exists() {
        return cwd_candidate;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("eia_state_monthly_panel_real.csv")
}

fn run_exercise_2a(n_threads: usize) -> Result<EiaSummary> {
    let path = resolve_eia_panel_path();
    let tbl = read_csv_file(&path)?;
    let n = tbl.rows.len();

    let unit_ids: Vec<usize> = tbl
        .parse_i64_column("unit_id")?
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let time_ids: Vec<usize> = tbl
        .parse_i64_column("time_id")?
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let netgen = tbl.parse_f64_column("netgen_mwh")?;
    let mmbtu = tbl.parse_f64_column("elec_mmbtu")?;
    let summer = tbl.parse_f64_column("summer_cap_mw")?;
    let winter = tbl.parse_f64_column("winter_cap_mw")?;
    let derate = tbl.parse_f64_column("thermal_derate_mw")?;

    let mut x_rows = Vec::with_capacity(n * 4);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        y.push(netgen[i].max(1.0).ln());
        x_rows.push(1.0);
        x_rows.push(mmbtu[i].max(1.0).ln());
        x_rows.push(summer[i].max(1.0).ln());
        x_rows.push(derate[i] / winter[i].max(1.0));
    }
    let x = Matrix::from_row_major(n, 4, x_rows)?;
    let panel = PanelIndex {
        unit_ids: unit_ids.clone(),
        time_ids: time_ids.clone(),
    };

    let mut uniq_units = unit_ids.clone();
    uniq_units.sort_unstable();
    uniq_units.dedup();
    let mut uniq_times = time_ids.clone();
    uniq_times.sort_unstable();
    uniq_times.dedup();

    let ols = solve_ols_qr(&x, &y)?;
    let diag = compute_regression_diagnostics(&ols)?;
    let c_ols = analytic_ols_cov(&ols)?;
    let c_hc3 = white_hc(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        ols.rank as f64,
        WhiteHcType::Hc3,
    )?;
    let c_cl = cluster_robust_cov(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        &unit_ids,
        ols.rank as f64,
    )?;
    let c_2w = two_way_cluster_cov(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        &unit_ids,
        &time_ids,
        ols.rank as f64,
    )?;
    let dk_cfg = DriscollKraayConfig {
        bandwidth: BandwidthSelection::Fixed(2),
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        absorbed_fe_dof: 0,
    };
    let c_dk = driscoll_kraay_se(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        &panel,
        ols.rank as f64,
        &dk_cfg,
    )?;

    // Joint Wald test: H_0: beta_2 = 0 and beta_3 = 0 (capacity and thermal derate jointly zero)
    let r_mat = Matrix::from_row_major(2, 4, vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])?;
    let wald = wald_joint_test(
        &ols.coefficients,
        &c_cl.vcov,
        &r_mat,
        &[0.0, 0.0],
        c_cl.df_inference,
    )?;

    // Freedman-Lane residual permutation test on beta_3 (thermal derate share)
    let perm = permutation_test_freedman_lane_with_threads(&x, &y, 3, 999, 2026_0302, n_threads)?;

    // Multi-quantile Pinball-Loss regression across q = {0.10, 0.50, 0.90}
    let qr_quantiles = vec![0.10, 0.50, 0.90];
    let q_cfg = QuantileConfig {
        quantiles: qr_quantiles.clone(),
        solver: QuantileSolver::FrischNewtonIpm,
        non_crossing: NonCrossingMethod::Rearrangement,
        penalty_lambda: 0.0,
        tol: 1e-10,
        max_iter: 100,
        n_threads: n_threads.min(3),
    };
    let q_fit = QuantileModel::fit_multi(&x, &y, None, &q_cfg)?;
    let mut qr_betas = Vec::with_capacity(qr_quantiles.len());
    let mut qr_ses = Vec::with_capacity(qr_quantiles.len());
    let mut qr_losses = Vec::with_capacity(qr_quantiles.len());
    for fit in &q_fit.fits {
        let cov_q = quantile_sandwich_cov(&x, &y, fit, Some(0))?;
        qr_betas.push(fit.coefficients.clone());
        qr_ses.push(cov_q.std_errors);
        qr_losses.push(fit.pinball_loss);
    }

    Ok(EiaSummary {
        n_obs: n,
        n_units: uniq_units.len(),
        n_periods: uniq_times.len(),
        beta_ols: ols.coefficients,
        se_ols: c_ols.std_errors,
        se_hc3: c_hc3.std_errors,
        se_cluster_state: c_cl.std_errors,
        se_cluster_2way: c_2w.std_errors,
        se_dk: c_dk.std_errors,
        p_cluster_state: c_cl.p_values,
        p_dk: c_dk.p_values,
        r_squared: ols.r_squared,
        adj_r_squared: ols.adj_r_squared,
        durbin_watson: diag.durbin_watson,
        jarque_bera_stat: diag.jarque_bera_stat,
        jarque_bera_p: diag.jarque_bera_p_value,
        wald_f: wald.f_stat,
        wald_p_f: wald.p_value_f,
        wald_chi2: wald.chi2_stat,
        wald_p_chi2: wald.p_value_chi2,
        perm_t: perm.observed_t_stat,
        perm_p: perm.p_value,
        qr_quantiles,
        qr_betas,
        qr_ses,
        qr_losses,
    })
}

// ---------------------------------------------------------------------------
// Part 2B: Hourly Electricity Demand, Quantile Fan, DM Test & CMIP6 Stress
// ---------------------------------------------------------------------------

fn load_hourly_dataset() -> Result<(Vec<HourlyLoadRecord>, &'static str)> {
    let cwd_candidate = PathBuf::from("benchmarks/data/parity.csv");
    if cwd_candidate.exists() {
        return Ok((
            load_hourly_csv(&cwd_candidate)?,
            "benchmarks/data/parity.csv",
        ));
    }
    let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("data")
        .join("parity.csv");
    if manifest_candidate.exists() {
        return Ok((
            load_hourly_csv(&manifest_candidate)?,
            "benchmarks/data/parity.csv",
        ));
    }
    let synth = generate_synthetic_hourly_series(&SyntheticLoadConfig::default())?;
    Ok((synth.records, "generate_synthetic_hourly_series (default)"))
}

fn build_hdd_cdd_matrix(temps_c: &[f64], base_c: f64) -> Result<Matrix> {
    let mut rows = Vec::with_capacity(temps_c.len() * 5);
    for &t in temps_c {
        let h = hdd(t, base_c);
        let c = cdd(t, base_c);
        rows.extend_from_slice(&[1.0, h, h * h, c, c * c]);
    }
    Matrix::from_row_major(temps_c.len(), 5, rows)
}

// ---------------------------------------------------------------------------
// LaTeX Table Printers (booktabs + threeparttable)
// ---------------------------------------------------------------------------

fn print_latex_table_1(rows_1a: &[Study1aRow], rows_1b: &[Study1bRow]) {
    println!("% === BEGIN LATEX TABLE 1 ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Monte Carlo Finite-Sample Performance and Power Under AR(1) Heteroskedastic Errors}}");
    println!("\\label{{tab:mc_size_power}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{rrrrrrrrr}}");
    println!("\\toprule");
    println!("\\multicolumn{{9}}{{l}}{{\\textit{{Panel A: Quadratic CDD Curvature ($\\beta_{{C2}} = 8.5$), $R = 300$ Replications per $T$}}}} \\\\");
    println!("\\midrule");
    println!(
        "$T$ & Bias & RMSE & Emp.\\ SD & OLS Cov. & HC1 Cov. & NW Cov. & NW Size & Mean $L^*$ \\\\"
    );
    println!("\\midrule");
    for row in rows_1a {
        let b = &row.beta_c2;
        println!(
            "{} & {:+.4} & {:.4} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} & {:.1} \\\\",
            row.t_len,
            b.bias,
            b.rmse,
            b.emp_sd,
            b.cov_ols,
            b.cov_hc1,
            b.cov_nw,
            b.size_nw,
            b.mean_nw_bw
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{9}}{{l}}{{\\textit{{Panel B: Empirical Size ($\\beta_{{C2}} = 0$) and Power ($H_0: \\beta_{{C2}} = 0$, $\\alpha = 0.05$, NW Auto HAC, $R = 200$)}}}} \\\\");
    println!("\\midrule");
    println!("$T$ & & & $\\beta_{{C2}}=0.0$ & $0.3$ & $0.6$ & $1.2$ & $2.5$ & $5.0$ \\\\");
    println!("\\midrule");
    for row in rows_1b {
        println!(
            "{} & & & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            row.t_len,
            row.rejection_rates[0],
            row.rejection_rates[1],
            row.rejection_rates[2],
            row.rejection_rates[3],
            row.rejection_rates[4],
            row.rejection_rates[5],
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}");
    println!("\\footnotesize");
    println!("\\item \\textit{{Notes:}} DGP simulates AR(1) weather centered on $18.333^\\circ$C ($65^\\circ$F) with diurnal amplitude $5.5^\\circ$C and load errors $u_t = 0.75 u_{{t-1}} + \\sigma_t \\nu_t$, $\\sigma_t = 180\\sqrt{{1-0.75^2}}(1 + 0.04\\,\\mathrm{{CDD}}_t)$. Nominal CI coverage is $0.950$; nominal size is $0.050$. NW uses Bartlett kernel with Newey--West (1994) automatic bandwidth $L^*$ and finite-sample DOF scaling $T/(T-r)$.");
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!("% === END LATEX TABLE 1 ===");
}

fn print_latex_table_2(eia: &EiaSummary) {
    let labels = [
        "Intercept",
        "$\\ln(\\mathrm{Elec\\_MMBtu})$",
        "$\\ln(\\mathrm{SummerCap})$",
        "Thermal Derate Share",
    ];
    println!("% === BEGIN LATEX TABLE 2 ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!(
        "\\caption{{U.S.\\ EIA Form 923/860 State-Month Panel ($N = {}$, $T = {}$, $n = {}$): Dependent Variable $\\ln(\\mathrm{{NetGen}}_{{it}})$}}",
        eia.n_units, eia.n_periods, eia.n_obs
    );
    println!("\\label{{tab:eia_panel}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lcccc}}");
    println!("\\toprule");
    println!("Regressor & OLS & QR ($q=0.10$) & QR ($q=0.50$) & QR ($q=0.90$) \\\\");
    println!("\\midrule");
    for (j, label) in labels.iter().enumerate() {
        println!(
            "{} & {:.4} & {:.4} & {:.4} & {:.4} \\\\",
            label, eia.beta_ols[j], eia.qr_betas[0][j], eia.qr_betas[1][j], eia.qr_betas[2][j]
        );
        println!(
            "\\quad [OLS / QR SE] & ({:.4}) & ({:.4}) & ({:.4}) & ({:.4}) \\\\",
            eia.se_ols[j], eia.qr_ses[0][j], eia.qr_ses[1][j], eia.qr_ses[2][j]
        );
        println!(
            "\\quad [HC3 / 1-Way Cl.] & ({:.4} / {:.4}) & --- & --- & --- \\\\",
            eia.se_hc3[j], eia.se_cluster_state[j]
        );
        println!(
            "\\quad [2-Way Cl. / DK ($L=2$)] & ({:.4} / {:.4}) & --- & --- & --- \\\\",
            eia.se_cluster_2way[j], eia.se_dk[j]
        );
    }
    println!("\\midrule");
    println!(
        "$R^2$ / Adj.\\ $R^2$ & {:.4} / {:.4} & --- & --- & --- \\\\",
        eia.r_squared, eia.adj_r_squared
    );
    println!(
        "Mean Pinball Loss & --- & {:.4} & {:.4} & {:.4} \\\\",
        eia.qr_losses[0], eia.qr_losses[1], eia.qr_losses[2]
    );
    println!(
        "Joint Wald $F$ ($\\beta_2=\\beta_3=0$) & {:.3} ($p={:.4}$) & --- & --- & --- \\\\",
        eia.wald_f, eia.wald_p_f
    );
    println!(
        "Freedman--Lane Perm.\\ ($\\beta_3=0$) & $t={:.3}$ ($p={:.4}$) & --- & --- & --- \\\\",
        eia.perm_t, eia.perm_p
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}");
    println!("\\footnotesize");
    println!("\\item \\textit{{Notes:}} Source: real U.S.\\ EIA Form 923 (2026 monthly schedules 1--5) merged with Form 860 Schedule 3 operable generator capacity. QR standard errors use Bofinger/Hall--Sheather kernel-density sandwich covariance; DK uses Hoechle (2007) finite-sample adjustment with fixed lag $L=2$ (note: small $T={}$ warrants interpreting DK asymptotics cautiously alongside state-clustered SEs).", eia.n_periods);
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!("% === END LATEX TABLE 2 ===");
}

fn print_latex_table_3(report: &loadfcst_core::climate::ClimateStressReport, n_draws: usize) {
    println!("% === BEGIN LATEX TABLE 3 ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{CMIP6 Extreme-Heat Electricity Demand Stress Projections (Penalized Cubic B-Spline, {} Krinsky--Robb HAC Draws)}}", n_draws);
    println!("\\label{{tab:cmip6_stress}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lccccc}}");
    println!("\\toprule");
    println!("Scenario & $\\overline{{\\Delta T}}$ ($^\\circ$C) & $\\Delta E$ (\\%) & $\\Delta L_{{\\max}}$ (MW) & $\\Delta Q_{{0.99}}$ (MW) & $+N_{{\\mathrm{{exc}}}}$ (hrs) \\\\");
    println!("\\midrule");
    for imp in &report.impacts {
        let name_esc = imp.scenario_name.replace('_', "\\_");
        println!(
            "{} & {:+.2} & {:+.2} & {:+.1} & {:+.1} & {:+} \\\\",
            name_esc,
            imp.realized_mean_delta_c,
            imp.delta_energy_pct.estimate,
            imp.delta_peak_mw.estimate,
            imp.delta_q99_mw.estimate,
            imp.delta_exceedance_hours,
        );
        println!(
            "\\quad [95\\% HAC CI] & --- & [{:+.2}, {:+.2}] & [{:+.1}, {:+.1}] & [{:+.1}, {:+.1}] & ({} tot.) \\\\",
            imp.delta_energy_pct.ci_lower,
            imp.delta_energy_pct.ci_upper,
            imp.delta_peak_mw.ci_lower,
            imp.delta_peak_mw.ci_upper,
            imp.delta_q99_mw.ci_lower,
            imp.delta_q99_mw.ci_upper,
            imp.exceedance_hours,
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}");
    println!("\\footnotesize");
    println!(
        "\\item \\textit{{Notes:}} Baseline energy = {:.1} GWh; baseline peak = {:.1} MW; capacity exceedance threshold = {:.1} MW (empirical 99th percentile, {} baseline hours). Projections apply $C^1$ linear boundary extrapolation beyond historical temperature support and hold building stock and AC penetration fixed.",
        report.baseline_energy_mwh / 1_000.0,
        report.baseline_peak_mw,
        report.capacity_threshold_mw,
        report.baseline_exceedance_hours,
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!("% === END LATEX TABLE 3 ===");
}

// ---------------------------------------------------------------------------
// Main orchestration
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let t0 = Instant::now();
    let n_threads = detect_threads();
    println!("================================================================================");
    println!("loadfcst-rs — Worked PhD Empirical Replication & Monte Carlo Size/Power Study");
    println!("Threads detected: {n_threads} | Pure base Rust (zero external crates)");
    println!("================================================================================");
    println!();

    // -----------------------------------------------------------------------
    // PART 1A: Time-series Monte Carlo finite-sample size, bias, RMSE, coverage
    // -----------------------------------------------------------------------
    let t_1a = Instant::now();
    let rows_1a = run_study_1a(n_threads)?;
    println!(
        "[Part 1A] Time-Series Quadratic HDD/CDD Monte Carlo (AR(1) phi=0.75, hetero errors, R=300, {:.2}s)",
        t_1a.elapsed().as_secs_f64()
    );
    println!("  beta_C = 140.0 (linear cooling slope):");
    println!(
        "  {:>6} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "T", "Bias", "RMSE", "EmpSD", "SE_OLS", "SE_HC1", "SE_NW", "Cov_OLS", "Cov_NW"
    );
    for row in &rows_1a {
        let s = &row.beta_c;
        println!(
            "  {:>6} {:>+9.4} {:>9.4} {:>9.4} {:>8.4} {:>8.4} {:>8.4} {:>8.3} {:>8.3}",
            row.t_len,
            s.bias,
            s.rmse,
            s.emp_sd,
            s.mean_se_ols,
            s.mean_se_hc1,
            s.mean_se_nw,
            s.cov_ols,
            s.cov_nw
        );
    }
    println!();
    println!("  beta_C2 = 8.5 (convex cooling curvature):");
    println!(
        "  {:>6} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "T",
        "Bias",
        "RMSE",
        "EmpSD",
        "SE_OLS",
        "SE_HC1",
        "SE_NW",
        "Cov_OLS",
        "Cov_HC1",
        "Cov_NW",
        "AvgL*"
    );
    for row in &rows_1a {
        let s = &row.beta_c2;
        println!(
            "  {:>6} {:>+9.4} {:>9.4} {:>9.4} {:>8.4} {:>8.4} {:>8.4} {:>8.3} {:>8.3} {:>8.3} {:>7.2}",
            row.t_len,
            s.bias,
            s.rmse,
            s.emp_sd,
            s.mean_se_ols,
            s.mean_se_hc1,
            s.mean_se_nw,
            s.cov_ols,
            s.cov_hc1,
            s.cov_nw,
            s.mean_nw_bw
        );
    }
    println!(
        "  Empirical rejection size at nominal alpha=0.05 (beta_C2=8.5, T={}): OLS={:.3}, HC1={:.3}, NW={:.3}",
        rows_1a[rows_1a.len() - 1].t_len,
        rows_1a[rows_1a.len() - 1].beta_c2.size_ols,
        rows_1a[rows_1a.len() - 1].beta_c2.size_hc1,
        rows_1a[rows_1a.len() - 1].beta_c2.size_nw,
    );
    println!();

    // -----------------------------------------------------------------------
    // PART 1B: Finite-sample power curve for H_0: beta_C2 = 0
    // -----------------------------------------------------------------------
    let t_1b = Instant::now();
    let rows_1b = run_study_1b(n_threads)?;
    println!(
        "[Part 1B] Power Curve: H_0: beta_C2 = 0 (alpha=0.05, NW-1994 Auto HAC, R=200, {:.2}s)",
        t_1b.elapsed().as_secs_f64()
    );
    println!(
        "  {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "T", "0.0(sz)", "0.3", "0.6", "1.2", "2.5", "5.0"
    );
    for row in &rows_1b {
        println!(
            "  {:>6} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
            row.t_len,
            row.rejection_rates[0],
            row.rejection_rates[1],
            row.rejection_rates[2],
            row.rejection_rates[3],
            row.rejection_rates[4],
            row.rejection_rates[5],
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // PART 1C: Cross-sectionally dependent climate panel (Driscoll-Kraay)
    // -----------------------------------------------------------------------
    let t_1c = Instant::now();
    let rows_1c = run_study_1c(n_threads)?;
    println!(
        "[Part 1C] Cross-Sectionally Dependent Panel MC (N=50, beta=1.50, R=200, {:.2}s)",
        t_1c.elapsed().as_secs_f64()
    );
    println!(
        "  {:>4} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "T",
        "Bias",
        "RMSE",
        "EmpSD",
        "SE_OLS",
        "SE_Cl",
        "SE_DK",
        "Cov_OLS",
        "Cov_Cl",
        "Cov_DK",
        "AvgL"
    );
    for row in &rows_1c {
        println!(
            "  {:>4} {:>+8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.3} {:>8.3} {:>8.3} {:>7.2}",
            row.t_len,
            row.bias,
            row.rmse,
            row.emp_sd,
            row.mean_se_ols,
            row.mean_se_cluster,
            row.mean_se_dk,
            row.cov_ols,
            row.cov_cluster,
            row.cov_dk,
            row.mean_dk_bw,
        );
    }
    let last_1c = &rows_1c[rows_1c.len() - 1];
    println!(
        "  Empirical rejection size at nominal alpha=0.05 (T={}): OLS={:.3}, StateCl={:.3}, DK={:.3}",
        last_1c.t_len, last_1c.size_ols, last_1c.size_cluster, last_1c.size_dk
    );
    println!();

    // -----------------------------------------------------------------------
    // PART 2A: Real U.S. EIA Form 923 + Form 860 State-Month Panel
    // -----------------------------------------------------------------------
    let t_2a = Instant::now();
    let eia = run_exercise_2a(n_threads)?;
    println!(
        "[Part 2A] Real U.S. EIA Form 923/860 Panel (N={} states x T={} months = {}, {:.2}s)",
        eia.n_units,
        eia.n_periods,
        eia.n_obs,
        t_2a.elapsed().as_secs_f64()
    );
    let names = [
        "Intercept",
        "ln(Elec_MMBtu)",
        "ln(SummerCap)",
        "ThermalDerateShare",
    ];
    println!(
        "  R^2={:.5}, Adj R^2={:.5}, DW={:.4}, JB={:.3} (p={:.4e})",
        eia.r_squared,
        eia.adj_r_squared,
        eia.durbin_watson,
        eia.jarque_bera_stat,
        eia.jarque_bera_p
    );
    println!(
        "  {:>20} {:>10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "Regressor", "Beta_OLS", "SE_OLS", "SE_HC3", "SE_1WCl", "SE_2WCl", "SE_DK2", "p_DK2"
    );
    for (j, name) in names.iter().enumerate() {
        println!(
            "  {:>20} {:>+10.5} {:>9.5} {:>9.5} {:>9.5} {:>9.5} {:>9.5} {:>9.4e}",
            name,
            eia.beta_ols[j],
            eia.se_ols[j],
            eia.se_hc3[j],
            eia.se_cluster_state[j],
            eia.se_cluster_2way[j],
            eia.se_dk[j],
            eia.p_dk[j]
        );
    }
    println!(
        "  1-Way State Cluster p-values: ln(MMBtu)={:.4e}, ln(SummerCap)={:.4e}, DerateShare={:.4e}",
        eia.p_cluster_state[1], eia.p_cluster_state[2], eia.p_cluster_state[3]
    );
    println!(
        "  Joint Wald Test H_0:(beta_2=0, beta_3=0) [State Cluster]: F={:.4} (p={:.4e}), chi2={:.4} (p={:.4e})",
        eia.wald_f, eia.wald_p_f, eia.wald_chi2, eia.wald_p_chi2
    );
    println!(
        "  Freedman-Lane Permutation Test H_0:(beta_3=0, B=999): t_obs={:.4}, p_exact={:.4}",
        eia.perm_t, eia.perm_p
    );
    println!("  Multi-Quantile Pinball Regression (Frisch-Newton IPM, Bofinger Sandwich SE):");
    for (m, &q) in eia.qr_quantiles.iter().enumerate() {
        println!(
            "    q={:.2}: PL={:.5} | ln(MMBtu)={:+.4} ({:.4}) | ln(Cap)={:+.4} ({:.4}) | Derate={:+.4} ({:.4})",
            q,
            eia.qr_losses[m],
            eia.qr_betas[m][1],
            eia.qr_ses[m][1],
            eia.qr_betas[m][2],
            eia.qr_ses[m][2],
            eia.qr_betas[m][3],
            eia.qr_ses[m][3],
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // PART 2B: Hourly Electricity Demand, Quantile Fan, DM Test & CMIP6 Stress
    // -----------------------------------------------------------------------
    let t_2b = Instant::now();
    let (records, data_src) = load_hourly_dataset()?;
    let n_hr = records.len();
    let y_hr: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps_hr: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

    let hac_24 = NeweyWestConfig {
        kernel: KernelType::Bartlett,
        bandwidth: BandwidthSelection::Fixed(24),
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        intercept_col: Some(0),
        n_threads,
    };

    // 1. Tao Hong (2014) 285-column vanilla benchmark
    let th_cfg = TaoHongConfig {
        hac_config: Some(hac_24),
        ..TaoHongConfig::default()
    };
    let th_fit = TaoHongModel::fit_with_threads(&records, &th_cfg, n_threads)?;

    // 2. Quadratic HDD/CDD
    let hdd_cfg = HddCddConfig {
        hac_config: Some(hac_24),
        ..HddCddConfig::default()
    };
    let hdd_fit = fit_hdd_cdd(&y_hr, &temps_hr, None, &hdd_cfg)?;

    // 3. Deschenes & Greenstone (2011) 9-bin temperature response
    let bin_cfg = TemperatureBinConfig {
        hac_config: Some(hac_24),
        ..TemperatureBinConfig::default()
    };
    let bin_fit = fit_temperature_bins(&y_hr, &temps_hr, None, None, &bin_cfg)?;

    // 4. Penalized cubic B-spline (REML + exact f''^2 penalty + LinearBoundary)
    let sp_cfg = PenalizedSplineConfig {
        degree: 3,
        knots: KnotPlacement::Quantile(8),
        extrapolation: SplineExtrapolation::LinearBoundary,
        identifiability: SplineIdentifiability::SumToZero,
        penalty_type: PenaltyType::IntegratedSecondDerivative,
        smoothing: SmoothingSelection::Reml,
        reference_temp_c: 18.0,
        hac_config: Some(hac_24),
    };
    let sp_fit = fit_penalized_spline(&y_hr, &temps_hr, None, &sp_cfg)?;
    let grid_c = [
        -5.0, 0.0, 5.0, 10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0,
    ];
    let sp_curve = evaluate_spline_response_curve(&sp_fit, &grid_c, true)?;

    // 5. 19-quantile Pinball-Loss fan + 90% PI Winkler score
    let x_hdd_all = build_hdd_cdd_matrix(&temps_hr, STANDARD_DEGREE_DAY_BASE_C)?;
    let q_fan_cfg = QuantileConfig {
        n_threads,
        ..QuantileConfig::default()
    };
    let q_fan = QuantileModel::fit_multi(&x_hdd_all, &y_hr, None, &q_fan_cfg)?;
    let q_fcst = QuantileModel::predict(&q_fan, &x_hdd_all)?;
    let winkler_90 = q_fcst.evaluate_winkler(&y_hr, 0, 18, 0.10)?;

    // 6. Out-of-sample holdout comparison (first 7,200 hrs train, last 1,560 hrs test) + DM/HLN
    let split = 7_200_usize.min(n_hr.saturating_sub(240));
    let train_rec = &records[..split];
    let test_rec = &records[split..];
    let y_test: Vec<f64> = test_rec.iter().map(|r| r.load_mw).collect();
    let th_train_cfg = TaoHongConfig {
        hac_config: None,
        ..TaoHongConfig::default()
    };
    let th_tr = TaoHongModel::fit_with_threads(train_rec, &th_train_cfg, n_threads)?;
    let th_pred = TaoHongModel::predict(&th_tr, &train_rec[split.saturating_sub(48)..], test_rec)?;
    let th_oos = compute_forecast_metrics(&y_test, &th_pred)?;

    let y_tr: Vec<f64> = train_rec.iter().map(|r| r.load_mw).collect();
    let t_tr: Vec<f64> = train_rec.iter().map(|r| r.temp_c).collect();
    let t_te: Vec<f64> = test_rec.iter().map(|r| r.temp_c).collect();
    let x_tr_hdd = build_hdd_cdd_matrix(&t_tr, STANDARD_DEGREE_DAY_BASE_C)?;
    let x_te_hdd = build_hdd_cdd_matrix(&t_te, STANDARD_DEGREE_DAY_BASE_C)?;
    let hdd_tr = solve_ols_qr(&x_tr_hdd, &y_tr)?;
    let hdd_pred = x_te_hdd.matvec(&hdd_tr.coefficients)?;
    let hdd_oos = compute_forecast_metrics(&y_test, &hdd_pred)?;

    let e_th: Vec<f64> = y_test
        .iter()
        .zip(th_pred.iter())
        .map(|(&a, &p)| a - p)
        .collect();
    let e_hdd: Vec<f64> = y_test
        .iter()
        .zip(hdd_pred.iter())
        .map(|(&a, &p)| a - p)
        .collect();
    let dm_sq = diebold_mariano_test(&e_th, &e_hdd, DieboldMarianoLoss::SquaredError, 24, None)?;
    let dm_abs = diebold_mariano_test(&e_th, &e_hdd, DieboldMarianoLoss::AbsoluteError, 24, None)?;

    // 7. CMIP6 extreme-heat stress projections (core 3 + extreme right-tail x1.40)
    let hot_p90 = empirical_quantile_type7(&temps_hr, 0.90)?;
    let mut scenarios = Cmip6Scenario::core_three_scenarios();
    scenarios.push(Cmip6Scenario {
        name: "Extreme-Heat +4.0C (x1.40 tail)".to_string(),
        ssp_code: "SSP5-8.5".to_string(),
        nominal_delta_c: 4.0,
        transform: WarmingTransform::LocationScaleExtreme {
            mean_shift_c: 4.0,
            upper_tail_scale: 1.40,
            hot_threshold_c: hot_p90,
        },
    });
    const N_KR_DRAWS: usize = 500;
    let stress_cfg = StressTestConfig {
        scenarios,
        uncertainty: UncertaintyMethod::ParametricHacDraws {
            n_draws: N_KR_DRAWS,
        },
        confidence_level: 0.95,
        seed: 2026_1228,
        capacity_threshold_mw: None,
        n_threads,
    };
    let stress = run_climate_stress_test(
        &records,
        StressResponseModel::PenalizedSpline(&sp_fit),
        &stress_cfg,
    )?;

    println!(
        "[Part 2B] Hourly Electricity Demand & Climate Stress ({data_src}, n={n_hr}, {:.2}s)",
        t_2b.elapsed().as_secs_f64()
    );
    println!(
        "  Tao Hong (p={}): R^2={:.6}, RMSE={:.2} MW, MAPE={:.3}%, DW={:.4}, AR(1)={:.4}, AIC={:.1}, BIC={:.1}, JB={:.2}",
        th_fit.design.n_features,
        th_fit.ols.r_squared,
        th_fit.in_sample_metrics.rmse,
        th_fit.in_sample_metrics.mape_pct,
        th_fit.diagnostics.durbin_watson,
        th_fit.diagnostics.resid_ar1,
        th_fit.diagnostics.aic,
        th_fit.diagnostics.bic,
        th_fit.diagnostics.jarque_bera_stat,
    );
    println!(
        "  Quadratic HDD/CDD (65F={:.4}C): R^2={:.5}, beta_H={:.2}, beta_H2={:.3}, beta_C={:.2}, beta_C2={:.3}",
        hdd_fit.config.base_heat_c,
        hdd_fit.ols.r_squared,
        hdd_fit.hdd_slope,
        hdd_fit.hdd_quad.unwrap_or(0.0),
        hdd_fit.cdd_slope,
        hdd_fit.cdd_quad.unwrap_or(0.0),
    );
    println!(
        "  Temperature Bins (ref [15,20)C): R^2={:.5} | <0C={:+.1} MW | [25,30)C={:+.1} MW | [30,35)C={:+.1} MW | >=35C={:+.1} MW",
        bin_fit.ols.r_squared,
        bin_fit.bin_estimates[0].estimate,
        bin_fit.bin_estimates[6].estimate,
        bin_fit.bin_estimates[7].estimate,
        bin_fit.bin_estimates[8].estimate,
    );
    println!(
        "  Penalized Cubic B-Spline (REML): lambda*={:.4}, EDF={:.3}, sqrt(sigma^2)={:.2} MW",
        sp_fit.lambda,
        sp_fit.edf_total,
        sp_fit.sigma2.sqrt(),
    );
    let pt_0 = &sp_curve[1];
    let pt_30 = &sp_curve[8];
    let pt_35 = &sp_curve[9];
    let pt_40 = &sp_curve[10];
    println!(
        "    Relative response f(T)-f(18C): 0C={:+.1} MW | 30C={:+.1} MW | 35C={:+.1} MW [CI {:.1}, {:.1}] | 40C(extrap)={:+.1} MW",
        pt_0.response,
        pt_30.response,
        pt_35.response,
        pt_35.ci_lower_95,
        pt_35.ci_upper_95,
        pt_40.response,
    );
    println!(
        "  19-Quantile Pinball Fan (q=0.05..0.95): MeanPL={:.4}, CRPS~={:.4}, CrossingsFixed={}, 90% PI Cov={:.3}, Width={:.1} MW, Winkler={:.1}",
        q_fan.in_sample_pinball.mean_pinball_loss,
        q_fan.in_sample_pinball.crps_approx,
        q_fan.raw_crossing_count,
        winkler_90.empirical_coverage,
        winkler_90.mean_width,
        winkler_90.winkler_score,
    );
    println!(
        "  OOS Holdout (train={split}, test={}): TaoHong RMSE={:.2} MW (MAPE={:.3}%) vs HDD/CDD RMSE={:.2} MW (MAPE={:.3}%)",
        n_hr - split,
        th_oos.rmse,
        th_oos.mape_pct,
        hdd_oos.rmse,
        hdd_oos.mape_pct,
    );
    println!(
        "  Diebold-Mariano / HLN (h=24, L={}): MSE diff={:.1}, HLN={:.3} (p={:.4e}) | MAE diff={:.1}, HLN={:.3} (p={:.4e})",
        dm_sq.bandwidth,
        dm_sq.mean_diff,
        dm_sq.hln_stat,
        dm_sq.p_value,
        dm_abs.mean_diff,
        dm_abs.hln_stat,
        dm_abs.p_value,
    );
    println!(
        "  CMIP6 Stress (baseline E={:.1} GWh, Peak={:.1} MW, cap_p99={:.1} MW, hot_p90={:.2}C, {} baseline exc hrs):",
        stress.baseline_energy_mwh / 1_000.0,
        stress.baseline_peak_mw,
        stress.capacity_threshold_mw,
        hot_p90,
        stress.baseline_exceedance_hours,
    );
    for imp in &stress.impacts {
        println!(
            "    {:<34} dE={:+.2}% [{:+.2}, {:+.2}] | dPeak={:+.1} MW [{:+.1}, {:+.1}] | +exc={} hrs",
            imp.scenario_name,
            imp.delta_energy_pct.estimate,
            imp.delta_energy_pct.ci_lower,
            imp.delta_energy_pct.ci_upper,
            imp.delta_peak_mw.estimate,
            imp.delta_peak_mw.ci_lower,
            imp.delta_peak_mw.ci_upper,
            imp.delta_exceedance_hours,
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // PART 3: Publication-ready LaTeX tables
    // -----------------------------------------------------------------------
    println!("[Part 3] Publication-Ready LaTeX Tables (booktabs + threeparttable)");
    println!();
    print_latex_table_1(&rows_1a, &rows_1b);
    println!();
    print_latex_table_2(&eia);
    println!();
    print_latex_table_3(&stress, N_KR_DRAWS);
    println!();

    println!(
        "Total runtime: {:.2}s | Status: COMPLETE",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
