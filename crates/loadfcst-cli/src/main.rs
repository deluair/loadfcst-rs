//! Zero-dependency production CLI for `loadfcst-rs`.
//!
//! Supports `estimate`, `parity`, `bench`, `demo`, plus direct single-model commands
//! (`tao-hong`, `spline`, `temp-bins`, `hdd-cdd`, `dshw`, `quantile`, `climate-stress`,
//! `backtest`, `info`).

#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use loadfcst_core::backtest::{run_rolling_backtest, BacktestConfig, BacktestWindow};
use loadfcst_core::calendar::{cdd, hdd, STANDARD_DEGREE_DAY_BASE_C};
use loadfcst_core::climate::{
    run_climate_stress_test, Cmip6Scenario, StressResponseModel, StressTestConfig,
    UncertaintyMethod,
};
use loadfcst_core::cov::{
    analytic_ols_cov, cluster_robust_cov, compute_regression_diagnostics, driscoll_kraay_se,
    newey_west_hac, permutation_test_freedman_lane_with_threads, two_way_cluster_cov, white_hc,
    wild_bootstrap_cov_with_threads, BandwidthSelection, DriscollKraayConfig, KernelType,
    NeweyWestConfig, PanelIndex, SmallSampleCorrection, WhiteHcType,
};
use loadfcst_core::dshw::{DshwConfig, DshwModel, DshwParams, DshwSeasonality};
use loadfcst_core::io::{
    load_daily_csv, load_hourly_csv, read_csv_file, DailyClimateLoadRecord, HourlyLoadRecord,
    JsonValue, StreamingCsvReader,
};
use loadfcst_core::linalg::{
    available_threads, empirical_quantile_type7, resolve_thread_count, solve_ols_qr, Matrix,
};
use loadfcst_core::metrics::compute_forecast_metrics;
use loadfcst_core::quantile::{NonCrossingMethod, QuantileConfig, QuantileModel, QuantileSolver};
use loadfcst_core::rng::{generate_synthetic_hourly_series, SyntheticLoadConfig};
use loadfcst_core::spline::{
    evaluate_spline_response_curve, fit_hdd_cdd, fit_penalized_spline, fit_temperature_bins,
    HddCddConfig, KnotPlacement, PenalizedSplineConfig, PenaltyType, SmoothingSelection,
    SplineExtrapolation, SplineIdentifiability, TemperatureBinConfig,
};
use loadfcst_core::tao_hong::{TaoHongConfig, TaoHongModel};
use loadfcst_core::{LoadfcstError, Result};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn find_flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    let eq_prefix = format!("{flag}=");
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&eq_prefix) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize> {
    match find_flag_value(args, flag) {
        Some(raw) => raw.parse().map_err(|_| LoadfcstError::InvalidParameter {
            name: flag.to_string(),
            reason: format!("expected non-negative integer, got '{raw}'"),
        }),
        None => Ok(default),
    }
}

fn write_json_output(args: &[String], doc: &JsonValue, print_stdout: bool) -> Result<()> {
    let pretty = doc.to_pretty_string();
    if let Some(out_path) = find_flag_value(args, "--output") {
        let p = Path::new(&out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, format!("{pretty}\n"))?;
    }
    if print_stdout {
        println!("{pretty}");
    }
    Ok(())
}

fn json_f64_arr(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

/// Auto-detected input dataset type for unified `estimate`, `parity`, and `bench` commands.
enum LoadedDataset {
    Hourly {
        source: String,
        records: Vec<HourlyLoadRecord>,
    },
    EiaPanel {
        source: String,
        x: Matrix,
        y: Vec<f64>,
        panel: PanelIndex,
    },
    Daily {
        source: String,
        records: Vec<DailyClimateLoadRecord>,
    },
}

fn load_eia_panel_csv(path: &Path) -> Result<(Matrix, Vec<f64>, PanelIndex)> {
    let tbl = read_csv_file(path)?;
    let unit_ids: Vec<usize> = tbl
        .parse_i64_column("unit_id")?
        .into_iter()
        .map(|v| v.max(0) as usize)
        .collect();
    let time_ids: Vec<usize> = tbl
        .parse_i64_column("time_id")?
        .into_iter()
        .map(|v| v.max(0) as usize)
        .collect();
    let netgen = tbl.parse_f64_column("netgen_mwh")?;
    let mmbtu = tbl.parse_f64_column("elec_mmbtu")?;
    let summer = tbl.parse_f64_column("summer_cap_mw")?;
    let winter = tbl.parse_f64_column("winter_cap_mw")?;
    let derate = tbl.parse_f64_column("thermal_derate_mw")?;

    let n = tbl.rows.len();
    let mut x = Matrix::zeros(n, 4)?;
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        y.push(netgen[i].max(1.0).ln());
        x.set(i, 0, 1.0)?;
        x.set(i, 1, mmbtu[i].max(1.0).ln())?;
        x.set(i, 2, summer[i].max(1.0).ln())?;
        x.set(i, 3, derate[i] / winter[i].max(1.0))?;
    }
    Ok((x, y, PanelIndex { unit_ids, time_ids }))
}

fn detect_and_load_input(args: &[String], default_synthetic_hours: usize) -> Result<LoadedDataset> {
    let Some(path_str) = find_flag_value(args, "--input") else {
        let n_hours = parse_usize_flag(args, "--synthetic", default_synthetic_hours)?;
        let cfg = SyntheticLoadConfig {
            n_hours,
            ..SyntheticLoadConfig::default()
        };
        let records = generate_synthetic_hourly_series(&cfg)?.records;
        return Ok(LoadedDataset::Hourly {
            source: format!("synthetic:{n_hours}h"),
            records,
        });
    };

    let path = Path::new(&path_str);
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let csv = StreamingCsvReader::new(reader)?;
    let headers: Vec<String> = csv.headers().to_vec();
    let has_any = |aliases: &[&str]| -> bool {
        aliases
            .iter()
            .any(|alias| headers.iter().any(|h| h.trim().eq_ignore_ascii_case(alias)))
    };

    if has_any(&["netgen_mwh"]) && has_any(&["elec_mmbtu"]) && has_any(&["unit_id"]) {
        let (x, y, panel) = load_eia_panel_csv(path)?;
        return Ok(LoadedDataset::EiaPanel {
            source: path_str,
            x,
            y,
            panel,
        });
    }

    if has_any(&["load_mw", "load", "demand_mw", "demand"])
        && has_any(&[
            "temp_c",
            "temp_f",
            "temperature_c",
            "temperature_f",
            "dry_bulb_c",
            "dry_bulb_f",
        ])
        && (has_any(&["hour"]) || has_any(&["timestamp", "datetime", "date_time"]))
    {
        let records = load_hourly_csv(path)?;
        return Ok(LoadedDataset::Hourly {
            source: path_str,
            records,
        });
    }

    if has_any(&["date", "timestamp", "day_date"])
        && has_any(&["load", "load_mwh", "load_mw", "demand_mwh", "demand"])
        && has_any(&["temp_mean_c", "temp_mean_f", "temp_c", "tavg_c", "tavg_f"])
    {
        let records = load_daily_csv(path)?;
        return Ok(LoadedDataset::Daily {
            source: path_str,
            records,
        });
    }

    // Fallback to hourly CSV loader to surface descriptive schema error.
    let records = load_hourly_csv(path)?;
    Ok(LoadedDataset::Hourly {
        source: path_str,
        records,
    })
}

fn load_hourly_from_args(
    args: &[String],
    default_synthetic_hours: usize,
) -> Result<Vec<HourlyLoadRecord>> {
    if let Some(path) = find_flag_value(args, "--input") {
        return load_hourly_csv(Path::new(&path));
    }
    let n_hours = parse_usize_flag(args, "--synthetic", default_synthetic_hours)?;
    let cfg = SyntheticLoadConfig {
        n_hours,
        ..SyntheticLoadConfig::default()
    };
    Ok(generate_synthetic_hourly_series(&cfg)?.records)
}

fn build_hdd_cdd_quad_matrix(temps: &[f64]) -> Result<Matrix> {
    let n = temps.len();
    let mut x = Matrix::zeros(n, 5)?;
    let data = x.as_mut_slice();
    let base = STANDARD_DEGREE_DAY_BASE_C;
    for (r, &t) in temps.iter().enumerate() {
        let h = hdd(t, base);
        let c = cdd(t, base);
        let row = &mut data[r * 5..(r + 1) * 5];
        row[0] = 1.0;
        row[1] = h;
        row[2] = h * h;
        row[3] = c;
        row[4] = c * c;
    }
    Ok(x)
}

fn run(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];
    let as_json = has_flag(rest, "--json");

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("loadfcst {VERSION}");
            Ok(())
        }
        "info" => {
            print_info(rest, as_json)?;
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest, as_json),
        "tao-hong" => cmd_tao_hong(rest, as_json),
        "spline" => cmd_spline(rest, as_json),
        "temp-bins" => cmd_temp_bins(rest, as_json),
        "hdd-cdd" => cmd_hdd_cdd(rest, as_json),
        "dshw" => cmd_dshw(rest, as_json),
        "quantile" => cmd_quantile(rest, as_json),
        "climate-stress" => cmd_climate_stress(rest, as_json),
        "backtest" => cmd_backtest(rest, as_json),
        unknown => Err(LoadfcstError::InvalidParameter {
            name: "command".to_string(),
            reason: format!("unknown subcommand '{unknown}' (run 'loadfcst --help' for usage)"),
        }),
    }
}

/// `loadfcst estimate --input <csv> --output <json> [--threads N]`
fn cmd_estimate(args: &[String]) -> Result<()> {
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let t_load0 = Instant::now();
    let dataset = detect_and_load_input(args, 8_760)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1_000.0;

    let t_est0 = Instant::now();
    let doc = match dataset {
        LoadedDataset::Hourly { source, records } => {
            let n_obs = records.len();
            let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
            let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

            // 1. Tao Hong (2014) Vanilla benchmark + Newey-West HAC (L = 24)
            let t_th0 = Instant::now();
            let th_cfg = TaoHongConfig {
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..TaoHongConfig::default()
            };
            let th_fit = TaoHongModel::fit_with_threads(&records, &th_cfg, threads)?;
            let th_ms = t_th0.elapsed().as_secs_f64() * 1_000.0;

            // 2. Penalized Cubic B-Spline (REML) + Newey-West HAC
            let t_sp0 = Instant::now();
            let sp_cfg = PenalizedSplineConfig {
                knots: KnotPlacement::Quantile(8),
                smoothing: SmoothingSelection::Reml,
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..PenalizedSplineConfig::default()
            };
            let sp_fit = fit_penalized_spline(&y, &temps, None, &sp_cfg)?;
            let eval_grid = [
                -5.0, 0.0, 5.0, 10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0,
            ];
            let sp_curve = evaluate_spline_response_curve(&sp_fit, &eval_grid, true)?;
            let sp_ms = t_sp0.elapsed().as_secs_f64() * 1_000.0;

            // 3. Nonlinear HDD/CDD response model
            let t_hd0 = Instant::now();
            let hdd_cfg = HddCddConfig {
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..HddCddConfig::default()
            };
            let hdd_fit = fit_hdd_cdd(&y, &temps, None, &hdd_cfg)?;
            let hd_ms = t_hd0.elapsed().as_secs_f64() * 1_000.0;

            // 4. Deschenes-Greenstone Temperature-Bin response model
            let t_tb0 = Instant::now();
            let tb_cfg = TemperatureBinConfig {
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..TemperatureBinConfig::default()
            };
            let tb_fit = fit_temperature_bins(&y, &temps, None, None, &tb_cfg)?;
            let tb_ms = t_tb0.elapsed().as_secs_f64() * 1_000.0;

            // 5. CMIP6 +1.5C/+2.5C/+4.0C peak-demand stress projection
            let t_cm0 = Instant::now();
            let stress_cfg = StressTestConfig {
                scenarios: Cmip6Scenario::core_three_scenarios(),
                uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 200 },
                n_threads: threads,
                ..StressTestConfig::default()
            };
            let stress_rep = run_climate_stress_test(
                &records,
                StressResponseModel::PenalizedSpline(&sp_fit),
                &stress_cfg,
            )?;
            let cm_ms = t_cm0.elapsed().as_secs_f64() * 1_000.0;

            let total_ms = t_est0.elapsed().as_secs_f64() * 1_000.0;

            let curve_json: Vec<JsonValue> = sp_curve
                .iter()
                .map(|pt| {
                    JsonValue::Object(vec![
                        ("temp_c".to_string(), JsonValue::Number(pt.temp_c)),
                        ("response_mw".to_string(), JsonValue::Number(pt.response)),
                        ("std_error".to_string(), JsonValue::Number(pt.std_error)),
                        ("ci_lower_95".to_string(), JsonValue::Number(pt.ci_lower_95)),
                        ("ci_upper_95".to_string(), JsonValue::Number(pt.ci_upper_95)),
                    ])
                })
                .collect();

            let bins_json: Vec<JsonValue> = tb_fit
                .bin_estimates
                .iter()
                .map(|b| {
                    JsonValue::Object(vec![
                        ("label".to_string(), JsonValue::String(b.label.clone())),
                        ("obs_count".to_string(), JsonValue::Int(b.obs_count as i64)),
                        ("estimate_mw".to_string(), JsonValue::Number(b.estimate)),
                        ("std_error".to_string(), JsonValue::Number(b.std_error)),
                        ("p_value".to_string(), JsonValue::Number(b.p_value)),
                    ])
                })
                .collect();

            let impacts_json: Vec<JsonValue> = stress_rep
                .impacts
                .iter()
                .map(|imp| {
                    JsonValue::Object(vec![
                        (
                            "scenario".to_string(),
                            JsonValue::String(imp.scenario_name.clone()),
                        ),
                        ("ssp".to_string(), JsonValue::String(imp.ssp_code.clone())),
                        (
                            "delta_energy_mwh".to_string(),
                            JsonValue::Number(imp.delta_energy_mwh.estimate),
                        ),
                        (
                            "delta_energy_se".to_string(),
                            JsonValue::Number(imp.delta_energy_mwh.std_error),
                        ),
                        (
                            "delta_energy_pct".to_string(),
                            JsonValue::Number(imp.delta_energy_pct.estimate),
                        ),
                        (
                            "delta_peak_mw".to_string(),
                            JsonValue::Number(imp.delta_peak_mw.estimate),
                        ),
                        (
                            "delta_peak_se".to_string(),
                            JsonValue::Number(imp.delta_peak_mw.std_error),
                        ),
                        (
                            "delta_peak_pct".to_string(),
                            JsonValue::Number(imp.delta_peak_pct.estimate),
                        ),
                        (
                            "delta_q99_mw".to_string(),
                            JsonValue::Number(imp.delta_q99_mw.estimate),
                        ),
                        (
                            "exceedance_hours".to_string(),
                            JsonValue::Int(imp.exceedance_hours as i64),
                        ),
                    ])
                })
                .collect();

            let th_hac_se = th_fit
                .hac_cov
                .as_ref()
                .map(|h| h.std_errors.as_slice())
                .unwrap_or(&[]);
            let hdd_hac_se = hdd_fit
                .cov_hac
                .as_ref()
                .map(|h| h.std_errors.as_slice())
                .unwrap_or(&[]);

            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("estimate".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("hourly_load_temp".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(n_obs as i64)),
                ("threads".to_string(), JsonValue::Int(threads as i64)),
                ("load_ms".to_string(), JsonValue::Number(load_ms)),
                ("elapsed_ms".to_string(), JsonValue::Number(total_ms)),
                (
                    "tao_hong".to_string(),
                    JsonValue::Object(vec![
                        (
                            "n_features".to_string(),
                            JsonValue::Int(th_fit.design.n_features as i64),
                        ),
                        ("rank".to_string(), JsonValue::Int(th_fit.ols.rank as i64)),
                        (
                            "r_squared".to_string(),
                            JsonValue::Number(th_fit.ols.r_squared),
                        ),
                        (
                            "adj_r_squared".to_string(),
                            JsonValue::Number(th_fit.ols.adj_r_squared),
                        ),
                        (
                            "rmse".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.rmse),
                        ),
                        (
                            "mae".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.mae),
                        ),
                        (
                            "mape_pct".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.mape_pct),
                        ),
                        ("rss".to_string(), JsonValue::Number(th_fit.ols.rss)),
                        (
                            "durbin_watson".to_string(),
                            JsonValue::Number(th_fit.diagnostics.durbin_watson),
                        ),
                        ("aic".to_string(), JsonValue::Number(th_fit.diagnostics.aic)),
                        ("bic".to_string(), JsonValue::Number(th_fit.diagnostics.bic)),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&th_fit.ols.coefficients),
                        ),
                        (
                            "std_errors_ols".to_string(),
                            json_f64_arr(&th_fit.analytic_cov.std_errors),
                        ),
                        ("std_errors_hac".to_string(), json_f64_arr(th_hac_se)),
                        ("elapsed_ms".to_string(), JsonValue::Number(th_ms)),
                    ]),
                ),
                (
                    "penalized_spline".to_string(),
                    JsonValue::Object(vec![
                        ("lambda".to_string(), JsonValue::Number(sp_fit.lambda)),
                        ("edf_total".to_string(), JsonValue::Number(sp_fit.edf_total)),
                        (
                            "edf_spline".to_string(),
                            JsonValue::Number(sp_fit.edf_spline),
                        ),
                        ("rss".to_string(), JsonValue::Number(sp_fit.rss)),
                        ("sigma2".to_string(), JsonValue::Number(sp_fit.sigma2)),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&sp_fit.coefficients),
                        ),
                        ("response_curve".to_string(), JsonValue::Array(curve_json)),
                        ("elapsed_ms".to_string(), JsonValue::Number(sp_ms)),
                    ]),
                ),
                (
                    "hdd_cdd".to_string(),
                    JsonValue::Object(vec![
                        (
                            "base_heat_c".to_string(),
                            JsonValue::Number(hdd_fit.config.base_heat_c),
                        ),
                        (
                            "base_cool_c".to_string(),
                            JsonValue::Number(hdd_fit.config.base_cool_c),
                        ),
                        (
                            "hdd_slope".to_string(),
                            JsonValue::Number(hdd_fit.hdd_slope),
                        ),
                        (
                            "hdd_quad".to_string(),
                            hdd_fit
                                .hdd_quad
                                .map(JsonValue::Number)
                                .unwrap_or(JsonValue::Null),
                        ),
                        (
                            "cdd_slope".to_string(),
                            JsonValue::Number(hdd_fit.cdd_slope),
                        ),
                        (
                            "cdd_quad".to_string(),
                            hdd_fit
                                .cdd_quad
                                .map(JsonValue::Number)
                                .unwrap_or(JsonValue::Null),
                        ),
                        (
                            "r_squared".to_string(),
                            JsonValue::Number(hdd_fit.ols.r_squared),
                        ),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&hdd_fit.ols.coefficients),
                        ),
                        ("std_errors_hac".to_string(), json_f64_arr(hdd_hac_se)),
                        ("elapsed_ms".to_string(), JsonValue::Number(hd_ms)),
                    ]),
                ),
                (
                    "temperature_bins".to_string(),
                    JsonValue::Object(vec![
                        (
                            "r_squared".to_string(),
                            JsonValue::Number(tb_fit.ols.r_squared),
                        ),
                        ("bins".to_string(), JsonValue::Array(bins_json)),
                        ("elapsed_ms".to_string(), JsonValue::Number(tb_ms)),
                    ]),
                ),
                (
                    "cmip6_stress".to_string(),
                    JsonValue::Object(vec![
                        (
                            "baseline_energy_mwh".to_string(),
                            JsonValue::Number(stress_rep.baseline_energy_mwh),
                        ),
                        (
                            "baseline_peak_mw".to_string(),
                            JsonValue::Number(stress_rep.baseline_peak_mw),
                        ),
                        (
                            "capacity_threshold_mw".to_string(),
                            JsonValue::Number(stress_rep.capacity_threshold_mw),
                        ),
                        ("impacts".to_string(), JsonValue::Array(impacts_json)),
                        ("elapsed_ms".to_string(), JsonValue::Number(cm_ms)),
                    ]),
                ),
            ])
        }
        LoadedDataset::EiaPanel {
            source,
            x,
            y,
            panel,
        } => {
            let n_obs = y.len();
            let ols = solve_ols_qr(&x, &y)?;
            let analytic = analytic_ols_cov(&ols)?;
            let diag = compute_regression_diagnostics(&ols)?;
            let hac = newey_west_hac(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                ols.rank as f64,
                &NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(4),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                },
            )?;
            let dk = driscoll_kraay_se(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel,
                ols.rank as f64,
                &DriscollKraayConfig {
                    bandwidth: BandwidthSelection::Fixed(2),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    absorbed_fe_dof: 0,
                },
            )?;
            let cl_state = cluster_robust_cov(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel.unit_ids,
                ols.rank as f64,
            )?;
            let q_cfg = QuantileConfig {
                quantiles: vec![0.10, 0.25, 0.50, 0.75, 0.90],
                tol: 1e-11,
                max_iter: 120,
                n_threads: threads,
                ..QuantileConfig::default()
            };
            let q_fit = QuantileModel::fit_multi(&x, &y, None, &q_cfg)?;
            let total_ms = t_est0.elapsed().as_secs_f64() * 1_000.0;

            let q_entries: Vec<JsonValue> = q_fit
                .fits
                .iter()
                .map(|f| {
                    JsonValue::Object(vec![
                        ("quantile".to_string(), JsonValue::Number(f.quantile)),
                        (
                            "pinball_loss".to_string(),
                            JsonValue::Number(f.pinball_loss),
                        ),
                        ("coefficients".to_string(), json_f64_arr(&f.coefficients)),
                    ])
                })
                .collect();

            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("estimate".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("eia_state_panel".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(n_obs as i64)),
                ("threads".to_string(), JsonValue::Int(threads as i64)),
                ("load_ms".to_string(), JsonValue::Number(load_ms)),
                ("elapsed_ms".to_string(), JsonValue::Number(total_ms)),
                ("r_squared".to_string(), JsonValue::Number(ols.r_squared)),
                ("rss".to_string(), JsonValue::Number(ols.rss)),
                ("aic".to_string(), JsonValue::Number(diag.aic)),
                ("bic".to_string(), JsonValue::Number(diag.bic)),
                ("coefficients".to_string(), json_f64_arr(&ols.coefficients)),
                (
                    "std_errors_ols".to_string(),
                    json_f64_arr(&analytic.std_errors),
                ),
                (
                    "std_errors_hac_l4".to_string(),
                    json_f64_arr(&hac.std_errors),
                ),
                (
                    "std_errors_driscoll_kraay_l2".to_string(),
                    json_f64_arr(&dk.std_errors),
                ),
                (
                    "std_errors_cluster_state".to_string(),
                    json_f64_arr(&cl_state.std_errors),
                ),
                (
                    "mean_pinball_loss".to_string(),
                    JsonValue::Number(q_fit.in_sample_pinball.mean_pinball_loss),
                ),
                ("quantiles".to_string(), JsonValue::Array(q_entries)),
            ])
        }
        LoadedDataset::Daily { source, records } => {
            let n_obs = records.len();
            let y: Vec<f64> = records.iter().map(|r| r.load).collect();
            let temps: Vec<f64> = records.iter().map(|r| r.temp_mean_c).collect();
            let sp_fit = fit_penalized_spline(&y, &temps, None, &PenalizedSplineConfig::default())?;
            let hdd_fit = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default())?;
            let total_ms = t_est0.elapsed().as_secs_f64() * 1_000.0;
            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("estimate".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("daily_climate_load".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(n_obs as i64)),
                ("threads".to_string(), JsonValue::Int(threads as i64)),
                ("load_ms".to_string(), JsonValue::Number(load_ms)),
                ("elapsed_ms".to_string(), JsonValue::Number(total_ms)),
                (
                    "spline_lambda".to_string(),
                    JsonValue::Number(sp_fit.lambda),
                ),
                (
                    "spline_edf".to_string(),
                    JsonValue::Number(sp_fit.edf_total),
                ),
                ("spline_rss".to_string(), JsonValue::Number(sp_fit.rss)),
                (
                    "hdd_slope".to_string(),
                    JsonValue::Number(hdd_fit.hdd_slope),
                ),
                (
                    "cdd_slope".to_string(),
                    JsonValue::Number(hdd_fit.cdd_slope),
                ),
                (
                    "hdd_r_squared".to_string(),
                    JsonValue::Number(hdd_fit.ols.r_squared),
                ),
            ])
        }
    };

    write_json_output(args, &doc, true)
}

/// `loadfcst parity --input <csv> --output <json> [--threads N]`
fn cmd_parity(args: &[String]) -> Result<()> {
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let t0 = Instant::now();
    let dataset = detect_and_load_input(args, 8_760)?;

    let doc = match dataset {
        LoadedDataset::Hourly { source, records } => {
            let n_obs = records.len();
            let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
            let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

            // 1. Tao Hong (2014) Vanilla OLS + HAC (Bartlett L=24) + White HC1
            let th_cfg = TaoHongConfig {
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..TaoHongConfig::default()
            };
            let th_fit = TaoHongModel::fit_with_threads(&records, &th_cfg, threads)?;
            let (x_th, _, _) = TaoHongModel::build_design_matrix(&records, &th_cfg)?;
            let th_hc1 = white_hc(
                &x_th,
                &th_fit.ols.residuals,
                &th_fit.ols.coefficients,
                &th_fit.ols.xtx_inv,
                th_fit.ols.rank as f64,
                WhiteHcType::Hc1,
            )?;

            // 2. Penalized Cubic B-Spline (fixed lambda = 10.0, uniform 5 interior knots)
            let sp_cfg = PenalizedSplineConfig {
                degree: 3,
                knots: KnotPlacement::Uniform(5),
                extrapolation: SplineExtrapolation::LinearBoundary,
                identifiability: SplineIdentifiability::SumToZero,
                penalty_type: PenaltyType::IntegratedSecondDerivative,
                smoothing: SmoothingSelection::Fixed(10.0),
                reference_temp_c: 18.0,
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
            };
            let sp_fit = fit_penalized_spline(&y, &temps, None, &sp_cfg)?;
            let gcv_sp = (n_obs as f64) * sp_fit.rss / ((n_obs as f64) - sp_fit.edf_total).powi(2);
            let eval_grid = [
                -5.0, 0.0, 5.0, 10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0,
            ];
            let sp_curve = evaluate_spline_response_curve(&sp_fit, &eval_grid, true)?;

            // 3. HDD/CDD Quadratic + NW Bartlett L=24 + White HC1
            let hdd_cfg = HddCddConfig {
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..HddCddConfig::default()
            };
            let hdd_fit = fit_hdd_cdd(&y, &temps, None, &hdd_cfg)?;
            let hdd_ols_cov = analytic_ols_cov(&hdd_fit.ols)?;
            let hdd_metrics = compute_forecast_metrics(&y, &hdd_fit.ols.fitted)?;
            let x_hdd = build_hdd_cdd_quad_matrix(&temps)?;
            let hdd_hc1 = white_hc(
                &x_hdd,
                &hdd_fit.ols.residuals,
                &hdd_fit.ols.coefficients,
                &hdd_fit.ols.xtx_inv,
                hdd_fit.ols.rank as f64,
                WhiteHcType::Hc1,
            )?;

            // 4. Deschenes-Greenstone Temperature-Bin Model + NW Bartlett L=24
            let tb_cfg = TemperatureBinConfig {
                hac_config: Some(NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(24),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                }),
                ..TemperatureBinConfig::default()
            };
            let tb_fit = fit_temperature_bins(&y, &temps, None, None, &tb_cfg)?;
            let tb_ols_cov = analytic_ols_cov(&tb_fit.ols)?;

            // 5. Multi-Quantile Pinball-Loss (exact Frisch-Newton IPM, tol = 1e-13)
            let q_levels = vec![0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95];
            let q_cfg = QuantileConfig {
                quantiles: q_levels,
                solver: QuantileSolver::FrischNewtonIpm,
                non_crossing: NonCrossingMethod::Rearrangement,
                penalty_lambda: 0.0,
                tol: 1e-13,
                max_iter: 120,
                n_threads: threads,
            };
            let q_fit = QuantileModel::fit_multi(&x_hdd, &y, None, &q_cfg)?;

            // 6. Double-Seasonal Holt-Winters (fixed Taylor 2003 params) if n >= 336
            let dshw_json = if n_obs >= 336 {
                let d_cfg = DshwConfig {
                    seasonality: DshwSeasonality::Multiplicative,
                    fixed_params: Some(DshwParams::default()),
                    ..DshwConfig::default()
                };
                let d_fit = DshwModel::fit(&y, &d_cfg)?;
                let d_fc = DshwModel::forecast(&d_fit, 24)?;
                JsonValue::Object(vec![
                    ("sse".to_string(), JsonValue::Number(d_fit.sse)),
                    (
                        "rmse".to_string(),
                        JsonValue::Number(d_fit.in_sample_metrics.rmse),
                    ),
                    (
                        "mae".to_string(),
                        JsonValue::Number(d_fit.in_sample_metrics.mae),
                    ),
                    (
                        "mape_pct".to_string(),
                        JsonValue::Number(d_fit.in_sample_metrics.mape_pct),
                    ),
                    ("forecast_24h".to_string(), json_f64_arr(&d_fc.point)),
                ])
            } else {
                JsonValue::Null
            };

            // 7. CMIP6 deterministic point stress projections (+1.5C / +2.5C / +4.0C)
            let stress_cfg = StressTestConfig {
                scenarios: Cmip6Scenario::core_three_scenarios(),
                uncertainty: UncertaintyMethod::PointOnly,
                n_threads: threads,
                ..StressTestConfig::default()
            };
            let stress_rep = run_climate_stress_test(
                &records,
                StressResponseModel::PenalizedSpline(&sp_fit),
                &stress_cfg,
            )?;

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let sp_curve_json: Vec<JsonValue> = sp_curve
                .iter()
                .map(|pt| {
                    JsonValue::Object(vec![
                        ("temp_c".to_string(), JsonValue::Number(pt.temp_c)),
                        ("response_mw".to_string(), JsonValue::Number(pt.response)),
                        ("std_error".to_string(), JsonValue::Number(pt.std_error)),
                    ])
                })
                .collect();

            let q_json: Vec<JsonValue> = q_fit
                .fits
                .iter()
                .map(|f| {
                    JsonValue::Object(vec![
                        ("quantile".to_string(), JsonValue::Number(f.quantile)),
                        (
                            "pinball_loss".to_string(),
                            JsonValue::Number(f.pinball_loss),
                        ),
                        ("duality_gap".to_string(), JsonValue::Number(f.duality_gap)),
                        ("converged".to_string(), JsonValue::Bool(f.converged)),
                        ("coefficients".to_string(), json_f64_arr(&f.coefficients)),
                    ])
                })
                .collect();

            let stress_json: Vec<JsonValue> = stress_rep
                .impacts
                .iter()
                .map(|imp| {
                    JsonValue::Object(vec![
                        (
                            "scenario".to_string(),
                            JsonValue::String(imp.scenario_name.clone()),
                        ),
                        (
                            "delta_energy_mwh".to_string(),
                            JsonValue::Number(imp.delta_energy_mwh.estimate),
                        ),
                        (
                            "delta_energy_pct".to_string(),
                            JsonValue::Number(imp.delta_energy_pct.estimate),
                        ),
                        (
                            "delta_peak_mw".to_string(),
                            JsonValue::Number(imp.delta_peak_mw.estimate),
                        ),
                        (
                            "delta_peak_pct".to_string(),
                            JsonValue::Number(imp.delta_peak_pct.estimate),
                        ),
                        (
                            "delta_q95_mw".to_string(),
                            JsonValue::Number(imp.delta_q95_mw.estimate),
                        ),
                        (
                            "delta_q99_mw".to_string(),
                            JsonValue::Number(imp.delta_q99_mw.estimate),
                        ),
                        (
                            "exceedance_hours".to_string(),
                            JsonValue::Int(imp.exceedance_hours as i64),
                        ),
                    ])
                })
                .collect();

            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("parity".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("hourly_load_temp".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(n_obs as i64)),
                ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
                (
                    "tao_hong_vanilla".to_string(),
                    JsonValue::Object(vec![
                        (
                            "n_features".to_string(),
                            JsonValue::Int(th_fit.design.n_features as i64),
                        ),
                        ("rank".to_string(), JsonValue::Int(th_fit.ols.rank as i64)),
                        ("rss".to_string(), JsonValue::Number(th_fit.ols.rss)),
                        ("sigma2".to_string(), JsonValue::Number(th_fit.ols.sigma2)),
                        (
                            "r_squared".to_string(),
                            JsonValue::Number(th_fit.ols.r_squared),
                        ),
                        (
                            "adj_r_squared".to_string(),
                            JsonValue::Number(th_fit.ols.adj_r_squared),
                        ),
                        (
                            "rmse".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.rmse),
                        ),
                        (
                            "mae".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.mae),
                        ),
                        (
                            "mape_pct".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.mape_pct),
                        ),
                        (
                            "smape_pct".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.smape_pct),
                        ),
                        (
                            "mbe".to_string(),
                            JsonValue::Number(th_fit.in_sample_metrics.mbe),
                        ),
                        (
                            "durbin_watson".to_string(),
                            JsonValue::Number(th_fit.diagnostics.durbin_watson),
                        ),
                        ("aic".to_string(), JsonValue::Number(th_fit.diagnostics.aic)),
                        ("bic".to_string(), JsonValue::Number(th_fit.diagnostics.bic)),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&th_fit.ols.coefficients),
                        ),
                        (
                            "std_errors_ols".to_string(),
                            json_f64_arr(&th_fit.analytic_cov.std_errors),
                        ),
                        (
                            "std_errors_hc1".to_string(),
                            json_f64_arr(&th_hc1.std_errors),
                        ),
                        (
                            "std_errors_hac_bartlett_l24".to_string(),
                            json_f64_arr(
                                th_fit
                                    .hac_cov
                                    .as_ref()
                                    .map(|h| h.std_errors.as_slice())
                                    .unwrap_or(&[]),
                            ),
                        ),
                    ]),
                ),
                (
                    "penalized_spline_fixed".to_string(),
                    JsonValue::Object(vec![
                        ("lambda".to_string(), JsonValue::Number(sp_fit.lambda)),
                        ("edf_total".to_string(), JsonValue::Number(sp_fit.edf_total)),
                        (
                            "edf_spline".to_string(),
                            JsonValue::Number(sp_fit.edf_spline),
                        ),
                        ("rss".to_string(), JsonValue::Number(sp_fit.rss)),
                        ("gcv".to_string(), JsonValue::Number(gcv_sp)),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&sp_fit.coefficients),
                        ),
                        (
                            "std_errors_hac_l24".to_string(),
                            json_f64_arr(
                                sp_fit
                                    .cov_hac
                                    .as_ref()
                                    .map(|h| h.std_errors.as_slice())
                                    .unwrap_or(&[]),
                            ),
                        ),
                        (
                            "response_curve".to_string(),
                            JsonValue::Array(sp_curve_json),
                        ),
                    ]),
                ),
                (
                    "hdd_cdd_quadratic".to_string(),
                    JsonValue::Object(vec![
                        (
                            "base_heat_c".to_string(),
                            JsonValue::Number(hdd_fit.config.base_heat_c),
                        ),
                        (
                            "base_cool_c".to_string(),
                            JsonValue::Number(hdd_fit.config.base_cool_c),
                        ),
                        ("rss".to_string(), JsonValue::Number(hdd_fit.ols.rss)),
                        (
                            "r_squared".to_string(),
                            JsonValue::Number(hdd_fit.ols.r_squared),
                        ),
                        ("rmse".to_string(), JsonValue::Number(hdd_metrics.rmse)),
                        ("mae".to_string(), JsonValue::Number(hdd_metrics.mae)),
                        (
                            "mape_pct".to_string(),
                            JsonValue::Number(hdd_metrics.mape_pct),
                        ),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&hdd_fit.ols.coefficients),
                        ),
                        (
                            "std_errors_ols".to_string(),
                            json_f64_arr(&hdd_ols_cov.std_errors),
                        ),
                        (
                            "std_errors_hc1".to_string(),
                            json_f64_arr(&hdd_hc1.std_errors),
                        ),
                        (
                            "std_errors_hac_l24".to_string(),
                            json_f64_arr(
                                hdd_fit
                                    .cov_hac
                                    .as_ref()
                                    .map(|h| h.std_errors.as_slice())
                                    .unwrap_or(&[]),
                            ),
                        ),
                    ]),
                ),
                (
                    "temperature_bins".to_string(),
                    JsonValue::Object(vec![
                        ("rss".to_string(), JsonValue::Number(tb_fit.ols.rss)),
                        (
                            "r_squared".to_string(),
                            JsonValue::Number(tb_fit.ols.r_squared),
                        ),
                        (
                            "coefficients".to_string(),
                            json_f64_arr(&tb_fit.ols.coefficients),
                        ),
                        (
                            "std_errors_ols".to_string(),
                            json_f64_arr(&tb_ols_cov.std_errors),
                        ),
                        (
                            "std_errors_hac_l24".to_string(),
                            json_f64_arr(
                                tb_fit
                                    .cov_hac
                                    .as_ref()
                                    .map(|h| h.std_errors.as_slice())
                                    .unwrap_or(&[]),
                            ),
                        ),
                    ]),
                ),
                (
                    "multi_quantile_pinball".to_string(),
                    JsonValue::Object(vec![
                        (
                            "mean_pinball_loss".to_string(),
                            JsonValue::Number(q_fit.in_sample_pinball.mean_pinball_loss),
                        ),
                        (
                            "crps_approx".to_string(),
                            JsonValue::Number(q_fit.in_sample_pinball.crps_approx),
                        ),
                        (
                            "raw_crossing_count".to_string(),
                            JsonValue::Int(q_fit.raw_crossing_count as i64),
                        ),
                        ("quantiles".to_string(), JsonValue::Array(q_json)),
                    ]),
                ),
                ("dshw_fixed".to_string(), dshw_json),
                (
                    "cmip6_point_stress".to_string(),
                    JsonValue::Object(vec![
                        (
                            "baseline_energy_mwh".to_string(),
                            JsonValue::Number(stress_rep.baseline_energy_mwh),
                        ),
                        (
                            "baseline_peak_mw".to_string(),
                            JsonValue::Number(stress_rep.baseline_peak_mw),
                        ),
                        ("impacts".to_string(), JsonValue::Array(stress_json)),
                    ]),
                ),
            ])
        }
        LoadedDataset::EiaPanel {
            source,
            x,
            y,
            panel,
        } => {
            let n_obs = y.len();
            let ols = solve_ols_qr(&x, &y)?;
            let analytic = analytic_ols_cov(&ols)?;
            let hc0 = white_hc(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                WhiteHcType::Hc0,
            )?;
            let hc1 = white_hc(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                WhiteHcType::Hc1,
            )?;
            let hc2 = white_hc(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                WhiteHcType::Hc2,
            )?;
            let hc3 = white_hc(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                WhiteHcType::Hc3,
            )?;

            let nw_bart = newey_west_hac(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                &NeweyWestConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth: BandwidthSelection::Fixed(4),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                },
            )?;
            let nw_parz = newey_west_hac(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                &NeweyWestConfig {
                    kernel: KernelType::Parzen,
                    bandwidth: BandwidthSelection::Fixed(4),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                },
            )?;
            let nw_qs = newey_west_hac(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                4.0,
                &NeweyWestConfig {
                    kernel: KernelType::QuadraticSpectral,
                    bandwidth: BandwidthSelection::Fixed(4),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    intercept_col: Some(0),
                    n_threads: threads,
                },
            )?;
            let dk = driscoll_kraay_se(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel,
                4.0,
                &DriscollKraayConfig {
                    bandwidth: BandwidthSelection::Fixed(2),
                    small_sample: SmallSampleCorrection::FiniteSampleDof,
                    absorbed_fe_dof: 0,
                },
            )?;
            let cl_state = cluster_robust_cov(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel.unit_ids,
                4.0,
            )?;
            let cl_2way = two_way_cluster_cov(
                &x,
                &ols.residuals,
                &ols.coefficients,
                &ols.xtx_inv,
                &panel.unit_ids,
                &panel.time_ids,
                4.0,
            )?;

            let q_levels = vec![0.10, 0.25, 0.50, 0.75, 0.90];
            let q_fit = QuantileModel::fit_multi(
                &x,
                &y,
                None,
                &QuantileConfig {
                    quantiles: q_levels,
                    solver: QuantileSolver::FrischNewtonIpm,
                    non_crossing: NonCrossingMethod::Rearrangement,
                    penalty_lambda: 0.0,
                    tol: 1e-11,
                    max_iter: 120,
                    n_threads: threads,
                },
            )?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let qr_obj: Vec<(String, JsonValue)> = q_fit
                .fits
                .iter()
                .map(|f| {
                    (
                        format!("{:.2}", f.quantile),
                        JsonValue::Object(vec![
                            (
                                "pinball_loss".to_string(),
                                JsonValue::Number(f.pinball_loss),
                            ),
                            ("beta".to_string(), json_f64_arr(&f.coefficients)),
                        ]),
                    )
                })
                .collect();

            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("parity".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("eia_state_panel".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(n_obs as i64)),
                ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
                ("rss".to_string(), JsonValue::Number(ols.rss)),
                ("r_squared".to_string(), JsonValue::Number(ols.r_squared)),
                ("beta_ols".to_string(), json_f64_arr(&ols.coefficients)),
                ("se_ols".to_string(), json_f64_arr(&analytic.std_errors)),
                ("se_hc0".to_string(), json_f64_arr(&hc0.std_errors)),
                ("se_hc1".to_string(), json_f64_arr(&hc1.std_errors)),
                ("se_hc2".to_string(), json_f64_arr(&hc2.std_errors)),
                ("se_hc3".to_string(), json_f64_arr(&hc3.std_errors)),
                (
                    "se_nw_bart_L4".to_string(),
                    json_f64_arr(&nw_bart.std_errors),
                ),
                (
                    "se_nw_parz_L4".to_string(),
                    json_f64_arr(&nw_parz.std_errors),
                ),
                ("se_nw_qs_L4".to_string(), json_f64_arr(&nw_qs.std_errors)),
                ("se_dk_L2".to_string(), json_f64_arr(&dk.std_errors)),
                (
                    "se_cluster_state".to_string(),
                    json_f64_arr(&cl_state.std_errors),
                ),
                (
                    "se_twoway_cluster".to_string(),
                    json_f64_arr(&cl_2way.std_errors),
                ),
                ("qr".to_string(), JsonValue::Object(qr_obj)),
            ])
        }
        LoadedDataset::Daily { source, records } => {
            let n_obs = records.len();
            let y: Vec<f64> = records.iter().map(|r| r.load).collect();
            let temps: Vec<f64> = records.iter().map(|r| r.temp_mean_c).collect();
            let hdd_fit = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default())?;
            let sp_fit = fit_penalized_spline(
                &y,
                &temps,
                None,
                &PenalizedSplineConfig {
                    smoothing: SmoothingSelection::Fixed(10.0),
                    ..PenalizedSplineConfig::default()
                },
            )?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("parity".to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("daily_climate_load".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(n_obs as i64)),
                ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
                (
                    "hdd_coefficients".to_string(),
                    json_f64_arr(&hdd_fit.ols.coefficients),
                ),
                ("hdd_rss".to_string(), JsonValue::Number(hdd_fit.ols.rss)),
                (
                    "spline_coefficients".to_string(),
                    json_f64_arr(&sp_fit.coefficients),
                ),
                ("spline_rss".to_string(), JsonValue::Number(sp_fit.rss)),
                (
                    "spline_edf".to_string(),
                    JsonValue::Number(sp_fit.edf_total),
                ),
            ])
        }
    };

    write_json_output(args, &doc, true)
}

struct HourlyBenchRunResult {
    total_ms: f64,
    tao_hong_ms: f64,
    spline_ms: f64,
    quantile_19_ms: f64,
    cmip6_20_ms: f64,
    dshw_ms: f64,
    th_r2: f64,
    th_mape_pct: f64,
    th_rmse: f64,
    spline_lambda: f64,
    spline_edf: f64,
    mean_pinball_loss: f64,
    cmip6_max_delta_peak_mw: f64,
    dshw_mape_pct: f64,
}

fn run_hourly_bench_once(
    records: &[HourlyLoadRecord],
    threads: usize,
) -> Result<HourlyBenchRunResult> {
    let t_total = Instant::now();
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

    // 1. Tao Hong (2014) Vanilla QR + Newey-West HAC (L=24)
    let t0 = Instant::now();
    let th_cfg = TaoHongConfig {
        hac_config: Some(NeweyWestConfig {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::Fixed(24),
            small_sample: SmallSampleCorrection::FiniteSampleDof,
            intercept_col: Some(0),
            n_threads: threads,
        }),
        ..TaoHongConfig::default()
    };
    let th_fit = TaoHongModel::fit_with_threads(records, &th_cfg, threads)?;
    let tao_hong_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 2. Penalized Cubic B-Spline (REML) + Newey-West HAC (L=24)
    let t1 = Instant::now();
    let sp_cfg = PenalizedSplineConfig {
        knots: KnotPlacement::Quantile(8),
        smoothing: SmoothingSelection::Reml,
        hac_config: Some(NeweyWestConfig {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::Fixed(24),
            small_sample: SmallSampleCorrection::FiniteSampleDof,
            intercept_col: Some(0),
            n_threads: threads,
        }),
        ..PenalizedSplineConfig::default()
    };
    let sp_fit = fit_penalized_spline(&y, &temps, None, &sp_cfg)?;
    let spline_ms = t1.elapsed().as_secs_f64() * 1_000.0;

    // 3. Multi-Quantile Pinball-Loss (19 quantiles q = 0.05..=0.95) on HDD/CDD quadratic design
    let t2 = Instant::now();
    let x_hdd = build_hdd_cdd_quad_matrix(&temps)?;
    let q_cfg = QuantileConfig {
        tol: 1e-10,
        max_iter: 100,
        n_threads: threads,
        ..QuantileConfig::default()
    };
    let q_fit = QuantileModel::fit_multi(&x_hdd, &y, None, &q_cfg)?;
    let quantile_19_ms = t2.elapsed().as_secs_f64() * 1_000.0;

    // 4. CMIP6 20-scenario extreme-heat stress projections with Krinsky-Robb HAC draws
    let t3 = Instant::now();
    let hot_p90 = empirical_quantile_type7(&temps, 0.90)?;
    let stress_cfg = StressTestConfig {
        scenarios: Cmip6Scenario::standard_twenty_scenarios(hot_p90),
        uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 200 },
        n_threads: threads,
        ..StressTestConfig::default()
    };
    let stress_rep = run_climate_stress_test(
        records,
        StressResponseModel::PenalizedSpline(&sp_fit),
        &stress_cfg,
    )?;
    let cmip6_20_ms = t3.elapsed().as_secs_f64() * 1_000.0;

    // 5. Double-Seasonal Holt-Winters fixed filter pass (24h + 168h)
    let t4 = Instant::now();
    let dshw_mape_pct = if y.len() >= 336 {
        let d_cfg = DshwConfig {
            fixed_params: Some(DshwParams::default()),
            ..DshwConfig::default()
        };
        let d_fit = DshwModel::fit(&y, &d_cfg)?;
        d_fit.in_sample_metrics.mape_pct
    } else {
        0.0
    };
    let dshw_ms = t4.elapsed().as_secs_f64() * 1_000.0;

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    let cmip6_max_delta_peak_mw = stress_rep
        .impacts
        .iter()
        .map(|i| i.delta_peak_mw.estimate)
        .fold(f64::NEG_INFINITY, f64::max);

    Ok(HourlyBenchRunResult {
        total_ms,
        tao_hong_ms,
        spline_ms,
        quantile_19_ms,
        cmip6_20_ms,
        dshw_ms,
        th_r2: th_fit.ols.r_squared,
        th_mape_pct: th_fit.in_sample_metrics.mape_pct,
        th_rmse: th_fit.in_sample_metrics.rmse,
        spline_lambda: sp_fit.lambda,
        spline_edf: sp_fit.edf_total,
        mean_pinball_loss: q_fit.in_sample_pinball.mean_pinball_loss,
        cmip6_max_delta_peak_mw,
        dshw_mape_pct,
    })
}

/// `loadfcst bench --input <csv> --runs 3 --threads <N> --output <json>`
fn cmd_bench(args: &[String]) -> Result<()> {
    let runs = parse_usize_flag(args, "--runs", 3)?;
    if runs == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "--runs".to_string(),
            reason: "runs must be >= 1".to_string(),
        });
    }
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);

    let t_load0 = Instant::now();
    let dataset = detect_and_load_input(args, 8_760)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1_000.0;

    let doc = match dataset {
        LoadedDataset::Hourly { source, records } => {
            let cold = run_hourly_bench_once(&records, threads)?;
            let mut warm = Vec::with_capacity(runs);
            for _ in 0..runs {
                warm.push(run_hourly_bench_once(&records, threads)?);
            }
            let warm_totals: Vec<f64> = warm.iter().map(|r| r.total_ms).collect();
            let med_total = median_f64(&warm_totals);
            let min_total = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
            let max_total = warm_totals
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mean_total = warm_totals.iter().sum::<f64>() / (warm_totals.len() as f64);

            let med_th = median_f64(&warm.iter().map(|r| r.tao_hong_ms).collect::<Vec<_>>());
            let med_sp = median_f64(&warm.iter().map(|r| r.spline_ms).collect::<Vec<_>>());
            let med_q19 = median_f64(&warm.iter().map(|r| r.quantile_19_ms).collect::<Vec<_>>());
            let med_cm20 = median_f64(&warm.iter().map(|r| r.cmip6_20_ms).collect::<Vec<_>>());
            let med_dshw = median_f64(&warm.iter().map(|r| r.dshw_ms).collect::<Vec<_>>());
            let last = &warm[warm.len() - 1];
            let threads_1_ms = if threads == 1 {
                med_total
            } else {
                run_hourly_bench_once(&records, 1)?.total_ms
            };
            let scaling_x = if med_total > 0.0 {
                threads_1_ms / med_total
            } else {
                1.0
            };

            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("bench".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("hourly_load_temp".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(records.len() as i64)),
                ("threads".to_string(), JsonValue::Int(threads as i64)),
                ("runs".to_string(), JsonValue::Int(runs as i64)),
                ("load_ms".to_string(), JsonValue::Number(load_ms)),
                ("cold_ms".to_string(), JsonValue::Number(cold.total_ms)),
                ("warm_runs_ms".to_string(), json_f64_arr(&warm_totals)),
                ("median_ms".to_string(), JsonValue::Number(med_total)),
                ("scale_ms_median".to_string(), JsonValue::Number(med_total)),
                ("min_ms".to_string(), JsonValue::Number(min_total)),
                ("max_ms".to_string(), JsonValue::Number(max_total)),
                ("mean_ms".to_string(), JsonValue::Number(mean_total)),
                (
                    "threads_scaling".to_string(),
                    JsonValue::Object(vec![
                        ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                        ("threads_n".to_string(), JsonValue::Int(threads as i64)),
                        ("threads_n_ms".to_string(), JsonValue::Number(med_total)),
                        ("speedup_x".to_string(), JsonValue::Number(scaling_x)),
                    ]),
                ),
                (
                    "component_median_ms".to_string(),
                    JsonValue::Object(vec![
                        ("tao_hong_285_hac".to_string(), JsonValue::Number(med_th)),
                        (
                            "penalized_spline_reml".to_string(),
                            JsonValue::Number(med_sp),
                        ),
                        ("multi_quantile_19".to_string(), JsonValue::Number(med_q19)),
                        (
                            "cmip6_20_scenarios_kr200".to_string(),
                            JsonValue::Number(med_cm20),
                        ),
                        ("dshw_filter".to_string(), JsonValue::Number(med_dshw)),
                    ]),
                ),
                (
                    "estimates".to_string(),
                    JsonValue::Object(vec![
                        (
                            "tao_hong_r_squared".to_string(),
                            JsonValue::Number(last.th_r2),
                        ),
                        (
                            "tao_hong_rmse_mw".to_string(),
                            JsonValue::Number(last.th_rmse),
                        ),
                        (
                            "tao_hong_mape_pct".to_string(),
                            JsonValue::Number(last.th_mape_pct),
                        ),
                        (
                            "spline_lambda".to_string(),
                            JsonValue::Number(last.spline_lambda),
                        ),
                        ("spline_edf".to_string(), JsonValue::Number(last.spline_edf)),
                        (
                            "mean_pinball_loss_19q".to_string(),
                            JsonValue::Number(last.mean_pinball_loss),
                        ),
                        (
                            "cmip6_max_delta_peak_mw".to_string(),
                            JsonValue::Number(last.cmip6_max_delta_peak_mw),
                        ),
                        (
                            "dshw_mape_pct".to_string(),
                            JsonValue::Number(last.dshw_mape_pct),
                        ),
                    ]),
                ),
            ])
        }
        LoadedDataset::EiaPanel {
            source,
            x,
            y,
            panel,
        } => {
            let run_once = |n_th: usize| -> Result<(f64, f64, f64, f64)> {
                let t = Instant::now();
                let ols = solve_ols_qr(&x, &y)?;
                let _hac = newey_west_hac(
                    &x,
                    &ols.residuals,
                    &ols.coefficients,
                    &ols.xtx_inv,
                    4.0,
                    &NeweyWestConfig {
                        bandwidth: BandwidthSelection::Fixed(4),
                        n_threads: n_th,
                        ..NeweyWestConfig::default()
                    },
                )?;
                let _dk = driscoll_kraay_se(
                    &x,
                    &ols.residuals,
                    &ols.coefficients,
                    &ols.xtx_inv,
                    &panel,
                    4.0,
                    &DriscollKraayConfig::default(),
                )?;
                let q_fit = QuantileModel::fit_multi(
                    &x,
                    &y,
                    None,
                    &QuantileConfig {
                        n_threads: n_th,
                        tol: 1e-10,
                        ..QuantileConfig::default()
                    },
                )?;
                let _wb = wild_bootstrap_cov_with_threads(
                    &x,
                    &ols.residuals,
                    &ols.coefficients,
                    &ols.xtx_inv,
                    4.0,
                    400,
                    2026,
                    n_th,
                )?;
                let perm =
                    permutation_test_freedman_lane_with_threads(&x, &y, 1, 1_000, 2026, n_th)?;
                Ok((
                    t.elapsed().as_secs_f64() * 1_000.0,
                    ols.r_squared,
                    q_fit.in_sample_pinball.mean_pinball_loss,
                    perm.p_value,
                ))
            };
            let (cold_ms, _, _, _) = run_once(threads)?;
            let mut warm_ms = Vec::with_capacity(runs);
            let mut last_r2 = 0.0;
            let mut last_pl = 0.0;
            let mut last_perm_p = 0.0;
            for _ in 0..runs {
                let (ms, r2, pl, pp) = run_once(threads)?;
                warm_ms.push(ms);
                last_r2 = r2;
                last_pl = pl;
                last_perm_p = pp;
            }
            let med_ms = median_f64(&warm_ms);
            let min_ms = warm_ms.iter().copied().fold(f64::INFINITY, f64::min);
            let max_ms = warm_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let threads_1_ms = if threads == 1 { med_ms } else { run_once(1)?.0 };
            let scaling_x = if med_ms > 0.0 {
                threads_1_ms / med_ms
            } else {
                1.0
            };
            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("bench".to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(VERSION.to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("eia_state_panel".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(y.len() as i64)),
                ("threads".to_string(), JsonValue::Int(threads as i64)),
                ("runs".to_string(), JsonValue::Int(runs as i64)),
                ("load_ms".to_string(), JsonValue::Number(load_ms)),
                ("cold_ms".to_string(), JsonValue::Number(cold_ms)),
                ("warm_runs_ms".to_string(), json_f64_arr(&warm_ms)),
                ("median_ms".to_string(), JsonValue::Number(med_ms)),
                ("scale_ms_median".to_string(), JsonValue::Number(med_ms)),
                ("min_ms".to_string(), JsonValue::Number(min_ms)),
                ("max_ms".to_string(), JsonValue::Number(max_ms)),
                (
                    "threads_scaling".to_string(),
                    JsonValue::Object(vec![
                        ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                        ("threads_n".to_string(), JsonValue::Int(threads as i64)),
                        ("threads_n_ms".to_string(), JsonValue::Number(med_ms)),
                        ("speedup_x".to_string(), JsonValue::Number(scaling_x)),
                    ]),
                ),
                (
                    "estimates".to_string(),
                    JsonValue::Object(vec![
                        ("ols_r_squared".to_string(), JsonValue::Number(last_r2)),
                        (
                            "mean_pinball_loss_19q".to_string(),
                            JsonValue::Number(last_pl),
                        ),
                        (
                            "freedman_lane_p_value".to_string(),
                            JsonValue::Number(last_perm_p),
                        ),
                    ]),
                ),
            ])
        }
        LoadedDataset::Daily { source, records } => {
            let y: Vec<f64> = records.iter().map(|r| r.load).collect();
            let temps: Vec<f64> = records.iter().map(|r| r.temp_mean_c).collect();
            let run_once = || -> Result<(f64, f64, f64)> {
                let t = Instant::now();
                let sp = fit_penalized_spline(&y, &temps, None, &PenalizedSplineConfig::default())?;
                let hdd = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default())?;
                Ok((
                    t.elapsed().as_secs_f64() * 1_000.0,
                    sp.edf_total,
                    hdd.ols.r_squared,
                ))
            };
            let (cold_ms, _, _) = run_once()?;
            let mut warm_ms = Vec::with_capacity(runs);
            let mut last_edf = 0.0;
            let mut last_r2 = 0.0;
            for _ in 0..runs {
                let (ms, edf, r2) = run_once()?;
                warm_ms.push(ms);
                last_edf = edf;
                last_r2 = r2;
            }
            let med_ms = median_f64(&warm_ms);
            let threads_1_ms = if threads == 1 { med_ms } else { run_once()?.0 };
            let scaling_x = if med_ms > 0.0 {
                threads_1_ms / med_ms
            } else {
                1.0
            };
            JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::String("bench".to_string()),
                ),
                (
                    "dataset_kind".to_string(),
                    JsonValue::String("daily_climate_load".to_string()),
                ),
                ("source".to_string(), JsonValue::String(source)),
                ("n_obs".to_string(), JsonValue::Int(records.len() as i64)),
                ("threads".to_string(), JsonValue::Int(threads as i64)),
                ("runs".to_string(), JsonValue::Int(runs as i64)),
                ("load_ms".to_string(), JsonValue::Number(load_ms)),
                ("cold_ms".to_string(), JsonValue::Number(cold_ms)),
                ("warm_runs_ms".to_string(), json_f64_arr(&warm_ms)),
                ("median_ms".to_string(), JsonValue::Number(med_ms)),
                ("scale_ms_median".to_string(), JsonValue::Number(med_ms)),
                (
                    "threads_scaling".to_string(),
                    JsonValue::Object(vec![
                        ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                        ("threads_n".to_string(), JsonValue::Int(threads as i64)),
                        ("threads_n_ms".to_string(), JsonValue::Number(med_ms)),
                        ("speedup_x".to_string(), JsonValue::Number(scaling_x)),
                    ]),
                ),
                (
                    "estimates".to_string(),
                    JsonValue::Object(vec![
                        ("spline_edf".to_string(), JsonValue::Number(last_edf)),
                        ("hdd_cdd_r_squared".to_string(), JsonValue::Number(last_r2)),
                    ]),
                ),
            ])
        }
    };

    write_json_output(args, &doc, true)
}

/// `loadfcst demo [--threads N] [--json] [--output <json>]`
fn cmd_demo(args: &[String], as_json: bool) -> Result<()> {
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let n_hours = parse_usize_flag(args, "--synthetic", 8_760)?;
    let t_total = Instant::now();

    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours,
        ..SyntheticLoadConfig::default()
    })?;
    let records = &series.records;
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

    // 1. Tao Hong (2014) Vanilla benchmark
    let t0 = Instant::now();
    let th_cfg = TaoHongConfig {
        hac_config: Some(NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(24),
            n_threads: threads,
            ..NeweyWestConfig::default()
        }),
        ..TaoHongConfig::default()
    };
    let th_fit = TaoHongModel::fit_with_threads(records, &th_cfg, threads)?;
    let th_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 2. Penalized Cubic B-Spline (REML)
    let t1 = Instant::now();
    let sp_cfg = PenalizedSplineConfig {
        knots: KnotPlacement::Quantile(8),
        smoothing: SmoothingSelection::Reml,
        hac_config: Some(NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(24),
            n_threads: threads,
            ..NeweyWestConfig::default()
        }),
        ..PenalizedSplineConfig::default()
    };
    let sp_fit = fit_penalized_spline(&y, &temps, None, &sp_cfg)?;
    let curve_pts =
        evaluate_spline_response_curve(&sp_fit, &[-5.0, 5.0, 18.0, 30.0, 35.0, 40.0], true)?;
    let sp_ms = t1.elapsed().as_secs_f64() * 1_000.0;

    // 3. Quadratic HDD/CDD
    let hdd_fit = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default())?;

    // 4. Double-Seasonal Holt-Winters (optimized on 4 weeks = 672h)
    let t2 = Instant::now();
    let dshw_slice = &y[..y.len().min(672)];
    let dshw_fit = DshwModel::fit(
        dshw_slice,
        &DshwConfig {
            max_iter: 120,
            n_threads: threads,
            ..DshwConfig::default()
        },
    )?;
    let dshw_ms = t2.elapsed().as_secs_f64() * 1_000.0;

    // 5. Multi-Quantile Pinball-Loss (19 quantiles q = 0.05..0.95)
    let t3 = Instant::now();
    let x_hdd = build_hdd_cdd_quad_matrix(&temps)?;
    let q_fit = QuantileModel::fit_multi(
        &x_hdd,
        &y,
        None,
        &QuantileConfig {
            n_threads: threads,
            tol: 1e-10,
            ..QuantileConfig::default()
        },
    )?;
    let q_ms = t3.elapsed().as_secs_f64() * 1_000.0;

    // 6. CMIP6 +1.5C / +2.5C / +4.0C Climate Stress Projections
    let t4 = Instant::now();
    let stress_rep = run_climate_stress_test(
        records,
        StressResponseModel::PenalizedSpline(&sp_fit),
        &StressTestConfig {
            scenarios: Cmip6Scenario::core_three_scenarios(),
            uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 200 },
            n_threads: threads,
            ..StressTestConfig::default()
        },
    )?;
    let cm_ms = t4.elapsed().as_secs_f64() * 1_000.0;

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;

    if as_json || find_flag_value(args, "--output").is_some() {
        let impacts: Vec<JsonValue> = stress_rep
            .impacts
            .iter()
            .map(|imp| {
                JsonValue::Object(vec![
                    (
                        "scenario".to_string(),
                        JsonValue::String(imp.scenario_name.clone()),
                    ),
                    (
                        "delta_energy_pct".to_string(),
                        JsonValue::Number(imp.delta_energy_pct.estimate),
                    ),
                    (
                        "delta_peak_mw".to_string(),
                        JsonValue::Number(imp.delta_peak_mw.estimate),
                    ),
                    (
                        "delta_peak_pct".to_string(),
                        JsonValue::Number(imp.delta_peak_pct.estimate),
                    ),
                    (
                        "exceedance_hours".to_string(),
                        JsonValue::Int(imp.exceedance_hours as i64),
                    ),
                ])
            })
            .collect();
        let doc = JsonValue::Object(vec![
            ("command".to_string(), JsonValue::String("demo".to_string())),
            (
                "version".to_string(),
                JsonValue::String(VERSION.to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Int(n_hours as i64)),
            ("threads".to_string(), JsonValue::Int(threads as i64)),
            ("elapsed_ms".to_string(), JsonValue::Number(total_ms)),
            (
                "tao_hong_r_squared".to_string(),
                JsonValue::Number(th_fit.ols.r_squared),
            ),
            (
                "tao_hong_mape_pct".to_string(),
                JsonValue::Number(th_fit.in_sample_metrics.mape_pct),
            ),
            (
                "spline_lambda".to_string(),
                JsonValue::Number(sp_fit.lambda),
            ),
            (
                "spline_edf".to_string(),
                JsonValue::Number(sp_fit.edf_total),
            ),
            (
                "hdd_slope".to_string(),
                JsonValue::Number(hdd_fit.hdd_slope),
            ),
            (
                "cdd_slope".to_string(),
                JsonValue::Number(hdd_fit.cdd_slope),
            ),
            (
                "dshw_mape_pct".to_string(),
                JsonValue::Number(dshw_fit.in_sample_metrics.mape_pct),
            ),
            (
                "mean_pinball_loss_19q".to_string(),
                JsonValue::Number(q_fit.in_sample_pinball.mean_pinball_loss),
            ),
            ("cmip6_impacts".to_string(), JsonValue::Array(impacts)),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }

    println!("==========================================================================");
    println!(" loadfcst v{VERSION} — Pure Base Rust Load Forecasting & Climate Econometrics");
    println!(" Dataset: Deterministic 1-Year Hourly Series (n={n_hours}, threads={threads})");
    println!("==========================================================================");
    println!(
        " [1] Tao Hong (2014) Vanilla (p={}, rank={})   | R2={:.5} | RMSE={:6.2} MW | MAPE={:.3}% | {:.1} ms",
        th_fit.design.n_features,
        th_fit.ols.rank,
        th_fit.ols.r_squared,
        th_fit.in_sample_metrics.rmse,
        th_fit.in_sample_metrics.mape_pct,
        th_ms
    );
    println!(
        " [2] Penalized Cubic B-Spline (REML, 8 knots)   | lambda={:.3e} | EDF={:.2} (spline={:.2}) | {:.1} ms",
        sp_fit.lambda, sp_fit.edf_total, sp_fit.edf_spline, sp_ms
    );
    print!("     Response vs 18C:");
    for pt in &curve_pts {
        print!("  {:+.0}C:{:+.0}MW", pt.temp_c, pt.response);
    }
    println!();
    println!(
        " [3] Quadratic HDD/CDD (base 18.33C / 65F)      | HDD={:6.2} MW/C | CDD={:6.2} MW/C | R2={:.4}",
        hdd_fit.hdd_slope, hdd_fit.cdd_slope, hdd_fit.ols.r_squared
    );
    println!(
        " [4] DSHW 24h+168h + AR(1) (n={}h opt)         | phi={:.3} | RMSE={:6.2} MW | MAPE={:.3}% | {:.1} ms",
        dshw_slice.len(),
        dshw_fit.params.phi,
        dshw_fit.in_sample_metrics.rmse,
        dshw_fit.in_sample_metrics.mape_pct,
        dshw_ms
    );
    println!(
        " [5] Multi-Quantile Pinball (q=0.05..0.95, 19q) | Mean PL={:6.2} MW | CRPS={:6.2} MW | {:.1} ms",
        q_fit.in_sample_pinball.mean_pinball_loss,
        q_fit.in_sample_pinball.crps_approx,
        q_ms
    );
    println!(
        " [6] CMIP6 Climate Stress (baseline peak={:.1} MW, 200 HAC draws, {:.1} ms):",
        stress_rep.baseline_peak_mw, cm_ms
    );
    for imp in &stress_rep.impacts {
        println!(
            "     {:18} | dEnergy={:+6.2}% | dPeak={:+7.1} MW ({:+5.2}%, SE={:5.1}) | exc={}h",
            imp.scenario_name,
            imp.delta_energy_pct.estimate,
            imp.delta_peak_mw.estimate,
            imp.delta_peak_pct.estimate,
            imp.delta_peak_mw.std_error,
            imp.exceedance_hours
        );
    }
    println!("--------------------------------------------------------------------------");
    println!(
        " Total Demo Runtime: {:.1} ms (0 external crates, pure std)",
        total_ms
    );
    println!("==========================================================================");
    Ok(())
}

fn cmd_tao_hong(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 8_760)?;
    let lag_hours = parse_usize_flag(args, "--lag-hours", 0)?;
    let moving_avg_days = parse_usize_flag(args, "--ma-days", 0)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);

    let t0 = Instant::now();
    let mut cfg = TaoHongConfig {
        lag_hours,
        moving_avg_days,
        ..TaoHongConfig::default()
    };
    if let Some(hac) = &mut cfg.hac_config {
        hac.n_threads = threads;
    }
    let fit = TaoHongModel::fit_with_threads(&records, &cfg, threads)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    if as_json || find_flag_value(args, "--output").is_some() {
        let doc = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("tao_hong".to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Int(fit.design.n_obs as i64)),
            (
                "n_features".to_string(),
                JsonValue::Int(fit.design.n_features as i64),
            ),
            ("rank".to_string(), JsonValue::Int(fit.ols.rank as i64)),
            (
                "r_squared".to_string(),
                JsonValue::Number(fit.ols.r_squared),
            ),
            (
                "rmse".to_string(),
                JsonValue::Number(fit.in_sample_metrics.rmse),
            ),
            (
                "mae".to_string(),
                JsonValue::Number(fit.in_sample_metrics.mae),
            ),
            (
                "mape_pct".to_string(),
                JsonValue::Number(fit.in_sample_metrics.mape_pct),
            ),
            (
                "hac_bandwidth".to_string(),
                JsonValue::Int(
                    fit.hac_cov
                        .as_ref()
                        .map(|h| h.bandwidth_used as i64)
                        .unwrap_or(0),
                ),
            ),
            ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "Tao Hong Fit (n={}, p={}, rank={}): R2={:.6}, RMSE={:.2} MW, MAPE={:.3}%, elapsed={:.1} ms",
        fit.design.n_obs,
        fit.design.n_features,
        fit.ols.rank,
        fit.ols.r_squared,
        fit.in_sample_metrics.rmse,
        fit.in_sample_metrics.mape_pct,
        elapsed_ms
    );
    Ok(())
}

fn cmd_spline(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 8_760)?;
    let k_int = parse_usize_flag(args, "--knots", 8)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

    let t0 = Instant::now();
    let mut cfg = PenalizedSplineConfig {
        knots: KnotPlacement::Quantile(k_int),
        ..PenalizedSplineConfig::default()
    };
    if let Some(hac) = &mut cfg.hac_config {
        hac.n_threads = threads;
    }
    let fit = fit_penalized_spline(&y, &temps, None, &cfg)?;
    let grid: Vec<f64> = (-5..=40).step_by(5).map(f64::from).collect();
    let curve = evaluate_spline_response_curve(&fit, &grid, true)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    if as_json || find_flag_value(args, "--output").is_some() {
        let pts: Vec<JsonValue> = curve
            .iter()
            .map(|pt| {
                JsonValue::Object(vec![
                    ("temp_c".to_string(), JsonValue::Number(pt.temp_c)),
                    ("response_mw".to_string(), JsonValue::Number(pt.response)),
                    ("std_error".to_string(), JsonValue::Number(pt.std_error)),
                ])
            })
            .collect();
        let doc = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("penalized_cubic_bspline".to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Int(y.len() as i64)),
            ("lambda".to_string(), JsonValue::Number(fit.lambda)),
            ("edf_total".to_string(), JsonValue::Number(fit.edf_total)),
            ("edf_spline".to_string(), JsonValue::Number(fit.edf_spline)),
            ("rss".to_string(), JsonValue::Number(fit.rss)),
            ("response_curve".to_string(), JsonValue::Array(pts)),
            ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "Penalized Cubic B-Spline (n={}, lambda={:.4e}, edf={:.2}, spline_edf={:.2}, elapsed={:.1} ms)",
        y.len(),
        fit.lambda,
        fit.edf_total,
        fit.edf_spline,
        elapsed_ms
    );
    for pt in &curve {
        println!(
            "  T={:5.1} C -> delta={:+8.2} MW (SE={:.2}, 95% CI=[{:+.1}, {:+.1}])",
            pt.temp_c, pt.response, pt.std_error, pt.ci_lower_95, pt.ci_upper_95
        );
    }
    Ok(())
}

fn cmd_temp_bins(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 8_760)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();
    let mut cfg = TemperatureBinConfig::default();
    if let Some(hac) = &mut cfg.hac_config {
        hac.n_threads = threads;
    }
    let fit = fit_temperature_bins(&y, &temps, None, None, &cfg)?;

    if as_json || find_flag_value(args, "--output").is_some() {
        let bins: Vec<JsonValue> = fit
            .bin_estimates
            .iter()
            .map(|b| {
                JsonValue::Object(vec![
                    ("label".to_string(), JsonValue::String(b.label.clone())),
                    ("obs_count".to_string(), JsonValue::Int(b.obs_count as i64)),
                    ("estimate_mw".to_string(), JsonValue::Number(b.estimate)),
                    ("std_error".to_string(), JsonValue::Number(b.std_error)),
                    ("p_value".to_string(), JsonValue::Number(b.p_value)),
                ])
            })
            .collect();
        let doc = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("temperature_bins".to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Int(y.len() as i64)),
            (
                "r_squared".to_string(),
                JsonValue::Number(fit.ols.r_squared),
            ),
            ("bins".to_string(), JsonValue::Array(bins)),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "Temperature-Bin Response Model (n={}, R2={:.5}):",
        y.len(),
        fit.ols.r_squared
    );
    for b in &fit.bin_estimates {
        println!(
            "  {:16} (n={:5}): {:+8.2} MW (SE={:6.2}, p={:.4})",
            b.label, b.obs_count, b.estimate, b.std_error, b.p_value
        );
    }
    Ok(())
}

fn cmd_hdd_cdd(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 8_760)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();
    let mut cfg = HddCddConfig::default();
    if let Some(hac) = &mut cfg.hac_config {
        hac.n_threads = threads;
    }
    let fit = fit_hdd_cdd(&y, &temps, None, &cfg)?;

    if as_json || find_flag_value(args, "--output").is_some() {
        let doc = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("hdd_cdd".to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Int(y.len() as i64)),
            (
                "base_heat_c".to_string(),
                JsonValue::Number(fit.config.base_heat_c),
            ),
            (
                "base_cool_c".to_string(),
                JsonValue::Number(fit.config.base_cool_c),
            ),
            ("hdd_slope".to_string(), JsonValue::Number(fit.hdd_slope)),
            ("cdd_slope".to_string(), JsonValue::Number(fit.cdd_slope)),
            (
                "r_squared".to_string(),
                JsonValue::Number(fit.ols.r_squared),
            ),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "HDD/CDD Model (n={}, R2={:.5}): HDD={:.2} MW/C (quad={:?}), CDD={:.2} MW/C (quad={:?})",
        y.len(),
        fit.ols.r_squared,
        fit.hdd_slope,
        fit.hdd_quad,
        fit.cdd_slope,
        fit.cdd_quad
    );
    Ok(())
}

fn cmd_dshw(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 1_344)?;
    let horizon = parse_usize_flag(args, "--horizon", 24)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let cfg = DshwConfig {
        n_threads: threads,
        ..DshwConfig::default()
    };
    let fit = DshwModel::fit(&y, &cfg)?;
    let fc = DshwModel::forecast(&fit, horizon)?;

    if as_json || find_flag_value(args, "--output").is_some() {
        let doc = JsonValue::Object(vec![
            ("model".to_string(), JsonValue::String("dshw".to_string())),
            ("n_obs".to_string(), JsonValue::Int(y.len() as i64)),
            ("alpha".to_string(), JsonValue::Number(fit.params.alpha)),
            ("delta".to_string(), JsonValue::Number(fit.params.delta)),
            ("omega".to_string(), JsonValue::Number(fit.params.omega)),
            ("phi".to_string(), JsonValue::Number(fit.params.phi)),
            (
                "rmse".to_string(),
                JsonValue::Number(fit.in_sample_metrics.rmse),
            ),
            (
                "mape_pct".to_string(),
                JsonValue::Number(fit.in_sample_metrics.mape_pct),
            ),
            ("forecast_point".to_string(), json_f64_arr(&fc.point)),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "DSHW Fit (n={}, alpha={:.4}, delta={:.4}, omega={:.4}, phi={:.4}): RMSE={:.2} MW, MAPE={:.3}%",
        y.len(),
        fit.params.alpha,
        fit.params.delta,
        fit.params.omega,
        fit.params.phi,
        fit.in_sample_metrics.rmse,
        fit.in_sample_metrics.mape_pct
    );
    Ok(())
}

fn cmd_quantile(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 2_160)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let th_cfg = TaoHongConfig {
        hac_config: None,
        ..TaoHongConfig::default()
    };
    let (x, y, _) = TaoHongModel::build_design_matrix(&records, &th_cfg)?;
    let q_cfg = QuantileConfig {
        n_threads: threads,
        ..QuantileConfig::default()
    };
    let fit = QuantileModel::fit_multi(&x, &y, None, &q_cfg)?;

    if as_json || find_flag_value(args, "--output").is_some() {
        let doc = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String("multi_quantile_pinball".to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Int(y.len() as i64)),
            (
                "n_quantiles".to_string(),
                JsonValue::Int(fit.fits.len() as i64),
            ),
            (
                "mean_pinball_loss".to_string(),
                JsonValue::Number(fit.in_sample_pinball.mean_pinball_loss),
            ),
            (
                "crps_approx".to_string(),
                JsonValue::Number(fit.in_sample_pinball.crps_approx),
            ),
            (
                "raw_crossing_count".to_string(),
                JsonValue::Int(fit.raw_crossing_count as i64),
            ),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "Multi-Quantile Pinball Fit (n={}, M={}): mean_pinball={:.2} MW, CRPS={:.2} MW, crossings_fixed={}",
        y.len(),
        fit.fits.len(),
        fit.in_sample_pinball.mean_pinball_loss,
        fit.in_sample_pinball.crps_approx,
        fit.raw_crossing_count
    );
    Ok(())
}

fn cmd_climate_stress(args: &[String], as_json: bool) -> Result<()> {
    let records = load_hourly_from_args(args, 8_760)?;
    let n_scen = parse_usize_flag(args, "--scenarios", 3)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);

    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();
    let fit = fit_penalized_spline(&y, &temps, None, &PenalizedSplineConfig::default())?;

    let scenarios = if n_scen >= 20 {
        let hot_p90 = empirical_quantile_type7(&temps, 0.90)?;
        Cmip6Scenario::standard_twenty_scenarios(hot_p90)
    } else {
        Cmip6Scenario::core_three_scenarios()
    };
    let stress_cfg = StressTestConfig {
        scenarios,
        uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 200 },
        n_threads: threads,
        ..StressTestConfig::default()
    };
    let report = run_climate_stress_test(
        &records,
        StressResponseModel::PenalizedSpline(&fit),
        &stress_cfg,
    )?;

    if as_json || find_flag_value(args, "--output").is_some() {
        let impacts: Vec<JsonValue> = report
            .impacts
            .iter()
            .map(|imp| {
                JsonValue::Object(vec![
                    (
                        "scenario".to_string(),
                        JsonValue::String(imp.scenario_name.clone()),
                    ),
                    ("ssp".to_string(), JsonValue::String(imp.ssp_code.clone())),
                    (
                        "delta_energy_pct".to_string(),
                        JsonValue::Number(imp.delta_energy_pct.estimate),
                    ),
                    (
                        "delta_peak_mw".to_string(),
                        JsonValue::Number(imp.delta_peak_mw.estimate),
                    ),
                    (
                        "delta_peak_pct".to_string(),
                        JsonValue::Number(imp.delta_peak_pct.estimate),
                    ),
                    (
                        "exceedance_hours".to_string(),
                        JsonValue::Int(imp.exceedance_hours as i64),
                    ),
                ])
            })
            .collect();
        let doc = JsonValue::Object(vec![
            (
                "baseline_energy_mwh".to_string(),
                JsonValue::Number(report.baseline_energy_mwh),
            ),
            (
                "baseline_peak_mw".to_string(),
                JsonValue::Number(report.baseline_peak_mw),
            ),
            ("impacts".to_string(), JsonValue::Array(impacts)),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "CMIP6 Climate Stress Report (n={}, baseline peak={:.1} MW):",
        report.n_obs, report.baseline_peak_mw
    );
    for imp in &report.impacts {
        println!(
            "  {:34} | dE={:+6.2}% | dPeak={:+7.1} MW ({:+5.2}%) | exc_hrs={}",
            imp.scenario_name,
            imp.delta_energy_pct.estimate,
            imp.delta_peak_mw.estimate,
            imp.delta_peak_pct.estimate,
            imp.exceedance_hours
        );
    }
    Ok(())
}

fn cmd_backtest(args: &[String], as_json: bool) -> Result<()> {
    let folds = parse_usize_flag(args, "--folds", 30)?;
    let horizon = parse_usize_flag(args, "--horizon", 24)?;
    let threads = resolve_thread_count(parse_usize_flag(args, "--threads", 0)?);
    let records = load_hourly_from_args(args, 8_760 + folds * horizon)?;
    let first_origin = records.len() - folds * horizon;

    let bt_cfg = BacktestConfig {
        window: BacktestWindow::Expanding,
        first_origin,
        n_folds: folds,
        step_hours: horizon,
        horizon_hours: horizon,
        refit_every_folds: 1,
        n_threads: threads,
    };
    let th_cfg = TaoHongConfig {
        hac_config: None,
        ..TaoHongConfig::default()
    };

    let summary = run_rolling_backtest(&records, "TaoHong-Vanilla", &bt_cfg, |train, test| {
        let fit = TaoHongModel::fit(train, &th_cfg)?;
        TaoHongModel::predict(&fit, &[], test)
    })?;

    if as_json || find_flag_value(args, "--output").is_some() {
        let doc = JsonValue::Object(vec![
            (
                "model".to_string(),
                JsonValue::String(summary.model_name.clone()),
            ),
            (
                "n_folds".to_string(),
                JsonValue::Int(summary.folds.len() as i64),
            ),
            (
                "pooled_rmse".to_string(),
                JsonValue::Number(summary.pooled_metrics.rmse),
            ),
            (
                "pooled_mae".to_string(),
                JsonValue::Number(summary.pooled_metrics.mae),
            ),
            (
                "pooled_mape_pct".to_string(),
                JsonValue::Number(summary.pooled_metrics.mape_pct),
            ),
            (
                "total_elapsed_ms".to_string(),
                JsonValue::Number(summary.total_elapsed_ms),
            ),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "Rolling Backtest [{}] ({} folds x {}h): RMSE={:.2} MW, MAPE={:.3}%, elapsed={:.1} ms",
        summary.model_name,
        summary.folds.len(),
        horizon,
        summary.pooled_metrics.rmse,
        summary.pooled_metrics.mape_pct,
        summary.total_elapsed_ms
    );
    Ok(())
}

fn print_usage() {
    println!(
        "loadfcst {VERSION} — Electricity Load Forecasting & Climate-Damage Econometrics\n\
         \n\
         USAGE:\n\
         \x20 loadfcst <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
         \x20 estimate         Run full estimation suite on CSV (--input, --output, --threads)\n\
         \x20 parity           Run exact parity suite and emit machine-readable JSON (--input, --output)\n\
         \x20 bench            Run cold + warm multi-core timing benchmark (--input, --runs, --threads, --output)\n\
         \x20 demo             Run self-contained synthetic demonstration and print formatted summary\n\
         \n\
         ESTIMATOR COMMANDS:\n\
         \x20 info             Show build metadata, CPU parallelism, and CMIP6 presets (--json)\n\
         \x20 tao-hong         Fit Tao Hong (2014/2016) vanilla or recency-effect hourly load model\n\
         \x20 spline           Fit penalized cubic B-spline temperature-response curve (GCV/REML)\n\
         \x20 temp-bins        Fit Deschenes-Greenstone temperature-bin model (HAC / Driscoll-Kraay)\n\
         \x20 hdd-cdd          Fit piecewise-linear / nonlinear HDD-CDD response model\n\
         \x20 dshw             Fit Double-Seasonal Holt-Winters (24h + 168h) exponential smoothing\n\
         \x20 quantile         Fit multi-quantile Pinball-Loss load model (q=0.05..0.95)\n\
         \x20 climate-stress   Run CMIP6 +1.5C/+2.5C/+4.0C & 20-scenario peak-demand stress tests\n\
         \x20 backtest         Run rolling 365-day hourly load backtest across CPU cores\n\
         \x20 help             Show this help message\n\
         \x20 version          Print version\n\
         \n\
         COMMON OPTIONS:\n\
         \x20 --input <CSV>      Path to hourly, daily, or EIA panel CSV file\n\
         \x20 --output <JSON>    Path to write machine-readable JSON results\n\
         \x20 --runs <R>         Number of warm benchmark repetitions (default: 3)\n\
         \x20 --threads <N>      Worker thread count via std::thread::scope (0 = auto)\n\
         \x20 --synthetic <N>    Length of synthetic hourly benchmark series\n\
         \x20 --json             Emit structured JSON output"
    );
}

fn print_info(args: &[String], as_json: bool) -> Result<()> {
    let core_scenarios = Cmip6Scenario::core_three_scenarios();
    let threads = available_threads();
    if as_json || find_flag_value(args, "--output").is_some() {
        let scenarios_json: Vec<JsonValue> = core_scenarios
            .iter()
            .map(|s| {
                JsonValue::Object(vec![
                    ("name".to_string(), JsonValue::String(s.name.clone())),
                    (
                        "ssp_code".to_string(),
                        JsonValue::String(s.ssp_code.clone()),
                    ),
                    (
                        "nominal_delta_c".to_string(),
                        JsonValue::Number(s.nominal_delta_c),
                    ),
                ])
            })
            .collect();
        let doc = JsonValue::Object(vec![
            (
                "crate".to_string(),
                JsonValue::String("loadfcst".to_string()),
            ),
            (
                "version".to_string(),
                JsonValue::String(VERSION.to_string()),
            ),
            ("external_dependencies".to_string(), JsonValue::Int(0)),
            (
                "available_threads".to_string(),
                JsonValue::Int(threads as i64),
            ),
            (
                "core_cmip6_scenarios".to_string(),
                JsonValue::Array(scenarios_json),
            ),
        ]);
        write_json_output(args, &doc, as_json)?;
        if as_json {
            return Ok(());
        }
    }
    println!(
        "loadfcst {VERSION} (pure base Rust, 0 external dependencies, {threads} logical CPUs)"
    );
    println!("Core CMIP6 scenarios:");
    for s in &core_scenarios {
        println!(
            "  - {} [{}]: +{:.1} C",
            s.name, s.ssp_code, s.nominal_delta_c
        );
    }
    Ok(())
}
