//! End-to-end tests for Tao Hong (2014/2016) vanilla & recency models, Deschenes-Greenstone
//! temperature-bin & HDD/CDD models, Double-Seasonal Holt-Winters (DSHW), multi-quantile
//! Pinball-Loss load forecasting, CMIP6 +1.5C/+2.5C/+4.0C & 20-scenario climate stress tests,
//! rolling backtests, Diebold-Mariano tests, and strict error handling.

use loadfcst_core::backtest::{run_rolling_backtest, BacktestConfig, BacktestWindow};
use loadfcst_core::calendar::{
    celsius_to_fahrenheit, fahrenheit_to_celsius, STANDARD_DEGREE_DAY_BASE_C,
};
use loadfcst_core::climate::{
    apply_warming_transform, run_climate_stress_test, run_quantile_peak_stress_test, Cmip6Scenario,
    StressResponseModel, StressTestConfig, UncertaintyMethod,
};
use loadfcst_core::cov::{BandwidthSelection, DriscollKraayConfig, NeweyWestConfig, PanelIndex};
use loadfcst_core::dshw::{DshwConfig, DshwModel, DshwParams, DshwSeasonality};
use loadfcst_core::linalg::empirical_quantile_type7;
use loadfcst_core::metrics::{compute_forecast_metrics, diebold_mariano_test, DieboldMarianoLoss};
use loadfcst_core::quantile::{NonCrossingMethod, QuantileConfig, QuantileModel, QuantileSolver};
use loadfcst_core::rng::{generate_synthetic_hourly_series, SyntheticLoadConfig};
use loadfcst_core::spline::{
    aggregate_temperatures_to_bin_counts, fit_hdd_cdd, fit_penalized_spline,
    fit_temperature_bin_counts, fit_temperature_bins, BSplineBasis, FixedEffectsSpec, HddCddConfig,
    KnotPlacement, PenalizedSplineConfig, PenaltyType, SplineExtrapolation, TemperatureBinConfig,
};
use loadfcst_core::tao_hong::{
    HolidayTreatment, RecencyInteractionScope, TaoHongConfig, TaoHongModel,
};
use loadfcst_core::LoadfcstError;

#[test]
fn tao_hong_vanilla_285_cols_and_parallel_recency_selection() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 8_760,
        seed: 202_601,
        ..SyntheticLoadConfig::default()
    })
    .expect("generate 1yr synthetic hourly series");

    let cfg = TaoHongConfig {
        hac_config: Some(NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(24),
            n_threads: 2,
            ..NeweyWestConfig::default()
        }),
        ..TaoHongConfig::default()
    };
    assert_eq!(cfg.expected_feature_count(), 285);

    let fit =
        TaoHongModel::fit_with_threads(&series.records, &cfg, 4).expect("TaoHongModel::fit 4t");
    let fit_1t =
        TaoHongModel::fit_with_threads(&series.records, &cfg, 1).expect("TaoHongModel::fit 1t");
    assert_eq!(fit.design.n_features, 285);
    assert_eq!(fit.design.n_obs, 8_760);
    assert_eq!(
        fit.ols.rank, 285,
        "full 1-year series must be full rank 285"
    );
    assert_eq!(fit.ols.rank, fit_1t.ols.rank);
    let max_coef_diff = fit
        .ols
        .coefficients
        .iter()
        .zip(fit_1t.ols.coefficients.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_coef_diff < 1e-9,
        "TSQR 4-thread vs 1-thread Tao Hong coefficient max diff = {max_coef_diff:e}"
    );
    let max_hac_rel_diff = fit
        .hac_cov
        .as_ref()
        .expect("HAC 4t")
        .std_errors
        .iter()
        .zip(fit_1t.hac_cov.as_ref().expect("HAC 1t").std_errors.iter())
        .map(|(&a, &b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_hac_rel_diff < 1e-7,
        "TSQR 4-thread vs 1-thread HAC SE max rel diff = {max_hac_rel_diff:e}"
    );
    assert!(
        fit.ols.r_squared > 0.90,
        "Tao Hong vanilla R2 should exceed 0.90, got {}",
        fit.ols.r_squared
    );
    assert!(
        fit.in_sample_metrics.mape_pct < 3.0,
        "Tao Hong MAPE should be < 3%, got {}%",
        fit.in_sample_metrics.mape_pct
    );
    let hac = fit.hac_cov.as_ref().expect("HAC cov");
    assert_eq!(hac.std_errors.len(), 285);
    assert!(hac.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));

    // Recency model with HolidayTreatment::AdditiveHourInteraction
    let rec_cfg = TaoHongConfig {
        lag_hours: 2,
        moving_avg_days: 1,
        recency_scope: RecencyInteractionScope::CubicOnly,
        holiday_treatment: HolidayTreatment::AdditiveHourInteraction,
        hac_config: None,
        ..TaoHongConfig::default()
    };
    let train = &series.records[..8_000];
    let val = &series.records[8_000..];
    let rec_fit = TaoHongModel::fit(train, &rec_cfg).expect("recency fit");
    assert_eq!(rec_fit.design.n_features, 285 + 24 + 3 * 3);
    let preds = TaoHongModel::predict(&rec_fit, &train[train.len() - 24..], val).expect("predict");
    assert_eq!(preds.len(), val.len());
    let val_actual: Vec<f64> = val.iter().map(|r| r.load_mw).collect();
    let val_m = compute_forecast_metrics(&val_actual, &preds).expect("val metrics");
    assert!(
        val_m.mape_pct < 3.0,
        "out-of-sample recency MAPE={}",
        val_m.mape_pct
    );

    // Parallel vs serial recency selection determinism (on fast 1500h train + 240h val split)
    let sel_tr = &series.records[..1_500];
    let sel_va = &series.records[1_500..1_740];
    let sel_1 = TaoHongModel::select_recency_pair(sel_tr, sel_va, &rec_cfg, &[0, 1, 2], &[0, 1], 1)
        .expect("select 1t");
    let sel_4 = TaoHongModel::select_recency_pair(sel_tr, sel_va, &rec_cfg, &[0, 1, 2], &[0, 1], 4)
        .expect("select 4t");
    assert_eq!(sel_1.best.lag_hours, sel_4.best.lag_hours);
    assert_eq!(sel_1.best.moving_avg_days, sel_4.best.moving_avg_days);
    assert!(
        (sel_1.best.validation_metrics.mape_pct - sel_4.best.validation_metrics.mape_pct).abs()
            < 1e-12
    );
}

#[test]
fn deschenes_greenstone_temp_bins_twoway_fe_and_hdd_cdd() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 4_320,
        seed: 77,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();

    // 1. High-frequency temperature-bin model with Newey-West HAC
    let bin_cfg = TemperatureBinConfig {
        hac_config: Some(NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(12),
            ..NeweyWestConfig::default()
        }),
        ..TemperatureBinConfig::default()
    };
    let bin_fit = fit_temperature_bins(&y, &temps, None, None, &bin_cfg).expect("bin_fit");
    let ref_est = bin_fit
        .bin_estimates
        .iter()
        .find(|b| b.is_reference)
        .expect("ref bin");
    assert_eq!(ref_est.estimate, 0.0);
    // Extreme hot bin (>35C or highest populated bin) and cold bin (<0C) must exceed comfort bin!
    let cold_est = bin_fit.bin_estimates.first().expect("cold");
    let hot_est = bin_fit
        .bin_estimates
        .iter()
        .rev()
        .find(|b| b.obs_count > 10)
        .expect("hot");
    assert!(
        cold_est.estimate > 0.0,
        "cold bin should raise load: {}",
        cold_est.estimate
    );
    assert!(
        hot_est.estimate > 0.0,
        "hot bin should raise load: {}",
        hot_est.estimate
    );

    // 2. Aggregated exposure-count panel model with Two-Way FE + Driscoll-Kraay SEs
    let edges = vec![5.0, 15.0, 22.0, 28.0]; // 5 bins, ref = 2 ([15, 22))
    let n_units = 8_usize;
    let n_periods = 15_usize;
    let mut unit_ids = Vec::new();
    let mut time_ids = Vec::new();
    let mut y_panel = Vec::new();
    let mut daily_periods: Vec<Vec<f64>> = Vec::new();
    let true_thetas = [14.0, 5.0, 0.0, 9.0, 22.0];

    for u in 0..n_units {
        for t in 0..n_periods {
            // Unbalanced: skip one interior cell to exercise alternating projection FE solver
            if u == 3 && t == 7 {
                continue;
            }
            unit_ids.push(u);
            time_ids.push(t);
            let mut daily_temps = Vec::with_capacity(30);
            for d in 0..30 {
                let seasonal = 16.0 + 13.0 * (2.0 * std::f64::consts::PI * (t as f64) / 12.0).sin();
                let lat_shift = (u as f64 - 3.5) * 1.8;
                let day_var = 4.5 * ((d as f64 * 1.7 + u as f64 + t as f64).cos());
                daily_temps.push(seasonal + lat_shift + day_var);
            }
            daily_periods.push(daily_temps);
        }
    }
    let exposure_mat = aggregate_temperatures_to_bin_counts(&daily_periods, &edges).expect("agg");
    for (row_idx, (&u, &t)) in unit_ids.iter().zip(time_ids.iter()).enumerate() {
        let fe_u = 100.0 * (u as f64);
        let fe_t = 35.0 * (t as f64);
        let mut y_val = fe_u + fe_t;
        for (b, &theta_b) in true_thetas.iter().enumerate() {
            y_val += theta_b * exposure_mat.get(row_idx, b).expect("exp get");
        }
        y_val += 0.25 * ((u * 13 + t * 7) as f64).sin();
        y_panel.push(y_val);
    }
    let panel_cfg = TemperatureBinConfig {
        bin_edges_c: edges,
        reference_bin: 2,
        fixed_effects: FixedEffectsSpec::TwoWay,
        hac_config: None,
        driscoll_kraay_config: Some(DriscollKraayConfig {
            bandwidth: BandwidthSelection::Fixed(2),
            ..DriscollKraayConfig::default()
        }),
    };
    let panel_idx = PanelIndex { unit_ids, time_ids };
    let count_fit =
        fit_temperature_bin_counts(&y_panel, &exposure_mat, None, Some(&panel_idx), &panel_cfg)
            .expect("fit_temperature_bin_counts");
    assert_eq!(count_fit.absorbed_fe_dof, n_units + n_periods - 1);
    assert!(count_fit.cov_driscoll_kraay.is_some());
    for (b, &true_th) in true_thetas.iter().enumerate() {
        let est = count_fit.bin_estimates[b].estimate;
        assert!(
            (est - true_th).abs() < 0.25,
            "TwoWay FE bin {b} recovery failed: est={est}, true={true_th}"
        );
    }

    // 3. Piecewise-linear & quadratic HDD/CDD + profile threshold estimation
    assert!((celsius_to_fahrenheit(STANDARD_DEGREE_DAY_BASE_C) - 65.0).abs() < 1e-12);
    assert!((fahrenheit_to_celsius(65.0) - STANDARD_DEGREE_DAY_BASE_C).abs() < 1e-12);

    let hdd_fit = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default()).expect("hdd_cdd");
    assert!(hdd_fit.hdd_slope > 0.0, "HDD slope should be positive");
    assert!(hdd_fit.cdd_slope > 0.0, "CDD slope should be positive");

    let thresh_cfg = HddCddConfig {
        include_quadratic_tails: false,
        estimate_thresholds: true,
        hac_config: None,
        ..HddCddConfig::default()
    };
    let thresh_fit = fit_hdd_cdd(&y, &temps, None, &thresh_cfg).expect("hdd_cdd thresholds");
    assert!(thresh_fit.config.base_heat_c <= thresh_fit.config.base_cool_c);
    assert!(thresh_fit.hdd_slope > 0.0 && thresh_fit.cdd_slope > 0.0);
    assert!(
        thresh_fit.ols.r_squared >= hdd_fit.ols.r_squared - 0.05 && thresh_fit.ols.r_squared > 0.15,
        "temperature-only HDD/CDD R2={}",
        thresh_fit.ols.r_squared
    );
}

#[test]
fn dshw_multiplicative_and_additive_optimization_and_forecast() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 672, // 4 weeks = 4 * 168
        seed: 31415,
        ..SyntheticLoadConfig::default()
    })
    .expect("4-week series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();

    // Fixed-parameter SSE evaluation vs full fit consistency
    let fixed_p = DshwParams::default();
    let cfg_fixed = DshwConfig {
        seasonality: DshwSeasonality::Multiplicative,
        fixed_params: Some(fixed_p),
        ..DshwConfig::default()
    };
    let sse_direct = DshwModel::evaluate_sse(&y, &cfg_fixed, &fixed_p).expect("evaluate_sse");
    let fit_fixed = DshwModel::fit(&y, &cfg_fixed).expect("fit fixed");
    assert!((sse_direct - fit_fixed.sse).abs() < 1e-9);

    // Optimized Multiplicative DSHW must beat or match default fixed params
    let cfg_opt = DshwConfig {
        seasonality: DshwSeasonality::Multiplicative,
        max_iter: 120,
        n_threads: 2,
        ..DshwConfig::default()
    };
    let fit_opt = DshwModel::fit(&y, &cfg_opt).expect("fit opt mult");
    assert!(
        fit_opt.sse <= fit_fixed.sse * 1.0001,
        "optimized SSE {} should not exceed fixed SSE {}",
        fit_opt.sse,
        fit_fixed.sse
    );
    assert!(fit_opt.in_sample_metrics.mape_pct < 5.0);

    let fc = DshwModel::forecast(&fit_opt, 24).expect("forecast 24h");
    assert_eq!(fc.point.len(), 24);
    for k in 0..24 {
        assert!(fc.point[k] > 0.0 && fc.point[k].is_finite());
        assert!(fc.lower_95[k] < fc.point[k] && fc.point[k] < fc.upper_95[k]);
    }

    // Additive DSHW with trend enabled
    let cfg_add = DshwConfig {
        seasonality: DshwSeasonality::Additive,
        include_trend: true,
        include_ar1: true,
        max_iter: 80,
        n_threads: 1,
        ..DshwConfig::default()
    };
    let fit_add = DshwModel::fit(&y, &cfg_add).expect("fit opt add");
    let fc_add = DshwModel::forecast(&fit_add, 24).expect("forecast add");
    assert_eq!(fc_add.point.len(), 24);
    assert!(fc_add.point.iter().all(|v| v.is_finite()));
}

#[test]
fn multi_quantile_pinball_and_huber_penalized_spline() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 1_200,
        seed: 555,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();

    let basis = BSplineBasis::from_temperatures(
        &temps,
        3,
        &KnotPlacement::Quantile(5),
        SplineExtrapolation::LinearBoundary,
    )
    .expect("basis");
    let x_b = basis.eval_matrix(&temps).expect("B");
    let p_mat = basis
        .penalty_matrix(PenaltyType::SecondDifference)
        .expect("P_diff");

    // 1. Default 19-quantile Frisch-Newton IPM (q = 0.05..=0.95), 1 thread vs 4 threads
    let q_cfg_1 = QuantileConfig {
        n_threads: 1,
        tol: 1e-9,
        ..QuantileConfig::default()
    };
    let q_cfg_4 = QuantileConfig {
        n_threads: 4,
        tol: 1e-9,
        ..QuantileConfig::default()
    };
    let fit_1 = QuantileModel::fit_multi(&x_b, &y, None, &q_cfg_1).expect("fit 1t");
    let fit_4 = QuantileModel::fit_multi(&x_b, &y, None, &q_cfg_4).expect("fit 4t");
    assert_eq!(fit_1.fits.len(), 19);
    assert!(
        (fit_1.in_sample_pinball.mean_pinball_loss - fit_4.in_sample_pinball.mean_pinball_loss)
            .abs()
            < 1e-12
    );
    assert!(
        (fit_1.in_sample_pinball.crps_approx - 2.0 * fit_1.in_sample_pinball.mean_pinball_loss)
            .abs()
            < 1e-14
    );
    // Empirical CDF across 0.05..0.95 should increase monotonically
    for w in fit_1.in_sample_pinball.empirical_cdf.windows(2) {
        assert!(w[0] <= w[1] + 1e-12);
    }

    // 2. Huber-smoothed penalized spline quantile regression with PAVA non-crossing
    let huber_cfg = QuantileConfig {
        quantiles: vec![0.10, 0.50, 0.90],
        solver: QuantileSolver::HuberSmoothedIrls,
        non_crossing: NonCrossingMethod::IsotonicPava,
        penalty_lambda: 5.0,
        tol: 1e-7,
        max_iter: 150,
        n_threads: 2,
    };
    let hfit = QuantileModel::fit_multi(&x_b, &y, Some(&p_mat), &huber_cfg).expect("huber fit");
    let hfc = QuantileModel::predict(&hfit, &x_b).expect("huber predict");
    for row in &hfc.predictions {
        assert!(row[0] <= row[1] + 1e-12 && row[1] <= row[2] + 1e-12);
    }
}

#[test]
fn cmip6_climate_stress_core_and_twenty_scenarios() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 4_380,
        seed: 2050,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();
    let hot_p90 = empirical_quantile_type7(&temps, 0.90).expect("p90");

    let sp_fit = fit_penalized_spline(
        &y,
        &temps,
        None,
        &PenalizedSplineConfig {
            hac_config: Some(NeweyWestConfig {
                bandwidth: BandwidthSelection::Fixed(12),
                ..NeweyWestConfig::default()
            }),
            ..PenalizedSplineConfig::default()
        },
    )
    .expect("spline fit");

    // 1. Core 3 CMIP6 scenarios (+1.5C, +2.5C, +4.0C) with analytical delta method + HAC draws
    let core_cfg = StressTestConfig {
        scenarios: Cmip6Scenario::core_three_scenarios(),
        uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 50 },
        n_threads: 3,
        ..StressTestConfig::default()
    };
    let report = run_climate_stress_test(
        &series.records,
        StressResponseModel::PenalizedSpline(&sp_fit),
        &core_cfg,
    )
    .expect("core stress");
    assert_eq!(report.impacts.len(), 3);
    let dp_15 = report.impacts[0].delta_peak_mw.estimate;
    let dp_25 = report.impacts[1].delta_peak_mw.estimate;
    let dp_40 = report.impacts[2].delta_peak_mw.estimate;
    assert!(
        dp_40 > dp_25 && dp_25 > dp_15 && dp_15 > 0.0,
        "peak demand must escalate monotonically under warming: +1.5C={dp_15}, +2.5C={dp_25}, +4.0C={dp_40}"
    );
    assert!(report.impacts[2].exceedance_hours >= report.impacts[0].exceedance_hours);
    assert!(report.impacts[2].delta_energy_mwh.std_error > 0.0);

    // 2. 20-scenario CMIP6 grid with Krinsky-Robb HAC draws
    let twenty = Cmip6Scenario::standard_twenty_scenarios(hot_p90);
    assert_eq!(twenty.len(), 20);
    let twenty_cfg = StressTestConfig {
        scenarios: twenty,
        uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 60 },
        n_threads: 4,
        ..StressTestConfig::default()
    };
    let rep20 = run_climate_stress_test(
        &series.records,
        StressResponseModel::PenalizedSpline(&sp_fit),
        &twenty_cfg,
    )
    .expect("20-scenario stress");
    assert_eq!(rep20.impacts.len(), 20);
    assert!(rep20
        .impacts
        .iter()
        .all(|i| i.delta_peak_mw.std_error >= 0.0));

    // 3. Circular moving-block bootstrap on HDD/CDD model
    let hdd_fit = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default()).expect("hdd fit");
    let boot_cfg = StressTestConfig {
        scenarios: vec![Cmip6Scenario::core_three_scenarios()[2].clone()],
        uncertainty: UncertaintyMethod::CircularBlockBootstrap {
            n_replications: 12,
            block_len: 168,
        },
        n_threads: 2,
        ..StressTestConfig::default()
    };
    let rep_boot = run_climate_stress_test(
        &series.records,
        StressResponseModel::HddCdd(&hdd_fit),
        &boot_cfg,
    )
    .expect("bootstrap stress");
    assert_eq!(rep_boot.impacts.len(), 1);
    assert!(
        rep_boot.impacts[0].delta_peak_mw.ci_lower <= rep_boot.impacts[0].delta_peak_mw.ci_upper
    );

    // 4. Quantile peak-demand stress test (Tao Hong multi-quantile q = 0.50, 0.90, 0.95)
    let th_q_cfg = TaoHongConfig {
        include_trend: false,
        hac_config: None,
        ..TaoHongConfig::default()
    };
    let (x_q, y_q, _) = TaoHongModel::build_design_matrix(&series.records[..1_440], &th_q_cfg)
        .expect("build TaoHong design for QR");
    let q_fit = QuantileModel::fit_multi(
        &x_q,
        &y_q,
        None,
        &QuantileConfig {
            quantiles: vec![0.50, 0.90, 0.95],
            tol: 1e-8,
            n_threads: 3,
            ..QuantileConfig::default()
        },
    )
    .expect("q_fit");
    let q_stress = run_quantile_peak_stress_test(
        &series.records[..1_440],
        &th_q_cfg,
        &q_fit,
        &Cmip6Scenario::core_three_scenarios(),
    )
    .expect("run_quantile_peak_stress_test");
    assert_eq!(q_stress.len(), 3);
    assert!(q_stress[2].delta_q95_peak_mw > q_stress[0].delta_q95_peak_mw);

    // Direct warming transform sanity
    let shifted = apply_warming_transform(
        &series.records,
        &Cmip6Scenario::core_three_scenarios()[0].transform,
    )
    .expect("transform");
    assert!((shifted[0].temp_c - series.records[0].temp_c - 1.5).abs() < 1e-12);
}

#[test]
fn rolling_backtest_multithread_parity_and_diebold_mariano() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 1_500,
        seed: 8080,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");

    let bt_cfg_1 = BacktestConfig {
        window: BacktestWindow::Expanding,
        first_origin: 1_200,
        n_folds: 8,
        step_hours: 24,
        horizon_hours: 24,
        refit_every_folds: 2,
        n_threads: 1,
    };
    let bt_cfg_4 = BacktestConfig {
        n_threads: 4,
        ..bt_cfg_1.clone()
    };
    let th_cfg = TaoHongConfig {
        hac_config: None,
        ..TaoHongConfig::default()
    };

    let s1 = run_rolling_backtest(&series.records, "TH", &bt_cfg_1, |tr, te| {
        let f = TaoHongModel::fit(tr, &th_cfg)?;
        TaoHongModel::predict(&f, &[], te)
    })
    .expect("bt 1t");
    let s4 = run_rolling_backtest(&series.records, "TH", &bt_cfg_4, |tr, te| {
        let f = TaoHongModel::fit(tr, &th_cfg)?;
        TaoHongModel::predict(&f, &[], te)
    })
    .expect("bt 4t");

    assert_eq!(s1.folds.len(), 8);
    assert!((s1.pooled_metrics.rmse - s4.pooled_metrics.rmse).abs() < 1e-12);
    assert!((s1.pooled_metrics.mape_pct - s4.pooled_metrics.mape_pct).abs() < 1e-12);

    // Diebold-Mariano test comparing model 1 (small errors) vs model 2 (large errors)
    let e1: Vec<f64> = (0..200).map(|i| 1.0 + 0.3 * (i as f64).sin()).collect();
    let e2: Vec<f64> = (0..200).map(|i| 4.0 + 0.5 * (i as f64).cos()).collect();
    for loss in [
        DieboldMarianoLoss::SquaredError,
        DieboldMarianoLoss::AbsoluteError,
        DieboldMarianoLoss::Pinball(0.90),
    ] {
        let dm = diebold_mariano_test(&e1, &e2, loss, 24, None).expect("dm");
        assert!(dm.mean_diff < 0.0, "model 1 has strictly smaller loss");
        assert!(dm.p_value < 1e-6, "p_value={}", dm.p_value);
    }
}

#[test]
fn structured_error_handling_without_panics() {
    // Zero actual load triggers DivisionByZero in MAPE
    let err = compute_forecast_metrics(&[100.0, 0.0], &[99.0, 1.0]).expect_err("div0");
    assert!(matches!(err, LoadfcstError::DivisionByZero { .. }));

    // Non-finite input triggers NonFiniteValue
    let err = compute_forecast_metrics(&[100.0, f64::NAN], &[99.0, 1.0]).expect_err("nan");
    assert!(matches!(err, LoadfcstError::NonFiniteValue { .. }));

    // Multiplicative DSHW rejects non-positive series
    let bad_y = vec![-10.0; 400];
    let err = DshwModel::fit(&bad_y, &DshwConfig::default()).expect_err("non-pos");
    assert!(matches!(err, LoadfcstError::NonPositiveValues { .. }));

    // Quantile out of (0, 1) rejected
    let bad_q = QuantileConfig {
        quantiles: vec![0.0, 0.5],
        ..QuantileConfig::default()
    };
    let err = bad_q.validate().expect_err("bad quantile");
    assert!(matches!(err, LoadfcstError::InvalidQuantile { .. }));
}
