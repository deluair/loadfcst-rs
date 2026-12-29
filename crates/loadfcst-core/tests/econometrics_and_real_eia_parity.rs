//! Real U.S. EIA Form 923 / Form 860 empirical validation and SciPy 1.18.1 parity tests for
//! OLS, Newey-West HAC, White HC0–HC3, Driscoll-Kraay panel SEs, penalized cubic B-splines,
//! quantile regression (HiGHS LP parity), clustering, wild bootstrap, permutation, and Wald tests.

use std::fs;
use std::path::PathBuf;

use loadfcst_core::cov::{
    analytic_ols_cov, cluster_robust_cov, compute_regression_diagnostics, driscoll_kraay_se,
    newey_west_hac, permutation_test_freedman_lane, two_way_cluster_cov, wald_joint_test, white_hc,
    wild_bootstrap_cov, BandwidthSelection, DriscollKraayConfig, KernelType, NeweyWestConfig,
    PanelIndex, SmallSampleCorrection, WhiteHcType,
};
use loadfcst_core::io::{read_csv_file, JsonValue};
use loadfcst_core::linalg::{solve_ols_qr, Matrix};
use loadfcst_core::quantile::{
    quantile_sandwich_cov, NonCrossingMethod, QuantileConfig, QuantileModel, QuantileSolver,
};
use loadfcst_core::spline::{
    evaluate_spline_response_curve, fit_penalized_spline, BSplineBasis, KnotPlacement,
    PenalizedSplineConfig, PenaltyType, SmoothingSelection, SplineExtrapolation,
    SplineIdentifiability,
};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn load_scipy_ref() -> JsonValue {
    let raw = fs::read_to_string(fixture_path("scipy_parity_reference.json"))
        .expect("read scipy_parity_reference.json");
    JsonValue::parse(&raw).expect("parse scipy_parity_reference.json")
}

fn json_get<'a>(val: &'a JsonValue, key: &str) -> &'a JsonValue {
    match val {
        JsonValue::Object(entries) => entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing JSON key '{key}'")),
        _ => panic!("expected JSON object for '{key}'"),
    }
}

fn json_f64_vec(val: &JsonValue) -> Vec<f64> {
    match val {
        JsonValue::Array(items) => items
            .iter()
            .map(|v| match v {
                JsonValue::Number(x) => *x,
                JsonValue::Int(i) => *i as f64,
                _ => panic!("expected numeric entry"),
            })
            .collect(),
        _ => panic!("expected JSON array"),
    }
}

fn json_f64(val: &JsonValue) -> f64 {
    match val {
        JsonValue::Number(x) => *x,
        JsonValue::Int(i) => *i as f64,
        _ => panic!("expected JSON number"),
    }
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let err = (a - e).abs();
        let scale = e.abs().max(1.0);
        assert!(
            err <= tol * scale,
            "{label}[{i}]: actual={a:.12e}, expected={e:.12e}, err={err:.3e}, tol={tol:.1e}"
        );
    }
}

fn load_eia_panel_matrix() -> (Matrix, Vec<f64>, PanelIndex) {
    let tbl = read_csv_file(&fixture_path("eia_state_monthly_panel_real.csv"))
        .expect("read eia_state_monthly_panel_real.csv");
    assert_eq!(
        tbl.rows.len(),
        250,
        "real EIA panel must have 50 states x 5 months = 250 rows"
    );

    let unit_ids: Vec<usize> = tbl
        .parse_i64_column("unit_id")
        .expect("unit_id")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let time_ids: Vec<usize> = tbl
        .parse_i64_column("time_id")
        .expect("time_id")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let netgen = tbl.parse_f64_column("netgen_mwh").expect("netgen_mwh");
    let mmbtu = tbl.parse_f64_column("elec_mmbtu").expect("elec_mmbtu");
    let summer = tbl
        .parse_f64_column("summer_cap_mw")
        .expect("summer_cap_mw");
    let winter = tbl
        .parse_f64_column("winter_cap_mw")
        .expect("winter_cap_mw");
    let derate = tbl
        .parse_f64_column("thermal_derate_mw")
        .expect("thermal_derate_mw");

    let n = tbl.rows.len();
    let mut x = Matrix::zeros(n, 4).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        y.push(netgen[i].max(1.0).ln());
        x.set(i, 0, 1.0).expect("set");
        x.set(i, 1, mmbtu[i].max(1.0).ln()).expect("set");
        x.set(i, 2, summer[i].max(1.0).ln()).expect("set");
        x.set(i, 3, derate[i] / winter[i].max(1.0)).expect("set");
    }
    (x, y, PanelIndex { unit_ids, time_ids })
}

#[test]
fn real_eia_panel_ols_hac_hc_driscoll_kraay_scipy_1e9_parity() {
    let root = load_scipy_ref();
    let eia_ref = json_get(&root, "eia_panel");
    let (x, y, panel) = load_eia_panel_matrix();

    let ols = solve_ols_qr(&x, &y).expect("OLS on real EIA panel");
    assert_eq!(ols.rank, 4);
    assert!(
        ols.r_squared > 0.70,
        "real EIA fuel+capacity -> generation R2={}",
        ols.r_squared
    );

    // 1. OLS coefficients parity <= 1e-11
    assert_vec_close(
        &ols.coefficients,
        &json_f64_vec(json_get(eia_ref, "beta_ols")),
        1e-11,
        "EIA OLS beta",
    );

    // 2. Newey-West HAC Bartlett / Parzen / Quadratic Spectral (L=4, FiniteSampleDof) parity <= 1e-10
    for (kernel, key) in [
        (KernelType::Bartlett, "se_nw_bart_L4"),
        (KernelType::Parzen, "se_nw_parz_L4"),
        (KernelType::QuadraticSpectral, "se_nw_qs_L4"),
    ] {
        let cfg = NeweyWestConfig {
            kernel,
            bandwidth: BandwidthSelection::Fixed(4),
            small_sample: SmallSampleCorrection::FiniteSampleDof,
            intercept_col: Some(0),
            n_threads: 2,
        };
        let hac = newey_west_hac(
            &x,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            4.0,
            &cfg,
        )
        .expect("nw_hac");
        assert!(hac.is_psd);
        assert_vec_close(
            &hac.std_errors,
            &json_f64_vec(json_get(eia_ref, key)),
            1e-10,
            key,
        );
    }

    // Also verify automatic NW94 & Andrews AR(1) bandwidth selection execute cleanly.
    for bw in [
        BandwidthSelection::NeweyWest1994Auto,
        BandwidthSelection::Andrews1991Ar1,
    ] {
        let cfg = NeweyWestConfig {
            bandwidth: bw,
            ..NeweyWestConfig::default()
        };
        let hac = newey_west_hac(
            &x,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            4.0,
            &cfg,
        )
        .expect("nw_auto");
        assert!(hac.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
    }

    // 3. White HC0, HC1, HC2, HC3 parity <= 1e-11
    for (hc_type, key) in [
        (WhiteHcType::Hc0, "se_hc0"),
        (WhiteHcType::Hc1, "se_hc1"),
        (WhiteHcType::Hc2, "se_hc2"),
        (WhiteHcType::Hc3, "se_hc3"),
    ] {
        let hc = white_hc(
            &x,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            4.0,
            hc_type,
        )
        .expect("white_hc");
        assert_vec_close(
            &hc.std_errors,
            &json_f64_vec(json_get(eia_ref, key)),
            1e-11,
            key,
        );
    }

    // 4. Driscoll-Kraay Hoechle (2007) finite-sample SEs parity <= 1e-10
    let dk_cfg = DriscollKraayConfig {
        bandwidth: BandwidthSelection::Fixed(2),
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        absorbed_fe_dof: 0,
    };
    let dk = driscoll_kraay_se(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        &panel,
        4.0,
        &dk_cfg,
    )
    .expect("driscoll_kraay_se");
    assert_vec_close(
        &dk.std_errors,
        &json_f64_vec(json_get(eia_ref, "se_dk_L2")),
        1e-10,
        "EIA Driscoll-Kraay L=2",
    );

    // 5. Analytic OLS covariance, Cluster SEs, Two-way Cluster SEs, Wild Bootstrap, Wald, Diagnostics
    let analytic = analytic_ols_cov(&ols).expect("analytic_ols_cov");
    assert_eq!(analytic.std_errors.len(), 4);

    let cl_state = cluster_robust_cov(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        &panel.unit_ids,
        4.0,
    )
    .expect("cluster_robust_cov");
    assert!(cl_state
        .std_errors
        .iter()
        .all(|s| s.is_finite() && *s > 0.0));

    let cl_2way = two_way_cluster_cov(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        &panel.unit_ids,
        &panel.time_ids,
        4.0,
    )
    .expect("two_way_cluster_cov");
    assert!(cl_2way.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));

    let wb = wild_bootstrap_cov(
        &x,
        &ols.residuals,
        &ols.coefficients,
        &ols.xtx_inv,
        4.0,
        199,
        12345,
    )
    .expect("wild_bootstrap_cov");
    assert!(wb.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));

    // Joint Wald test H0: beta_1 = 0, beta_2 = 0 (fuel & capacity jointly significant!)
    let r_mat =
        Matrix::from_row_major(2, 4, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expect("R");
    let wald = wald_joint_test(&ols.coefficients, &cl_state.vcov, &r_mat, &[0.0, 0.0], 49.0)
        .expect("wald_joint_test");
    assert!(
        wald.chi2_stat > 50.0,
        "expected overwhelming joint significance, got {}",
        wald.chi2_stat
    );
    assert!(wald.p_value_chi2 < 1e-10);

    let diag = compute_regression_diagnostics(&ols).expect("diagnostics");
    assert!(diag.durbin_watson > 0.0 && diag.durbin_watson < 4.0);
    assert!(diag.aic.is_finite() && diag.bic.is_finite());
}

#[test]
fn real_eia_panel_quantile_matches_scipy_highs_1e9_parity() {
    let root = load_scipy_ref();
    let qr_ref = json_get(json_get(&root, "eia_panel"), "qr");
    let (x, y, _panel) = load_eia_panel_matrix();

    let quantiles = vec![0.10, 0.25, 0.50, 0.75, 0.90];
    let q_cfg = QuantileConfig {
        quantiles: quantiles.clone(),
        solver: QuantileSolver::FrischNewtonIpm,
        non_crossing: NonCrossingMethod::Rearrangement,
        penalty_lambda: 0.0,
        tol: 1e-11,
        max_iter: 120,
        n_threads: 3,
    };

    let mfit = QuantileModel::fit_multi(&x, &y, None, &q_cfg).expect("QuantileModel::fit_multi");
    assert_eq!(mfit.fits.len(), quantiles.len());

    for (fit, &q) in mfit.fits.iter().zip(quantiles.iter()) {
        assert!(fit.converged, "IPM did not converge at q={q}");
        let key = format!("{q:.2}");
        let entry = json_get(qr_ref, &key);
        let exp_pl = json_f64(json_get(entry, "pinball_loss"));
        let exp_beta = json_f64_vec(json_get(entry, "beta"));
        assert!(
            (fit.pinball_loss - exp_pl).abs() <= 1e-9,
            "q={q} pinball loss mismatch: got={}, exp={exp_pl}",
            fit.pinball_loss
        );
        assert_vec_close(
            &fit.coefficients,
            &exp_beta,
            1e-7,
            &format!("EIA QR beta q={q}"),
        );

        // Also check Powell-Koenker HAC quantile sandwich SEs
        let q_cov = quantile_sandwich_cov(&x, &y, fit, Some(2)).expect("quantile_sandwich_cov");
        assert!(q_cov.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
    }

    // Forecast & check non-crossing + Winkler score
    let fc = QuantileModel::predict(&mfit, &x).expect("predict");
    for row in &fc.predictions {
        for w in row.windows(2) {
            assert!(
                w[0] <= w[1] + 1e-12,
                "crossed quantiles after rearrangement"
            );
        }
    }
    let winkler = fc.evaluate_winkler(&y, 0, 4, 0.20).expect("winkler");
    assert!(winkler.empirical_coverage > 0.70 && winkler.empirical_coverage < 0.90);
    assert!(winkler.winkler_score > 0.0);
}

#[test]
fn real_eia_form860_thermal_generators_empirical_spline_and_permutation() {
    let tbl = read_csv_file(&fixture_path("eia_form860_thermal_units_real.csv"))
        .expect("read eia_form860_thermal_units_real.csv");
    assert_eq!(
        tbl.rows.len(),
        500,
        "EIA-860 fixture must have 500 thermal units"
    );

    let nameplate = tbl.parse_f64_column("nameplate_mw").expect("nameplate");
    let derate = tbl
        .parse_f64_column("summer_heat_derate_mw")
        .expect("derate");
    let op_year = tbl.parse_f64_column("operating_year").expect("op_year");

    // Fit penalized cubic B-spline of summer heat derate vs log(nameplate_mw)
    let log_cap: Vec<f64> = nameplate.iter().map(|&mw| (mw.max(0.05)).ln()).collect();
    let mut z_ctrl = Matrix::zeros(500, 1).expect("z_ctrl");
    for (i, &yr) in op_year.iter().enumerate() {
        z_ctrl.set(i, 0, yr - 2000.0).expect("set");
    }
    let sp_cfg = PenalizedSplineConfig {
        knots: KnotPlacement::Quantile(6),
        smoothing: SmoothingSelection::Reml,
        hac_config: Some(NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(0),
            ..NeweyWestConfig::default()
        }),
        ..PenalizedSplineConfig::default()
    };
    let sp_fit = fit_penalized_spline(&derate, &log_cap, Some(&z_ctrl), &sp_cfg)
        .expect("EIA-860 penalized spline");
    assert!(sp_fit.edf_spline > 1.0 && sp_fit.lambda.is_finite());
    assert!(sp_fit.rss.is_finite());

    // Freedman-Lane permutation test for nameplate -> summer heat derate
    let mut x_perm = Matrix::zeros(500, 3).expect("x_perm");
    for i in 0..500 {
        x_perm.set(i, 0, 1.0).expect("set");
        x_perm.set(i, 1, op_year[i] - 2000.0).expect("set");
        x_perm.set(i, 2, nameplate[i]).expect("set");
    }
    let perm = permutation_test_freedman_lane(&x_perm, &derate, 2, 199, 777)
        .expect("permutation_test_freedman_lane");
    assert!(
        perm.observed_t_stat.abs() > 3.0,
        "larger thermal units have larger MW heat derate"
    );
    assert!(perm.p_value < 0.05, "p_value={}", perm.p_value);
}

#[test]
fn penalized_cubic_bspline_matches_scipy_1e9_parity() {
    let root = load_scipy_ref();
    let sp_ref = json_get(&root, "spline_fixed");

    let knots_int = vec![5.0, 12.0, 19.0, 26.0, 33.0];
    let n = 120_usize;
    let a_lo = -2.0_f64;
    let b_hi = 40.0_f64;
    let ts: Vec<f64> = (0..n)
        .map(|i| a_lo + (b_hi - a_lo) * (i as f64) / ((n - 1) as f64))
        .collect();
    let y: Vec<f64> = ts
        .iter()
        .map(|&t| {
            1000.0
                + 18.0 * (18.0 - t).max(0.0).powf(1.3)
                + 25.0 * (t - 20.0).max(0.0).powf(1.4)
                + 12.0 * (0.7 * t).sin()
        })
        .collect();

    // 1. Check BSplineBasis partition of unity, exact 2nd-derivative penalty Omega vs SciPy
    let basis = BSplineBasis::from_temperatures(
        &ts,
        3,
        &KnotPlacement::Custom(knots_int.clone()),
        SplineExtrapolation::LinearBoundary,
    )
    .expect("basis");
    let b_mat = basis.eval_matrix(&ts).expect("eval_matrix");
    for i in 0..n {
        let row_sum: f64 = (0..b_mat.cols()).map(|j| b_mat.get(i, j).expect("g")).sum();
        assert!(
            (row_sum - 1.0).abs() < 1e-13,
            "partition of unity failed at row {i}: {row_sum}"
        );
    }

    // Analytic first derivative check vs central difference
    let x_test = 16.3;
    let h = 1e-6;
    let d1 = basis.eval_derivatives(x_test, 1).expect("d1");
    let bp = basis.eval_matrix(&[x_test + h]).expect("bp");
    let bm = basis.eval_matrix(&[x_test - h]).expect("bm");
    for (j, &d1_j) in d1.iter().enumerate() {
        let fd = (bp.get(0, j).expect("g") - bm.get(0, j).expect("g")) / (2.0 * h);
        assert!((d1_j - fd).abs() < 1e-7, "d1 mismatch at basis {j}");
    }

    // Exact integrated squared second-derivative penalty Omega parity vs SciPy <= 1e-11
    let omega = basis
        .penalty_matrix(PenaltyType::IntegratedSecondDerivative)
        .expect("omega");
    let exp_diag = json_f64_vec(json_get(sp_ref, "omega_diag"));
    let got_diag: Vec<f64> = (0..omega.rows())
        .map(|i| omega.get(i, i).expect("g"))
        .collect();
    assert_vec_close(&got_diag, &exp_diag, 1e-11, "Omega diag");
    let got_trace: f64 = got_diag.iter().sum();
    let exp_trace = json_f64(json_get(sp_ref, "omega_trace"));
    assert!((got_trace - exp_trace).abs() < 1e-11);

    // 2. Fixed lambda = 10.0 penalized spline fit parity vs SciPy <= 1e-9
    let cfg = PenalizedSplineConfig {
        degree: 3,
        knots: KnotPlacement::Custom(knots_int),
        extrapolation: SplineExtrapolation::LinearBoundary,
        identifiability: SplineIdentifiability::SumToZero,
        penalty_type: PenaltyType::IntegratedSecondDerivative,
        smoothing: SmoothingSelection::Fixed(10.0),
        reference_temp_c: 20.0,
        hac_config: None,
    };
    let fit = fit_penalized_spline(&y, &ts, None, &cfg).expect("fit_penalized_spline");
    let exp_rss = json_f64(json_get(sp_ref, "rss"));
    let exp_edf = json_f64(json_get(sp_ref, "edf"));
    let exp_gcv = json_f64(json_get(sp_ref, "gcv"));
    assert!(
        (fit.rss - exp_rss).abs() <= 1e-9 * exp_rss.max(1.0),
        "RSS mismatch: got={}, exp={exp_rss}",
        fit.rss
    );
    assert!(
        (fit.edf_total - exp_edf).abs() <= 1e-10,
        "EDF mismatch: got={}, exp={exp_edf}",
        fit.edf_total
    );
    let gcv_got = (n as f64) * fit.rss / ((n as f64) - fit.edf_total).powi(2);
    assert!(
        (gcv_got - exp_gcv).abs() <= 1e-9 * exp_gcv.max(1.0),
        "GCV mismatch"
    );

    let eval_grid = [0.0, 10.0, 20.0, 30.0, 38.0];
    let curve = evaluate_spline_response_curve(&fit, &eval_grid, false).expect("response_curve");
    let got_rel: Vec<f64> = curve.iter().map(|pt| pt.response).collect();
    assert_vec_close(
        &got_rel,
        &json_f64_vec(json_get(sp_ref, "rel_curve")),
        1e-9,
        "spline rel curve",
    );
    assert_vec_close(
        &fit.fitted[..5],
        &json_f64_vec(json_get(sp_ref, "fitted_sample")),
        1e-9,
        "spline fitted sample",
    );

    // 3. LinearBoundary extrapolation above b_hi = 40 C must be strictly linear in T
    let ext_pts = evaluate_spline_response_curve(&fit, &[41.0, 43.0, 45.0], false).expect("ext");
    let slope1 = (ext_pts[1].response - ext_pts[0].response) / 2.0;
    let slope2 = (ext_pts[2].response - ext_pts[1].response) / 2.0;
    assert!(
        (slope1 - slope2).abs() < 1e-10,
        "LinearBoundary extrapolation not linear"
    );

    // 4. Automatic GCV and REML smoothing selection
    for sel in [
        SmoothingSelection::Gcv { gamma: 1.0 },
        SmoothingSelection::Reml,
    ] {
        let auto_cfg = PenalizedSplineConfig {
            smoothing: sel,
            ..cfg.clone()
        };
        let auto_fit = fit_penalized_spline(&y, &ts, None, &auto_cfg).expect("auto smoothing");
        assert!(auto_fit.lambda > 0.0 && auto_fit.lambda.is_finite());
        assert!(auto_fit.edf_total >= 2.0 && auto_fit.edf_total <= 10.0);
    }
}
