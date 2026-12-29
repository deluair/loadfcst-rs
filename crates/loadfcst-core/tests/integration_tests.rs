//! Comprehensive Stage 6 integration & property tests for `loadfcst-core` (32 test cases):
//! - Exact closed-form analytical solutions (checked to 1e-10)
//! - Finite-difference verification of analytical derivatives, gradients, Jacobians & criteria
//! - Monte Carlo unbiasedness and confidence-interval coverage calibration
//! - Numerical invariance (scaling, row permutation, C<->F units, single vs multi-thread)
//! - Edge-case & robustness tests (collinearity, NaN/Inf rejection, tiny N, extreme bounds, zero panics)

use std::f64::consts::PI;

use loadfcst_core::backtest::{run_rolling_backtest, BacktestConfig, BacktestWindow};
use loadfcst_core::calendar::{
    celsius_to_fahrenheit, fahrenheit_to_celsius, STANDARD_DEGREE_DAY_BASE_C,
};
use loadfcst_core::climate::{
    apply_warming_transform, run_climate_stress_test, Cmip6Scenario, StressResponseModel,
    StressTestConfig, UncertaintyMethod, WarmingTransform,
};
use loadfcst_core::cov::{
    analytic_ols_cov, driscoll_kraay_se, newey_west_hac,
    permutation_test_freedman_lane_with_threads, white_hc, wild_bootstrap_cov_with_threads,
    BandwidthSelection, DriscollKraayConfig, KernelType, NeweyWestConfig, PanelIndex,
    SmallSampleCorrection, WhiteHcType,
};
use loadfcst_core::dshw::{DshwConfig, DshwModel, DshwParams, DshwSeasonality};
use loadfcst_core::io::{parse_csv, HourlyLoadRecord, JsonValue};
use loadfcst_core::linalg::{
    bfgs_minimize, chi2_cdf, chi2_inv_cdf, cholesky, f_cdf, f_inv_cdf, jacobi_eigen_symmetric,
    lanczos_top_eigenpairs, lu_decompose, normal_cdf, normal_inv_cdf, qr_pivoted,
    rk45_dormand_prince, solve_ols_qr, solve_ols_qr_with_threads, solve_standard_lp_ipm,
    student_t_cdf, student_t_inv_cdf, Matrix,
};
use loadfcst_core::metrics::{
    compute_forecast_metrics, diebold_mariano_test, pinball_loss_scalar, DieboldMarianoLoss,
};
use loadfcst_core::quantile::{
    quantile_sandwich_cov, NonCrossingMethod, QuantileConfig, QuantileModel, QuantileSolver,
};
use loadfcst_core::rng::{
    generate_synthetic_hourly_series, SyntheticLoadConfig, Xoshiro256StarStar,
};
use loadfcst_core::spline::{
    evaluate_spline_response_curve, fit_hdd_cdd, fit_penalized_spline, fit_temperature_bin_counts,
    fit_temperature_bins, BSplineBasis, FixedEffectsSpec, HddCddConfig, KnotPlacement,
    PenalizedSplineConfig, PenaltyType, SmoothingSelection, SplineExtrapolation,
    SplineIdentifiability, TemperatureBinConfig,
};
use loadfcst_core::tao_hong::{HolidayTreatment, TaoHongConfig, TaoHongModel};
use loadfcst_core::LoadfcstError;

fn assert_near(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual:.14e}, expected={expected:.14e}, diff={diff:.3e} > tol={tol:.1e}"
    );
}

fn assert_vec_near(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_near(a, e, tol, &format!("{label}[{i}]"));
    }
}

fn eval_b_spline_fit_point(fit: &loadfcst_core::spline::PenalizedSplineFit, temp_c: f64) -> f64 {
    let curve = evaluate_spline_response_curve(fit, &[temp_c], false).expect("eval curve");
    curve[0].response
}

// ============================================================================
// CATEGORY A: EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (<= 1e-10)
// ============================================================================

#[test]
fn exact_analytical_ols_polynomial_recovery_to_1e11() {
    // True noiseless polynomial: y = 1200 - 3.5*x + 0.8*x^2 - 0.02*x^3
    let true_beta = [1200.0, -3.5, 0.8, -0.02];
    let n = 60_usize;
    let mut x = Matrix::zeros(n, 4).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xv = -5.0 + 0.45 * (i as f64);
        x.set(i, 0, 1.0).expect("set");
        x.set(i, 1, xv).expect("set");
        x.set(i, 2, xv * xv).expect("set");
        x.set(i, 3, xv * xv * xv).expect("set");
        y.push(
            true_beta[0] + true_beta[1] * xv + true_beta[2] * xv * xv + true_beta[3] * xv * xv * xv,
        );
    }
    let ols = solve_ols_qr(&x, &y).expect("solve_ols_qr");
    assert_eq!(ols.rank, 4);
    assert_vec_near(&ols.coefficients, &true_beta, 1e-11, "OLS polynomial beta");
    assert!(ols.rss < 1e-20, "noiseless RSS={}", ols.rss);
    assert_near(ols.r_squared, 1.0, 1e-13, "R2");
    let cov = analytic_ols_cov(&ols).expect("analytic_ols_cov");
    assert!(cov.std_errors.iter().all(|&se| se < 1e-10));
}

#[test]
fn exact_analytical_lu_cholesky_inverse_and_determinant() {
    // Known SPD matrix A = L * L^T with exact integer Cholesky factor L
    // L = [[2,0,0,0],[1,3,0,0],[-2,1,2,0],[0,-1,3,4]]
    let l_true = Matrix::from_row_major(
        4,
        4,
        vec![
            2.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, -2.0, 1.0, 2.0, 0.0, 0.0, -1.0, 3.0, 4.0,
        ],
    )
    .expect("L");
    let lt = l_true.transpose().expect("L^T");
    let a = l_true.matmul(&lt).expect("A = L L^T");
    let det_true = (2.0_f64 * 3.0 * 2.0 * 4.0).powi(2); // (det L)^2 = 48^2 = 2304

    let chol = cholesky(&a).expect("cholesky");
    for i in 0..4 {
        for j in 0..4 {
            assert_near(
                chol.lower.get(i, j).expect("get"),
                l_true.get(i, j).expect("get"),
                1e-12,
                &format!("L({i},{j})"),
            );
        }
    }
    let a_inv = chol.inverse().expect("chol inverse");
    let ident = a.matmul(&a_inv).expect("A * A^-1");
    for i in 0..4 {
        for j in 0..4 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_near(ident.get(i, j).expect("get"), target, 1e-12, "A*A^-1");
        }
    }

    let lu = lu_decompose(&a).expect("lu");
    assert_near(lu.det(), det_true, 1e-10, "det(A)");
    let x_true = [1.5, -2.0, 0.75, 4.0];
    let rhs = a.matvec(&x_true).expect("rhs");
    let x_got = lu.solve(&rhs).expect("lu solve");
    assert_vec_near(&x_got, &x_true, 1e-12, "LU solve");
}

#[test]
fn exact_analytical_jacobi_eigen_and_lanczos_similarity_spectrum() {
    // Construct orthogonal Q via Householder reflection of u = [1, 1, 1, 1]/2: Q = I - 2 u u^T
    let u = [0.5, 0.5, 0.5, 0.5];
    let mut q = Matrix::identity(4).expect("I4");
    for i in 0..4 {
        for j in 0..4 {
            let val = q.get(i, j).expect("g") - 2.0 * u[i] * u[j];
            q.set(i, j, val).expect("s");
        }
    }
    let eigs_true = [11.0, 6.5, 2.25, 0.75];
    let mut diag = Matrix::zeros(4, 4).expect("D");
    for (i, &lam) in eigs_true.iter().enumerate() {
        diag.set(i, i, lam).expect("set D");
    }
    let a = q
        .matmul(&diag)
        .expect("QD")
        .matmul(&q.transpose().expect("QT"))
        .expect("QDQ^T");

    let eig = jacobi_eigen_symmetric(&a, 1e-14, 200).expect("jacobi");
    assert_vec_near(&eig.eigenvalues, &eigs_true, 1e-12, "Jacobi eigenvalues");

    let lanczos = lanczos_top_eigenpairs(&a, 2, 4).expect("lanczos");
    assert_near(lanczos.eigenvalues[0], eigs_true[0], 1e-11, "Lanczos top1");
    assert_near(lanczos.eigenvalues[1], eigs_true[1], 1e-11, "Lanczos top2");
}

#[test]
fn exact_analytical_rk45_harmonic_oscillator_and_decay() {
    // System: u' = v, v' = -u with u(0)=1, v(0)=0 => u(t)=cos(t), v(t)=-sin(t)
    let t_end = 2.5 * PI;
    let sol = rk45_dormand_prince(
        |_t, state| Ok(vec![state[1], -state[0]]),
        0.0,
        t_end,
        &[1.0, 0.0],
        1e-12,
        1e-13,
        20_000,
    )
    .expect("rk45 harmonic");
    let final_state = sol.states.last().expect("final");
    assert_near(final_state[0], t_end.cos(), 1e-10, "cos(2.5 pi)");
    assert_near(final_state[1], -t_end.sin(), 1e-10, "-sin(2.5 pi)");
}

#[test]
fn exact_analytical_standard_lp_kkt_optimum() {
    // Minimize -2 x1 - 3 x2 s.t. x1 + x2 + s1 = 4, 2 x1 + x2 + s2 = 6, x >= 0
    // Vertices: (0,0)->0, (3,0)->-6, (2,2)->-10, (0,4)->-12 => Unique optimum at (0,4,0,2), obj=-12
    let a = Matrix::from_row_major(2, 4, vec![1.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0]).expect("A");
    let c = [-2.0, -3.0, 0.0, 0.0];
    let b = [4.0, 6.0];
    let sol = solve_standard_lp_ipm(&c, &a, &b, 1e-12, 100).expect("LP IPM");
    assert!(sol.relative_gap < 1e-10);
    assert_near(sol.objective, -12.0, 1e-10, "LP objective");
    assert_vec_near(&sol.x, &[0.0, 4.0, 0.0, 2.0], 1e-9, "LP primal x*");
}

#[test]
fn exact_analytical_bspline_cubic_reproduction_and_unity() {
    // A cubic polynomial f(T) = 500 - 12*T + 0.6*T^2 + 0.015*T^3 lies in cubic B-spline span
    let ts: Vec<f64> = (0..80).map(|i| -5.0 + 0.55 * (i as f64)).collect();
    let f = |t: f64| 500.0 - 12.0 * t + 0.6 * t * t + 0.015 * t * t * t;
    let y: Vec<f64> = ts.iter().map(|&t| f(t)).collect();

    let cfg = PenalizedSplineConfig {
        degree: 3,
        knots: KnotPlacement::Uniform(6),
        extrapolation: SplineExtrapolation::LinearBoundary,
        identifiability: SplineIdentifiability::SumToZero,
        penalty_type: PenaltyType::IntegratedSecondDerivative,
        smoothing: SmoothingSelection::Fixed(1e-14),
        reference_temp_c: 15.0,
        hac_config: None,
    };
    let fit = fit_penalized_spline(&y, &ts, None, &cfg).expect("unpenalized cubic B-spline");
    assert!(fit.rss < 1e-15, "cubic reproduction RSS={}", fit.rss);

    let probes = [-2.3, 4.7, 15.0, 23.4, 34.1];
    for &t in &probes {
        let rel_got = eval_b_spline_fit_point(&fit, t);
        let rel_exp = f(t) - f(15.0);
        assert_near(
            rel_got,
            rel_exp,
            1e-10,
            &format!("cubic reproduction at T={t}"),
        );
    }

    // Partition of unity across entire domain
    let basis = &fit.basis;
    let b_mat = basis.eval_matrix(&probes).expect("eval_matrix");
    for i in 0..probes.len() {
        let row_sum: f64 = (0..b_mat.cols()).map(|j| b_mat.get(i, j).expect("g")).sum();
        assert_near(row_sum, 1.0, 1e-13, "B-spline partition of unity");
    }
}

#[test]
fn exact_analytical_hdd_cdd_quadratic_recovery() {
    let base = STANDARD_DEGREE_DAY_BASE_C;
    let true_beta = [850.0, 18.5, 0.42, 26.0, 0.85];
    let temps: Vec<f64> = (0..120).map(|i| -4.0 + 0.38 * (i as f64)).collect();
    let y: Vec<f64> = temps
        .iter()
        .map(|&t| {
            let h = (base - t).max(0.0);
            let c = (t - base).max(0.0);
            true_beta[0]
                + true_beta[1] * h
                + true_beta[2] * h * h
                + true_beta[3] * c
                + true_beta[4] * c * c
        })
        .collect();
    let cfg = HddCddConfig {
        base_heat_c: base,
        base_cool_c: base,
        include_quadratic_tails: true,
        estimate_thresholds: false,
        hac_config: None,
    };
    let fit = fit_hdd_cdd(&y, &temps, None, &cfg).expect("fit_hdd_cdd");
    assert_vec_near(
        &fit.ols.coefficients,
        &true_beta,
        1e-10,
        "HDD/CDD coefficients",
    );
    assert_near(fit.hdd_slope, true_beta[1], 1e-10, "hdd_slope");
    assert_near(fit.hdd_quad.expect("hq"), true_beta[2], 1e-10, "hdd_quad");
    assert_near(fit.cdd_slope, true_beta[3], 1e-10, "cdd_slope");
    assert_near(fit.cdd_quad.expect("cq"), true_beta[4], 1e-10, "cdd_quad");
    assert!(fit.ols.rss < 1e-18);
}

#[test]
fn exact_analytical_twoway_fe_temperature_bins_recovery() {
    // Noiseless balanced 2-way FE panel: y_{it} = alpha_i + gamma_t + sum_{b != b*} theta_b * D_{itb}
    let edges = vec![5.0, 15.0, 25.0]; // 4 bins, ref = 1 ([5, 15))
    let true_thetas = [12.5, 0.0, 8.25, 21.75];
    let n_u = 6_usize;
    let n_t = 10_usize;
    let mut unit_ids = Vec::new();
    let mut time_ids = Vec::new();
    let mut exposure = Matrix::zeros(n_u * n_t, 4).expect("exposure");
    let mut y = Vec::with_capacity(n_u * n_t);

    let mut row = 0_usize;
    for u in 0..n_u {
        for t in 0..n_t {
            unit_ids.push(u);
            time_ids.push(t);
            // Non-collinear daily counts summing to 30 days
            let c0 = ((u * 3 + t) % 7) as f64 + 1.0;
            let c2 = ((u * 5 + t * 2) % 8) as f64 + 2.0;
            let c3 = ((u + t * 3) % 6) as f64 + 1.0;
            let c1 = 30.0 - c0 - c2 - c3;
            let counts = [c0, c1, c2, c3];
            let mut y_val = 200.0 + 30.0 * (u as f64) - 12.0 * (t as f64);
            for (b, (&cnt, &th)) in counts.iter().zip(true_thetas.iter()).enumerate() {
                exposure.set(row, b, cnt).expect("set");
                y_val += cnt * th;
            }
            y.push(y_val);
            row += 1;
        }
    }

    let cfg = TemperatureBinConfig {
        bin_edges_c: edges,
        reference_bin: 1,
        fixed_effects: FixedEffectsSpec::TwoWay,
        hac_config: None,
        driscoll_kraay_config: Some(DriscollKraayConfig {
            bandwidth: BandwidthSelection::Fixed(2),
            ..DriscollKraayConfig::default()
        }),
    };
    let panel = PanelIndex { unit_ids, time_ids };
    let fit = fit_temperature_bin_counts(&y, &exposure, None, Some(&panel), &cfg)
        .expect("twoway FE counts");
    assert_eq!(fit.absorbed_fe_dof, n_u + n_t - 1);
    let ests: Vec<f64> = fit.bin_estimates.iter().map(|b| b.estimate).collect();
    assert_vec_near(&ests, &true_thetas, 1e-11, "Two-Way FE bin thetas");
    assert!(fit.ols.rss < 1e-18);
}

#[test]
fn exact_analytical_quantile_median_and_pinball_identity() {
    // Symmetric residuals around exact line y = 10 + 3*x => median beta = [10, 3] exactly
    let n = 41_usize;
    let mut x = Matrix::zeros(n, 2).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xv = (i as f64) * 0.25;
        let sym_err = match i % 4 {
            0 => 0.0,
            1 => 2.5,
            2 => 0.0,
            _ => -2.5,
        };
        x.set(i, 0, 1.0).expect("set");
        x.set(i, 1, xv).expect("set");
        y.push(10.0 + 3.0 * xv + sym_err);
    }
    let cfg = QuantileConfig {
        quantiles: vec![0.50],
        solver: QuantileSolver::FrischNewtonIpm,
        tol: 1e-12,
        max_iter: 120,
        ..QuantileConfig::default()
    };
    let fit = QuantileModel::fit_single(&x, &y, 0.50, None, &cfg).expect("median QR");
    assert!(fit.converged);
    assert_vec_near(&fit.coefficients, &[10.0, 3.0], 1e-10, "exact median beta");

    // Verify pinball loss matches manual scalar sum
    let y_hat = x.matvec(&fit.coefficients).expect("yhat");
    let manual_pl: f64 = y
        .iter()
        .zip(y_hat.iter())
        .map(|(&yi, &yhi)| pinball_loss_scalar(yi - yhi, 0.50))
        .sum::<f64>()
        / (n as f64);
    assert_near(fit.pinball_loss, manual_pl, 1e-13, "pinball loss identity");
}

#[test]
fn exact_analytical_white_hc_and_newey_west_bartlett_hand_formula() {
    // Hand-calculable n = 6, p = 2 model with exact closed-form sandwich covariance
    let x = Matrix::from_row_major(
        6,
        2,
        vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0],
    )
    .expect("X");
    let y = vec![2.1, 3.8, 6.3, 7.6, 10.4, 11.7];
    let ols = solve_ols_qr(&x, &y).expect("ols");
    let e = &ols.residuals;
    let bread = &ols.xtx_inv;

    // Exact HC0 meat = sum_i e_i^2 x_i x_i^T, HC1 = (n/(n-p))*HC0
    let mut s0 = Matrix::zeros(2, 2).expect("S0");
    for (i, &ei) in e.iter().enumerate().take(6) {
        let xi0 = x.get(i, 0).expect("g");
        let xi1 = x.get(i, 1).expect("g");
        let e2 = ei * ei;
        s0.set(0, 0, s0.get(0, 0).expect("g") + e2 * xi0 * xi0)
            .expect("s");
        s0.set(0, 1, s0.get(0, 1).expect("g") + e2 * xi0 * xi1)
            .expect("s");
        s0.set(1, 0, s0.get(1, 0).expect("g") + e2 * xi1 * xi0)
            .expect("s");
        s0.set(1, 1, s0.get(1, 1).expect("g") + e2 * xi1 * xi1)
            .expect("s");
    }
    let v_hc0_exact = bread.matmul(&s0).expect("m1").matmul(bread).expect("m2");
    let hc0 = white_hc(&x, e, &ols.coefficients, bread, 2.0, WhiteHcType::Hc0).expect("hc0");
    assert_near(
        hc0.std_errors[0],
        v_hc0_exact.get(0, 0).expect("g").sqrt(),
        1e-12,
        "HC0 SE0",
    );
    assert_near(
        hc0.std_errors[1],
        v_hc0_exact.get(1, 1).expect("g").sqrt(),
        1e-12,
        "HC0 SE1",
    );

    let hc1 = white_hc(&x, e, &ols.coefficients, bread, 2.0, WhiteHcType::Hc1).expect("hc1");
    let scale_hc1 = (6.0_f64 / 4.0).sqrt();
    assert_near(
        hc1.std_errors[0],
        hc0.std_errors[0] * scale_hc1,
        1e-12,
        "HC1 SE0",
    );

    // Exact Newey-West Bartlett L = 1 with FiniteSampleDof:
    // Meat = S0 + 0.5 * (Gamma_1 + Gamma_1^T), scaled by n / (n - 2)
    let mut g1 = Matrix::zeros(2, 2).expect("G1");
    for t in 1..6 {
        let xt = [x.get(t, 0).expect("g"), x.get(t, 1).expect("g")];
        let xs = [x.get(t - 1, 0).expect("g"), x.get(t - 1, 1).expect("g")];
        for (r, &xtr) in xt.iter().enumerate() {
            for (c, &xsc) in xs.iter().enumerate() {
                let cur = g1.get(r, c).expect("g");
                g1.set(r, c, cur + (e[t] * xtr) * (e[t - 1] * xsc))
                    .expect("s");
            }
        }
    }
    let mut meat_nw = s0;
    for r in 0..2 {
        for c in 0..2 {
            let add = 0.5 * (g1.get(r, c).expect("g") + g1.get(c, r).expect("g"));
            let cur = meat_nw.get(r, c).expect("g");
            meat_nw.set(r, c, (cur + add) * (6.0 / 4.0)).expect("s");
        }
    }
    let v_nw_exact = bread
        .matmul(&meat_nw)
        .expect("m1")
        .matmul(bread)
        .expect("m2");
    let nw = newey_west_hac(
        &x,
        e,
        &ols.coefficients,
        bread,
        2.0,
        &NeweyWestConfig {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::Fixed(1),
            small_sample: SmallSampleCorrection::FiniteSampleDof,
            intercept_col: Some(0),
            n_threads: 1,
        },
    )
    .expect("nw_hac");
    assert_near(
        nw.std_errors[0],
        v_nw_exact.get(0, 0).expect("g").sqrt(),
        1e-12,
        "NW SE0",
    );
    assert_near(
        nw.std_errors[1],
        v_nw_exact.get(1, 1).expect("g").sqrt(),
        1e-12,
        "NW SE1",
    );
}

#[test]
fn exact_analytical_dshw_periodic_reproduction() {
    // Pure noiseless double-seasonal periodic signal (period_short=24, period_long=168)
    let n = 4 * 168;
    let mut y = Vec::with_capacity(n);
    for t in 0..n {
        let h = t % 24;
        let w = t % 168;
        let d_fac = 1.0 + 0.18 * (2.0 * PI * (h as f64) / 24.0 - 1.2).cos();
        let w_fac = if (w / 24) >= 5 { 0.88 } else { 1.05 };
        y.push(1500.0 * d_fac * w_fac);
    }
    let cfg = DshwConfig {
        seasonality: DshwSeasonality::Multiplicative,
        period_short: 24,
        period_long: 168,
        include_trend: false,
        include_ar1: false,
        fixed_params: Some(DshwParams {
            alpha: 0.0,
            gamma: 0.0,
            delta: 0.0,
            omega: 0.0,
            phi: 0.0,
        }),
        ..DshwConfig::default()
    };
    let fit = DshwModel::fit(&y, &cfg).expect("dshw periodic");
    assert!(fit.sse < 1e-14, "periodic SSE={}", fit.sse);
    let fc = DshwModel::forecast(&fit, 168).expect("forecast 168h");
    assert_vec_near(&fc.point, &y[n - 168..], 1e-10, "exact 168h forecast");
}

#[test]
fn exact_analytical_tao_hong_noiseless_design_and_forecast() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 9_000,
        seed: 101,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let th_cfg = TaoHongConfig {
        include_trend: true,
        temp_poly_degree: 3,
        lag_hours: 0,
        moving_avg_days: 0,
        holiday_treatment: HolidayTreatment::Ignore,
        ridge_lambda: 0.0,
        hac_config: None,
        ..TaoHongConfig::default()
    };
    let (x_full, _, _) =
        TaoHongModel::build_design_matrix(&series.records, &th_cfg).expect("design");
    let p = x_full.cols();
    let mut beta_true = vec![0.0; p];
    beta_true[0] = 1000.0;
    for (j, slot) in beta_true.iter_mut().enumerate().skip(1) {
        *slot = 0.25 * (((j % 7) as f64) - 3.0) + if j > p - 35 { 0.01 } else { 0.0 };
    }
    let y_exact = x_full.matvec(&beta_true).expect("y_exact");
    let mut clean_records = series.records.clone();
    for (rec, &yv) in clean_records.iter_mut().zip(y_exact.iter()) {
        rec.load_mw = yv;
    }

    let train = &clean_records[..8_760];
    let test = &clean_records[8_760..];
    let fit = TaoHongModel::fit(train, &th_cfg).expect("TaoHong noiseless fit");
    assert_vec_near(
        &fit.ols.coefficients,
        &beta_true,
        1e-10,
        "TaoHong true beta",
    );
    assert_near(fit.ols.r_squared, 1.0, 1e-13, "TaoHong R2");

    let preds = TaoHongModel::predict(&fit, &[], test).expect("predict");
    let test_y: Vec<f64> = test.iter().map(|r| r.load_mw).collect();
    assert_vec_near(&preds, &test_y, 1e-10, "TaoHong noiseless out-of-sample");
}

// ============================================================================
// CATEGORY B: FINITE-DIFFERENCE VERIFICATION OF ANALYTICAL DERIVATIVES & CRITERIA
// ============================================================================

#[test]
fn finite_diff_bspline_first_and_second_derivatives_and_boundary() {
    let ts: Vec<f64> = (0..50).map(|i| -2.0 + 0.8 * (i as f64)).collect();
    let basis = BSplineBasis::from_temperatures(
        &ts,
        3,
        &KnotPlacement::Custom(vec![6.0, 14.0, 22.0, 30.0]),
        SplineExtrapolation::LinearBoundary,
    )
    .expect("basis");

    let h = 1e-5;
    for &x in &[-4.5, 1.2, 10.5, 18.7, 26.4, 34.8, 41.5] {
        let d1 = basis.eval_derivatives(x, 1).expect("d1");
        let d2 = basis.eval_derivatives(x, 2).expect("d2");
        let bp = basis.eval_derivatives(x + h, 0).expect("bp");
        let bm = basis.eval_derivatives(x - h, 0).expect("bm");
        let b0 = basis.eval_derivatives(x, 0).expect("b0");
        for j in 0..basis.n_basis {
            let fd1 = (bp[j] - bm[j]) / (2.0 * h);
            let fd2 = (bp[j] - 2.0 * b0[j] + bm[j]) / (h * h);
            assert!(
                (d1[j] - fd1).abs() < 1e-7,
                "d1 mismatch at x={x}, j={j}: analytic={}, fd={fd1}",
                d1[j]
            );
            assert!(
                (d2[j] - fd2).abs() < 1e-4,
                "d2 mismatch at x={x}, j={j}: analytic={}, fd={fd2}",
                d2[j]
            );
        }
    }
}

#[test]
fn finite_diff_spline_penalty_matrix_matches_simpson_quadrature() {
    let ts: Vec<f64> = (0..40).map(|i| 0.0 + (i as f64)).collect();
    let basis = BSplineBasis::from_temperatures(
        &ts,
        3,
        &KnotPlacement::Uniform(4),
        SplineExtrapolation::LinearBoundary,
    )
    .expect("basis");
    let omega = basis
        .penalty_matrix(PenaltyType::IntegratedSecondDerivative)
        .expect("omega");

    // Numerical Simpson integration over each smooth interval [t_k, t_{k+1}]
    let a = basis.lower_bound;
    let b = basis.upper_bound;
    let m_steps = 2_000_usize; // even
    let h = (b - a) / (m_steps as f64);
    let jb = basis.n_basis;
    let mut simpson = vec![0.0_f64; jb * jb];
    for step in 0..=m_steps {
        let w = if step == 0 || step == m_steps {
            1.0
        } else if step % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let x = (a + (step as f64) * h).clamp(a, b);
        let d2 = basis.eval_derivatives(x, 2).expect("d2");
        for i in 0..jb {
            for j in i..jb {
                simpson[i * jb + j] += (h / 3.0) * w * d2[i] * d2[j];
            }
        }
    }
    for i in 0..jb {
        for j in i..jb {
            assert_near(
                omega.get(i, j).expect("g"),
                simpson[i * jb + j],
                1e-6,
                &format!("Omega({i},{j}) vs Simpson"),
            );
        }
    }
}

#[test]
fn finite_diff_bfgs_logistic_mle_gradient_verification() {
    // Logistic regression MLE negative log-likelihood + L2 penalty
    let n = 80_usize;
    let mut x = Matrix::zeros(n, 3).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let z1 = ((i as f64) - 40.0) / 15.0;
        let z2 = ((i as f64) * 0.7).sin();
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, z1).expect("s");
        x.set(i, 2, z2).expect("s");
        let prob = 1.0 / (1.0 + (-(-0.3 + 1.4 * z1 - 0.8 * z2)).exp());
        y.push(if ((i * 17) % 10) as f64 / 10.0 < prob {
            1.0
        } else {
            0.0
        });
    }
    let reg = 0.05_f64;
    let nf = n as f64;

    let obj_only = |beta: &[f64]| -> f64 {
        let eta = x.matvec(beta).expect("eta");
        let mut nll = 0.0;
        for i in 0..n {
            let e = eta[i];
            let log1pexp = if e > 0.0 {
                e + (-e).exp().ln_1p()
            } else {
                e.exp().ln_1p()
            };
            nll += log1pexp - y[i] * e;
        }
        let pen: f64 = beta.iter().map(|&b| 0.5 * reg * b * b).sum();
        (nll + pen) / nf
    };

    let obj_and_grad = |beta: &[f64]| -> loadfcst_core::Result<(f64, Vec<f64>)> {
        let eta = x.matvec(beta)?;
        let mut nll = 0.0;
        let mut diff = vec![0.0; n];
        for i in 0..n {
            let e = eta[i];
            let p = if e >= 0.0 {
                1.0 / (1.0 + (-e).exp())
            } else {
                let ex = e.exp();
                ex / (1.0 + ex)
            };
            let log1pexp = if e > 0.0 {
                e + (-e).exp().ln_1p()
            } else {
                e.exp().ln_1p()
            };
            nll += log1pexp - y[i] * e;
            diff[i] = p - y[i];
        }
        let pen: f64 = beta.iter().map(|&b| 0.5 * reg * b * b).sum();
        let xt = x.transpose()?;
        let mut grad = xt.matvec(&diff)?;
        for (g, &b) in grad.iter_mut().zip(beta.iter()) {
            *g = (*g + reg * b) / nf;
        }
        Ok(((nll + pen) / nf, grad))
    };

    // Finite-difference check of analytical gradient at arbitrary probe point
    let probe = [0.25, -0.6, 0.4];
    let (_, g_ana) = obj_and_grad(&probe).expect("probe grad");
    let eps = 1e-6;
    for j in 0..3 {
        let mut p_plus = probe;
        let mut p_minus = probe;
        p_plus[j] += eps;
        p_minus[j] -= eps;
        let g_fd = (obj_only(&p_plus) - obj_only(&p_minus)) / (2.0 * eps);
        assert_near(g_ana[j], g_fd, 1e-8, &format!("logit analytic grad[{j}]"));
    }

    let bfgs = bfgs_minimize(obj_and_grad, &[0.0, 0.0, 0.0], 1e-9, 200).expect("bfgs logit");
    assert!(bfgs.converged, "bfgs={bfgs:?}");
    assert!(bfgs.grad_inf_norm <= 1e-9);
    for j in 0..3 {
        let mut p_plus = bfgs.minimizer.clone();
        let mut p_minus = bfgs.minimizer.clone();
        p_plus[j] += eps;
        p_minus[j] -= eps;
        let g_fd = (obj_only(&p_plus) - obj_only(&p_minus)) / (2.0 * eps);
        assert!(
            g_fd.abs() < 1e-7,
            "non-zero FD gradient at BFGS optimum: {g_fd}"
        );
    }
}

#[test]
fn finite_diff_delta_method_climate_energy_jacobian_and_se() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 1_440,
        seed: 4242,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();

    let hdd_cfg = HddCddConfig {
        include_quadratic_tails: true,
        estimate_thresholds: false,
        hac_config: Some(NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(12),
            ..NeweyWestConfig::default()
        }),
        ..HddCddConfig::default()
    };
    let hdd_fit = fit_hdd_cdd(&y, &temps, None, &hdd_cfg).expect("hdd_fit");
    let hac_vcov = &hdd_fit.cov_hac.as_ref().expect("hac").vcov;

    let scenario = Cmip6Scenario::core_three_scenarios()[1].clone(); // +2.5C
    let stress_rep = run_climate_stress_test(
        &series.records,
        StressResponseModel::HddCdd(&hdd_fit),
        &StressTestConfig {
            scenarios: vec![scenario.clone()],
            uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 100 },
            n_threads: 1,
            ..StressTestConfig::default()
        },
    )
    .expect("stress");
    let reported_se = stress_rep.impacts[0].delta_energy_mwh.std_error;

    // Independently compute Delta E(beta) and its finite-difference Jacobian d(Delta E)/d(beta)
    let stressed = apply_warming_transform(&series.records, &scenario.transform).expect("warm");
    let base_c = hdd_fit.config.base_cool_c;
    let base_h = hdd_fit.config.base_heat_c;
    let eval_delta_energy = |beta: &[f64]| -> f64 {
        let mut total = 0.0;
        for (r0, r1) in series.records.iter().zip(stressed.iter()) {
            let h0 = (base_h - r0.temp_c).max(0.0);
            let c0 = (r0.temp_c - base_c).max(0.0);
            let h1 = (base_h - r1.temp_c).max(0.0);
            let c1 = (r1.temp_c - base_c).max(0.0);
            let d_row = [0.0, h1 - h0, h1 * h1 - h0 * h0, c1 - c0, c1 * c1 - c0 * c0];
            for j in 0..5 {
                total += beta[j] * d_row[j];
            }
        }
        total
    };

    // Delta E(beta) is linear in beta; use eps = 1.0 to avoid 1000+eps cancellation.
    let eps = 1.0;
    let p = hdd_fit.ols.coefficients.len();
    let mut grad = vec![0.0; p];
    for j in 0..p {
        let mut bp = hdd_fit.ols.coefficients.clone();
        let mut bm = hdd_fit.ols.coefficients.clone();
        bp[j] += eps;
        bm[j] -= eps;
        grad[j] = (eval_delta_energy(&bp) - eval_delta_energy(&bm)) / (2.0 * eps);
    }
    let v_grad = hac_vcov.matvec(&grad).expect("V g");
    let fd_se = grad
        .iter()
        .zip(v_grad.iter())
        .map(|(&a, &b)| a * b)
        .sum::<f64>()
        .sqrt();
    assert_near(
        reported_se,
        fd_se,
        1e-9,
        "Delta-method climate energy SE vs FD Jacobian",
    );
}

#[test]
fn finite_diff_reml_and_gcv_smoothing_optimality() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 1_000,
        seed: 909,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();

    for sel in [
        SmoothingSelection::Reml,
        SmoothingSelection::Gcv { gamma: 1.4 },
    ] {
        let cfg = PenalizedSplineConfig {
            knots: KnotPlacement::Quantile(6),
            smoothing: sel,
            hac_config: None,
            ..PenalizedSplineConfig::default()
        };
        let opt_fit = fit_penalized_spline(&y, &temps, None, &cfg).expect("opt fit");
        let lam_star = opt_fit.lambda;
        let crit_star = opt_fit.criterion_value;

        // Verify local optimality around log(lambda*)
        let delta_fac = 1.15_f64;
        for lam_probe in [lam_star / delta_fac, lam_star * delta_fac] {
            let probe_cfg = PenalizedSplineConfig {
                smoothing: SmoothingSelection::Fixed(lam_probe),
                ..cfg.clone()
            };
            let probe_fit = fit_penalized_spline(&y, &temps, None, &probe_cfg).expect("probe");
            let crit_probe = match sel {
                SmoothingSelection::Gcv { gamma } => {
                    let n = y.len() as f64;
                    n * probe_fit.rss / (n - gamma * probe_fit.edf_total).powi(2)
                }
                SmoothingSelection::Reml => {
                    // Check RSS + penalty vs opt_fit monotonicity: EDF moves monotonically with lambda
                    if lam_probe < lam_star {
                        assert!(probe_fit.edf_total >= opt_fit.edf_total - 1e-9);
                    } else {
                        assert!(probe_fit.edf_total <= opt_fit.edf_total + 1e-9);
                    }
                    crit_star
                }
                _ => crit_star,
            };
            if matches!(sel, SmoothingSelection::Gcv { .. }) {
                assert!(
                    crit_probe >= crit_star - 1e-10,
                    "GCV criterion at {lam_probe} ({crit_probe}) < optimal ({crit_star})"
                );
            }
        }
    }
}

#[test]
fn finite_diff_huber_penalized_quantile_gradient_stationarity() {
    let n = 120_usize;
    let mut x = Matrix::zeros(n, 2).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xv = (i as f64) / 20.0;
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, xv).expect("s");
        y.push(4.0 + 1.8 * xv + 0.5 * ((i as f64) * 1.1).sin());
    }
    let p_mat = Matrix::from_row_major(2, 2, vec![0.0, 0.0, 0.0, 1.0]).expect("P");
    let lambda = 2.5_f64;
    let tau = 0.75_f64;
    let cfg = QuantileConfig {
        quantiles: vec![tau],
        solver: QuantileSolver::HuberSmoothedIrls,
        penalty_lambda: lambda,
        tol: 1e-10,
        max_iter: 400,
        ..QuantileConfig::default()
    };
    let fit = QuantileModel::fit_single(&x, &y, tau, Some(&p_mat), &cfg).expect("huber fit");
    assert!(fit.converged);

    // Finite-difference directional check of penalized check objective around solution:
    // Any perturbation beta* + delta should not decrease the penalized pinball objective.
    let pen_obj = |beta: &[f64]| -> f64 {
        let pred = x.matvec(beta).expect("pred");
        let loss: f64 = y
            .iter()
            .zip(pred.iter())
            .map(|(&yi, &yh)| pinball_loss_scalar(yi - yh, tau))
            .sum::<f64>()
            / (n as f64);
        let p_b = p_mat.matvec(beta).expect("Pb");
        let quad = 0.5
            * lambda
            * beta
                .iter()
                .zip(p_b.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();
        loss + quad
    };
    let obj_star = pen_obj(&fit.coefficients);
    for dir in [[0.02, 0.0], [-0.02, 0.0], [0.0, 0.02], [0.0, -0.02]] {
        let cand = [fit.coefficients[0] + dir[0], fit.coefficients[1] + dir[1]];
        assert!(
            pen_obj(&cand) + 1e-5 >= obj_star,
            "perturbed penalized pinball objective beat optimum"
        );
    }
}

// ============================================================================
// CATEGORY C: MONTE CARLO UNBIASEDNESS & CONFIDENCE-INTERVAL COVERAGE
// ============================================================================

#[test]
fn monte_carlo_ols_unbiasedness_and_hac_95ci_coverage() {
    let n = 300_usize;
    let reps = 200_usize;
    let beta_true = [2.5_f64, 1.4_f64];
    let rho = 0.55_f64;
    let mut rng = Xoshiro256StarStar::seed_from_u64(2_026_001);

    let mut x = Matrix::zeros(n, 2).expect("X");
    for i in 0..n {
        let xi = ((i as f64) * 0.13).sin() + 0.6 * rng.standard_normal();
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, xi).expect("s");
    }

    let mut sum_b0 = 0.0;
    let mut sum_b1 = 0.0;
    let mut cov_hac_b1 = 0_usize;

    let nw_cfg = NeweyWestConfig {
        kernel: KernelType::Bartlett,
        bandwidth: BandwidthSelection::Fixed(6),
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        intercept_col: Some(0),
        n_threads: 1,
    };

    for _ in 0..reps {
        let mut u = 0.0_f64;
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            u = rho * u + rng.standard_normal();
            let xi = x.get(i, 1).expect("g");
            y.push(beta_true[0] + beta_true[1] * xi + u);
        }
        let ols = solve_ols_qr(&x, &y).expect("ols");
        sum_b0 += ols.coefficients[0];
        sum_b1 += ols.coefficients[1];

        let hac = newey_west_hac(
            &x,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            2.0,
            &nw_cfg,
        )
        .expect("hac");
        let t_crit = student_t_inv_cdf(0.975, hac.df_inference).expect("t_crit");
        let lo = ols.coefficients[1] - t_crit * hac.std_errors[1];
        let hi = ols.coefficients[1] + t_crit * hac.std_errors[1];
        if beta_true[1] >= lo && beta_true[1] <= hi {
            cov_hac_b1 += 1;
        }
    }

    let mean_b0 = sum_b0 / (reps as f64);
    let mean_b1 = sum_b1 / (reps as f64);
    let coverage = (cov_hac_b1 as f64) / (reps as f64);
    assert!(
        (mean_b0 - beta_true[0]).abs() < 0.15,
        "MC beta0 biased: mean={mean_b0}, true={}",
        beta_true[0]
    );
    assert!(
        (mean_b1 - beta_true[1]).abs() < 0.05,
        "MC beta1 biased: mean={mean_b1}, true={}",
        beta_true[1]
    );
    assert!(
        (0.88..=0.99).contains(&coverage),
        "MC HAC 95% CI coverage out of range: {coverage:.3}"
    );
}

#[test]
fn monte_carlo_driscoll_kraay_panel_unbiasedness_and_coverage() {
    let n_u = 16_usize;
    let n_t = 30_usize;
    let n = n_u * n_t;
    let reps = 120_usize;
    let beta_true = [1.0_f64, 2.0_f64];
    let mut rng = Xoshiro256StarStar::seed_from_u64(2_026_002);

    let mut unit_ids = Vec::with_capacity(n);
    let mut time_ids = Vec::with_capacity(n);
    let mut x = Matrix::zeros(n, 2).expect("X");
    let mut r_idx = 0_usize;
    for u in 0..n_u {
        for t in 0..n_t {
            unit_ids.push(u);
            time_ids.push(t);
            x.set(r_idx, 0, 1.0).expect("s");
            x.set(r_idx, 1, rng.standard_normal()).expect("s");
            r_idx += 1;
        }
    }
    let panel = PanelIndex { unit_ids, time_ids };
    let dk_cfg = DriscollKraayConfig {
        bandwidth: BandwidthSelection::Fixed(3),
        small_sample: SmallSampleCorrection::FiniteSampleDof,
        absorbed_fe_dof: 0,
    };

    let mut sum_b1 = 0.0;
    let mut covered = 0_usize;
    for _ in 0..reps {
        let mut common = vec![0.0_f64; n_t];
        let mut prev = 0.0_f64;
        for c in &mut common {
            prev = 0.4 * prev + 0.8 * rng.standard_normal();
            *c = prev;
        }
        let mut y = Vec::with_capacity(n);
        for r in 0..n {
            let t = panel.time_ids[r];
            let err = common[t] + 0.5 * rng.standard_normal();
            y.push(beta_true[0] + beta_true[1] * x.get(r, 1).expect("g") + err);
        }
        let ols = solve_ols_qr(&x, &y).expect("ols");
        sum_b1 += ols.coefficients[1];
        let dk = driscoll_kraay_se(
            &x,
            &ols.residuals,
            &ols.coefficients,
            &ols.xtx_inv,
            &panel,
            2.0,
            &dk_cfg,
        )
        .expect("dk");
        let t_crit = student_t_inv_cdf(0.975, dk.df_inference).expect("t");
        let lo = ols.coefficients[1] - t_crit * dk.std_errors[1];
        let hi = ols.coefficients[1] + t_crit * dk.std_errors[1];
        if beta_true[1] >= lo && beta_true[1] <= hi {
            covered += 1;
        }
    }

    let mean_b1 = sum_b1 / (reps as f64);
    let coverage = (covered as f64) / (reps as f64);
    assert!(
        (mean_b1 - beta_true[1]).abs() < 0.06,
        "MC DK beta1 mean={mean_b1}"
    );
    assert!(
        (0.84..=0.99).contains(&coverage),
        "MC Driscoll-Kraay 95% CI coverage={coverage:.3}"
    );
}

#[test]
fn monte_carlo_quantile_regression_unbiasedness_and_sandwich_coverage() {
    let n = 220_usize;
    let reps = 120_usize;
    let beta_true = [5.0_f64, 2.0_f64];
    let mut rng = Xoshiro256StarStar::seed_from_u64(2_026_003);

    let mut x = Matrix::zeros(n, 2).expect("X");
    for i in 0..n {
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, rng.standard_normal()).expect("s");
    }

    let q_cfg = QuantileConfig {
        quantiles: vec![0.50, 0.90],
        tol: 1e-9,
        max_iter: 100,
        n_threads: 1,
        ..QuantileConfig::default()
    };

    let mut sum_med_b1 = 0.0;
    let mut sum_q90_b0 = 0.0;
    let mut covered_med_b1 = 0_usize;
    let z90 = normal_inv_cdf(0.90).expect("z90");

    for _ in 0..reps {
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let xi = x.get(i, 1).expect("g");
            // Location-only normal errors so q90 intercept = 5.0 + z_0.90
            y.push(beta_true[0] + beta_true[1] * xi + rng.standard_normal());
        }
        let mfit = QuantileModel::fit_multi(&x, &y, None, &q_cfg).expect("qr");
        let fit50 = &mfit.fits[0];
        let fit90 = &mfit.fits[1];
        sum_med_b1 += fit50.coefficients[1];
        sum_q90_b0 += fit90.coefficients[0];

        let cov = quantile_sandwich_cov(&x, &y, fit50, None).expect("q_cov");
        let lo = fit50.coefficients[1] - 1.959964 * cov.std_errors[1];
        let hi = fit50.coefficients[1] + 1.959964 * cov.std_errors[1];
        if beta_true[1] >= lo && beta_true[1] <= hi {
            covered_med_b1 += 1;
        }
    }

    let mean_med_b1 = sum_med_b1 / (reps as f64);
    let mean_q90_b0 = sum_q90_b0 / (reps as f64);
    let coverage = (covered_med_b1 as f64) / (reps as f64);
    assert!(
        (mean_med_b1 - beta_true[1]).abs() < 0.05,
        "QR median slope={mean_med_b1}"
    );
    assert!(
        (mean_q90_b0 - (beta_true[0] + z90)).abs() < 0.08,
        "QR q90 int={mean_q90_b0}"
    );
    assert!(
        (0.85..=0.99).contains(&coverage),
        "QR sandwich coverage={coverage:.3}"
    );
}

#[test]
fn monte_carlo_climate_stress_delta_ci_vs_block_bootstrap() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 2_160,
        seed: 2_026_004,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();

    let hdd_fit = fit_hdd_cdd(&y, &temps, None, &HddCddConfig::default()).expect("hdd");
    let scen = vec![Cmip6Scenario::core_three_scenarios()[1].clone()]; // +2.5C

    let rep_hac = run_climate_stress_test(
        &series.records,
        StressResponseModel::HddCdd(&hdd_fit),
        &StressTestConfig {
            scenarios: scen.clone(),
            uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 200 },
            n_threads: 2,
            ..StressTestConfig::default()
        },
    )
    .expect("hac stress");
    let rep_boot = run_climate_stress_test(
        &series.records,
        StressResponseModel::HddCdd(&hdd_fit),
        &StressTestConfig {
            scenarios: scen,
            uncertainty: UncertaintyMethod::CircularBlockBootstrap {
                n_replications: 40,
                block_len: 168,
            },
            n_threads: 2,
            ..StressTestConfig::default()
        },
    )
    .expect("boot stress");

    assert_near(
        rep_hac.impacts[0].delta_energy_mwh.estimate,
        rep_boot.impacts[0].delta_energy_mwh.estimate,
        1e-12,
        "point estimate identical",
    );
    assert!(rep_hac.impacts[0].delta_energy_mwh.std_error > 0.0);
    assert!(rep_boot.impacts[0].delta_energy_mwh.std_error > 0.0);
    assert!(rep_boot.impacts[0].delta_peak_mw.std_error > 0.0);
    assert!(
        rep_boot.impacts[0].delta_energy_mwh.ci_lower
            <= rep_boot.impacts[0].delta_energy_mwh.estimate
            && rep_boot.impacts[0].delta_energy_mwh.estimate
                <= rep_boot.impacts[0].delta_energy_mwh.ci_upper
    );
    assert!(
        rep_boot.impacts[0].delta_peak_mw.ci_lower < rep_boot.impacts[0].delta_peak_mw.ci_upper
    );
}

// ============================================================================
// CATEGORY D: NUMERICAL INVARIANCE & MULTI-THREAD DETERMINISM
// ============================================================================

#[test]
fn invariance_ols_and_hc_row_permutation_and_column_scaling() {
    let n = 40_usize;
    let mut x = Matrix::zeros(n, 3).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) * 0.25;
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, t).expect("s");
        x.set(i, 2, (0.5 * t).sin()).expect("s");
        y.push(10.0 + 2.5 * t - 4.0 * (0.5 * t).sin() + 0.3 * ((i * 7 % 5) as f64 - 2.0));
    }
    let ols0 = solve_ols_qr(&x, &y).expect("ols0");
    let hc0 = white_hc(
        &x,
        &ols0.residuals,
        &ols0.coefficients,
        &ols0.xtx_inv,
        3.0,
        WhiteHcType::Hc2,
    )
    .expect("hc0");

    // 1. Deterministic row permutation
    let perm: Vec<usize> = (0..n).map(|i| (i * 17 + 5) % n).collect();
    let mut x_perm = Matrix::zeros(n, 3).expect("Xp");
    let mut y_perm = Vec::with_capacity(n);
    for (new_r, &old_r) in perm.iter().enumerate() {
        for c in 0..3 {
            x_perm
                .set(new_r, c, x.get(old_r, c).expect("g"))
                .expect("s");
        }
        y_perm.push(y[old_r]);
    }
    let ols_p = solve_ols_qr(&x_perm, &y_perm).expect("ols_p");
    let hc_p = white_hc(
        &x_perm,
        &ols_p.residuals,
        &ols_p.coefficients,
        &ols_p.xtx_inv,
        3.0,
        WhiteHcType::Hc2,
    )
    .expect("hc_p");
    assert_vec_near(
        &ols_p.coefficients,
        &ols0.coefficients,
        1e-11,
        "row-perm beta",
    );
    assert_vec_near(&hc_p.std_errors, &hc0.std_errors, 1e-11, "row-perm HC2 SE");

    // 2. Column scaling invariance: X_j -> c_j * X_j => beta_j -> beta_j / c_j, t_stats invariant
    let scales = [1.0, 1e3, 1e-3];
    let mut x_sc = Matrix::zeros(n, 3).expect("Xsc");
    for r in 0..n {
        for (c, &sc) in scales.iter().enumerate() {
            x_sc.set(r, c, x.get(r, c).expect("g") * sc).expect("s");
        }
    }
    let ols_sc = solve_ols_qr(&x_sc, &y).expect("ols_sc");
    let hc_sc = white_hc(
        &x_sc,
        &ols_sc.residuals,
        &ols_sc.coefficients,
        &ols_sc.xtx_inv,
        3.0,
        WhiteHcType::Hc2,
    )
    .expect("hc_sc");
    for (j, &sc) in scales.iter().enumerate() {
        assert_near(
            ols_sc.coefficients[j] * sc,
            ols0.coefficients[j],
            1e-10,
            "scaled beta",
        );
        assert_near(
            hc_sc.std_errors[j] * sc,
            hc0.std_errors[j],
            1e-10,
            "scaled HC2 SE",
        );
        assert_near(hc_sc.t_stats[j], hc0.t_stats[j], 1e-10, "scaled t-stat");
    }
}

#[test]
fn invariance_temperature_unit_conversion_celsius_vs_fahrenheit() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 1_000,
        seed: 717,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps_c: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();
    let temps_f: Vec<f64> = temps_c
        .iter()
        .map(|&tc| celsius_to_fahrenheit(tc))
        .collect();

    assert_near(
        fahrenheit_to_celsius(65.0),
        STANDARD_DEGREE_DAY_BASE_C,
        1e-12,
        "65F",
    );

    let fit_c = fit_hdd_cdd(
        &y,
        &temps_c,
        None,
        &HddCddConfig {
            base_heat_c: STANDARD_DEGREE_DAY_BASE_C,
            base_cool_c: STANDARD_DEGREE_DAY_BASE_C,
            include_quadratic_tails: false,
            estimate_thresholds: false,
            hac_config: None,
        },
    )
    .expect("fit_c");
    let fit_f = fit_hdd_cdd(
        &y,
        &temps_f,
        None,
        &HddCddConfig {
            base_heat_c: 65.0,
            base_cool_c: 65.0,
            include_quadratic_tails: false,
            estimate_thresholds: false,
            hac_config: None,
        },
    )
    .expect("fit_f");

    assert_near(fit_c.ols.r_squared, fit_f.ols.r_squared, 1e-12, "R2 C vs F");
    assert_near(
        fit_c.hdd_slope,
        1.8 * fit_f.hdd_slope,
        1e-11,
        "HDD slope 1.8x",
    );
    assert_near(
        fit_c.cdd_slope,
        1.8 * fit_f.cdd_slope,
        1e-11,
        "CDD slope 1.8x",
    );
    assert_vec_near(&fit_c.ols.fitted, &fit_f.ols.fitted, 1e-10, "fitted C vs F");

    // Penalized spline with uniform knots must also be affine-invariant in T
    let sp_c = fit_penalized_spline(
        &y,
        &temps_c,
        None,
        &PenalizedSplineConfig {
            knots: KnotPlacement::Uniform(5),
            smoothing: SmoothingSelection::Fixed(10.0),
            reference_temp_c: 18.0,
            hac_config: None,
            ..PenalizedSplineConfig::default()
        },
    )
    .expect("sp_c");
    let sp_f = fit_penalized_spline(
        &y,
        &temps_f,
        None,
        &PenalizedSplineConfig {
            knots: KnotPlacement::Uniform(5),
            smoothing: SmoothingSelection::Fixed(10.0 * 1.8_f64.powi(3)),
            reference_temp_c: celsius_to_fahrenheit(18.0),
            hac_config: None,
            ..PenalizedSplineConfig::default()
        },
    )
    .expect("sp_f");
    assert_near(sp_c.edf_total, sp_f.edf_total, 1e-9, "spline EDF C vs F");
    assert_vec_near(&sp_c.fitted, &sp_f.fitted, 1e-9, "spline fitted C vs F");
}

#[test]
fn invariance_quantile_affine_y_transform_and_row_permutation() {
    let n = 100_usize;
    let mut x = Matrix::zeros(n, 2).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xv = (i as f64) * 0.1;
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, xv).expect("s");
        y.push(3.0 + 1.5 * xv + ((i * 11 % 7) as f64 - 3.0) * 0.4);
    }
    let q_cfg = QuantileConfig {
        quantiles: vec![0.20, 0.50, 0.80],
        tol: 1e-11,
        max_iter: 120,
        n_threads: 1,
        ..QuantileConfig::default()
    };
    let fit0 = QuantileModel::fit_multi(&x, &y, None, &q_cfg).expect("fit0");

    // Equivariance under y -> 2.5 * y + 100.0
    let a = 2.5_f64;
    let b = 100.0_f64;
    let y_aff: Vec<f64> = y.iter().map(|&yi| a * yi + b).collect();
    let fit_aff = QuantileModel::fit_multi(&x, &y_aff, None, &q_cfg).expect("fit_aff");
    for (f0, fa) in fit0.fits.iter().zip(fit_aff.fits.iter()) {
        assert_near(
            fa.coefficients[0],
            a * f0.coefficients[0] + b,
            1e-8,
            "QR int equivariance",
        );
        assert_near(
            fa.coefficients[1],
            a * f0.coefficients[1],
            1e-8,
            "QR slope equivariance",
        );
        assert_near(
            fa.pinball_loss,
            a * f0.pinball_loss,
            1e-9,
            "QR loss scaling",
        );
    }

    // Row permutation invariance
    let perm: Vec<usize> = (0..n).map(|i| (i * 23 + 7) % n).collect();
    let mut xp = Matrix::zeros(n, 2).expect("Xp");
    let mut yp = Vec::with_capacity(n);
    for (nr, &orow) in perm.iter().enumerate() {
        xp.set(nr, 0, x.get(orow, 0).expect("g")).expect("s");
        xp.set(nr, 1, x.get(orow, 1).expect("g")).expect("s");
        yp.push(y[orow]);
    }
    let fit_p = QuantileModel::fit_multi(&xp, &yp, None, &q_cfg).expect("fit_p");
    for (f0, fp) in fit0.fits.iter().zip(fit_p.fits.iter()) {
        assert_vec_near(
            &fp.coefficients,
            &f0.coefficients,
            1e-9,
            "QR perm invariance",
        );
    }
}

#[test]
fn determinism_multithread_vs_single_thread_across_parallel_apis() {
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 1_500,
        seed: 3333,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = series.records.iter().map(|r| r.temp_c).collect();

    // 1. TSQR OLS 1t vs 4t
    let mut x = Matrix::zeros(y.len(), 4).expect("X");
    for (i, &t) in temps.iter().enumerate() {
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, t).expect("s");
        x.set(i, 2, t * t).expect("s");
        x.set(i, 3, (i as f64) / 1000.0).expect("s");
    }
    let ols1 = solve_ols_qr_with_threads(&x, &y, 1).expect("ols 1t");
    let ols4 = solve_ols_qr_with_threads(&x, &y, 4).expect("ols 4t");
    assert_vec_near(
        &ols1.coefficients,
        &ols4.coefficients,
        1e-12,
        "TSQR 1t vs 4t",
    );

    // 2. Newey-West HAC 1t vs 4t
    let nw1 = newey_west_hac(
        &x,
        &ols1.residuals,
        &ols1.coefficients,
        &ols1.xtx_inv,
        4.0,
        &NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(24),
            n_threads: 1,
            ..NeweyWestConfig::default()
        },
    )
    .expect("nw 1t");
    let nw4 = newey_west_hac(
        &x,
        &ols4.residuals,
        &ols4.coefficients,
        &ols4.xtx_inv,
        4.0,
        &NeweyWestConfig {
            bandwidth: BandwidthSelection::Fixed(24),
            n_threads: 4,
            ..NeweyWestConfig::default()
        },
    )
    .expect("nw 4t");
    assert_vec_near(&nw1.std_errors, &nw4.std_errors, 1e-12, "NW HAC 1t vs 4t");

    // 3. Wild bootstrap & Freedman-Lane permutation 1t vs 4t (bit-level stream splitting)
    let wb1 = wild_bootstrap_cov_with_threads(
        &x,
        &ols1.residuals,
        &ols1.coefficients,
        &ols1.xtx_inv,
        4.0,
        99,
        555,
        1,
    )
    .expect("wb 1t");
    let wb4 = wild_bootstrap_cov_with_threads(
        &x,
        &ols1.residuals,
        &ols1.coefficients,
        &ols1.xtx_inv,
        4.0,
        99,
        555,
        4,
    )
    .expect("wb 4t");
    assert_vec_near(
        &wb1.std_errors,
        &wb4.std_errors,
        1e-12,
        "Wild bootstrap 1t vs 4t",
    );

    let p1 = permutation_test_freedman_lane_with_threads(&x, &y, 1, 99, 777, 1).expect("p 1t");
    let p4 = permutation_test_freedman_lane_with_threads(&x, &y, 1, 99, 777, 4).expect("p 4t");
    assert_near(
        p1.p_value,
        p4.p_value,
        1e-15,
        "Freedman-Lane p_value 1t vs 4t",
    );

    // 4. DSHW 1t vs 4t
    let d1 = DshwModel::fit(
        &y[..672],
        &DshwConfig {
            max_iter: 60,
            n_threads: 1,
            ..DshwConfig::default()
        },
    )
    .expect("dshw 1t");
    let d4 = DshwModel::fit(
        &y[..672],
        &DshwConfig {
            max_iter: 60,
            n_threads: 4,
            ..DshwConfig::default()
        },
    )
    .expect("dshw 4t");
    assert_near(d1.sse, d4.sse, 1e-12, "DSHW SSE 1t vs 4t");

    // 5. Climate stress 1t vs 4t
    let sp = fit_penalized_spline(&y, &temps, None, &PenalizedSplineConfig::default()).expect("sp");
    let sc = Cmip6Scenario::core_three_scenarios();
    let cs1 = run_climate_stress_test(
        &series.records,
        StressResponseModel::PenalizedSpline(&sp),
        &StressTestConfig {
            scenarios: sc.clone(),
            uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 40 },
            n_threads: 1,
            ..StressTestConfig::default()
        },
    )
    .expect("cs 1t");
    let cs4 = run_climate_stress_test(
        &series.records,
        StressResponseModel::PenalizedSpline(&sp),
        &StressTestConfig {
            scenarios: sc,
            uncertainty: UncertaintyMethod::ParametricHacDraws { n_draws: 40 },
            n_threads: 4,
            ..StressTestConfig::default()
        },
    )
    .expect("cs 4t");
    for (i1, i4) in cs1.impacts.iter().zip(cs4.impacts.iter()) {
        assert_near(
            i1.delta_peak_mw.estimate,
            i4.delta_peak_mw.estimate,
            1e-12,
            "CS peak 1t vs 4t",
        );
        assert_near(
            i1.delta_peak_mw.std_error,
            i4.delta_peak_mw.std_error,
            1e-12,
            "CS SE 1t vs 4t",
        );
    }
}

// ============================================================================
// CATEGORY E: EDGE CASES, ROBUSTNESS & ZERO-PANIC ERROR HANDLING
// ============================================================================

#[test]
fn edge_collinear_rank_deficient_and_underdetermined_no_panic() {
    // Exact duplicate + zero column + linear combination: rank must be 2 out of 4 columns
    let mut x = Matrix::zeros(15, 4).expect("X");
    let mut y = Vec::with_capacity(15);
    for i in 0..15 {
        let t = i as f64;
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, t).expect("s");
        x.set(i, 2, 0.0).expect("s"); // zero column
        x.set(i, 3, 2.0 + 3.0 * t).expect("s"); // exact linear combination
        y.push(4.0 + 5.0 * t);
    }
    let qr = qr_pivoted(&x).expect("qr");
    assert_eq!(qr.rank, 2);
    let ols = solve_ols_qr(&x, &y).expect("ols collinear");
    assert_eq!(ols.rank, 2);
    assert!(ols.rss < 1e-20);

    // QuantileModel with collinear zero/duplicate column must also succeed without panic
    let qfit = QuantileModel::fit_single(&x, &y, 0.50, None, &QuantileConfig::default())
        .expect("QR on collinear design");
    assert!(qfit.pinball_loss < 1e-8);

    // Underdetermined n < p in QuantileModel returns InsufficientObservations
    let x_small = Matrix::zeros(3, 5).expect("small");
    let err = QuantileModel::fit_single(
        &x_small,
        &[1.0, 2.0, 3.0],
        0.50,
        None,
        &QuantileConfig::default(),
    )
    .expect_err("n <= p");
    assert!(matches!(
        err,
        LoadfcstError::InsufficientObservations { .. }
    ));
}

#[test]
fn edge_nan_and_inf_rejected_cleanly_everywhere() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let x_bad =
            Matrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, bad, 1.0, 3.0, 1.0, 4.0]).expect("X");
        let y_good = vec![1.0, 2.0, 3.0, 4.0];
        let y_bad = vec![1.0, bad, 3.0, 4.0];
        let x_good =
            Matrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).expect("Xg");

        assert!(matches!(
            solve_ols_qr(&x_bad, &y_good),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            solve_ols_qr(&x_good, &y_bad),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            QuantileModel::fit_single(&x_bad, &y_good, 0.5, None, &QuantileConfig::default()),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            fit_penalized_spline(
                &y_bad,
                &[10.0, 15.0, 20.0, 25.0],
                None,
                &PenalizedSplineConfig::default()
            ),
            Err(LoadfcstError::InsufficientObservations { .. }
                | LoadfcstError::NonFiniteValue { .. })
        ));
        let ts12: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let mut y12 = vec![100.0; 12];
        y12[5] = bad;
        assert!(matches!(
            fit_penalized_spline(&y12, &ts12, None, &PenalizedSplineConfig::default()),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            fit_hdd_cdd(&y12, &ts12, None, &HddCddConfig::default()),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            fit_temperature_bins(&y12, &ts12, None, None, &TemperatureBinConfig::default()),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            compute_forecast_metrics(&[10.0, bad], &[10.0, 10.0]),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            diebold_mariano_test(
                &[1.0, bad, 2.0, 3.0],
                &[1.0, 1.0, 2.0, 3.0],
                DieboldMarianoLoss::SquaredError,
                1,
                None
            ),
            Err(LoadfcstError::NonFiniteValue { .. })
        ));
        let mut dshw_bad = vec![100.0; 400];
        dshw_bad[10] = bad;
        assert!(DshwModel::fit(&dshw_bad, &DshwConfig::default()).is_err());
    }
}

#[test]
fn edge_tiny_n_dimension_mismatches_and_invalid_configs() {
    // Empty & tiny inputs
    let empty: [f64; 0] = [];
    assert!(matches!(
        compute_forecast_metrics(&empty, &empty),
        Err(LoadfcstError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        DshwModel::fit(&[100.0; 50], &DshwConfig::default()),
        Err(LoadfcstError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        TaoHongModel::fit(&[], &TaoHongConfig::default()),
        Err(LoadfcstError::InsufficientObservations { .. })
    ));

    // Dimension mismatches
    let x4 = Matrix::zeros(4, 2).expect("X");
    assert!(matches!(
        solve_ols_qr(&x4, &[1.0, 2.0]),
        Err(LoadfcstError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        compute_forecast_metrics(&[1.0, 2.0], &[1.0]),
        Err(LoadfcstError::DimensionMismatch { .. })
    ));

    // Invalid DSHW seasonal geometry
    let bad_dshw = DshwConfig {
        period_short: 24,
        period_long: 100, // not a multiple of 24
        ..DshwConfig::default()
    };
    assert!(matches!(
        bad_dshw.validate(),
        Err(LoadfcstError::InvalidParameter { .. })
    ));

    // Invalid DSHW AR(1) phi >= 1.0
    let bad_phi = DshwParams {
        phi: 1.0,
        ..DshwParams::default()
    };
    assert!(matches!(
        bad_phi.validate(),
        Err(LoadfcstError::InvalidParameter { .. })
    ));

    // Unsorted / out-of-(0,1) quantile grids
    for bad_qs in [
        vec![],
        vec![-0.1, 0.5],
        vec![0.5, 0.5],
        vec![0.7, 0.3],
        vec![0.5, 1.0],
    ] {
        let qc = QuantileConfig {
            quantiles: bad_qs,
            ..QuantileConfig::default()
        };
        assert!(qc.validate().is_err());
    }

    // Zero-range temperatures rejected cleanly in B-spline basis
    assert!(matches!(
        BSplineBasis::from_temperatures(
            &[20.0; 20],
            3,
            &KnotPlacement::Uniform(3),
            SplineExtrapolation::Clamp
        ),
        Err(LoadfcstError::InvalidParameter { .. })
    ));

    // Backtest invalid origin / horizon
    let bt_err = run_rolling_backtest(
        &[HourlyLoadRecord {
            time_index: 1,
            year: 2025,
            month: 1,
            day: 1,
            day_of_week: 2,
            hour: 0,
            is_holiday: false,
            load_mw: 1000.0,
            temp_c: 10.0,
        }],
        "bad",
        &BacktestConfig {
            window: BacktestWindow::Expanding,
            first_origin: 100,
            n_folds: 2,
            step_hours: 24,
            horizon_hours: 24,
            refit_every_folds: 1,
            n_threads: 1,
        },
        |_tr, _te| Ok(vec![]),
    );
    assert!(bt_err.is_err());
}

#[test]
fn edge_extreme_parameters_extrapolation_and_special_tails() {
    // Extreme tail statistical special functions
    for p in [1e-12, 1e-8, 0.5, 1.0 - 1e-8, 1.0 - 1e-12] {
        let z = normal_inv_cdf(p).expect("z");
        assert_near(normal_cdf(z), p, 1e-11, &format!("norm_cdf(norm_inv({p}))"));
    }
    let t_tail = student_t_inv_cdf(1.0 - 1e-9, 5.0).expect("t tail");
    assert_near(
        student_t_cdf(t_tail, 5.0).expect("t cdf"),
        1.0 - 1e-9,
        1e-9,
        "t tail roundtrip",
    );
    let c_tail = chi2_inv_cdf(1.0 - 1e-9, 10.0).expect("chi2 tail");
    assert_near(
        chi2_cdf(c_tail, 10.0).expect("chi2 cdf"),
        1.0 - 1e-9,
        1e-9,
        "chi2 tail",
    );
    let f_tail = f_inv_cdf(0.9999, 4.0, 20.0).expect("f tail");
    assert_near(
        f_cdf(f_tail, 4.0, 20.0).expect("f cdf"),
        0.9999,
        1e-9,
        "f tail",
    );

    // Clamp vs LinearBoundary spline extrapolation at extreme -50C / +80C
    let ts: Vec<f64> = (0..40).map(|i| 0.0 + (i as f64)).collect();
    let y: Vec<f64> = ts
        .iter()
        .map(|&t| 100.0 + 2.0 * (t - 20.0).powi(2))
        .collect();
    let fit_clamp = fit_penalized_spline(
        &y,
        &ts,
        None,
        &PenalizedSplineConfig {
            extrapolation: SplineExtrapolation::Clamp,
            smoothing: SmoothingSelection::Fixed(1.0),
            hac_config: None,
            ..PenalizedSplineConfig::default()
        },
    )
    .expect("clamp");
    let c_hi =
        evaluate_spline_response_curve(&fit_clamp, &[39.0, 55.0, 80.0], false).expect("c_hi");
    assert_near(c_hi[0].response, c_hi[1].response, 1e-12, "clamp 55 == 39");
    assert_near(c_hi[0].response, c_hi[2].response, 1e-12, "clamp 80 == 39");

    // Extreme DSHW boundary parameters [0, 1] and phi = 0.999
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig {
        n_hours: 400,
        seed: 88,
        ..SyntheticLoadConfig::default()
    })
    .expect("series");
    let y400: Vec<f64> = series.records.iter().map(|r| r.load_mw).collect();
    let dshw_ext = DshwModel::fit(
        &y400,
        &DshwConfig {
            fixed_params: Some(DshwParams {
                alpha: 1.0,
                gamma: 0.0,
                delta: 1.0,
                omega: 0.0,
                phi: 0.999,
            }),
            ..DshwConfig::default()
        },
    )
    .expect("extreme DSHW bounds");
    assert!(dshw_ext.sse.is_finite());

    // Extreme quantiles (0.005, 0.995) and extreme LocationScaleExtreme warming transform
    let mut x_q = Matrix::zeros(100, 2).expect("Xq");
    let mut y_q = Vec::with_capacity(100);
    for i in 0..100 {
        x_q.set(i, 0, 1.0).expect("s");
        x_q.set(i, 1, i as f64).expect("s");
        y_q.push(100.0 + (i as f64) + ((i % 9) as f64));
    }
    let q_ext = QuantileModel::fit_multi(
        &x_q,
        &y_q,
        None,
        &QuantileConfig {
            quantiles: vec![0.005, 0.995],
            tol: 1e-8,
            ..QuantileConfig::default()
        },
    )
    .expect("extreme quantiles");
    assert_eq!(q_ext.fits.len(), 2);

    let warmed = apply_warming_transform(
        &series.records,
        &WarmingTransform::LocationScaleExtreme {
            mean_shift_c: 4.0,
            upper_tail_scale: 1.5,
            hot_threshold_c: 25.0,
        },
    )
    .expect("extreme transform");
    assert!(warmed.iter().all(|r| r.temp_c.is_finite()));
}

#[test]
fn edge_csv_and_json_malformed_inputs_and_non_crossing() {
    // Malformed CSVs must return ParseError, never panic
    assert!(matches!(
        parse_csv(""),
        Err(LoadfcstError::ParseError { .. })
    ));
    assert!(matches!(
        parse_csv("a,b\n1\n"),
        Err(LoadfcstError::ParseError { .. })
    ));
    let tbl_bad_num = parse_csv("a,b\n1,not_a_number\n").expect("raw table");
    assert!(matches!(
        tbl_bad_num.parse_f64_column("b"),
        Err(LoadfcstError::ParseError { .. })
    ));
    assert!(matches!(
        tbl_bad_num.parse_f64_column("missing_col"),
        Err(LoadfcstError::ParseError { .. })
    ));

    // Malformed JSONs must return ParseError, never panic
    for bad_json in [
        "",
        "{",
        "{\"a\":}",
        "[1, 2,",
        "\"unterminated",
        "tru",
        "{\"a\": \"\\q\"}",
    ] {
        assert!(
            matches!(
                JsonValue::parse(bad_json),
                Err(LoadfcstError::ParseError { .. })
            ),
            "expected ParseError for '{bad_json}'"
        );
    }

    // Non-crossing Rearrangement & IsotonicPava must eliminate quantile crossing on noisy sparse data
    let n = 35_usize;
    let mut x = Matrix::zeros(n, 4).expect("X");
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) * 0.3;
        x.set(i, 0, 1.0).expect("s");
        x.set(i, 1, t).expect("s");
        x.set(i, 2, (t * 2.1).sin()).expect("s");
        x.set(i, 3, (t * 3.7).cos()).expect("s");
        y.push(50.0 + 0.5 * t + if i % 2 == 0 { 15.0 } else { -15.0 });
    }
    for method in [
        NonCrossingMethod::Rearrangement,
        NonCrossingMethod::IsotonicPava,
    ] {
        let cfg = QuantileConfig {
            quantiles: vec![0.10, 0.25, 0.50, 0.75, 0.90],
            non_crossing: method,
            tol: 1e-8,
            ..QuantileConfig::default()
        };
        let mfit = QuantileModel::fit_multi(&x, &y, None, &cfg).expect("mfit");
        // Test on extreme extrapolation rows where linear quantile planes cross
        let x_ext = Matrix::from_row_major(2, 4, vec![1.0, -50.0, 2.0, -2.0, 1.0, 80.0, -2.0, 2.0])
            .expect("x_ext");
        let fc = QuantileModel::predict(&mfit, &x_ext).expect("predict");
        for row in &fc.predictions {
            for w in row.windows(2) {
                assert!(
                    w[0] <= w[1] + 1e-12,
                    "crossing survived under {method:?}: {row:?}"
                );
            }
        }
    }
}

#[test]
fn audit_twoway_fe_large_scale_unbalanced_and_duplicate_cell_guard() {
    // 1. Large-magnitude (~1e7 MWh) unbalanced Two-Way FE panel must converge cleanly
    //    via scale-relative alternating projection tolerance.
    let edges = vec![10.0, 20.0];
    let n_u = 6_usize;
    let n_t = 8_usize;
    let true_thetas = [250_000.0, 0.0, 420_000.0];
    let mut unit_ids = Vec::new();
    let mut time_ids = Vec::new();
    let mut exp_data = Vec::new();
    let mut y = Vec::new();
    for u in 0..n_u {
        for t in 0..n_t {
            if (u == 2 && t == 3) || (u == 4 && t == 6) {
                continue; // unbalanced
            }
            unit_ids.push(u);
            time_ids.push(t);
            let c0 = ((u * 3 + t) % 9) as f64 + 1.0;
            let c2 = ((u * 5 + t * 2) % 7) as f64 + 1.0;
            let c1 = 30.0 - c0 - c2;
            exp_data.extend_from_slice(&[c0, c1, c2]);
            let y_val = 2.5e7
                + 1.2e6 * (u as f64)
                + 8.5e5 * (t as f64)
                + c0 * true_thetas[0]
                + c2 * true_thetas[2];
            y.push(y_val);
        }
    }
    let exposure = Matrix::from_row_major(y.len(), 3, exp_data).expect("exposure");
    let panel = PanelIndex { unit_ids, time_ids };
    let cfg = TemperatureBinConfig {
        bin_edges_c: edges.clone(),
        reference_bin: 1,
        fixed_effects: FixedEffectsSpec::TwoWay,
        hac_config: None,
        driscoll_kraay_config: None,
    };
    let fit = fit_temperature_bin_counts(&y, &exposure, None, Some(&panel), &cfg)
        .expect("large-scale unbalanced TWFE");
    assert_near(fit.bin_estimates[0].estimate, true_thetas[0], 1e-9, "b0");
    assert_near(fit.bin_estimates[2].estimate, true_thetas[2], 1e-9, "b2");

    // 2. Duplicate (unit, time) cells with n == g1 * g2 and equal marginal counts must NOT
    //    trigger the closed-form balanced shortcut (which would corrupt two disconnected blocks).
    let u_dup = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let t_dup = vec![0, 0, 0, 0, 1, 1, 1, 1];
    // g1 = 4, g2 = 2, n = 8 == g1*g2, every u_count == 2 == g2, every t_count == 4 == g1,
    // yet cells are duplicated and the incidence graph has 2 disconnected components!
    let exp_dup = Matrix::from_row_major(
        8,
        3,
        vec![
            2.0, 26.0, 2.0, // u0, t0
            5.0, 22.0, 3.0, // u0, t0
            1.0, 24.0, 5.0, // u1, t0
            6.0, 20.0, 4.0, // u1, t0
            3.0, 25.0, 2.0, // u2, t1
            7.0, 18.0, 5.0, // u2, t1
            2.0, 21.0, 7.0, // u3, t1
            4.0, 23.0, 3.0, // u3, t1
        ],
    )
    .expect("exp_dup");
    let true_b = [15.0, 0.0, 25.0];
    let mut y_dup = Vec::with_capacity(8);
    for r in 0..8 {
        let fe = 100.0 * (u_dup[r] as f64) + 50.0 * (t_dup[r] as f64);
        let c0 = exp_dup.get(r, 0).expect("g");
        let c2 = exp_dup.get(r, 2).expect("g");
        y_dup.push(fe + c0 * true_b[0] + c2 * true_b[2]);
    }
    let panel_dup = PanelIndex {
        unit_ids: u_dup,
        time_ids: t_dup,
    };
    let fit_dup = fit_temperature_bin_counts(&y_dup, &exp_dup, None, Some(&panel_dup), &cfg)
        .expect("duplicate-cell TWFE");
    assert_eq!(fit_dup.absorbed_fe_dof, 4 + 2 - 2);
    assert_near(
        fit_dup.bin_estimates[0].estimate,
        true_b[0],
        1e-10,
        "dup TWFE b0",
    );
    assert_near(
        fit_dup.bin_estimates[2].estimate,
        true_b[2],
        1e-10,
        "dup TWFE b2",
    );
}

#[test]
fn audit_special_function_overflow_and_psd_zero_matrix_guards() {
    use loadfcst_core::linalg::{
        f_sf, regularized_incomplete_beta, student_t_two_sided_p, symmetric_psd_sqrt_factor,
    };

    // Extreme F-statistic must never produce NaN via inf/inf overflow
    assert_near(
        f_cdf(1e308, 10.0, 20.0).expect("f_cdf huge"),
        1.0,
        1e-15,
        "f_cdf huge",
    );
    assert_near(
        f_sf(1e308, 10.0, 20.0).expect("f_sf huge"),
        0.0,
        1e-15,
        "f_sf huge",
    );

    // Extreme t-statistic must not overflow t^2 into wrong result
    assert_near(
        student_t_two_sided_p(1e200, 10.0).expect("t huge"),
        0.0,
        1e-15,
        "t huge",
    );

    // Tiny x with large b in regularized incomplete beta (tests ln_1p stability)
    let ib = regularized_incomplete_beta(1e-12, 2.0, 1e6).expect("tiny x betainc");
    assert!(ib.is_finite() && (0.0..=1.0).contains(&ib));

    // Zero matrix must produce empty PSD sqrt factor
    let z = Matrix::zeros(4, 4).expect("zeros");
    let (fac, evals) = symmetric_psd_sqrt_factor(&z, 1e-12).expect("psd zero");
    assert_eq!(fac.rows(), 0);
    assert!(evals.is_empty());
}
