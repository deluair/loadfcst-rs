//! Unit tests and SciPy 1.18.1 / NumPy 2.5.5 numerical parity tests for `linalg`, `rng`, and `io`.

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use loadfcst_core::io::{parse_csv, CsvTable, JsonValue, StreamingCsvReader};
use loadfcst_core::linalg::{
    beta_fn, bfgs_minimize, bivariate_normal_cdf, brent_minimize, chi2_cdf, chi2_inv_cdf, cholesky,
    dot_product, empirical_quantile_type7, erf_exact, erfc_exact, f_cdf, f_inv_cdf, gamma_fn,
    jacobi_eigen_symmetric, kahan_sum, lanczos_top_eigenpairs, log_sum_exp, lu_decompose,
    nelder_mead_minimize, neumaier_sum, normal_cdf, normal_inv_cdf, qr_pivoted,
    regularized_incomplete_beta, regularized_lower_gamma, regularized_upper_gamma,
    rk45_dormand_prince, solve_ols_qr, solve_standard_lp_ipm, student_t_cdf, student_t_inv_cdf,
    CsrMatrix, Matrix, WelfordAccumulator,
};
use loadfcst_core::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};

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
        _ => panic!("expected JSON object for key '{key}'"),
    }
}

fn json_arr(val: &JsonValue) -> &[JsonValue] {
    match val {
        JsonValue::Array(items) => items,
        _ => panic!("expected JSON array"),
    }
}

fn json_f64(val: &JsonValue) -> f64 {
    match val {
        JsonValue::Number(x) => *x,
        JsonValue::Int(i) => *i as f64,
        _ => panic!("expected JSON numeric value"),
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, abs_err={err:.3e}, rel_err={:.3e} > tol={tol:.1e}",
        err / scale
    );
}

#[test]
fn special_functions_match_scipy_to_1e12() {
    let root = load_scipy_ref();
    let sp = json_get(&root, "special");

    for row in json_arr(json_get(sp, "erf")) {
        let a = json_arr(row);
        let (x, exp) = (json_f64(&a[0]), json_f64(&a[1]));
        assert_close(erf_exact(x), exp, 1e-13, &format!("erf({x})"));
    }
    for row in json_arr(json_get(sp, "erfc")) {
        let a = json_arr(row);
        let (x, exp) = (json_f64(&a[0]), json_f64(&a[1]));
        assert_close(erfc_exact(x), exp, 1e-13, &format!("erfc({x})"));
    }
    for row in json_arr(json_get(sp, "gamma")) {
        let a = json_arr(row);
        let (x, exp) = (json_f64(&a[0]), json_f64(&a[1]));
        assert_close(
            gamma_fn(x).expect("gamma"),
            exp,
            1e-12,
            &format!("gamma({x})"),
        );
    }
    for row in json_arr(json_get(sp, "beta")) {
        let a = json_arr(row);
        let (p, q, exp) = (json_f64(&a[0]), json_f64(&a[1]), json_f64(&a[2]));
        assert_close(
            beta_fn(p, q).expect("beta"),
            exp,
            1e-12,
            &format!("beta({p},{q})"),
        );
    }
    for row in json_arr(json_get(sp, "betainc")) {
        let a = json_arr(row);
        let (x, p, q, exp) = (
            json_f64(&a[0]),
            json_f64(&a[1]),
            json_f64(&a[2]),
            json_f64(&a[3]),
        );
        let got = regularized_incomplete_beta(x, p, q).expect("betainc");
        assert_close(got, exp, 1e-12, &format!("betainc({x},{p},{q})"));
    }
    for row in json_arr(json_get(sp, "gammainc")) {
        let a = json_arr(row);
        let (alpha, x, exp_lo, exp_hi) = (
            json_f64(&a[0]),
            json_f64(&a[1]),
            json_f64(&a[2]),
            json_f64(&a[3]),
        );
        assert_close(
            regularized_lower_gamma(alpha, x).expect("gammainc"),
            exp_lo,
            1e-12,
            &format!("gammainc({alpha},{x})"),
        );
        assert_close(
            regularized_upper_gamma(alpha, x).expect("gammaincc"),
            exp_hi,
            1e-12,
            &format!("gammaincc({alpha},{x})"),
        );
    }
    for row in json_arr(json_get(sp, "norm_cdf")) {
        let a = json_arr(row);
        let (z, exp) = (json_f64(&a[0]), json_f64(&a[1]));
        assert_close(normal_cdf(z), exp, 1e-13, &format!("norm_cdf({z})"));
    }
    for row in json_arr(json_get(sp, "norm_ppf")) {
        let a = json_arr(row);
        let (p, exp) = (json_f64(&a[0]), json_f64(&a[1]));
        assert_close(
            normal_inv_cdf(p).expect("norm_ppf"),
            exp,
            1e-12,
            &format!("norm_ppf({p})"),
        );
    }
    for row in json_arr(json_get(sp, "t_cdf")) {
        let a = json_arr(row);
        let (t, df, exp) = (json_f64(&a[0]), json_f64(&a[1]), json_f64(&a[2]));
        assert_close(
            student_t_cdf(t, df).expect("t_cdf"),
            exp,
            1e-12,
            &format!("t_cdf({t},{df})"),
        );
    }
    for row in json_arr(json_get(sp, "t_ppf")) {
        let a = json_arr(row);
        let (p, df, exp) = (json_f64(&a[0]), json_f64(&a[1]), json_f64(&a[2]));
        assert_close(
            student_t_inv_cdf(p, df).expect("t_ppf"),
            exp,
            1e-11,
            &format!("t_ppf({p},{df})"),
        );
    }
    for row in json_arr(json_get(sp, "chi2_cdf")) {
        let a = json_arr(row);
        let (x, df, exp) = (json_f64(&a[0]), json_f64(&a[1]), json_f64(&a[2]));
        assert_close(
            chi2_cdf(x, df).expect("chi2_cdf"),
            exp,
            1e-12,
            &format!("chi2_cdf({x},{df})"),
        );
    }
    for row in json_arr(json_get(sp, "chi2_ppf")) {
        let a = json_arr(row);
        let (p, df, exp) = (json_f64(&a[0]), json_f64(&a[1]), json_f64(&a[2]));
        assert_close(
            chi2_inv_cdf(p, df).expect("chi2_ppf"),
            exp,
            1e-11,
            &format!("chi2_ppf({p},{df})"),
        );
    }
    for row in json_arr(json_get(sp, "f_cdf")) {
        let a = json_arr(row);
        let (x, d1, d2, exp) = (
            json_f64(&a[0]),
            json_f64(&a[1]),
            json_f64(&a[2]),
            json_f64(&a[3]),
        );
        assert_close(
            f_cdf(x, d1, d2).expect("f_cdf"),
            exp,
            1e-12,
            &format!("f_cdf({x},{d1},{d2})"),
        );
    }
    for row in json_arr(json_get(sp, "f_ppf")) {
        let a = json_arr(row);
        let (p, d1, d2, exp) = (
            json_f64(&a[0]),
            json_f64(&a[1]),
            json_f64(&a[2]),
            json_f64(&a[3]),
        );
        assert_close(
            f_inv_cdf(p, d1, d2).expect("f_ppf"),
            exp,
            1e-11,
            &format!("f_ppf({p},{d1},{d2})"),
        );
    }
    for row in json_arr(json_get(sp, "bvn_cdf")) {
        let a = json_arr(row);
        let (h, k, rho, exp) = (
            json_f64(&a[0]),
            json_f64(&a[1]),
            json_f64(&a[2]),
            json_f64(&a[3]),
        );
        assert_close(
            bivariate_normal_cdf(h, k, rho).expect("bvn_cdf"),
            exp,
            1e-12,
            &format!("bvn_cdf({h},{k},{rho})"),
        );
    }
}

#[test]
fn linear_algebra_decompositions_ode_bfgs_and_lp_parity() {
    // 1. LU with partial pivoting & determinant
    let a = Matrix::from_row_major(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0])
        .expect("matrix a");
    let b = vec![8.0, -11.0, -3.0];
    let lu = lu_decompose(&a).expect("lu");
    let x = lu.solve(&b).expect("lu solve");
    assert_close(x[0], 2.0, 1e-13, "lu x0");
    assert_close(x[1], 3.0, 1e-13, "lu x1");
    assert_close(x[2], -1.0, 1e-13, "lu x2");
    assert_close(lu.det(), -1.0, 1e-13, "lu det");

    // 2. Cholesky on SPD matrix
    let spd = Matrix::from_row_major(
        3,
        3,
        vec![4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0],
    )
    .expect("spd");
    let chol = cholesky(&spd).expect("chol");
    let inv = chol.inverse().expect("chol inv");
    let prod = spd.matmul(&inv).expect("spd * inv");
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j).expect("get"), target, 1e-12, "chol inv");
        }
    }

    // 3. Column-pivoted QR rank detection on collinear matrix
    let mut x_col = Matrix::zeros(20, 3).expect("x_col");
    let mut y_col = Vec::with_capacity(20);
    for i in 0..20 {
        let t = i as f64;
        x_col.set(i, 0, 1.0).expect("set");
        x_col.set(i, 1, t).expect("set");
        x_col.set(i, 2, 2.0 * t + 1.0).expect("set"); // exact linear combination
        y_col.push(3.0 + 4.5 * t);
    }
    let qr = qr_pivoted(&x_col).expect("qr");
    assert_eq!(qr.rank, 2, "must detect exact rank 2 on collinear design");
    let ols = solve_ols_qr(&x_col, &y_col).expect("ols");
    assert_eq!(ols.rank, 2);
    assert!(ols.rss < 1e-22, "exact fit residual RSS={}", ols.rss);

    // 4. Symmetric Jacobi & Lanczos + CSR sparse matvec
    let sym = Matrix::from_row_major(
        4,
        4,
        vec![
            5.0, 1.0, 0.2, 0.0, 1.0, 4.0, 0.5, 0.1, 0.2, 0.5, 3.0, 0.8, 0.0, 0.1, 0.8, 2.0,
        ],
    )
    .expect("sym");
    let eig = jacobi_eigen_symmetric(&sym, 1e-14, 100).expect("jacobi");
    let csr = CsrMatrix::from_dense(&sym, 1e-15);
    let probe = vec![1.0, -2.0, 0.5, 3.0];
    let mv_dense = sym.matvec(&probe).expect("dense matvec");
    let mv_csr = csr.matvec(&probe).expect("csr matvec");
    for i in 0..4 {
        assert_close(mv_csr[i], mv_dense[i], 1e-14, &format!("csr matvec[{i}]"));
    }
    let lanczos = lanczos_top_eigenpairs(&sym, 2, 4).expect("lanczos");
    assert_close(
        lanczos.eigenvalues[0],
        eig.eigenvalues[0],
        1e-10,
        "lanczos top1",
    );
    assert_close(
        lanczos.eigenvalues[1],
        eig.eigenvalues[1],
        1e-10,
        "lanczos top2",
    );

    // 5. BFGS on 2D Rosenbrock function
    let bfgs = bfgs_minimize(
        |v| {
            let x = v[0];
            let y = v[1];
            let f = (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2);
            let gx = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x);
            let gy = 200.0 * (y - x * x);
            Ok((f, vec![gx, gy]))
        },
        &[-1.2, 1.0],
        1e-10,
        500,
    )
    .expect("bfgs");
    assert!(bfgs.converged, "bfgs={bfgs:?}");
    assert_close(bfgs.minimizer[0], 1.0, 1e-8, "bfgs rosenbrock x");
    assert_close(bfgs.minimizer[1], 1.0, 1e-8, "bfgs rosenbrock y");

    // 6. Brent 1D & Nelder-Mead
    let (xb, fb) =
        brent_minimize(|z| Ok((z - 2.75).powi(2) + 1.5), -5.0, 10.0, 1e-12, 200).expect("brent");
    assert_close(xb, 2.75, 1e-10, "brent x");
    assert_close(fb, 1.5, 1e-12, "brent f");

    let (xnm, fnm, _) = nelder_mead_minimize(
        |v| (v[0] + 3.0).powi(2) + 2.0 * (v[1] - 4.0).powi(2),
        &[0.0, 0.0],
        0.5,
        1_000,
        1e-15,
    )
    .expect("nelder_mead");
    assert_close(xnm[0], -3.0, 1e-6, "nm x0");
    assert_close(xnm[1], 4.0, 1e-6, "nm x1");
    assert!(fnm < 1e-12);

    // 7. Dormand-Prince RK45: dy/dt = -0.5 y + sin(t), y(0) = 2.0 on [0, 10]
    let ode = rk45_dormand_prince(
        |t, y| Ok(vec![-0.5 * y[0] + t.sin()]),
        0.0,
        10.0,
        &[2.0],
        1e-11,
        1e-13,
        10_000,
    )
    .expect("rk45");
    let y_exact_10 = 2.8 * (-5.0_f64).exp() + (2.0 * 10.0_f64.sin() - 4.0 * 10.0_f64.cos()) / 5.0;
    let y_got = ode.states.last().expect("ode last")[0];
    assert_close(y_got, y_exact_10, 1e-10, "rk45 y(10)");

    // 8. Standard-form IPM LP vs SciPy HiGHS
    let root = load_scipy_ref();
    let lp_ref = json_get(&root, "standard_lp");
    let exp_obj = json_f64(json_get(lp_ref, "obj"));
    let exp_x: Vec<f64> = json_arr(json_get(lp_ref, "x"))
        .iter()
        .map(json_f64)
        .collect();
    let a_lp = Matrix::from_row_major(
        3,
        5,
        vec![
            1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0, 2.0, 0.0, 0.0, 1.0,
        ],
    )
    .expect("a_lp");
    let lp_sol = solve_standard_lp_ipm(
        &[-3.0, -5.0, 0.0, 0.0, 0.0],
        &a_lp,
        &[4.0, 12.0, 18.0],
        1e-11,
        100,
    )
    .expect("lp_ipm");
    assert!(lp_sol.relative_gap < 1e-10);
    assert_close(lp_sol.objective, exp_obj, 1e-9, "lp obj");
    for (i, (&got, &exp)) in lp_sol.x.iter().zip(exp_x.iter()).enumerate() {
        assert_close(got, exp, 1e-8, &format!("lp x[{i}]"));
    }
}

#[test]
fn compensated_math_rng_and_io_roundtrip() {
    // Catastrophic cancellation test: 1.0 + 1e16 + 1.0 - 1e16 == 2.0
    let seq = [1.0, 1e16, 1.0, -1e16];
    assert_close(neumaier_sum(&seq), 2.0, 1e-15, "neumaier");
    assert_close(kahan_sum(&[1e-8; 100_000]), 1e-3, 1e-13, "kahan");
    assert_close(
        dot_product(&[1.0, 2.0, 3.0], &[4.0, -5.0, 6.0]).expect("dot"),
        12.0,
        1e-15,
        "dot",
    );
    assert_close(
        log_sum_exp(&[1000.0, 1000.0]).expect("lse"),
        1000.0 + 2.0_f64.ln(),
        1e-14,
        "lse",
    );

    let mut w = WelfordAccumulator::new();
    for x in [10.0, 12.0, 23.0, 23.0, 16.0, 23.0, 21.0, 16.0] {
        w.push(x).expect("welford push");
    }
    assert_close(w.mean().expect("mean"), 18.0, 1e-14, "welford mean");
    assert_close(
        w.sample_variance().expect("var"),
        27.428571428571427,
        1e-13,
        "welford var",
    );
    assert_close(
        empirical_quantile_type7(&[10.0, 20.0, 30.0, 40.0], 0.5).expect("q50"),
        25.0,
        1e-15,
        "q50",
    );

    // Xoshiro256** and Xoshiro256++ determinism & distribution moments
    let mut r1 = Xoshiro256StarStar::seed_from_u64(42);
    let mut r2 = Xoshiro256StarStar::seed_from_u64(42);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    let mut r_pp = Xoshiro256PlusPlus::seed_from_u64(99);
    let mut gamma_acc = WelfordAccumulator::new();
    for _ in 0..10_000 {
        gamma_acc
            .push(r1.gamma(4.0, 2.0).expect("gamma"))
            .expect("welford push");
    }
    let g_mean = gamma_acc.mean().expect("gamma mean");
    assert!((g_mean - 8.0).abs() < 0.2, "Gamma(4,2) mean {g_mean}");
    let dir = r1.dirichlet(&[2.0, 3.0, 5.0]).expect("dirichlet");
    assert_close(dir.iter().sum(), 1.0, 1e-14, "dirichlet simplex sum");
    let b_draw = r1.beta(2.0, 5.0).expect("beta");
    assert!(b_draw > 0.0 && b_draw < 1.0);
    let t_draw = r1.student_t(8.0).expect("t");
    assert!(t_draw.is_finite());
    let blk = r_pp.circular_block_bootstrap_indices(100, 12).expect("cbb");
    assert_eq!(blk.len(), 100);
    assert!(blk.iter().all(|&idx| idx < 100));

    // CSV streaming + RFC-4180 quotes + JSON round-trip
    let csv_text = "id,name,val\n1,\"Plant, North\",123.45\n2,\"Unit \"\"A\"\"\",678.90\n";
    let tbl: CsvTable = parse_csv(csv_text).expect("parse_csv");
    assert_eq!(tbl.rows.len(), 2);
    assert_eq!(tbl.parse_i64_column("id").expect("i64"), vec![1, 2]);
    assert_eq!(
        tbl.parse_string_column("name").expect("str"),
        vec!["Plant, North".to_string(), "Unit \"A\"".to_string()]
    );
    let vals = tbl.parse_f64_column("val").expect("f64");
    assert_close(vals[0], 123.45, 1e-15, "csv val0");
    assert_close(vals[1], 678.90, 1e-15, "csv val1");

    let mut stream = StreamingCsvReader::new(Cursor::new(csv_text.as_bytes())).expect("stream");
    let row0 = stream.next_row().expect("next").expect("some row0");
    assert_eq!(stream.parse_i64_cell(&row0, 0).expect("id"), 1);
    assert_eq!(
        stream.parse_str_cell(&row0, 1).expect("name"),
        "Plant, North"
    );
    assert_close(
        stream.parse_f64_cell(&row0, 2).expect("val"),
        123.45,
        1e-15,
        "stream f64",
    );

    let j = JsonValue::Object(vec![
        (
            "model".to_string(),
            JsonValue::String("loadfcst".to_string()),
        ),
        ("ok".to_string(), JsonValue::Bool(true)),
        ("count".to_string(), JsonValue::Int(42)),
        (
            "arr".to_string(),
            JsonValue::Array(vec![JsonValue::Number(1.25), JsonValue::Null]),
        ),
    ]);
    let s = j.to_pretty_string();
    let parsed = JsonValue::parse(&s).expect("json roundtrip");
    assert_eq!(parsed.to_compact_string(), j.to_compact_string());
}
