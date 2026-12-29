*! bench_stata.do — Independent StataNow 19.5 SE reference oracle & benchmark for loadfcst-rs.
*! Uses ONLY built-in Stata commands (import delimited, regress, newey, qreg, tsset, timer, file)
*! and compiled Mata (mata set matastrict on; ZERO external SSC packages).
*!
*! Implements from primary econometric specifications in docs/MATH_SPEC.md & benchmarks/bench_python.py:
*!   1. Tao Hong (2014, IJF) GEFCom 285-column vanilla hourly load OLS + White HC1 + Newey-West HAC (L=24)
*!   2. Penalized Cubic B-Spline temperature-response (Cox-de Boor, C^1 linear extrapolation,
*!      exact 2-pt Gauss-Legendre Omega, Wood Householder sum-to-zero Z_c, REML/Brent & fixed lambda=10,
*!      Newey-West HAC L=24, relative response curve & bands)
*!   3. Auffhammer & Mansur (2014, Energy Econ) nonlinear HDD/CDD quadratic (base 65F = 18.3333C)
*!      via built-in Stata `regress`, `regress ..., vce(robust)`, and `newey ..., lag(24)`
*!   4. Deschenes & Greenstone (2011, AEJ:Applied) temperature-bin response (9 bins, ref [15,20)C)
*!      via built-in Stata `regress` and `newey ..., lag(24)`
*!   5. Multi-quantile Pinball-Loss regression (q = 0.05..0.95) via Mehrotra Frisch-Newton primal-dual IPM
*!      + Chernozhukov et al. (2010) non-crossing rearrangement, cross-checked against built-in Stata `qreg`
*!   6. Taylor (2003) Multiplicative Double-Seasonal Holt-Winters (24h + 168h + AR(1)) filter & 24h forecast
*!   7. CMIP6 extreme-heat stress projections (core 3 scenarios + 20-scenario Krinsky-Robb HAC draws)
*!   8. Real U.S. EIA Form 923/860 state-month panel (HC0-HC3, Bartlett/Parzen/QS HAC, Driscoll-Kraay,
*!      1-way & 2-way cluster SEs, multi-quantile Pinball, cross-checked vs built-in Stata commands)

clear all
set more off
set seed 42
set type double
timer clear

* ---------------------------------------------------------------------------
* 1. Mata Numerical & Econometric Reference Engine
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

struct TaoHongRes {
    real scalar n_features
    real scalar rank
    real scalar rss
    real scalar sigma2
    real scalar r_squared
    real scalar adj_r_squared
    real scalar rmse
    real scalar mae
    real scalar mape_pct
    real scalar smape_pct
    real scalar mbe
    real scalar durbin_watson
    real scalar aic
    real scalar bic
    real colvector coefficients
    real colvector std_errors_ols
    real colvector std_errors_hc1
    real colvector std_errors_hac
}

struct SplineCurvePt {
    real scalar temp_c
    real scalar response_mw
    real scalar std_error
}

struct SplineRes {
    real scalar lambda
    real scalar edf_total
    real scalar edf_spline
    real scalar rss
    real scalar gcv
    real colvector coefficients
    real colvector std_errors_hac
    struct SplineCurvePt colvector curve
    real colvector knots
    real scalar lo
    real scalar hi
    real matrix zc
    real matrix X
    real colvector fitted
    real matrix vcov_hac
}

struct HddCddRes {
    real scalar base_heat_c
    real scalar base_cool_c
    real scalar rss
    real scalar r_squared
    real scalar rmse
    real scalar mae
    real scalar mape_pct
    real colvector coefficients
    real colvector std_errors_ols
    real colvector std_errors_hc1
    real colvector std_errors_hac
}

struct TempBinRes {
    real scalar rss
    real scalar r_squared
    real colvector coefficients
    real colvector std_errors_ols
    real colvector std_errors_hac
}

struct QuantileOne {
    real scalar quantile
    real colvector coefficients
    real scalar pinball_loss
    real scalar duality_gap
    real scalar converged
}

struct MultiQuantileRes {
    real scalar mean_pinball_loss
    real scalar crps_approx
    real scalar raw_crossing_count
    struct QuantileOne colvector quantiles
}

struct DshwRes {
    real scalar sse
    real scalar rmse
    real scalar mae
    real scalar mape_pct
    real colvector forecast_24h
}

struct Cmip6Impact {
    string scalar scenario
    real scalar delta_energy_mwh
    real scalar delta_energy_pct
    real scalar delta_peak_mw
    real scalar delta_peak_pct
    real scalar delta_q95_mw
    real scalar delta_q99_mw
    real scalar exceedance_hours
}

struct Cmip6Res {
    real scalar baseline_energy_mwh
    real scalar baseline_peak_mw
    struct Cmip6Impact colvector impacts
}

struct HourlyParityRes {
    string scalar source
    real scalar n_obs
    real scalar elapsed_ms
    struct TaoHongRes scalar th
    struct SplineRes scalar sp
    struct HddCddRes scalar hdd
    struct TempBinRes scalar tb
    struct MultiQuantileRes scalar mq
    struct DshwRes scalar dshw
    real scalar has_dshw
    struct Cmip6Res scalar cmip6
}

struct HourlyBenchOne {
    real scalar total_ms
    real scalar tao_hong_ms
    real scalar spline_ms
    real scalar quantile_19_ms
    real scalar cmip6_20_ms
    real scalar dshw_ms
    real scalar th_r2
    real scalar th_rmse
    real scalar th_mape
    real scalar sp_lambda
    real scalar sp_edf
    real scalar mean_pl_19q
    real scalar cmip6_max_dpeak
    real scalar dshw_mape
}

struct HourlyBenchSummary {
    string scalar source
    real scalar n_obs
    real scalar runs
    real scalar load_ms
    real scalar cold_ms
    real rowvector warm_runs_ms
    real scalar median_ms
    real scalar min_ms
    real scalar max_ms
    real scalar mean_ms
    real scalar med_th_ms
    real scalar med_sp_ms
    real scalar med_q19_ms
    real scalar med_cm20_ms
    real scalar med_dshw_ms
    real scalar est_th_r2
    real scalar est_th_rmse
    real scalar est_th_mape
    real scalar est_sp_lambda
    real scalar est_sp_edf
    real scalar est_mean_pl
    real scalar est_cmip6_max_dpeak
    real scalar est_dshw_mape
}

struct EiaPanelRes {
    real scalar present
    string scalar source
    real scalar n_obs
    real scalar elapsed_ms
    real scalar rss
    real scalar r_squared
    real colvector beta_ols
    real colvector se_ols
    real colvector se_hc0
    real colvector se_hc1
    real colvector se_hc2
    real colvector se_hc3
    real colvector se_nw_bart_l4
    real colvector se_nw_parz_l4
    real colvector se_nw_qs_l4
    real colvector se_dk_l2
    real colvector se_cluster_state
    real colvector se_twoway_cluster
    struct QuantileOne colvector qr
}

// ---------- JSON Buffer Helpers ----------

void lf_jb_init(struct JsonBuf scalar jb)
{
    jb.cap = 2048
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
}

void lf_jb_add(struct JsonBuf scalar jb, string scalar line)
{
    string colvector next_lines
    if (jb.n >= jb.cap) {
        next_lines = J(jb.cap * 2, 1, "")
        next_lines[1::jb.n] = jb.lines[1::jb.n]
        jb.lines = next_lines
        jb.cap = jb.cap * 2
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar lf_json_str(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

string scalar lf_json_num(real scalar x)
{
    if (missing(x)) return("null")
    if (x == 0.0) return("0.0")
    return(strtrim(strofreal(x, "%27.17e")))
}

string scalar lf_json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%22.0f")))
}

string scalar lf_json_bool(real scalar b)
{
    return(b != 0 ? "true" : "false")
}

void lf_jb_write_vec(struct JsonBuf scalar jb, string scalar indent, string scalar key, real rowvector v, string scalar comma)
{
    real scalar n, i
    string scalar sub, tail
    n = cols(v)
    if (n == 0) {
        lf_jb_add(jb, indent + lf_json_str(key) + ": []" + comma)
        return
    }
    lf_jb_add(jb, indent + lf_json_str(key) + ": [")
    sub = indent + "  "
    for (i = 1; i <= n; i++) {
        tail = (i < n ? "," : "")
        lf_jb_add(jb, sub + lf_json_num(v[i]) + tail)
    }
    lf_jb_add(jb, indent + "]" + comma)
}

real scalar lf_median_row(real rowvector v)
{
    real colvector sv
    real scalar m
    sv = sort(v', 1)
    m = rows(sv)
    if (m == 0) return(.)
    if (mod(m, 2) == 1) return(sv[(m + 1) / 2])
    return(0.5 * (sv[m / 2] + sv[m / 2 + 1]))
}

// ---------- Core Numerical Helpers ----------

real scalar lf_quantile_type7_sorted(real colvector sv, real scalar q)
{
    real scalar n, h, lo, hi, frac
    n = rows(sv)
    if (n == 0) return(.)
    if (n == 1) return(sv[1])
    h = q * (n - 1.0) + 1.0
    lo = floor(h)
    hi = ceil(h)
    if (lo < 1) lo = 1
    if (hi > n) hi = n
    frac = h - lo
    return((1.0 - frac) * sv[lo] + frac * sv[hi])
}

real scalar lf_quantile_type7(real colvector v, real scalar q)
{
    return(lf_quantile_type7_sorted(sort(v, 1), q))
}

void lf_forecast_metrics(real colvector y, real colvector yhat,
                         real scalar rss, real scalar rmse, real scalar mae,
                         real scalar mape_pct, real scalar smape_pct, real scalar mbe)
{
    real colvector err, abs_err, denom, sm_terms
    err = y - yhat
    abs_err = abs(err)
    rss = quadcross(err, err)
    rmse = sqrt(rss / rows(y))
    mae = mean(abs_err)
    mape_pct = 100.0 * mean(abs_err :/ abs(y))
    denom = abs(y) + abs(yhat)
    sm_terms = (denom :> 0.0) :* (2.0 * abs_err :/ (denom + (denom :<= 0.0)))
    smape_pct = 100.0 * mean(sm_terms)
    mbe = mean(yhat - y)
}

real matrix lf_hac_bartlett_sandwich(real matrix X, real colvector resid, real matrix bread,
                                       real scalar effective_rank, real scalar maxlags)
{
    real scalar n, p, lag, w, denom_bw, c_dof, j
    real rowvector eq_scale
    real matrix scores, meat, g, bread_eq, vcov
    real colvector d_bread

    n = rows(X)
    p = cols(X)

    // Symmetric diagonal equilibration prevents ill-conditioned Vandermonde rounding loss.
    d_bread = diagonal(bread)
    eq_scale = J(1, p, 1.0)
    for (j = 1; j <= p; j++) {
        if (d_bread[j] > 0.0 && !missing(d_bread[j])) {
            eq_scale[j] = sqrt(d_bread[j])
        }
    }

    scores = (X :* resid) :* eq_scale
    bread_eq = bread :/ (eq_scale' * eq_scale)

    meat = quadcross(scores, scores)
    denom_bw = maxlags + 1.0
    for (lag = 1; lag <= maxlags; lag++) {
        w = 1.0 - lag / denom_bw
        if (abs(w) <= 1e-15) continue
        g = cross(scores[(lag + 1)::n, .], scores[1::(n - lag), .])
        meat = meat + w * (g + g')
    }
    c_dof = n / (n - effective_rank)
    vcov = c_dof * ((eq_scale' * eq_scale) :* (bread_eq * meat * bread_eq))
    return(0.5 * (vcov + vcov'))
}

// Column-scaled thin Householder pivoted QR OLS + HC1 + Newey-West HAC
void lf_fit_ols_scaled(real matrix X, real colvector y, real scalar hac_lags, real scalar need_hc1,
                       real scalar rank_out, real scalar rss_out, real scalar sigma2_out,
                       real scalar r2_out, real scalar adj_r2_out,
                       real colvector beta_out, real colvector se_ols_out,
                       real colvector se_hc1_out, real colvector se_hac_out,
                       real colvector resid_out, real colvector fitted_out)
{
    real scalar n, p, j, tss, y_mean
    real rowvector scales, inv_scales
    real matrix Xs, A, R, Rinv, bread_p, bread_s, bread, meat_hc1, v_hc1, v_hac
    real colvector tau, perm, diag_r, qty, b_p, b_s, ym

    n = rows(X)
    p = cols(X)
    scales = sqrt(colsum(X :* X))
    inv_scales = J(1, p, 0.0)
    Xs = X
    for (j = 1; j <= p; j++) {
        if (scales[j] > 0.0) {
            inv_scales[j] = 1.0 / scales[j]
            Xs[., j] = X[., j] :* inv_scales[j]
        }
    }

    A = Xs
    tau = .
    R = .
    perm = .
    _hqrdp(A, tau, R, perm)
    diag_r = abs(diagonal(R))
    if (rows(diag_r) == 0 || max(diag_r) == 0.0) {
        rank_out = 0
    }
    else {
        rank_out = sum(diag_r :> (max((n, p)) * epsilon(1) * max(diag_r)))
    }

    qty = hqrdmultq1t(A, tau, y)
    b_p = solveupper(R[1::rank_out, 1::rank_out], qty[1::rank_out])
    b_s = J(p, 1, 0.0)
    b_s[perm[1::rank_out]] = b_p
    beta_out = b_s :* inv_scales'

    Rinv = solveupper(R[1::rank_out, 1::rank_out], I(rank_out))
    bread_p = Rinv * Rinv'
    bread_s = J(p, p, 0.0)
    bread_s[perm[1::rank_out], perm[1::rank_out]] = bread_p
    bread = (inv_scales' * inv_scales) :* bread_s
    bread = 0.5 * (bread + bread')

    fitted_out = X * beta_out
    resid_out = y - fitted_out
    rss_out = quadcross(resid_out, resid_out)
    sigma2_out = rss_out / (n - rank_out)

    y_mean = mean(y)
    ym = y :- y_mean
    tss = quadcross(ym, ym)
    r2_out = 1.0 - rss_out / tss
    adj_r2_out = 1.0 - (1.0 - r2_out) * ((n - 1.0) / (n - rank_out))

    se_ols_out = sqrt(rowmax((J(p, 1, 0.0), sigma2_out * diagonal(bread))))

    if (need_hc1 != 0) {
        meat_hc1 = quadcross(Xs, (n / (n - rank_out)) :* (resid_out :* resid_out), Xs)
        v_hc1 = bread_s * meat_hc1 * bread_s
        se_hc1_out = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_hc1)))) :* inv_scales'
    }
    else {
        se_hc1_out = J(0, 1, 0.0)
    }

    v_hac = lf_hac_bartlett_sandwich(X, resid_out, bread, rank_out, hac_lags)
    se_hac_out = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_hac))))
}

// ---------- 1. Tao Hong (2014) Vanilla Design & Estimator ----------

real matrix lf_build_tao_hong_design(real colvector t_idx, real colvector month,
                                     real colvector dow, real colvector hour,
                                     real colvector temp)
{
    real scalar n, i, mi, di, hi, t1, t2, t3
    real matrix X

    n = rows(t_idx)
    X = J(n, 285, 0.0)
    X[., 1] = J(n, 1, 1.0)
    X[., 2] = t_idx

    for (i = 1; i <= n; i++) {
        mi = month[i]
        di = dow[i]
        hi = hour[i]
        t1 = temp[i]
        t2 = t1 * t1
        t3 = t2 * t1

        if (mi >= 2) X[i, 2 + (mi - 1)] = 1.0
        if (di >= 1) X[i, 13 + di] = 1.0
        if (hi >= 1) X[i, 19 + hi] = 1.0
        if (di >= 1 && hi >= 1) X[i, 42 + (di - 1) * 23 + hi] = 1.0

        X[i, 181] = t1
        X[i, 182] = t2
        X[i, 183] = t3

        if (mi >= 2) {
            X[i, 183 + (mi - 1)] = t1
            X[i, 183 + 11 + (mi - 1)] = t2
            X[i, 183 + 22 + (mi - 1)] = t3
        }
        if (hi >= 1) {
            X[i, 216 + hi] = t1
            X[i, 216 + 23 + hi] = t2
            X[i, 216 + 46 + hi] = t3
        }
    }
    return(X)
}

struct TaoHongRes scalar lf_fit_tao_hong(real matrix X, real colvector y, real scalar need_hc1)
{
    struct TaoHongRes scalar out
    real scalar n, rank_v, rss_v, sig2_v, r2_v, adj_r2_v, sig2_mle, log_lik
    real colvector beta, se_ols, se_hc1, se_hac, resid, fitted, d_res

    n = rows(X)
    out.n_features = cols(X)
    rank_v = 0
    rss_v = 0.0
    sig2_v = 0.0
    r2_v = 0.0
    adj_r2_v = 0.0
    beta = J(0, 1, 0.0)
    se_ols = J(0, 1, 0.0)
    se_hc1 = J(0, 1, 0.0)
    se_hac = J(0, 1, 0.0)
    resid = J(0, 1, 0.0)
    fitted = J(0, 1, 0.0)

    lf_fit_ols_scaled(X, y, 24, need_hc1, rank_v, rss_v, sig2_v, r2_v, adj_r2_v,
                      beta, se_ols, se_hc1, se_hac, resid, fitted)

    out.rank = rank_v
    out.rss = rss_v
    out.sigma2 = sig2_v
    out.r_squared = r2_v
    out.adj_r_squared = adj_r2_v
    out.coefficients = beta
    out.std_errors_ols = se_ols
    out.std_errors_hc1 = se_hc1
    out.std_errors_hac = se_hac

    lf_forecast_metrics(y, fitted, rss_v, out.rmse, out.mae, out.mape_pct, out.smape_pct, out.mbe)

    if (rss_v > 0.0) {
        d_res = resid[2::n] - resid[1::(n - 1)]
        out.durbin_watson = quadcross(d_res, d_res) / rss_v
    }
    else {
        out.durbin_watson = 2.0
    }
    sig2_mle = max((rss_v, epsilon(1))) / n
    log_lik = -0.5 * n * (ln(2.0 * pi()) + ln(sig2_mle) + 1.0)
    out.aic = -2.0 * log_lik + 2.0 * rank_v
    out.bic = -2.0 * log_lik + rank_v * ln(n)
    return(out)
}

// ---------- 2. Penalized Cubic B-Spline (Cox-de Boor, Omega, Z_c, REML/Brent) ----------

real rowvector lf_bspline_deriv_pt(real colvector knots, real scalar n_basis, real scalar deg,
                                   real scalar x, real scalar deriv_order, real scalar lo, real scalar hi)
{
    real scalar n0, target_deg, j, d, cur_len, step, df, denom1, denom2, left, right, at_upper
    real rowvector basis, next

    n0 = n_basis + deg
    target_deg = deg - deriv_order
    basis = J(1, n0, 0.0)
    at_upper = (abs(x - hi) <= 1e-15 || x >= hi)
    if (at_upper) {
        for (j = n0; j >= 1; j--) {
            if (knots[j] < knots[j + 1]) {
                basis[j] = 1.0
                break
            }
        }
    }
    else {
        for (j = 1; j <= n0; j++) {
            if (knots[j] <= x && x < knots[j + 1]) {
                basis[j] = 1.0
                break
            }
        }
    }

    for (d = 1; d <= target_deg; d++) {
        cur_len = n0 - d
        next = J(1, cur_len, 0.0)
        for (j = 1; j <= cur_len; j++) {
            denom1 = knots[j + d] - knots[j]
            left = (denom1 > 0.0 ? ((x - knots[j]) / denom1) * basis[j] : 0.0)
            denom2 = knots[j + d + 1] - knots[j + 1]
            right = (denom2 > 0.0 ? ((knots[j + d + 1] - x) / denom2) * basis[j + 1] : 0.0)
            next[j] = left + right
        }
        basis = next
    }

    for (step = 1; step <= deriv_order; step++) {
        d = target_deg + step
        cur_len = n0 - d
        next = J(1, cur_len, 0.0)
        df = d
        for (j = 1; j <= cur_len; j++) {
            denom1 = knots[j + d] - knots[j]
            left = (denom1 > 0.0 ? df * basis[j] / denom1 : 0.0)
            denom2 = knots[j + d + 1] - knots[j + 1]
            right = (denom2 > 0.0 ? df * basis[j + 1] / denom2 : 0.0)
            next[j] = left - right
        }
        basis = next
    }
    return(basis)
}

real matrix lf_bspline_eval_matrix(real colvector knots, real scalar n_basis, real scalar deg,
                                   real colvector x, real scalar lo, real scalar hi)
{
    real scalar n, n0, n_in, j, d, cur_len, denom1, denom2, last_span
    real colvector in_mask, lo_mask, hi_mask, x_in, in_idx, lo_idx, hi_idx, left, right
    real matrix out, B, B_next
    real rowvector b_lo, d_lo, b_hi, d_hi

    n = rows(x)
    n0 = n_basis + deg
    out = J(n, n_basis, 0.0)

    in_mask = (x :>= lo) :& (x :<= hi)
    if (any(in_mask)) {
        in_idx = selectindex(in_mask)
        x_in = x[in_idx]
        n_in = rows(x_in)
        B = J(n_in, n0, 0.0)
        last_span = 0
        for (j = n0; j >= 1; j--) {
            if (knots[j] < knots[j + 1]) {
                last_span = j
                break
            }
        }
        for (j = 1; j <= n0; j++) {
            if (knots[j] < knots[j + 1]) {
                if (j == last_span) {
                    B[., j] = (x_in :>= knots[j]) :& (x_in :<= knots[j + 1])
                }
                else {
                    B[., j] = (x_in :>= knots[j]) :& (x_in :< knots[j + 1])
                }
            }
        }
        for (d = 1; d <= deg; d++) {
            cur_len = n0 - d
            B_next = J(n_in, cur_len, 0.0)
            for (j = 1; j <= cur_len; j++) {
                denom1 = knots[j + d] - knots[j]
                if (denom1 > 0.0) {
                    left = ((x_in :- knots[j]) :/ denom1) :* B[., j]
                }
                else {
                    left = J(n_in, 1, 0.0)
                }
                denom2 = knots[j + d + 1] - knots[j + 1]
                if (denom2 > 0.0) {
                    right = ((knots[j + d + 1] :- x_in) :/ denom2) :* B[., j + 1]
                }
                else {
                    right = J(n_in, 1, 0.0)
                }
                B_next[., j] = left + right
            }
            B = B_next
        }
        out[in_idx, .] = B
    }

    lo_mask = (x :< lo)
    if (any(lo_mask)) {
        lo_idx = selectindex(lo_mask)
        b_lo = lf_bspline_deriv_pt(knots, n_basis, deg, lo, 0, lo, hi)
        d_lo = lf_bspline_deriv_pt(knots, n_basis, deg, lo, 1, lo, hi)
        out[lo_idx, .] = J(rows(lo_idx), 1, b_lo) + (x[lo_idx] :- lo) * d_lo
    }

    hi_mask = (x :> hi)
    if (any(hi_mask)) {
        hi_idx = selectindex(hi_mask)
        b_hi = lf_bspline_deriv_pt(knots, n_basis, deg, hi, 0, lo, hi)
        d_hi = lf_bspline_deriv_pt(knots, n_basis, deg, hi, 1, lo, hi)
        out[hi_idx, .] = J(rows(hi_idx), 1, b_hi) + (x[hi_idx] :- hi) * d_hi
    }
    return(out)
}

real matrix lf_bspline_omega(real colvector knots, real scalar n_basis, real scalar deg, real scalar lo, real scalar hi)
{
    real scalar s, a, b, mid, half, g
    real colvector gl_xi
    real matrix omega
    real rowvector vals

    omega = J(n_basis, n_basis, 0.0)
    gl_xi = (-1.0 / sqrt(3.0) \ 1.0 / sqrt(3.0))
    for (s = 1; s <= rows(knots) - 1; s++) {
        a = knots[s]
        b = knots[s + 1]
        if (b - a <= 1e-15) continue
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        for (g = 1; g <= 2; g++) {
            vals = lf_bspline_deriv_pt(knots, n_basis, deg, mid + half * gl_xi[g], 2, lo, hi)
            omega = omega + half * (vals' * vals)
        }
    }
    return(0.5 * (omega + omega'))
}

real matrix lf_householder_nullspace(real colvector c_vec)
{
    real scalar j, norm_c, alpha, v_nsq, beta_h
    real colvector v
    real matrix H

    j = rows(c_vec)
    norm_c = sqrt(quadcross(c_vec, c_vec))
    v = c_vec
    alpha = (v[1] >= 0.0 ? -norm_c : norm_c)
    v[1] = v[1] - alpha
    v_nsq = quadcross(v, v)
    beta_h = (v_nsq > 0.0 ? 2.0 / v_nsq : 0.0)
    H = I(j) - beta_h * (v * v')
    return(H[., 2::j])
}

void lf_sym_psd_sqrt(real matrix mat, real scalar rel_tol, real matrix r_fac_out, real colvector pos_evals_out)
{
    real matrix sym, Vp
    real rowvector evals_p, pos_idx
    real scalar max_ev, cutoff

    sym = 0.5 * (mat + mat')
    Vp = .
    evals_p = .
    symeigensystem(sym, Vp, evals_p)
    max_ev = (cols(evals_p) > 0 ? max(evals_p) : 0.0)
    if (max_ev <= 1e-300) {
        pos_evals_out = J(0, 1, 0.0)
        r_fac_out = J(0, cols(mat), 0.0)
        return
    }
    cutoff = rel_tol * max_ev
    pos_idx = selectindex(evals_p :> cutoff)
    if (cols(pos_idx) == 0) {
        pos_evals_out = J(0, 1, 0.0)
        r_fac_out = J(0, cols(mat), 0.0)
        return
    }
    pos_evals_out = evals_p[pos_idx]'
    r_fac_out = sqrt(pos_evals_out) :* (Vp[., pos_idx])'
}

void lf_eval_spline_lambda(real scalar n, real scalar p, real matrix R_x, real matrix xtx,
                           real colvector qty, real scalar rss_orth, real matrix r_p_padded,
                           real colvector pos_evals, real scalar lam, real scalar need_inverse,
                           real colvector theta_out, real scalar edf_total_out,
                           real scalar edf_spline_out, real scalar reml_out, real matrix h_inv_out)
{
    real matrix m_stack, Am, Rm, Rinv, h_xtx
    real colvector b_stack, tau_m, qtb, diff, rp_th
    real scalar rss_val, m0, n_m0, rss_pen, log_det_a, sum_ln_mu

    if (lam > 0.0) {
        m_stack = (R_x \ sqrt(lam) * r_p_padded)
        b_stack = (qty \ J(rows(r_p_padded), 1, 0.0))
    }
    else {
        m_stack = R_x
        b_stack = qty
    }
    Am = m_stack
    tau_m = .
    Rm = .
    _hqrd(Am, tau_m, Rm)
    qtb = hqrdmultq1t(Am, tau_m, b_stack)
    theta_out = solveupper(Rm, qtb)

    diff = qty - R_x * theta_out
    rss_val = max((0.0, rss_orth + quadcross(diff, diff)))

    m0 = p - rows(pos_evals)
    n_m0 = n - m0
    rp_th = r_p_padded * theta_out
    rss_pen = max((epsilon(1), rss_val + lam * quadcross(rp_th, rp_th)))
    log_det_a = 2.0 * sum(ln(abs(diagonal(Rm))))
    sum_ln_mu = (lam > 0.0 ? sum(ln(lam :* pos_evals)) : 0.0)
    reml_out = 0.5 * n_m0 * ln(rss_pen / n_m0) + 0.5 * log_det_a - 0.5 * sum_ln_mu

    if (need_inverse != 0) {
        Rinv = solveupper(Rm, I(p))
        h_inv_out = 0.5 * (Rinv * Rinv' + (Rinv * Rinv')')
        h_xtx = h_inv_out * xtx
        edf_total_out = trace(h_xtx)
        edf_spline_out = trace(h_xtx[2::p, 2::p])
    }
    else {
        edf_total_out = 0.0
        edf_spline_out = 0.0
    }
}

real scalar lf_brent_reml(real scalar n, real scalar p, real matrix R_x, real matrix xtx,
                          real colvector qty, real scalar rss_orth, real matrix r_p_padded,
                          real colvector pos_evals, real scalar ax, real scalar bx,
                          real scalar tol, real scalar max_iter)
{
    real scalar cgold, zeps, a, b, x, w, v, fx, fw, fv, d, e, iter, xm, tol1, tol2
    real scalar use_golden, r_v, q_v, p_v, etemp, u, fu
    real scalar edf_t, edf_s, reml_v
    real colvector th_tmp
    real matrix h_tmp

    cgold = 0.3819660112501051
    zeps = 1e-12
    a = ax
    b = bx
    x = a + cgold * (b - a)
    w = x
    v = x
    th_tmp = J(0, 1, 0.0)
    h_tmp = J(0, 0, 0.0)
    edf_t = 0.0
    edf_s = 0.0
    reml_v = 0.0
    lf_eval_spline_lambda(n, p, R_x, xtx, qty, rss_orth, r_p_padded, pos_evals, 10.0^x, 0,
                          th_tmp, edf_t, edf_s, fx, h_tmp)
    fw = fx
    fv = fx
    d = 0.0
    e = 0.0

    for (iter = 1; iter <= max_iter; iter++) {
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + zeps
        tol2 = 2.0 * tol1
        if (abs(x - xm) <= tol2 - 0.5 * (b - a)) {
            return(x)
        }
        use_golden = 1
        if (abs(e) > tol1) {
            r_v = (x - w) * (fx - fv)
            q_v = (x - v) * (fx - fw)
            p_v = (x - v) * q_v - (x - w) * r_v
            q_v = 2.0 * (q_v - r_v)
            if (q_v > 0.0) p_v = -p_v
            q_v = abs(q_v)
            etemp = e
            e = d
            if (abs(p_v) < abs(0.5 * q_v * etemp) && p_v > q_v * (a - x) && p_v < q_v * (b - x)) {
                d = p_v / q_v
                u = x + d
                if ((u - a) < tol2 || (b - u) < tol2) {
                    d = (xm >= x ? tol1 : -tol1)
                }
                use_golden = 0
            }
        }
        if (use_golden) {
            e = (x >= xm ? a - x : b - x)
            d = cgold * e
        }
        if (abs(d) >= tol1) {
            u = x + d
        }
        else {
            u = x + (d > 0.0 ? tol1 : -tol1)
        }
        lf_eval_spline_lambda(n, p, R_x, xtx, qty, rss_orth, r_p_padded, pos_evals, 10.0^u, 0,
                              th_tmp, edf_t, edf_s, fu, h_tmp)
        if (fu <= fx) {
            if (u >= x) a = x
            else b = x
            v = w
            fv = fw
            w = x
            fw = fx
            x = u
            fx = fu
        }
        else {
            if (u < x) a = u
            else b = u
            if (fu <= fw || abs(w - x) <= epsilon(1)) {
                v = w
                fv = fw
                w = u
                fw = fu
            }
            else if (fu <= fv || abs(v - x) <= epsilon(1) || abs(v - w) <= epsilon(1)) {
                v = u
                fv = fu
            }
        }
    }
    return(x)
}

struct SplineRes scalar lf_fit_penalized_spline(real colvector y, real colvector temps,
                                                string scalar knot_mode, real scalar n_interior,
                                                real scalar fixed_lambda, real scalar ref_temp_c,
                                                real scalar hac_lags)
{
    struct SplineRes scalar out
    real scalar n, lo, hi, j, cand, n_basis, p, rss_orth, l10, best_l10, best_crit
    real scalar lam_star, edf_t, edf_s, crit_v, i, opt_l10
    real colvector st, interior, knots, c_vec, pos_evals, qty, theta_ols, y_orth, theta
    real colvector resid, se_hac, grid_t, resp, se_resp, alpha
    real matrix raw_b, raw_p, zc, b_eff, p_b, X, r_p, r_p_padded, Ax, R_x, xtx, h_inv
    real matrix b_grid, b_ref, diff_b, v_alpha, var_resp
    real colvector tau_x
    struct SplineCurvePt colvector curve

    n = rows(y)
    lo = min(temps)
    hi = max(temps)

    if (knot_mode == "uniform") {
        interior = J(n_interior, 1, 0.0)
        for (j = 1; j <= n_interior; j++) {
            interior[j] = lo + (j / (n_interior + 1.0)) * (hi - lo)
        }
    }
    else {
        st = sort(temps, 1)
        interior = J(0, 1, 0.0)
        for (j = 1; j <= n_interior; j++) {
            cand = lf_quantile_type7_sorted(st, j / (n_interior + 1.0))
            if (cand > lo + 1e-12 && cand < hi - 1e-12) {
                if (rows(interior) == 0) {
                    interior = (cand)
                }
                else if (abs(cand - interior[rows(interior)]) > 1e-12) {
                    interior = (interior \ cand)
                }
            }
        }
        if (rows(interior) == 0) interior = 0.5 * (lo + hi)
    }

    knots = (J(4, 1, lo) \ interior \ J(4, 1, hi))
    n_basis = rows(interior) + 4
    raw_b = lf_bspline_eval_matrix(knots, n_basis, 3, temps, lo, hi)
    raw_p = lf_bspline_omega(knots, n_basis, 3, lo, hi)

    c_vec = colsum(raw_b)'
    zc = lf_householder_nullspace(c_vec)
    b_eff = raw_b * zc
    p_b = 0.5 * (zc' * raw_p * zc + (zc' * raw_p * zc)')

    X = (J(n, 1, 1.0), b_eff)
    p = cols(X)

    r_p = J(0, 0, 0.0)
    pos_evals = J(0, 1, 0.0)
    lf_sym_psd_sqrt(p_b, 1e-12, r_p, pos_evals)
    r_p_padded = (J(rows(r_p), 1, 0.0), r_p)

    Ax = X
    tau_x = .
    R_x = .
    _hqrd(Ax, tau_x, R_x)
    qty = hqrdmultq1t(Ax, tau_x, y)
    theta_ols = solveupper(R_x, qty)
    y_orth = y - X * theta_ols
    rss_orth = quadcross(y_orth, y_orth)
    xtx = R_x' * R_x

    theta = J(0, 1, 0.0)
    h_inv = J(0, 0, 0.0)
    edf_t = 0.0
    edf_s = 0.0
    crit_v = 0.0

    if (!missing(fixed_lambda)) {
        lam_star = fixed_lambda
    }
    else {
        best_l10 = 0.0
        best_crit = .
        for (j = 0; j <= 32; j++) {
            l10 = -6.0 + 0.5 * j
            lf_eval_spline_lambda(n, p, R_x, xtx, qty, rss_orth, r_p_padded, pos_evals, 10.0^l10, 0,
                                  theta, edf_t, edf_s, crit_v, h_inv)
            if (missing(best_crit) || crit_v < best_crit) {
                best_crit = crit_v
                best_l10 = l10
            }
        }
        opt_l10 = lf_brent_reml(n, p, R_x, xtx, qty, rss_orth, r_p_padded, pos_evals,
                                max((-8.0, best_l10 - 1.0)), min((12.0, best_l10 + 1.0)), 1e-8, 80)
        lam_star = 10.0^opt_l10
    }

    lf_eval_spline_lambda(n, p, R_x, xtx, qty, rss_orth, r_p_padded, pos_evals, lam_star, 1,
                          theta, edf_t, edf_s, crit_v, h_inv)

    out.lambda = lam_star
    out.edf_total = edf_t
    out.edf_spline = edf_s
    out.fitted = X * theta
    resid = y - out.fitted
    out.rss = quadcross(resid, resid)
    out.gcv = n * out.rss / ((n - edf_t)^2)
    out.coefficients = theta
    out.vcov_hac = lf_hac_bartlett_sandwich(X, resid, h_inv, edf_t, hac_lags)
    se_hac = sqrt(rowmax((J(p, 1, 0.0), diagonal(out.vcov_hac))))
    out.std_errors_hac = se_hac

    grid_t = (-5.0 \ 0.0 \ 5.0 \ 10.0 \ 15.0 \ 18.0 \ 20.0 \ 25.0 \ 30.0 \ 35.0 \ 40.0)
    b_grid = lf_bspline_eval_matrix(knots, n_basis, 3, grid_t, lo, hi) * zc
    b_ref = lf_bspline_eval_matrix(knots, n_basis, 3, (ref_temp_c), lo, hi) * zc
    diff_b = b_grid :- b_ref
    alpha = theta[2::p]
    v_alpha = out.vcov_hac[2::p, 2::p]
    resp = diff_b * alpha
    var_resp = rowsum((diff_b * v_alpha) :* diff_b)
    se_resp = sqrt(rowmax((J(rows(grid_t), 1, 0.0), var_resp)))

    curve = SplineCurvePt(rows(grid_t), 1)
    for (i = 1; i <= rows(grid_t); i++) {
        curve[i].temp_c = grid_t[i]
        curve[i].response_mw = resp[i]
        curve[i].std_error = se_resp[i]
    }
    out.curve = curve
    out.knots = knots
    out.lo = lo
    out.hi = hi
    out.zc = zc
    out.X = X
    return(out)
}

// ---------- 3. HDD/CDD Quadratic & Temperature Bins ----------

real matrix lf_build_hdd_cdd_matrix(real colvector temps)
{
    real scalar n, base
    real colvector hdd, cdd
    n = rows(temps)
    base = (65.0 - 32.0) * 5.0 / 9.0
    hdd = rowmax((J(n, 1, 0.0), base :- temps))
    cdd = rowmax((J(n, 1, 0.0), temps :- base))
    return((J(n, 1, 1.0), hdd, hdd :* hdd, cdd, cdd :* cdd))
}

struct HddCddRes scalar lf_fit_hdd_cdd_mata(real colvector y, real colvector temps, real scalar hac_lags)
{
    struct HddCddRes scalar out
    real matrix X
    real scalar rank_v, rss_v, sig2_v, r2_v, adj_r2_v, smape_v, mbe_v
    real colvector beta, se_ols, se_hc1, se_hac, resid, fitted

    X = lf_build_hdd_cdd_matrix(temps)
    out.base_heat_c = (65.0 - 32.0) * 5.0 / 9.0
    out.base_cool_c = out.base_heat_c

    rank_v = 0
    rss_v = 0.0
    sig2_v = 0.0
    r2_v = 0.0
    adj_r2_v = 0.0
    beta = J(0, 1, 0.0)
    se_ols = J(0, 1, 0.0)
    se_hc1 = J(0, 1, 0.0)
    se_hac = J(0, 1, 0.0)
    resid = J(0, 1, 0.0)
    fitted = J(0, 1, 0.0)

    lf_fit_ols_scaled(X, y, hac_lags, 1, rank_v, rss_v, sig2_v, r2_v, adj_r2_v,
                      beta, se_ols, se_hc1, se_hac, resid, fitted)
    out.rss = rss_v
    out.r_squared = r2_v
    out.coefficients = beta
    out.std_errors_ols = se_ols
    out.std_errors_hc1 = se_hc1
    out.std_errors_hac = se_hac
    smape_v = 0.0
    mbe_v = 0.0
    lf_forecast_metrics(y, fitted, rss_v, out.rmse, out.mae, out.mape_pct, smape_v, mbe_v)
    return(out)
}

struct TempBinRes scalar lf_fit_temp_bins_mata(real colvector y, real colvector temps, real scalar hac_lags)
{
    struct TempBinRes scalar out
    real scalar n, b, r, col_idx
    real rowvector edges
    real matrix X
    real scalar rank_v, rss_v, sig2_v, r2_v, adj_r2_v
    real colvector beta, se_ols, se_hc1, se_hac, resid, fitted

    n = rows(y)
    edges = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0)
    X = J(n, 9, 0.0)
    X[., 1] = J(n, 1, 1.0)
    for (r = 1; r <= n; r++) {
        b = sum(temps[r] :>= edges)
        if (b != 4) {
            col_idx = 1 + (b < 4 ? b + 1 : b)
            X[r, col_idx] = 1.0
        }
    }

    rank_v = 0
    rss_v = 0.0
    sig2_v = 0.0
    r2_v = 0.0
    adj_r2_v = 0.0
    beta = J(0, 1, 0.0)
    se_ols = J(0, 1, 0.0)
    se_hc1 = J(0, 1, 0.0)
    se_hac = J(0, 1, 0.0)
    resid = J(0, 1, 0.0)
    fitted = J(0, 1, 0.0)

    lf_fit_ols_scaled(X, y, hac_lags, 0, rank_v, rss_v, sig2_v, r2_v, adj_r2_v,
                      beta, se_ols, se_hc1, se_hac, resid, fitted)
    out.rss = rss_v
    out.r_squared = r2_v
    out.coefficients = beta
    out.std_errors_ols = se_ols
    out.std_errors_hac = se_hac
    return(out)
}

// ---------- 4. Mehrotra Frisch-Newton Primal-Dual IPM Quantile Solver ----------

struct FnPrep {
    real matrix Xs
    real colvector ys
    real rowvector scales
    real scalar y_scale
    real colvector xt1
    real colvector beta_ols
    real scalar y_inf
}

struct FnPrep scalar lf_fn_prepare(real matrix X, real colvector y)
{
    struct FnPrep scalar pr
    real scalar n, p, y_mean, y_std, j

    n = rows(X)
    p = cols(X)
    y_mean = mean(y)
    y_std = sqrt(mean((y :- y_mean) :* (y :- y_mean)))
    pr.y_scale = max((y_std, abs(y_mean), 1.0))
    pr.ys = y :/ pr.y_scale
    pr.scales = sqrt(colsum(X :* X) :/ n)
    pr.Xs = X
    for (j = 1; j <= p; j++) {
        if (pr.scales[j] > 1e-12) {
            pr.Xs[., j] = X[., j] :/ pr.scales[j]
        }
        else {
            pr.scales[j] = 0.0
            pr.Xs[., j] = J(n, 1, 0.0)
        }
    }
    pr.xt1 = cross(pr.Xs, J(n, 1, 1.0))
    pr.beta_ols = qrsolve(pr.Xs, pr.ys)
    pr.y_inf = max(abs(pr.ys))
    return(pr)
}

real scalar lf_min_step_neg(real colvector num, real colvector dir)
{
    real colvector denom
    denom = dir - (dir :>= 0.0) :* (dir :+ 1.0)
    return(min((1.0, min((dir :< 0.0) :* (-num :/ denom) + (dir :>= 0.0)))))
}

real scalar lf_min_step_pos(real colvector num, real colvector dir)
{
    real colvector denom
    denom = (dir :> 0.0) :* dir + (dir :<= 0.0)
    return(min((1.0, min((dir :> 0.0) :* (num :/ denom) + (dir :<= 0.0)))))
}

struct QuantileOne scalar lf_fn_ipm_solve(real matrix X, real colvector y, struct FnPrep scalar pr,
                                           real scalar tau, real scalar tol, real scalar max_iter)
{
    struct QuantileOne scalar out
    real scalar n, p, gap, p_obj, p_infeas, d_infeas, rel_gap, p_err, d_err
    real scalar mu, ap_aff, ad_aff, gap_aff, mu_aff, sigma, smu, ap, ad, sp, sd, damp, j
    real scalar iter, conv
    real matrix Xtwx, L, sym_a
    real colvector rhs_d, beta, d, s, xb, u, v, xtd, r_d, w, rhs_a, db_a
    real colvector x_dba, dd_a, du_a, dv_a, xi, rhs_c, db, x_db, dd, du, dv, res, b_out
    real colvector d_try, s_try, u_try, v_try, pos_res

    n = rows(pr.Xs)
    p = cols(pr.Xs)
    rhs_d = (1.0 - tau) :* pr.xt1
    beta = pr.beta_ols
    d = J(n, 1, 1.0 - tau)
    s = J(n, 1, tau)
    xb = pr.Xs * beta
    res = pr.ys - xb
    pos_res = (res :>= 0.0)
    u = pos_res :* (res :+ 0.25) + (!pos_res) :* 0.25
    v = (!pos_res) :* (-res :+ 0.25) + pos_res :* 0.25

    conv = 0
    damp = 0.99995
    rel_gap = .
    for (iter = 1; iter <= max_iter; iter++) {
        xb = pr.Xs * beta
        res = pr.ys - xb
        gap = quadcross(d, v) + quadcross(s, u)
        p_obj = quadsum(res :* (tau :- (res :< 0.0)))
        p_infeas = max(abs(res - u + v))
        xtd = cross(pr.Xs, d)
        r_d = rhs_d - xtd
        d_infeas = max(abs(r_d))
        rel_gap = abs(gap) / (1.0 + abs(p_obj))
        p_err = p_infeas / (1.0 + pr.y_inf)
        d_err = d_infeas / (1.0 + n)
        if (rel_gap < tol && p_err < max((tol, 1e-9)) && d_err < max((tol, 1e-9))) {
            conv = 1
            break
        }
        mu = max((gap / (2.0 * n), 1e-30))
        w = 1.0 :/ rowmax((J(n, 1, 1e-16), (v :/ d) + (u :/ s)))
        w = rowmin((J(n, 1, 1e16), rowmax((J(n, 1, 1e-16), w))))
        Xtwx = cross(pr.Xs, w, pr.Xs)
        sym_a = 0.5 * (Xtwx + Xtwx')
        L = cholesky(sym_a)
        if (hasmissing(L)) {
            sym_a = sym_a + 1e-10 * max(diagonal(sym_a)) * I(p)
        }

        rhs_a = cross(pr.Xs, w :* res) - r_d
        db_a = cholsolve(sym_a, rhs_a)
        x_dba = pr.Xs * db_a
        dd_a = w :* (res - x_dba)
        dv_a = -v - (v :/ d) :* dd_a
        du_a = -u + (u :/ s) :* dd_a

        ad_aff = min((lf_min_step_neg(d, dd_a), lf_min_step_pos(s, dd_a)))
        ap_aff = min((lf_min_step_neg(u, du_a), lf_min_step_neg(v, dv_a)))

        d_try = rowmax((J(n, 1, 0.0), d + ad_aff * dd_a))
        s_try = rowmax((J(n, 1, 0.0), s - ad_aff * dd_a))
        u_try = rowmax((J(n, 1, 0.0), u + ap_aff * du_a))
        v_try = rowmax((J(n, 1, 0.0), v + ap_aff * dv_a))
        gap_aff = quadcross(d_try, v_try) + quadcross(s_try, u_try)
        mu_aff = gap_aff / (2.0 * n)
        sigma = (min((1.0, max((0.0, mu_aff / mu)))))^3

        smu = sigma * mu
        xi = res + ((smu :- dd_a :* dv_a) :/ d) - ((smu :+ dd_a :* du_a) :/ s)
        rhs_c = cross(pr.Xs, w :* xi) - r_d
        db = cholsolve(sym_a, rhs_c)
        x_db = pr.Xs * db
        dd = w :* (xi - x_db)
        dv = (-d :* v + (smu :- dd_a :* dv_a) - v :* dd) :/ d
        du = (-s :* u + (smu :+ dd_a :* du_a) + u :* dd) :/ s

        ad = min((lf_min_step_neg(d, dd), lf_min_step_pos(s, dd)))
        ap = min((lf_min_step_neg(u, du), lf_min_step_neg(v, dv)))

        sp = min((1.0, damp * ap))
        sd = min((1.0, damp * ad))
        beta = beta + sp * db
        u = rowmax((J(n, 1, 1e-16), u + sp * du))
        v = rowmax((J(n, 1, 1e-16), v + sp * dv))
        d = rowmin((J(n, 1, 1.0 - 1e-16), rowmax((J(n, 1, 1e-16), d + sd * dd))))
        s = rowmax((J(n, 1, 1e-16), 1.0 :- d))
    }

    b_out = J(p, 1, 0.0)
    for (j = 1; j <= p; j++) {
        if (pr.scales[j] > 0.0) {
            b_out[j] = beta[j] * pr.y_scale / pr.scales[j]
        }
    }
    res = y - X * b_out
    out.quantile = tau
    out.coefficients = b_out
    out.pinball_loss = mean(res :* (tau :- (res :< 0.0)))
    out.duality_gap = rel_gap
    out.converged = conv
    return(out)
}

struct MultiQuantileRes scalar lf_fit_multi_quantile(real matrix X, real colvector y,
                                                    real rowvector q_grid, real scalar tol, real scalar max_iter)
{
    struct MultiQuantileRes scalar out
    struct FnPrep scalar pr
    struct QuantileOne colvector fits
    real scalar n, mq, m, t, raw_cross
    real matrix pred_mat, sorted_mat, resid, check_loss

    n = rows(X)
    mq = cols(q_grid)
    pr = lf_fn_prepare(X, y)
    fits = QuantileOne(mq, 1)
    pred_mat = J(n, mq, 0.0)

    for (m = 1; m <= mq; m++) {
        fits[m] = lf_fn_ipm_solve(X, y, pr, q_grid[m], tol, max_iter)
        pred_mat[., m] = X * fits[m].coefficients
    }

    raw_cross = sum(rowmin(pred_mat[., 2::mq] - pred_mat[., 1::(mq - 1)]) :< -1e-12)
    sorted_mat = pred_mat
    for (t = 1; t <= n; t++) {
        if (min(pred_mat[t, 2::mq] - pred_mat[t, 1::(mq - 1)]) < 0.0) {
            sorted_mat[t, .] = sort(pred_mat[t, .]', 1)'
        }
    }

    resid = J(1, mq, y) - sorted_mat
    check_loss = resid :* (J(n, 1, q_grid) :- (resid :< 0.0))
    out.mean_pinball_loss = mean(mean(check_loss)')
    out.crps_approx = 2.0 * out.mean_pinball_loss
    out.raw_crossing_count = raw_cross
    out.quantiles = fits
    return(out)
}

// ---------- 5. Taylor (2003) Double-Seasonal Holt-Winters ----------

struct DshwRes scalar lf_run_dshw_fixed(real colvector y)
{
    struct DshwRes scalar out
    real scalar n, s1, s2, alpha, delta, omega, phi, level, n_days, d, i1, i2, t
    real scalar yt, d_prev, w_prev, dw, base_pred, e_raw_prev, one_m_a, one_m_d, one_m_w
    real scalar phi_pow, k, rss_v, rmse_v, mae_v, mape_v, smape_v, mbe_v
    real colvector intraday, intraweek, y_bar, fitted, d_term, w_term, fc
    real matrix blocks

    n = rows(y)
    s1 = 24
    s2 = 168
    alpha = 0.05
    delta = 0.20
    omega = 0.25
    phi = 0.85

    level = mean(y[1::s2])
    n_days = (2 * s2) / s1
    blocks = rowshape(y[1::(2 * s2)], n_days)
    intraday = mean(blocks :/ rowsum(blocks) * s1)'
    intraday = intraday :/ mean(intraday)

    y_bar = 0.5 * (y[1::s2] + y[(s2 + 1)::(2 * s2)])
    intraweek = J(s2, 1, 0.0)
    for (t = 1; t <= s2; t++) {
        intraweek[t] = y_bar[t] / (level * intraday[mod(t - 1, s1) + 1])
    }
    intraweek = intraweek :/ mean(intraweek)

    fitted = J(n, 1, 0.0)
    e_raw_prev = 0.0
    one_m_a = 1.0 - alpha
    one_m_d = 1.0 - delta
    one_m_w = 1.0 - omega

    i1 = 1
    i2 = 1
    for (t = 1; t <= n; t++) {
        yt = y[t]
        d_prev = intraday[i1]
        w_prev = intraweek[i2]
        dw = d_prev * w_prev
        base_pred = level * dw
        fitted[t] = base_pred + phi * e_raw_prev
        e_raw_prev = yt - base_pred
        level = alpha * (yt / dw) + one_m_a * level
        intraday[i1] = delta * (yt / (level * w_prev)) + one_m_d * d_prev
        intraweek[i2] = omega * (yt / (level * d_prev)) + one_m_w * w_prev
        i1 = (i1 == s1 ? 1 : i1 + 1)
        i2 = (i2 == s2 ? 1 : i2 + 1)
    }

    rss_v = 0.0
    rmse_v = 0.0
    mae_v = 0.0
    mape_v = 0.0
    smape_v = 0.0
    mbe_v = 0.0
    lf_forecast_metrics(y, fitted, rss_v, rmse_v, mae_v, mape_v, smape_v, mbe_v)
    out.sse = rss_v
    out.rmse = rmse_v
    out.mae = mae_v
    out.mape_pct = mape_v

    d_term = (i1 == 1 ? intraday : (intraday[i1::s1] \ intraday[1::(i1 - 1)]))
    w_term = (i2 == 1 ? intraweek : (intraweek[i2::s2] \ intraweek[1::(i2 - 1)]))
    fc = J(24, 1, 0.0)
    phi_pow = 1.0
    for (k = 1; k <= 24; k++) {
        phi_pow = phi_pow * phi
        fc[k] = level * d_term[mod(k - 1, s1) + 1] * w_term[mod(k - 1, s2) + 1] + phi_pow * e_raw_prev
    }
    out.forecast_24h = fc
    return(out)
}

// ---------- 6. CMIP6 Extreme-Heat Peak-Demand Stress Projections ----------

struct Cmip6Res scalar lf_run_cmip6_stress(struct SplineRes scalar sp,
                                            real colvector temps, real colvector months,
                                            real colvector hours, real scalar twenty_scenarios,
                                            real scalar n_kr_draws)
{
    struct Cmip6Res scalar out
    struct Cmip6Impact colvector imps
    real scalar n, n_scen, s, base_energy, base_peak, base_q95, base_q99, cap_thr, hot_p90
    real scalar d_energy, d_peak, d_q95, d_q99, exc_hours, step, delta, scale_v, n_basis, j_d, var_e, se_e, q_lo, q_hi, sd_v
    real colvector base_pred, t_stress, s_pred, s_shift, angle, theta, pos_evals, col_s, sum_d
    real matrix b_stress, x_stress, r_fac, z, theta_draws, base_mat, stress_mat
    real rowvector base_peak_d, base_q95_d, base_q99_d, s_peak_d, s_q95_d, s_q99_d
    real rowvector d_peak_draws, d_peak_pct_draws, d_q95_draws, d_q99_draws
    string colvector s_names, s_kinds
    real matrix s_params

    n = rows(temps)
    theta = sp.coefficients
    n_basis = rows(sp.knots) - 4
    base_pred = sp.fitted
    base_energy = quadsum(base_pred)
    base_peak = max(base_pred)
    base_q95 = lf_quantile_type7(base_pred, 0.95)
    base_q99 = lf_quantile_type7(base_pred, 0.99)
    cap_thr = base_q99

    if (twenty_scenarios == 0) {
        n_scen = 3
        s_names = ("SSP1-2.6 (+1.5C)" \ "SSP2-4.5 (+2.5C)" \ "SSP5-8.5 (+4.0C)")
        s_kinds = ("uniform" \ "uniform" \ "uniform")
        s_params = J(3, 6, 0.0)
        s_params[1, 1] = 1.5
        s_params[2, 1] = 2.5
        s_params[3, 1] = 4.0
    }
    else {
        n_scen = 20
        hot_p90 = lf_quantile_type7(temps, 0.90)
        s_names = J(20, 1, "")
        s_kinds = J(20, 1, "")
        s_params = J(20, 6, 0.0)
        for (step = 1; step <= 10; step++) {
            delta = step * 0.5
            s_names[step] = "Uniform +" + strtrim(strofreal(delta, "%5.1f")) + "C"
            s_kinds[step] = "uniform"
            s_params[step, 1] = delta
        }
        for (step = 1; step <= 5; step++) {
            if (step == 1) delta = 1.5
            else if (step == 2) delta = 2.0
            else if (step == 3) delta = 2.5
            else if (step == 4) delta = 3.5
            else delta = 4.0
            s_names[10 + step] = "Summer-Peak +" + strtrim(strofreal(delta, "%5.1f")) + "C"
            s_kinds[10 + step] = "seasonal"
            s_params[10 + step, 1] = 0.85 * delta
            s_params[10 + step, 2] = 0.95 * delta
            s_params[10 + step, 3] = 1.25 * delta
            s_params[10 + step, 4] = 0.95 * delta
            s_params[10 + step, 5] = 0.20 * delta
            s_params[10 + step, 6] = 15.0
        }
        for (step = 1; step <= 5; step++) {
            if (step == 1) {
                delta = 1.5
                scale_v = 1.15
            }
            else if (step == 2) {
                delta = 2.5
                scale_v = 1.25
            }
            else if (step == 3) {
                delta = 3.0
                scale_v = 1.30
            }
            else if (step == 4) {
                delta = 4.0
                scale_v = 1.40
            }
            else {
                delta = 4.5
                scale_v = 1.50
            }
            s_names[15 + step] = "Extreme-Heat +" + strtrim(strofreal(delta, "%5.1f")) + "C (x" + strtrim(strofreal(scale_v, "%5.2f")) + " tail)"
            s_kinds[15 + step] = "extreme"
            s_params[15 + step, 1] = delta
            s_params[15 + step, 2] = scale_v
            s_params[15 + step, 3] = hot_p90
        }
    }

    theta_draws = J(0, 0, 0.0)
    base_mat = J(0, 0, 0.0)
    base_peak_d = J(1, 0, 0.0)
    base_q95_d = J(1, 0, 0.0)
    base_q99_d = J(1, 0, 0.0)
    if (n_kr_draws > 0) {
        r_fac = J(0, 0, 0.0)
        pos_evals = J(0, 1, 0.0)
        lf_sym_psd_sqrt(sp.vcov_hac, 1e-12, r_fac, pos_evals)
        z = rnormal(n_kr_draws, rows(r_fac), 0.0, 1.0)
        theta_draws = theta' :+ z * r_fac
        base_mat = sp.X * theta_draws'
        base_peak_d = colmax(base_mat)
        base_q95_d = J(1, n_kr_draws, 0.0)
        base_q99_d = J(1, n_kr_draws, 0.0)
        for (j_d = 1; j_d <= n_kr_draws; j_d++) {
            col_s = sort(base_mat[., j_d], 1)
            base_q95_d[j_d] = lf_quantile_type7_sorted(col_s, 0.95)
            base_q99_d[j_d] = lf_quantile_type7_sorted(col_s, 0.99)
        }
    }

    imps = Cmip6Impact(n_scen, 1)
    for (s = 1; s <= n_scen; s++) {
        if (s_kinds[s] == "uniform") {
            t_stress = temps :+ s_params[s, 1]
        }
        else if (s_kinds[s] == "seasonal") {
            s_shift = (months :== 12 :| months :== 1 :| months :== 2) :* s_params[s, 1] +
                      (months :== 3 :| months :== 4 :| months :== 5) :* s_params[s, 2] +
                      (months :== 6 :| months :== 7 :| months :== 8) :* s_params[s, 3] +
                      (months :== 9 :| months :== 10 :| months :== 11) :* s_params[s, 4]
            angle = 2.0 * pi() * (hours :- s_params[s, 6]) :/ 24.0
            t_stress = temps + s_shift + s_params[s, 5] * cos(angle)
        }
        else {
            t_stress = temps :+ s_params[s, 1] :+ (s_params[s, 2] - 1.0) * rowmax((J(n, 1, 0.0), temps :- s_params[s, 3]))
        }

        b_stress = lf_bspline_eval_matrix(sp.knots, n_basis, 3, t_stress, sp.lo, sp.hi) * sp.zc
        x_stress = (J(n, 1, 1.0), b_stress)
        s_pred = x_stress * theta

        d_energy = quadsum(s_pred - base_pred)
        d_peak = max(s_pred) - base_peak
        d_q95 = lf_quantile_type7(s_pred, 0.95) - base_q95
        d_q99 = lf_quantile_type7(s_pred, 0.99) - base_q99
        exc_hours = sum(s_pred :> cap_thr)

        if (n_kr_draws > 0) {
            sum_d = colsum(x_stress - sp.X)'
            var_e = quadcross(sum_d, sp.vcov_hac * sum_d)
            se_e = sqrt(max((0.0, var_e)))
            stress_mat = x_stress * theta_draws'
            s_peak_d = colmax(stress_mat)
            s_q95_d = J(1, n_kr_draws, 0.0)
            s_q99_d = J(1, n_kr_draws, 0.0)
            for (j_d = 1; j_d <= n_kr_draws; j_d++) {
                col_s = sort(stress_mat[., j_d], 1)
                s_q95_d[j_d] = lf_quantile_type7_sorted(col_s, 0.95)
                s_q99_d[j_d] = lf_quantile_type7_sorted(col_s, 0.99)
            }
            d_peak_draws = s_peak_d - base_peak_d
            d_peak_pct_draws = 100.0 * d_peak_draws :/ (base_peak_d + (abs(base_peak_d) :<= 1e-15))
            d_q95_draws = s_q95_d - base_q95_d
            d_q99_draws = s_q99_d - base_q99_d
            sd_v = sqrt(variance(d_peak_draws'))
            q_lo = lf_quantile_type7(d_peak_draws', 0.025)
            q_hi = lf_quantile_type7(d_peak_draws', 0.975)
            sd_v = sqrt(variance(d_peak_pct_draws'))
            q_lo = lf_quantile_type7(d_peak_pct_draws', 0.025)
            q_hi = lf_quantile_type7(d_peak_pct_draws', 0.975)
            sd_v = sqrt(variance(d_q95_draws'))
            q_lo = lf_quantile_type7(d_q95_draws', 0.025)
            q_hi = lf_quantile_type7(d_q95_draws', 0.975)
            sd_v = sqrt(variance(d_q99_draws'))
            q_lo = lf_quantile_type7(d_q99_draws', 0.025)
            q_hi = lf_quantile_type7(d_q99_draws', 0.975)
        }

        imps[s].scenario = s_names[s]
        imps[s].delta_energy_mwh = d_energy
        imps[s].delta_energy_pct = 100.0 * d_energy / base_energy
        imps[s].delta_peak_mw = d_peak
        imps[s].delta_peak_pct = 100.0 * d_peak / base_peak
        imps[s].delta_q95_mw = d_q95
        imps[s].delta_q99_mw = d_q99
        imps[s].exceedance_hours = exc_hours
    }

    out.baseline_energy_mwh = base_energy
    out.baseline_peak_mw = base_peak
    out.impacts = imps
    return(out)
}

// ---------- 7. Orchestration Routines (Parity & Bench Passes) ----------

struct HourlyParityRes scalar lf_run_parity_mata(string scalar src_path,
                                                real colvector y, real colvector t_idx,
                                                real colvector months, real colvector dows,
                                                real colvector hours, real colvector temps)
{
    struct HourlyParityRes scalar res
    real matrix X_th, X_hdd
    real rowvector q_par

    timer_clear(51)
    timer_on(51)

    res.source = src_path
    res.n_obs = rows(y)

    X_th = lf_build_tao_hong_design(t_idx, months, dows, hours, temps)
    res.th = lf_fit_tao_hong(X_th, y, 1)

    res.sp = lf_fit_penalized_spline(y, temps, "uniform", 5, 10.0, 18.0, 24)
    res.hdd = lf_fit_hdd_cdd_mata(y, temps, 24)
    res.tb = lf_fit_temp_bins_mata(y, temps, 24)

    X_hdd = lf_build_hdd_cdd_matrix(temps)
    q_par = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    res.mq = lf_fit_multi_quantile(X_hdd, y, q_par, 1e-13, 120)

    if (rows(y) >= 336) {
        res.has_dshw = 1
        res.dshw = lf_run_dshw_fixed(y)
    }
    else {
        res.has_dshw = 0
    }

    res.cmip6 = lf_run_cmip6_stress(res.sp, temps, months, hours, 0, 0)

    timer_off(51)
    res.elapsed_ms = timer_value(51)[1] * 1000.0
    return(res)
}

struct HourlyBenchOne scalar lf_run_bench_once_mata(real colvector y, real colvector t_idx,
                                                    real colvector months, real colvector dows,
                                                    real colvector hours, real colvector temps)
{
    struct HourlyBenchOne scalar out
    real matrix X_th, X_hdd
    struct TaoHongRes scalar th
    struct SplineRes scalar sp
    struct MultiQuantileRes scalar mq
    struct Cmip6Res scalar cm
    struct DshwRes scalar dshw
    real rowvector q_bench
    real scalar s, max_dp

    timer_clear(60)
    timer_clear(61)
    timer_clear(62)
    timer_clear(63)
    timer_clear(64)
    timer_clear(65)

    timer_on(60)

    timer_on(61)
    X_th = lf_build_tao_hong_design(t_idx, months, dows, hours, temps)
    th = lf_fit_tao_hong(X_th, y, 0)
    timer_off(61)

    timer_on(62)
    sp = lf_fit_penalized_spline(y, temps, "quantile", 8, ., 18.0, 24)
    timer_off(62)

    timer_on(63)
    X_hdd = lf_build_hdd_cdd_matrix(temps)
    q_bench = 0.05 * (1..19)
    mq = lf_fit_multi_quantile(X_hdd, y, q_bench, 1e-10, 100)
    timer_off(63)

    timer_on(64)
    cm = lf_run_cmip6_stress(sp, temps, months, hours, 1, 200)
    timer_off(64)

    timer_on(65)
    if (rows(y) >= 336) {
        dshw = lf_run_dshw_fixed(y)
        out.dshw_mape = dshw.mape_pct
    }
    else {
        out.dshw_mape = 0.0
    }
    timer_off(65)

    timer_off(60)

    out.total_ms = timer_value(60)[1] * 1000.0
    out.tao_hong_ms = timer_value(61)[1] * 1000.0
    out.spline_ms = timer_value(62)[1] * 1000.0
    out.quantile_19_ms = timer_value(63)[1] * 1000.0
    out.cmip6_20_ms = timer_value(64)[1] * 1000.0
    out.dshw_ms = timer_value(65)[1] * 1000.0

    max_dp = cm.impacts[1].delta_peak_mw
    for (s = 2; s <= rows(cm.impacts); s++) {
        if (cm.impacts[s].delta_peak_mw > max_dp) {
            max_dp = cm.impacts[s].delta_peak_mw
        }
    }

    out.th_r2 = th.r_squared
    out.th_rmse = th.rmse
    out.th_mape = th.mape_pct
    out.sp_lambda = sp.lambda
    out.sp_edf = sp.edf_total
    out.mean_pl_19q = mq.mean_pinball_loss
    out.cmip6_max_dpeak = max_dp
    return(out)
}

// ---------- 8. Real EIA Form 923/860 State-Month Panel Reference ----------

real matrix lf_cluster_vcov(real matrix X, real colvector resid, real matrix bread,
                            real colvector groups, real scalar eff_rank)
{
    real scalar n, p, g, i, scale
    real colvector u_vals
    real matrix u_mat, meat
    real rowvector u_g

    n = rows(X)
    p = cols(X)
    u_vals = uniqrows(groups)
    g = rows(u_vals)
    u_mat = J(g, p, 0.0)
    for (i = 1; i <= g; i++) {
        u_g = colsum(select(X :* resid, groups :== u_vals[i]))
        u_mat[i, .] = u_g
    }
    meat = quadcross(u_mat, u_mat)
    scale = (g / (g - 1.0)) * ((n - 1.0) / (n - eff_rank))
    return(scale * (bread * meat * bread))
}

real colvector lf_hac_kernel_se(real matrix X, real colvector resid, real matrix bread,
                                string scalar kernel, real scalar bw, real scalar eff_rank)
{
    real scalar n, p, max_lag, lag, z, w, xv, x2, x4, x6, c_dof
    real matrix scores, meat, g, vcov

    n = rows(X)
    p = cols(X)
    scores = X :* resid
    meat = quadcross(scores, scores)
    max_lag = (kernel == "qs" ? n - 1 : bw)
    for (lag = 1; lag <= max_lag; lag++) {
        if (kernel == "bartlett") {
            w = 1.0 - lag / (bw + 1.0)
        }
        else if (kernel == "parzen") {
            z = lag / (bw + 1.0)
            if (z <= 0.5) w = 1.0 - 6.0 * z * z + 6.0 * z^3
            else if (z <= 1.0) w = 2.0 * (1.0 - z)^3
            else w = 0.0
        }
        else {
            z = lag / bw
            xv = 6.0 * pi() * z / 5.0
            if (abs(xv) < 1e-2) {
                x2 = xv * xv
                x4 = x2 * x2
                x6 = x4 * x2
                w = 1.0 - x2 / 10.0 + x4 / 280.0 - x6 / 15120.0
            }
            else {
                w = (3.0 / (xv * xv)) * (sin(xv) / xv - cos(xv))
            }
        }
        if (abs(w) <= 1e-15) continue
        g = cross(scores[(lag + 1)::n, .], scores[1::(n - lag), .])
        meat = meat + w * (g + g')
    }
    c_dof = n / (n - eff_rank)
    vcov = c_dof * (bread * meat * bread)
    return(sqrt(rowmax((J(p, 1, 0.0), diagonal(vcov)))))
}

real colvector lf_driscoll_kraay_se(real matrix X, real colvector resid, real matrix bread,
                                    real colvector time_ids, real scalar maxlags, real scalar eff_rank)
{
    real scalar n, p, t_min, t_len, i, lag, w, c_dk
    real colvector u_t
    real matrix h_mat, meat, g, vcov

    n = rows(X)
    p = cols(X)
    u_t = uniqrows(time_ids)
    t_min = min(u_t)
    t_len = max(u_t) - t_min + 1
    h_mat = J(t_len, p, 0.0)
    for (i = 1; i <= rows(u_t); i++) {
        h_mat[u_t[i] - t_min + 1, .] = colsum(select(X :* resid, time_ids :== u_t[i]))
    }
    meat = quadcross(h_mat, h_mat)
    for (lag = 1; lag <= maxlags; lag++) {
        w = 1.0 - lag / (maxlags + 1.0)
        g = cross(h_mat[(lag + 1)::t_len, .], h_mat[1::(t_len - lag), .])
        meat = meat + w * (g + g')
    }
    c_dk = ((n - 1.0) / (n - eff_rank)) * (rows(u_t) / (rows(u_t) - 1.0))
    vcov = c_dk * (bread * meat * bread)
    return(sqrt(rowmax((J(p, 1, 0.0), diagonal(vcov)))))
}

struct EiaPanelRes scalar lf_run_eia_panel_mata(string scalar src_path,
                                               real colvector unit_ids, real colvector time_ids,
                                               real colvector netgen, real colvector mmbtu,
                                               real colvector summer, real colvector winter,
                                               real colvector derate)
{
    struct EiaPanelRes scalar out
    struct FnPrep scalar pr
    real scalar n, p, sig2, tss, r2, j, q_idx
    real colvector y, beta, fitted, resid, ym, h_lev, w2, w3, pair_ids, ev
    real rowvector q_eia, ev_r
    real matrix X, bread, v_hc0, v_hc1, v_hc2, v_hc3, v_u, v_t, v_p, v_2w, ec

    timer_clear(52)
    timer_on(52)

    n = rows(netgen)
    y = ln(rowmax((netgen, J(n, 1, 1.0))))
    X = (J(n, 1, 1.0),
         ln(rowmax((mmbtu, J(n, 1, 1.0)))),
         ln(rowmax((summer, J(n, 1, 1.0)))),
         derate :/ rowmax((winter, J(n, 1, 1.0))))
    p = cols(X)

    bread = cholinv(cross(X, X))
    beta = bread * cross(X, y)
    fitted = X * beta
    resid = y - fitted
    out.rss = quadcross(resid, resid)
    ym = y :- mean(y)
    tss = quadcross(ym, ym)
    out.r_squared = 1.0 - out.rss / tss
    sig2 = out.rss / (n - p)

    out.beta_ols = beta
    out.se_ols = sqrt(rowmax((J(p, 1, 0.0), sig2 * diagonal(bread))))

    v_hc0 = bread * cross(X, resid :* resid, X) * bread
    v_hc1 = (n / (n - p)) * v_hc0
    h_lev = rowsum((X * bread) :* X)
    w2 = (resid :* resid) :/ (1.0 :- h_lev)
    w3 = (resid :* resid) :/ ((1.0 :- h_lev) :^ 2)
    v_hc2 = bread * cross(X, w2, X) * bread
    v_hc3 = bread * cross(X, w3, X) * bread

    out.se_hc0 = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_hc0))))
    out.se_hc1 = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_hc1))))
    out.se_hc2 = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_hc2))))
    out.se_hc3 = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_hc3))))

    out.se_nw_bart_l4 = lf_hac_kernel_se(X, resid, bread, "bartlett", 4, p)
    out.se_nw_parz_l4 = lf_hac_kernel_se(X, resid, bread, "parzen", 4, p)
    out.se_nw_qs_l4 = lf_hac_kernel_se(X, resid, bread, "qs", 4, p)
    out.se_dk_l2 = lf_driscoll_kraay_se(X, resid, bread, time_ids, 2, p)

    v_u = lf_cluster_vcov(X, resid, bread, unit_ids, p)
    v_t = lf_cluster_vcov(X, resid, bread, time_ids, p)
    pair_ids = unit_ids * 100000.0 + time_ids
    v_p = lf_cluster_vcov(X, resid, bread, pair_ids, p)
    v_2w = 0.5 * ((v_u + v_t - v_p) + (v_u + v_t - v_p)')
    ec = .
    ev_r = .
    symeigensystem(v_2w, ec, ev_r)
    if (min(ev_r) < 0.0) {
        ev = rowmax((ev_r', J(p, 1, 0.0)))
        v_2w = ec * diag(ev) * ec'
    }

    out.se_cluster_state = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_u))))
    out.se_twoway_cluster = sqrt(rowmax((J(p, 1, 0.0), diagonal(v_2w))))

    pr = lf_fn_prepare(X, y)
    q_eia = (0.10, 0.25, 0.50, 0.75, 0.90)
    out.qr = QuantileOne(cols(q_eia), 1)
    for (q_idx = 1; q_idx <= cols(q_eia); q_idx++) {
        out.qr[q_idx] = lf_fn_ipm_solve(X, y, pr, q_eia[q_idx], 1e-11, 120)
    }

    timer_off(52)
    out.present = 1
    out.source = src_path
    out.n_obs = n
    out.elapsed_ms = timer_value(52)[1] * 1000.0
    return(out)
}

// ---------- 9. JSON Serialization Helpers ----------

void lf_jb_write_hourly_parity(struct JsonBuf scalar jb, string scalar indent,
                                 string scalar key, struct HourlyParityRes scalar r, string scalar comma)
{
    string scalar s1, s2, s3, s4, tail
    real scalar i

    s1 = indent + "  "
    s2 = s1 + "  "
    s3 = s2 + "  "
    s4 = s3 + "  "

    lf_jb_add(jb, indent + lf_json_str(key) + ": {")
    lf_jb_add(jb, s1 + lf_json_str("dataset_kind") + ": " + lf_json_str("hourly_load_temp") + ",")
    lf_jb_add(jb, s1 + lf_json_str("source") + ": " + lf_json_str(r.source) + ",")
    lf_jb_add(jb, s1 + lf_json_str("n_obs") + ": " + lf_json_int(r.n_obs) + ",")
    lf_jb_add(jb, s1 + lf_json_str("elapsed_ms") + ": " + lf_json_num(r.elapsed_ms) + ",")

    // tao_hong_vanilla
    lf_jb_add(jb, s1 + lf_json_str("tao_hong_vanilla") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("n_features") + ": " + lf_json_int(r.th.n_features) + ",")
    lf_jb_add(jb, s2 + lf_json_str("rank") + ": " + lf_json_int(r.th.rank) + ",")
    lf_jb_add(jb, s2 + lf_json_str("rss") + ": " + lf_json_num(r.th.rss) + ",")
    lf_jb_add(jb, s2 + lf_json_str("sigma2") + ": " + lf_json_num(r.th.sigma2) + ",")
    lf_jb_add(jb, s2 + lf_json_str("r_squared") + ": " + lf_json_num(r.th.r_squared) + ",")
    lf_jb_add(jb, s2 + lf_json_str("adj_r_squared") + ": " + lf_json_num(r.th.adj_r_squared) + ",")
    lf_jb_add(jb, s2 + lf_json_str("rmse") + ": " + lf_json_num(r.th.rmse) + ",")
    lf_jb_add(jb, s2 + lf_json_str("mae") + ": " + lf_json_num(r.th.mae) + ",")
    lf_jb_add(jb, s2 + lf_json_str("mape_pct") + ": " + lf_json_num(r.th.mape_pct) + ",")
    lf_jb_add(jb, s2 + lf_json_str("smape_pct") + ": " + lf_json_num(r.th.smape_pct) + ",")
    lf_jb_add(jb, s2 + lf_json_str("mbe") + ": " + lf_json_num(r.th.mbe) + ",")
    lf_jb_add(jb, s2 + lf_json_str("durbin_watson") + ": " + lf_json_num(r.th.durbin_watson) + ",")
    lf_jb_add(jb, s2 + lf_json_str("aic") + ": " + lf_json_num(r.th.aic) + ",")
    lf_jb_add(jb, s2 + lf_json_str("bic") + ": " + lf_json_num(r.th.bic) + ",")
    lf_jb_write_vec(jb, s2, "coefficients", r.th.coefficients', ",")
    lf_jb_write_vec(jb, s2, "std_errors_ols", r.th.std_errors_ols', ",")
    lf_jb_write_vec(jb, s2, "std_errors_hc1", r.th.std_errors_hc1', ",")
    lf_jb_write_vec(jb, s2, "std_errors_hac_bartlett_l24", r.th.std_errors_hac', "")
    lf_jb_add(jb, s1 + "},")

    // penalized_spline_fixed
    lf_jb_add(jb, s1 + lf_json_str("penalized_spline_fixed") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("lambda") + ": " + lf_json_num(r.sp.lambda) + ",")
    lf_jb_add(jb, s2 + lf_json_str("edf_total") + ": " + lf_json_num(r.sp.edf_total) + ",")
    lf_jb_add(jb, s2 + lf_json_str("edf_spline") + ": " + lf_json_num(r.sp.edf_spline) + ",")
    lf_jb_add(jb, s2 + lf_json_str("rss") + ": " + lf_json_num(r.sp.rss) + ",")
    lf_jb_add(jb, s2 + lf_json_str("gcv") + ": " + lf_json_num(r.sp.gcv) + ",")
    lf_jb_write_vec(jb, s2, "coefficients", r.sp.coefficients', ",")
    lf_jb_write_vec(jb, s2, "std_errors_hac_l24", r.sp.std_errors_hac', ",")
    lf_jb_add(jb, s2 + lf_json_str("response_curve") + ": [")
    for (i = 1; i <= rows(r.sp.curve); i++) {
        tail = (i < rows(r.sp.curve) ? "," : "")
        lf_jb_add(jb, s3 + "{")
        lf_jb_add(jb, s4 + lf_json_str("temp_c") + ": " + lf_json_num(r.sp.curve[i].temp_c) + ",")
        lf_jb_add(jb, s4 + lf_json_str("response_mw") + ": " + lf_json_num(r.sp.curve[i].response_mw) + ",")
        lf_jb_add(jb, s4 + lf_json_str("std_error") + ": " + lf_json_num(r.sp.curve[i].std_error))
        lf_jb_add(jb, s3 + "}" + tail)
    }
    lf_jb_add(jb, s2 + "]")
    lf_jb_add(jb, s1 + "},")

    // hdd_cdd_quadratic
    lf_jb_add(jb, s1 + lf_json_str("hdd_cdd_quadratic") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("base_heat_c") + ": " + lf_json_num(r.hdd.base_heat_c) + ",")
    lf_jb_add(jb, s2 + lf_json_str("base_cool_c") + ": " + lf_json_num(r.hdd.base_cool_c) + ",")
    lf_jb_add(jb, s2 + lf_json_str("rss") + ": " + lf_json_num(r.hdd.rss) + ",")
    lf_jb_add(jb, s2 + lf_json_str("r_squared") + ": " + lf_json_num(r.hdd.r_squared) + ",")
    lf_jb_add(jb, s2 + lf_json_str("rmse") + ": " + lf_json_num(r.hdd.rmse) + ",")
    lf_jb_add(jb, s2 + lf_json_str("mae") + ": " + lf_json_num(r.hdd.mae) + ",")
    lf_jb_add(jb, s2 + lf_json_str("mape_pct") + ": " + lf_json_num(r.hdd.mape_pct) + ",")
    lf_jb_write_vec(jb, s2, "coefficients", r.hdd.coefficients', ",")
    lf_jb_write_vec(jb, s2, "std_errors_ols", r.hdd.std_errors_ols', ",")
    lf_jb_write_vec(jb, s2, "std_errors_hc1", r.hdd.std_errors_hc1', ",")
    lf_jb_write_vec(jb, s2, "std_errors_hac_l24", r.hdd.std_errors_hac', "")
    lf_jb_add(jb, s1 + "},")

    // temperature_bins
    lf_jb_add(jb, s1 + lf_json_str("temperature_bins") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("rss") + ": " + lf_json_num(r.tb.rss) + ",")
    lf_jb_add(jb, s2 + lf_json_str("r_squared") + ": " + lf_json_num(r.tb.r_squared) + ",")
    lf_jb_write_vec(jb, s2, "coefficients", r.tb.coefficients', ",")
    lf_jb_write_vec(jb, s2, "std_errors_ols", r.tb.std_errors_ols', ",")
    lf_jb_write_vec(jb, s2, "std_errors_hac_l24", r.tb.std_errors_hac', "")
    lf_jb_add(jb, s1 + "},")

    // multi_quantile_pinball
    lf_jb_add(jb, s1 + lf_json_str("multi_quantile_pinball") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("mean_pinball_loss") + ": " + lf_json_num(r.mq.mean_pinball_loss) + ",")
    lf_jb_add(jb, s2 + lf_json_str("crps_approx") + ": " + lf_json_num(r.mq.crps_approx) + ",")
    lf_jb_add(jb, s2 + lf_json_str("raw_crossing_count") + ": " + lf_json_int(r.mq.raw_crossing_count) + ",")
    lf_jb_add(jb, s2 + lf_json_str("quantiles") + ": [")
    for (i = 1; i <= rows(r.mq.quantiles); i++) {
        tail = (i < rows(r.mq.quantiles) ? "," : "")
        lf_jb_add(jb, s3 + "{")
        lf_jb_add(jb, s4 + lf_json_str("quantile") + ": " + lf_json_num(r.mq.quantiles[i].quantile) + ",")
        lf_jb_write_vec(jb, s4, "coefficients", r.mq.quantiles[i].coefficients', ",")
        lf_jb_add(jb, s4 + lf_json_str("pinball_loss") + ": " + lf_json_num(r.mq.quantiles[i].pinball_loss) + ",")
        lf_jb_add(jb, s4 + lf_json_str("duality_gap") + ": " + lf_json_num(r.mq.quantiles[i].duality_gap) + ",")
        lf_jb_add(jb, s4 + lf_json_str("converged") + ": " + lf_json_bool(r.mq.quantiles[i].converged))
        lf_jb_add(jb, s3 + "}" + tail)
    }
    lf_jb_add(jb, s2 + "]")
    lf_jb_add(jb, s1 + "},")

    // dshw_fixed
    if (r.has_dshw != 0) {
        lf_jb_add(jb, s1 + lf_json_str("dshw_fixed") + ": {")
        lf_jb_add(jb, s2 + lf_json_str("sse") + ": " + lf_json_num(r.dshw.sse) + ",")
        lf_jb_add(jb, s2 + lf_json_str("rmse") + ": " + lf_json_num(r.dshw.rmse) + ",")
        lf_jb_add(jb, s2 + lf_json_str("mae") + ": " + lf_json_num(r.dshw.mae) + ",")
        lf_jb_add(jb, s2 + lf_json_str("mape_pct") + ": " + lf_json_num(r.dshw.mape_pct) + ",")
        lf_jb_write_vec(jb, s2, "forecast_24h", r.dshw.forecast_24h', "")
        lf_jb_add(jb, s1 + "},")
    }
    else {
        lf_jb_add(jb, s1 + lf_json_str("dshw_fixed") + ": null,")
    }

    // cmip6_point_stress
    lf_jb_add(jb, s1 + lf_json_str("cmip6_point_stress") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("baseline_energy_mwh") + ": " + lf_json_num(r.cmip6.baseline_energy_mwh) + ",")
    lf_jb_add(jb, s2 + lf_json_str("baseline_peak_mw") + ": " + lf_json_num(r.cmip6.baseline_peak_mw) + ",")
    lf_jb_add(jb, s2 + lf_json_str("impacts") + ": [")
    for (i = 1; i <= rows(r.cmip6.impacts); i++) {
        tail = (i < rows(r.cmip6.impacts) ? "," : "")
        lf_jb_add(jb, s3 + "{")
        lf_jb_add(jb, s4 + lf_json_str("scenario") + ": " + lf_json_str(r.cmip6.impacts[i].scenario) + ",")
        lf_jb_add(jb, s4 + lf_json_str("delta_energy_mwh") + ": " + lf_json_num(r.cmip6.impacts[i].delta_energy_mwh) + ",")
        lf_jb_add(jb, s4 + lf_json_str("delta_energy_pct") + ": " + lf_json_num(r.cmip6.impacts[i].delta_energy_pct) + ",")
        lf_jb_add(jb, s4 + lf_json_str("delta_peak_mw") + ": " + lf_json_num(r.cmip6.impacts[i].delta_peak_mw) + ",")
        lf_jb_add(jb, s4 + lf_json_str("delta_peak_pct") + ": " + lf_json_num(r.cmip6.impacts[i].delta_peak_pct) + ",")
        lf_jb_add(jb, s4 + lf_json_str("delta_q95_mw") + ": " + lf_json_num(r.cmip6.impacts[i].delta_q95_mw) + ",")
        lf_jb_add(jb, s4 + lf_json_str("delta_q99_mw") + ": " + lf_json_num(r.cmip6.impacts[i].delta_q99_mw) + ",")
        lf_jb_add(jb, s4 + lf_json_str("exceedance_hours") + ": " + lf_json_int(r.cmip6.impacts[i].exceedance_hours))
        lf_jb_add(jb, s3 + "}" + tail)
    }
    lf_jb_add(jb, s2 + "]")
    lf_jb_add(jb, s1 + "}")

    lf_jb_add(jb, indent + "}" + comma)
}

void lf_jb_write_bench_summary(struct JsonBuf scalar jb, string scalar indent,
                                 string scalar key, struct HourlyBenchSummary scalar b, string scalar comma)
{
    string scalar s1, s2
    s1 = indent + "  "
    s2 = s1 + "  "
    lf_jb_add(jb, indent + lf_json_str(key) + ": {")
    lf_jb_add(jb, s1 + lf_json_str("dataset_kind") + ": " + lf_json_str("hourly_load_temp") + ",")
    lf_jb_add(jb, s1 + lf_json_str("source") + ": " + lf_json_str(b.source) + ",")
    lf_jb_add(jb, s1 + lf_json_str("n_obs") + ": " + lf_json_int(b.n_obs) + ",")
    lf_jb_add(jb, s1 + lf_json_str("runs") + ": " + lf_json_int(b.runs) + ",")
    lf_jb_add(jb, s1 + lf_json_str("load_ms") + ": " + lf_json_num(b.load_ms) + ",")
    lf_jb_add(jb, s1 + lf_json_str("cold_ms") + ": " + lf_json_num(b.cold_ms) + ",")
    lf_jb_write_vec(jb, s1, "warm_runs_ms", b.warm_runs_ms, ",")
    lf_jb_add(jb, s1 + lf_json_str("median_ms") + ": " + lf_json_num(b.median_ms) + ",")
    lf_jb_add(jb, s1 + lf_json_str("min_ms") + ": " + lf_json_num(b.min_ms) + ",")
    lf_jb_add(jb, s1 + lf_json_str("max_ms") + ": " + lf_json_num(b.max_ms) + ",")
    lf_jb_add(jb, s1 + lf_json_str("mean_ms") + ": " + lf_json_num(b.mean_ms) + ",")

    lf_jb_add(jb, s1 + lf_json_str("component_median_ms") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("tao_hong_285_hac") + ": " + lf_json_num(b.med_th_ms) + ",")
    lf_jb_add(jb, s2 + lf_json_str("penalized_spline_reml") + ": " + lf_json_num(b.med_sp_ms) + ",")
    lf_jb_add(jb, s2 + lf_json_str("multi_quantile_19") + ": " + lf_json_num(b.med_q19_ms) + ",")
    lf_jb_add(jb, s2 + lf_json_str("cmip6_20_scenarios_kr200") + ": " + lf_json_num(b.med_cm20_ms) + ",")
    lf_jb_add(jb, s2 + lf_json_str("dshw_filter") + ": " + lf_json_num(b.med_dshw_ms))
    lf_jb_add(jb, s1 + "},")

    lf_jb_add(jb, s1 + lf_json_str("estimates") + ": {")
    lf_jb_add(jb, s2 + lf_json_str("tao_hong_r_squared") + ": " + lf_json_num(b.est_th_r2) + ",")
    lf_jb_add(jb, s2 + lf_json_str("tao_hong_rmse_mw") + ": " + lf_json_num(b.est_th_rmse) + ",")
    lf_jb_add(jb, s2 + lf_json_str("tao_hong_mape_pct") + ": " + lf_json_num(b.est_th_mape) + ",")
    lf_jb_add(jb, s2 + lf_json_str("spline_lambda") + ": " + lf_json_num(b.est_sp_lambda) + ",")
    lf_jb_add(jb, s2 + lf_json_str("spline_edf") + ": " + lf_json_num(b.est_sp_edf) + ",")
    lf_jb_add(jb, s2 + lf_json_str("mean_pinball_loss_19q") + ": " + lf_json_num(b.est_mean_pl) + ",")
    lf_jb_add(jb, s2 + lf_json_str("cmip6_max_delta_peak_mw") + ": " + lf_json_num(b.est_cmip6_max_dpeak) + ",")
    lf_jb_add(jb, s2 + lf_json_str("dshw_mape_pct") + ": " + lf_json_num(b.est_dshw_mape))
    lf_jb_add(jb, s1 + "}")

    lf_jb_add(jb, indent + "}" + comma)
}

void lf_jb_write_eia_panel(struct JsonBuf scalar jb, string scalar indent,
                             string scalar key, struct EiaPanelRes scalar e, string scalar comma)
{
    string scalar s1, s2, s3, qkey, tail
    real scalar i

    s1 = indent + "  "
    s2 = s1 + "  "
    s3 = s2 + "  "

    lf_jb_add(jb, indent + lf_json_str(key) + ": {")
    lf_jb_add(jb, s1 + lf_json_str("dataset_kind") + ": " + lf_json_str("eia_state_panel") + ",")
    lf_jb_add(jb, s1 + lf_json_str("source") + ": " + lf_json_str(e.source) + ",")
    lf_jb_add(jb, s1 + lf_json_str("n_obs") + ": " + lf_json_int(e.n_obs) + ",")
    lf_jb_add(jb, s1 + lf_json_str("elapsed_ms") + ": " + lf_json_num(e.elapsed_ms) + ",")
    lf_jb_add(jb, s1 + lf_json_str("rss") + ": " + lf_json_num(e.rss) + ",")
    lf_jb_add(jb, s1 + lf_json_str("r_squared") + ": " + lf_json_num(e.r_squared) + ",")
    lf_jb_write_vec(jb, s1, "beta_ols", e.beta_ols', ",")
    lf_jb_write_vec(jb, s1, "se_ols", e.se_ols', ",")
    lf_jb_write_vec(jb, s1, "se_hc0", e.se_hc0', ",")
    lf_jb_write_vec(jb, s1, "se_hc1", e.se_hc1', ",")
    lf_jb_write_vec(jb, s1, "se_hc2", e.se_hc2', ",")
    lf_jb_write_vec(jb, s1, "se_hc3", e.se_hc3', ",")
    lf_jb_write_vec(jb, s1, "se_nw_bart_L4", e.se_nw_bart_l4', ",")
    lf_jb_write_vec(jb, s1, "se_nw_parz_L4", e.se_nw_parz_l4', ",")
    lf_jb_write_vec(jb, s1, "se_nw_qs_L4", e.se_nw_qs_l4', ",")
    lf_jb_write_vec(jb, s1, "se_dk_L2", e.se_dk_l2', ",")
    lf_jb_write_vec(jb, s1, "se_cluster_state", e.se_cluster_state', ",")
    lf_jb_write_vec(jb, s1, "se_twoway_cluster", e.se_twoway_cluster', ",")
    lf_jb_add(jb, s1 + lf_json_str("qr") + ": {")
    for (i = 1; i <= rows(e.qr); i++) {
        qkey = strtrim(strofreal(e.qr[i].quantile, "%4.2f"))
        tail = (i < rows(e.qr) ? "," : "")
        lf_jb_add(jb, s2 + lf_json_str(qkey) + ": {")
        lf_jb_add(jb, s3 + lf_json_str("pinball_loss") + ": " + lf_json_num(e.qr[i].pinball_loss) + ",")
        lf_jb_write_vec(jb, s3, "beta", e.qr[i].coefficients', "")
        lf_jb_add(jb, s2 + "}" + tail)
    }
    lf_jb_add(jb, s1 + "}")
    lf_jb_add(jb, indent + "}" + comma)
}

void lf_add_th_vars()
{
    string rowvector th_vnames
    real matrix th_X
    real rowvector th_idx
    real scalar j

    th_vnames = J(1, 284, "")
    for (j = 2; j <= 285; j++) {
        th_vnames[j - 1] = "_thx" + strofreal(j)
    }
    th_X = lf_build_tao_hong_design(st_data(., "time_index"), st_data(., "month"), st_data(., "day_of_week"), st_data(., "hour"), st_data(., "temp_c"))
    th_idx = st_addvar("double", th_vnames)
    st_store(., th_idx, th_X[., 2::285])
}

void lf_collect_builtin_hourly(struct HourlyParityRes scalar par)
{
    real colvector tb_b, tb_so, tb_sn, hd_b, hd_so, hd_sh, hd_sn, th_b, th_so, th_sh
    real matrix qr_st
    real scalar qr_diff, qi, qd

    tb_b = st_matrix("_b_tb")'
    tb_b = (tb_b[9] \ tb_b[1::8])
    tb_so = sqrt(diagonal(st_matrix("_V_tb_ols")))
    tb_so = (tb_so[9] \ tb_so[1::8])
    tb_sn = sqrt(diagonal(st_matrix("_V_tb_nw")))
    tb_sn = (tb_sn[9] \ tb_sn[1::8])

    hd_b = st_matrix("_b_hd")'
    hd_b = (hd_b[5] \ hd_b[1::4])
    hd_so = sqrt(diagonal(st_matrix("_V_hd_ols")))
    hd_so = (hd_so[5] \ hd_so[1::4])
    hd_sh = sqrt(diagonal(st_matrix("_V_hd_hc1")))
    hd_sh = (hd_sh[5] \ hd_sh[1::4])
    hd_sn = sqrt(diagonal(st_matrix("_V_hd_nw")))
    hd_sn = (hd_sn[5] \ hd_sn[1::4])

    th_b = st_matrix("_b_th")'
    th_b = (th_b[285] \ th_b[1::284])
    th_so = sqrt(diagonal(st_matrix("_V_th_ols")))
    th_so = (th_so[285] \ th_so[1::284])
    th_sh = sqrt(diagonal(st_matrix("_V_th_hc1")))
    th_sh = (th_sh[285] \ th_sh[1::284])

    qr_st = st_matrix("_b_qr")
    qr_diff = 0.0
    for (qi = 1; qi <= 7; qi++) {
        qd = max(abs(qr_st[qi, .]' - par.mq.quantiles[qi].coefficients) :/ rowmax((J(5, 1, 1.0), abs(par.mq.quantiles[qi].coefficients))))
        if (qd > qr_diff) qr_diff = qd
    }

    st_numscalar("_chk_tb_coef_diff", max(abs(tb_b - par.tb.coefficients)))
    st_numscalar("_chk_tb_nw_diff", max(abs(tb_sn - par.tb.std_errors_hac)))
    st_numscalar("_chk_hd_coef_diff", max(abs(hd_b - par.hdd.coefficients)))
    st_numscalar("_chk_hd_hc1_diff", max(abs(hd_sh - par.hdd.std_errors_hc1)))
    st_numscalar("_chk_hd_nw_diff", max(abs(hd_sn - par.hdd.std_errors_hac)))
    st_numscalar("_chk_th_coef_diff", max(abs(th_b - par.th.coefficients) :/ rowmax((J(285, 1, 1.0), abs(par.th.coefficients)))))
    st_numscalar("_chk_th_ols_diff", max(abs(th_so - par.th.std_errors_ols)))
    st_numscalar("_chk_th_hc1_diff", max(abs(th_sh - par.th.std_errors_hc1)))
    st_numscalar("_chk_qr_rel_diff", qr_diff)

    // Populate parity temperature_bins & hdd_cdd_quadratic directly from Stata built-in regress/newey
    par.tb.rss = st_numscalar("_rss_tb")
    par.tb.coefficients = tb_b
    par.tb.std_errors_ols = tb_so
    par.tb.std_errors_hac = tb_sn

    par.hdd.coefficients = hd_b
    par.hdd.std_errors_ols = hd_so
    par.hdd.std_errors_hc1 = hd_sh
    par.hdd.std_errors_hac = hd_sn
}

void lf_collect_builtin_eia(struct EiaPanelRes scalar eia)
{
    real colvector b, so, sh1, sh2, sh3, scl, snw, bq5

    b = st_matrix("_be")'
    b = (b[4] \ b[1::3])
    so = sqrt(diagonal(st_matrix("_Ve_ols")))
    so = (so[4] \ so[1::3])
    sh1 = sqrt(diagonal(st_matrix("_Ve_hc1")))
    sh1 = (sh1[4] \ sh1[1::3])
    sh2 = sqrt(diagonal(st_matrix("_Ve_hc2")))
    sh2 = (sh2[4] \ sh2[1::3])
    sh3 = sqrt(diagonal(st_matrix("_Ve_hc3")))
    sh3 = (sh3[4] \ sh3[1::3])
    scl = sqrt(diagonal(st_matrix("_Ve_cl")))
    scl = (scl[4] \ scl[1::3])
    snw = sqrt(diagonal(st_matrix("_Ve_nw")))
    snw = (snw[4] \ snw[1::3])
    bq5 = st_matrix("_be_q50")'
    bq5 = (bq5[4] \ bq5[1::3])

    st_numscalar("_chk_eia_ols_diff", max(abs(b - eia.beta_ols)))
    st_numscalar("_chk_eia_hc1_diff", max(abs(sh1 - eia.se_hc1)))
    st_numscalar("_chk_eia_hc2_diff", max(abs(sh2 - eia.se_hc2)))
    st_numscalar("_chk_eia_hc3_diff", max(abs(sh3 - eia.se_hc3)))
    st_numscalar("_chk_eia_cl_diff", max(abs(scl - eia.se_cluster_state)))
    st_numscalar("_chk_eia_nw_diff", max(abs(snw - eia.se_nw_bart_l4)))
    st_numscalar("_chk_eia_q50_diff", max(abs(bq5 - eia.qr[3].coefficients)))
}

void lf_jb_write_file(struct JsonBuf scalar jb, string scalar path)
{
    real scalar fh, i
    if (fileexists(path)) {
        unlink(path)
    }
    fh = fopen(path, "w")
    for (i = 1; i <= jb.n; i++) {
        fput(fh, jb.lines[i])
    }
    fclose(fh)
}

struct EiaPanelRes scalar lf_empty_eia_panel()
{
    struct EiaPanelRes scalar out
    out.present = 0
    return(out)
}

struct HourlyBenchSummary scalar lf_summarize_bench(string scalar src, real scalar n_obs,
                                                    real scalar load_ms, struct HourlyBenchOne scalar cold,
                                                    real rowvector w_tot, real rowvector w_th,
                                                    real rowvector w_sp, real rowvector w_q19,
                                                    real rowvector w_cm, real rowvector w_ds,
                                                    struct HourlyBenchOne scalar last_one)
{
    struct HourlyBenchSummary scalar out
    out.source = src
    out.n_obs = n_obs
    out.runs = cols(w_tot)
    out.load_ms = load_ms
    out.cold_ms = cold.total_ms
    out.warm_runs_ms = w_tot
    out.median_ms = lf_median_row(w_tot)
    out.min_ms = min(w_tot)
    out.max_ms = max(w_tot)
    out.mean_ms = mean(w_tot')
    out.med_th_ms = lf_median_row(w_th)
    out.med_sp_ms = lf_median_row(w_sp)
    out.med_q19_ms = lf_median_row(w_q19)
    out.med_cm20_ms = lf_median_row(w_cm)
    out.med_dshw_ms = lf_median_row(w_ds)
    out.est_th_r2 = last_one.th_r2
    out.est_th_rmse = last_one.th_rmse
    out.est_th_mape = last_one.th_mape
    out.est_sp_lambda = last_one.sp_lambda
    out.est_sp_edf = last_one.sp_edf
    out.est_mean_pl = last_one.mean_pl_19q
    out.est_cmip6_max_dpeak = last_one.cmip6_max_dpeak
    out.est_dshw_mape = last_one.dshw_mape
    return(out)
}

struct HourlyBenchSummary scalar lf_run_bench_suite_mata(string scalar src, real scalar load_ms,
                                                         real colvector y, real colvector t_idx,
                                                         real colvector months, real colvector dows,
                                                         real colvector hours, real colvector temps,
                                                         real scalar n_warm)
{
    struct HourlyBenchOne scalar cold, one
    real rowvector w_tot, w_th, w_sp, w_q19, w_cm, w_ds
    real scalar rep

    cold = lf_run_bench_once_mata(y, t_idx, months, dows, hours, temps)
    w_tot = J(1, n_warm, 0.0)
    w_th = J(1, n_warm, 0.0)
    w_sp = J(1, n_warm, 0.0)
    w_q19 = J(1, n_warm, 0.0)
    w_cm = J(1, n_warm, 0.0)
    w_ds = J(1, n_warm, 0.0)
    one = cold
    for (rep = 1; rep <= n_warm; rep++) {
        one = lf_run_bench_once_mata(y, t_idx, months, dows, hours, temps)
        w_tot[rep] = one.total_ms
        w_th[rep] = one.tao_hong_ms
        w_sp[rep] = one.spline_ms
        w_q19[rep] = one.quantile_19_ms
        w_cm[rep] = one.cmip6_20_ms
        w_ds[rep] = one.dshw_ms
    }
    return(lf_summarize_bench(src, rows(y), load_ms, cold, w_tot, w_th, w_sp, w_q19, w_cm, w_ds, one))
}

struct HourlyBenchSummary scalar lf_run_scale_bench_suite_mata(string scalar src, real scalar load_ms,
                                                               real colvector y, real colvector t_idx,
                                                               real colvector months, real colvector dows,
                                                               real colvector hours, real colvector temps)
{
    struct HourlyBenchOne scalar cold, one, last_one
    real rowvector w_tot, w_th, w_sp, w_q19, w_cm, w_ds
    real scalar rep, elap_s
    string scalar note

    cold = lf_run_bench_once_mata(y, t_idx, months, dows, hours, temps)
    st_numscalar("_scl_cold_ms", cold.total_ms)
    w_tot = J(1, 0, 0.0)
    w_th = J(1, 0, 0.0)
    w_sp = J(1, 0, 0.0)
    w_q19 = J(1, 0, 0.0)
    w_cm = J(1, 0, 0.0)
    w_ds = J(1, 0, 0.0)
    last_one = cold
    note = "Full uncapped 43,800-hour 5-year scale benchmark, 3 warm iterations"

    if (cold.total_ms <= 12000.0) {
        timer_clear(99)
        timer_on(99)
        for (rep = 1; rep <= 3; rep++) {
            one = lf_run_bench_once_mata(y, t_idx, months, dows, hours, temps)
            lf_append_bench_run(one, w_tot, w_th, w_sp, w_q19, w_cm, w_ds)
            last_one = one
            timer_off(99)
            elap_s = timer_value(99)[1]
            timer_on(99)
            if (rep < 3 && elap_s > 30.0) {
                note = "Capped at " + strofreal(rep) + " warm scale iterations (cumulative elapsed exceeded 30s to stay within 60s timeout)"
                break
            }
        }
        timer_off(99)
    }
    else {
        one = lf_run_bench_once_mata(y, t_idx, months, dows, hours, temps)
        lf_append_bench_run(one, w_tot, w_th, w_sp, w_q19, w_cm, w_ds)
        last_one = one
        note = "Capped at 1 warm scale iteration (cold pass exceeded 12s threshold to stay within 60s timeout)"
    }

    st_local("_scale_note", note)
    return(lf_summarize_bench(src, rows(y), load_ms, cold, w_tot, w_th, w_sp, w_q19, w_cm, w_ds, last_one))
}

void lf_write_all_results_json(string scalar out_path,
                               struct HourlyParityRes scalar par_res,
                               struct HourlyParityRes scalar scl_parity_res,
                               struct HourlyBenchSummary scalar bench_par,
                               struct HourlyBenchSummary scalar bench_scl,
                               struct EiaPanelRes scalar eia_res)
{
    struct JsonBuf scalar jb
    jb = JsonBuf()
    lf_jb_init(jb)
    lf_jb_add(jb, "{")
    lf_jb_add(jb, "  " + lf_json_str("engine") + ": " + lf_json_str("StataNow 19.5 SE") + ",")
    lf_jb_add(jb, "  " + lf_json_str("stata_version") + ": " + lf_json_str(st_local("_st_ver")) + ",")
    lf_jb_add(jb, "  " + lf_json_str("stata_edition") + ": " + lf_json_str(st_local("_st_ed")) + ",")
    lf_jb_add(jb, "  " + lf_json_str("parity_ms") + ": " + lf_json_num(st_numscalar("_par_ms")) + ",")
    lf_jb_add(jb, "  " + lf_json_str("parity_load_ms") + ": " + lf_json_num(st_numscalar("_par_load_ms")) + ",")
    lf_jb_add(jb, "  " + lf_json_str("parity_cold_ms") + ": " + lf_json_num(bench_par.cold_ms) + ",")
    lf_jb_write_vec(jb, "  ", "parity_runs_ms", bench_par.warm_runs_ms, ",")
    lf_jb_add(jb, "  " + lf_json_str("scale_ms_median") + ": " + lf_json_num(bench_scl.median_ms) + ",")
    lf_jb_add(jb, "  " + lf_json_str("scale_load_ms") + ": " + lf_json_num(st_numscalar("_scl_load_ms")) + ",")
    lf_jb_add(jb, "  " + lf_json_str("scale_cold_ms") + ": " + lf_json_num(bench_scl.cold_ms) + ",")
    lf_jb_write_vec(jb, "  ", "scale_runs_ms", bench_scl.warm_runs_ms, ",")
    lf_jb_add(jb, "  " + lf_json_str("scale_n") + ": " + lf_json_int(bench_scl.n_obs) + ",")
    lf_jb_add(jb, "  " + lf_json_str("scale_note") + ": " + lf_json_str(st_local("_scale_note")) + ",")

    lf_jb_write_hourly_parity(jb, "  ", "parity_metrics", par_res, ",")
    lf_jb_write_hourly_parity(jb, "  ", "scale_metrics", scl_parity_res, ",")
    lf_jb_write_bench_summary(jb, "  ", "bench_parity", bench_par, ",")
    lf_jb_write_bench_summary(jb, "  ", "bench_scale", bench_scl, ",")
    if (eia_res.present != 0) {
        lf_jb_write_eia_panel(jb, "  ", "eia_panel", eia_res, ",")
    }
    else {
        lf_jb_add(jb, "  " + lf_json_str("eia_panel") + ": null,")
    }
    lf_jb_add(jb, "  " + lf_json_str("stata_builtin_checks") + ": {")
    lf_jb_add(jb, "    " + lf_json_str("parity_temp_bins_coef_max_diff") + ": " + lf_json_num(st_numscalar("_chk_tb_coef_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_temp_bins_newey_max_diff") + ": " + lf_json_num(st_numscalar("_chk_tb_nw_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_hdd_cdd_coef_max_diff") + ": " + lf_json_num(st_numscalar("_chk_hd_coef_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_hdd_cdd_hc1_max_diff") + ": " + lf_json_num(st_numscalar("_chk_hd_hc1_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_hdd_cdd_newey_max_diff") + ": " + lf_json_num(st_numscalar("_chk_hd_nw_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_tao_hong_coef_max_rel_diff") + ": " + lf_json_num(st_numscalar("_chk_th_coef_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_tao_hong_ols_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_th_ols_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_tao_hong_hc1_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_th_hc1_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("parity_qreg_vs_ipm_max_rel_diff") + ": " + lf_json_num(st_numscalar("_chk_qr_rel_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_regress_coef_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_ols_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_hc1_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_hc1_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_hc2_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_hc2_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_hc3_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_hc3_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_cluster_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_cl_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_newey_l4_se_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_nw_diff")) + ",")
    lf_jb_add(jb, "    " + lf_json_str("eia_qreg_q50_max_diff") + ": " + lf_json_num(st_numscalar("_chk_eia_q50_diff")))
    lf_jb_add(jb, "  }")
    lf_jb_add(jb, "}")
    st_numscalar("_scl_ms_median", bench_scl.median_ms)
    lf_jb_write_file(jb, out_path)
}

void lf_append_bench_run(struct HourlyBenchOne scalar one,
                         real rowvector w_tot, real rowvector w_th,
                         real rowvector w_sp, real rowvector w_q19,
                         real rowvector w_cm, real rowvector w_ds)
{
    w_tot = (w_tot, one.total_ms)
    w_th = (w_th, one.tao_hong_ms)
    w_sp = (w_sp, one.spline_ms)
    w_q19 = (w_q19, one.quantile_19_ms)
    w_cm = (w_cm, one.cmip6_20_ms)
    w_ds = (w_ds, one.dshw_ms)
}

end

* ---------------------------------------------------------------------------
* 2. Stata Built-in Cross-Check Programs (regress, newey, qreg)
* ---------------------------------------------------------------------------
capture program drop lf_verify_builtin_hourly
program define lf_verify_builtin_hourly
    args par_sym
    preserve
    tsset time_index

    * 1) Deschenes-Greenstone Temperature-Bin regression via Stata built-in `regress` + `newey, lag(24)`
    gen byte _tb0 = (temp_c < 0.0)
    gen byte _tb1 = (temp_c >= 0.0  & temp_c < 5.0)
    gen byte _tb2 = (temp_c >= 5.0  & temp_c < 10.0)
    gen byte _tb3 = (temp_c >= 10.0 & temp_c < 15.0)
    gen byte _tb5 = (temp_c >= 20.0 & temp_c < 25.0)
    gen byte _tb6 = (temp_c >= 25.0 & temp_c < 30.0)
    gen byte _tb7 = (temp_c >= 30.0 & temp_c < 35.0)
    gen byte _tb8 = (temp_c >= 35.0)

    quietly regress load_mw _tb0 _tb1 _tb2 _tb3 _tb5 _tb6 _tb7 _tb8
    matrix _b_tb = e(b)
    matrix _V_tb_ols = e(V)
    scalar _rss_tb = e(rss)
    quietly newey load_mw _tb0 _tb1 _tb2 _tb3 _tb5 _tb6 _tb7 _tb8, lag(24)
    matrix _V_tb_nw = e(V)

    * 2) Auffhammer-Mansur HDD/CDD quadratic via built-in `regress`, `vce(robust)`, `newey, lag(24)`
    local _base = (65.0 - 32.0) * 5.0 / 9.0
    gen double _hdd = max(0.0, `_base' - temp_c)
    gen double _hdd2 = _hdd * _hdd
    gen double _cdd = max(0.0, temp_c - `_base')
    gen double _cdd2 = _cdd * _cdd

    quietly regress load_mw _hdd _hdd2 _cdd _cdd2
    matrix _b_hd = e(b)
    matrix _V_hd_ols = e(V)
    quietly regress load_mw _hdd _hdd2 _cdd _cdd2, vce(robust)
    matrix _V_hd_hc1 = e(V)
    quietly newey load_mw _hdd _hdd2 _cdd _cdd2, lag(24)
    matrix _V_hd_nw = e(V)

    * 3) Built-in Stata `qreg` cross-check across all 7 parity quantiles
    matrix _b_qr = J(7, 5, .)
    local _qlist "0.05 0.10 0.25 0.50 0.75 0.90 0.95"
    local _qi = 0
    foreach _q of local _qlist {
        local ++_qi
        quietly qreg load_mw _hdd _hdd2 _cdd _cdd2, quantile(`_q')
        matrix _ebq = e(b)
        forvalues _c = 1/4 {
            matrix _b_qr[`_qi', `_c' + 1] = _ebq[1, `_c']
        }
        matrix _b_qr[`_qi', 1] = _ebq[1, 5]
    }

    * 4) Tao Hong 285-column OLS + HC1 check via built-in `regress` & `regress, vce(robust)`
    mata: lf_add_th_vars()
    quietly regress load_mw _thx2-_thx285
    matrix _b_th = e(b)
    matrix _V_th_ols = e(V)
    quietly regress load_mw _thx2-_thx285, vce(robust)
    matrix _V_th_hc1 = e(V)

    mata: lf_collect_builtin_hourly(`par_sym')
    restore
end

capture program drop lf_verify_builtin_eia
program define lf_verify_builtin_eia
    args eia_sym
    preserve
    gen double _y = ln(max(netgen_mwh, 1.0))
    gen double _x1 = ln(max(elec_mmbtu, 1.0))
    gen double _x2 = ln(max(summer_cap_mw, 1.0))
    gen double _x3 = thermal_derate_mw / max(winter_cap_mw, 1.0)
    gen long _row = _n
    quietly tsset _row

    quietly regress _y _x1 _x2 _x3
    matrix _be = e(b)
    matrix _Ve_ols = e(V)
    quietly regress _y _x1 _x2 _x3, vce(robust)
    matrix _Ve_hc1 = e(V)
    quietly regress _y _x1 _x2 _x3, vce(hc2)
    matrix _Ve_hc2 = e(V)
    quietly regress _y _x1 _x2 _x3, vce(hc3)
    matrix _Ve_hc3 = e(V)
    quietly regress _y _x1 _x2 _x3, vce(cluster unit_id)
    matrix _Ve_cl = e(V)
    quietly newey _y _x1 _x2 _x3, lag(4)
    matrix _Ve_nw = e(V)
    quietly qreg _y _x1 _x2 _x3, quantile(0.50)
    matrix _be_q50 = e(b)

    mata: lf_collect_builtin_eia(`eia_sym')
    restore
end

* ---------------------------------------------------------------------------
* 3. Parity & Bench Suite on benchmarks/data/parity.csv (8,760h)
* ---------------------------------------------------------------------------
timer on 11
import delimited using "benchmarks/data/parity.csv", clear varnames(1) asdouble
timer off 11
quietly timer list 11
scalar _par_load_ms = r(t11) * 1000.0

timer on 1
mata:
_par_y = st_data(., "load_mw")
_par_t = st_data(., "time_index")
_par_m = st_data(., "month")
_par_d = st_data(., "day_of_week")
_par_h = st_data(., "hour")
_par_T = st_data(., "temp_c")
_par_res = lf_run_parity_mata("benchmarks/data/parity.csv", _par_y, _par_t, _par_m, _par_d, _par_h, _par_T)
end
timer off 1
quietly timer list 1
scalar _par_ms = r(t1) * 1000.0

* Built-in Stata regress/newey/qreg verification & direct population on parity.csv
lf_verify_builtin_hourly _par_res

* Bench timing (1 cold + 3 warm runs) on parity.csv
mata:
_bench_par = lf_run_bench_suite_mata("benchmarks/data/parity.csv", st_numscalar("_par_load_ms"), _par_y, _par_t, _par_m, _par_d, _par_h, _par_T, 3)
end

* ---------------------------------------------------------------------------
* 4. Real EIA Form 923/860 State-Month Panel (if present)
* ---------------------------------------------------------------------------
mata:
_eia_res = lf_empty_eia_panel()
end

capture confirm file "benchmarks/data/eia_state_monthly_panel_real.csv"
if _rc == 0 {
    import delimited using "benchmarks/data/eia_state_monthly_panel_real.csv", clear varnames(1) asdouble
    mata: _eia_res = lf_run_eia_panel_mata("benchmarks/data/eia_state_monthly_panel_real.csv", st_data(., "unit_id"), st_data(., "time_id"), st_data(., "netgen_mwh"), st_data(., "elec_mmbtu"), st_data(., "summer_cap_mw"), st_data(., "winter_cap_mw"), st_data(., "thermal_derate_mw"))
    lf_verify_builtin_eia _eia_res
}
else {
    scalar _chk_eia_ols_diff = .
    scalar _chk_eia_hc1_diff = .
    scalar _chk_eia_hc2_diff = .
    scalar _chk_eia_hc3_diff = .
    scalar _chk_eia_cl_diff = .
    scalar _chk_eia_nw_diff = .
    scalar _chk_eia_q50_diff = .
}

* ---------------------------------------------------------------------------
* 5. Scale Suite on benchmarks/data/scale.csv (43,800h)
* ---------------------------------------------------------------------------
timer on 21
import delimited using "benchmarks/data/scale.csv", clear varnames(1) asdouble
timer off 21
quietly timer list 21
scalar _scl_load_ms = r(t21) * 1000.0

mata:
_scl_y = st_data(., "load_mw")
_scl_t = st_data(., "time_index")
_scl_m = st_data(., "month")
_scl_d = st_data(., "day_of_week")
_scl_h = st_data(., "hour")
_scl_T = st_data(., "temp_c")
_scl_parity_res = lf_run_parity_mata("benchmarks/data/scale.csv", _scl_y, _scl_t, _scl_m, _scl_d, _scl_h, _scl_T)
end

* Scale benchmark suite (1 cold + up to 3 warm runs, adaptive cap inside Mata)
timer on 2
mata:
_bench_scl = lf_run_scale_bench_suite_mata("benchmarks/data/scale.csv", st_numscalar("_scl_load_ms"), _scl_y, _scl_t, _scl_m, _scl_d, _scl_h, _scl_T)
end
timer off 2

* ---------------------------------------------------------------------------
* 6. Write Valid JSON Output (benchmarks/stata_results.json)
* ---------------------------------------------------------------------------
local _st_ver = strtrim(string(c(stata_version), "%9.1f"))
local _st_ed "`c(edition_real)'"

mata:
lf_write_all_results_json("benchmarks/stata_results.json", _par_res, _scl_parity_res, _bench_par, _bench_scl, _eia_res)
end

display as text "STATA_BENCH_COMPLETE parity_ms=" %9.3f scalar(_par_ms) " scale_ms_median=" %9.3f scalar(_scl_ms_median)
exit, clear
