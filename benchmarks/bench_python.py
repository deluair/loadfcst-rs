#!/usr/bin/env python3
"""Independent vectorized Python reference oracle & benchmark for `loadfcst-rs`.

Uses NumPy, SciPy (`BSpline`, `linalg`, `optimize.linprog` HiGHS / bounded dual LP,
`minimize_scalar`), pandas, and statsmodels (`OLS`, HC0-HC3, Newey-West HAC).

Runs both `benchmarks/data/parity.csv` (8,760h) and `benchmarks/data/scale.csv`
(43,800h; cold + median of 3 warm runs for bench timing), plus the real U.S. EIA
Form 923/860 state-month panel (`benchmarks/data/eia_state_monthly_panel_real.csv`)
when present. Records wall-clock milliseconds and peak RSS MB (`resource.getrusage`)
into `benchmarks/python_results.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import scipy.linalg as la
import scipy.optimize as opt
import statsmodels
import statsmodels.api as sm
from scipy.interpolate import BSpline

STANDARD_DEGREE_DAY_BASE_C = (65.0 - 32.0) * 5.0 / 9.0
SPLINE_EVAL_GRID = np.array(
    [-5.0, 0.0, 5.0, 10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0],
    dtype=np.float64,
)
TEMP_BIN_EDGES = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0], dtype=np.float64)
TEMP_BIN_REF = 4  # [15, 20) C
PARITY_QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
BENCH_QUANTILES = [round(0.05 * k, 10) for k in range(1, 20)]
EIA_QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
CORE_SCENARIOS = [
    ("SSP1-2.6 (+1.5C)", "SSP1-2.6", 1.5),
    ("SSP2-4.5 (+2.5C)", "SSP2-4.5", 2.5),
    ("SSP5-8.5 (+4.0C)", "SSP5-8.5", 4.0),
]
DSHW_FIXED_PARAMS = (0.05, 0.0, 0.20, 0.25, 0.85)  # alpha, gamma, delta, omega, phi


def peak_rss_mb() -> float:
    """Returns process peak RSS in MiB (Linux `ru_maxrss` is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def load_hourly_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"year", "month", "day", "day_of_week", "hour", "is_holiday", "load_mw", "temp_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    if "time_index" not in df.columns:
        df["time_index"] = np.arange(1, len(df) + 1, dtype=np.int64)
    return df


def compute_forecast_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    err = y - yhat
    abs_err = np.abs(err)
    rss = float(np.sum(err * err))
    rmse = float(np.sqrt(rss / y.shape[0]))
    mae = float(np.mean(abs_err))
    mape_pct = float(100.0 * np.mean(abs_err / np.abs(y)))
    denom = np.abs(y) + np.abs(yhat)
    smape_pct = float(100.0 * np.mean(np.where(denom > 0.0, 2.0 * abs_err / denom, 0.0)))
    mbe = float(np.mean(yhat - y))
    return {
        "rss": rss,
        "rmse": rmse,
        "mae": mae,
        "mape_pct": mape_pct,
        "smape_pct": smape_pct,
        "mbe": mbe,
    }


def build_tao_hong_vanilla_design(df: pd.DataFrame) -> np.ndarray:
    """Builds exact 285-column Tao Hong (2014) GEFCom vanilla design matrix."""
    n = len(df)
    t_idx = df["time_index"].to_numpy(dtype=np.float64)
    month = df["month"].to_numpy(dtype=np.int64)
    dow = df["day_of_week"].to_numpy(dtype=np.int64)
    hour = df["hour"].to_numpy(dtype=np.int64)
    temp = df["temp_c"].to_numpy(dtype=np.float64)

    x = np.zeros((n, 285), dtype=np.float64)
    rows = np.arange(n)

    # Intercept & linear time trend.
    x[:, 0] = 1.0
    x[:, 1] = t_idx

    # Month main effects (m = 2..12 -> cols 2..13).
    m_mask = month >= 2
    x[rows[m_mask], 2 + (month[m_mask] - 2)] = 1.0

    # Day-of-week main effects (d = 1..6 -> cols 13..19).
    d_mask = dow >= 1
    x[rows[d_mask], 13 + (dow[d_mask] - 1)] = 1.0

    # Hour-of-day main effects (h = 1..23 -> cols 19..42).
    h_mask = hour >= 1
    x[rows[h_mask], 19 + (hour[h_mask] - 1)] = 1.0

    # Day-of-week x Hour interactions (6 x 23 = 138 -> cols 42..180).
    dh_mask = d_mask & h_mask
    x[rows[dh_mask], 42 + (dow[dh_mask] - 1) * 23 + (hour[dh_mask] - 1)] = 1.0

    # Temperature powers (k = 1, 2, 3 -> cols 180..183).
    t1 = temp
    t2 = t1 * temp
    t3 = t2 * temp
    powers = (t1, t2, t3)
    x[:, 180] = t1
    x[:, 181] = t2
    x[:, 182] = t3

    # T^k x Month (m = 2..12 -> cols 183..216).
    for k_idx, tk in enumerate(powers):
        x[rows[m_mask], 183 + k_idx * 11 + (month[m_mask] - 2)] = tk[m_mask]

    # T^k x Hour (h = 1..23 -> cols 216..285).
    for k_idx, tk in enumerate(powers):
        x[rows[h_mask], 216 + k_idx * 23 + (hour[h_mask] - 1)] = tk[h_mask]

    return x


def fit_ols_statsmodels_scaled(
    x: np.ndarray,
    y: np.ndarray,
    hac_lags: int = 24,
    need_hc1: bool = True,
) -> dict[str, Any]:
    """Fits OLS with column scaling through statsmodels.api.OLS + HC1 + Newey-West HAC.

    Column scaling preserves exact algebraic equivalence while eliminating Vandermonde
    condition-number inflation from T^3 and hourly time trend indices.
    """
    n, p = x.shape
    scales = np.linalg.norm(x, axis=0)
    nz = scales > 0.0
    xs = np.zeros_like(x)
    xs[:, nz] = x[:, nz] / scales[nz]

    res = sm.OLS(y, xs).fit(method="pinv")
    rank = round(float(res.nobs - res.df_resid))

    inv_scales = np.zeros(p, dtype=np.float64)
    inv_scales[nz] = 1.0 / scales[nz]

    beta = res.params * inv_scales
    fitted = res.fittedvalues
    resid = res.resid
    rss = float(res.ssr)
    sigma2 = float(rss / (n - rank))
    r2 = float(res.rsquared)
    adj_r2 = float(res.rsquared_adj)

    # Analytic OLS SEs.
    se_ols = res.bse * inv_scales

    # HC1 SEs via statsmodels sandwich covariance.
    se_hc1 = None
    if need_hc1:
        hc1_res = res.get_robustcov_results(cov_type="HC1")
        se_hc1 = np.asarray(hc1_res.bse, dtype=np.float64) * inv_scales

    # Newey-West HAC (Bartlett kernel, finite-sample n/(n-rank) correction) via statsmodels.
    hac_res = res.get_robustcov_results(
        cov_type="HAC",
        maxlags=hac_lags,
        kernel="bartlett",
        use_correction=True,
    )
    se_hac = np.asarray(hac_res.bse, dtype=np.float64) * inv_scales

    # Regression diagnostics matching loadfcst-core.
    sigma2_mle = max(rss, np.finfo(np.float64).eps) / float(n)
    log_lik = -0.5 * n * (math.log(2.0 * math.pi) + math.log(sigma2_mle) + 1.0)
    aic = -2.0 * log_lik + 2.0 * rank
    bic = -2.0 * log_lik + rank * math.log(float(n))
    dw = float(np.sum(np.diff(resid) ** 2) / rss) if rss > 0.0 else 2.0

    metrics = compute_forecast_metrics(y, fitted)
    return {
        "n_features": p,
        "rank": rank,
        "rss": rss,
        "sigma2": sigma2,
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "mape_pct": metrics["mape_pct"],
        "smape_pct": metrics["smape_pct"],
        "mbe": metrics["mbe"],
        "durbin_watson": dw,
        "aic": aic,
        "bic": bic,
        "coefficients": beta,
        "std_errors_ols": se_ols,
        "std_errors_hc1": se_hc1,
        "std_errors_hac": se_hac,
    }


def _householder_nullspace(c: np.ndarray) -> np.ndarray:
    """Canonical Householder orthogonal complement Z_c (J x (J - 1)) with c^T Z_c = 0."""
    j = c.shape[0]
    norm = float(np.linalg.norm(c))
    v = c.copy()
    alpha = -norm if v[0] >= 0.0 else norm
    v[0] -= alpha
    v_norm_sq = float(np.dot(v, v))
    beta = 2.0 / v_norm_sq if v_norm_sq > 0.0 else 0.0
    # Columns 1..j-1 of H = I - beta * v * v^T.
    h_tail = np.eye(j, dtype=np.float64)[:, 1:] - beta * np.outer(v, v[1:])
    return h_tail


def _build_clamped_cubic_basis(
    temps: np.ndarray,
    knot_mode: str,
    n_interior: int,
) -> tuple[np.ndarray, float, float]:
    min_t = float(np.min(temps))
    max_t = float(np.max(temps))
    if knot_mode == "uniform":
        interior = np.array(
            [min_t + (j / (n_interior + 1)) * (max_t - min_t) for j in range(1, n_interior + 1)],
            dtype=np.float64,
        )
    elif knot_mode == "quantile":
        qs = [j / (n_interior + 1) for j in range(1, n_interior + 1)]
        raw_q = np.quantile(temps, qs, method="linear")
        kept: list[float] = []
        for cand in raw_q:
            cf = float(cand)
            if min_t + 1e-12 < cf < max_t - 1e-12 and (not kept or abs(cf - kept[-1]) > 1e-12):
                kept.append(cf)
        if not kept:
            kept = [0.5 * (min_t + max_t)]
        interior = np.array(kept, dtype=np.float64)
    else:
        raise ValueError(f"unsupported knot_mode: {knot_mode}")

    knots = np.concatenate([np.full(4, min_t), interior, np.full(4, max_t)])
    return knots, min_t, max_t


def _eval_bspline_linear_extrap(
    x: np.ndarray,
    knots: np.ndarray,
    lo: float,
    hi: float,
    degree: int = 3,
) -> np.ndarray:
    """Evaluates clamped B-spline basis with C^1 linear tangent extrapolation outside [lo, hi]."""
    n_basis = knots.shape[0] - degree - 1
    out = np.empty((x.shape[0], n_basis), dtype=np.float64)

    in_mask = (x >= lo) & (x <= hi)
    if np.any(in_mask):
        out[in_mask] = BSpline.design_matrix(x[in_mask], knots, degree).toarray()

    lo_mask = x < lo
    hi_mask = x > hi
    if np.any(lo_mask) or np.any(hi_mask):
        eye = np.eye(n_basis, dtype=np.float64)
        spl_val = BSpline(knots, eye, degree)
        spl_der = spl_val.derivative(1)
        if np.any(lo_mask):
            b_lo = np.asarray(spl_val(lo), dtype=np.float64)
            d_lo = np.asarray(spl_der(lo), dtype=np.float64)
            dx = (x[lo_mask] - lo)[:, None]
            out[lo_mask] = b_lo[None, :] + dx * d_lo[None, :]
        if np.any(hi_mask):
            b_hi = np.asarray(spl_val(hi), dtype=np.float64)
            d_hi = np.asarray(spl_der(hi), dtype=np.float64)
            dx = (x[hi_mask] - hi)[:, None]
            out[hi_mask] = b_hi[None, :] + dx * d_hi[None, :]
    return out


def _exact_integrated_d2_penalty(knots: np.ndarray, degree: int = 3) -> np.ndarray:
    """Exact Omega_ij = int_a^b B_i''(t) B_j''(t) dt via 2-point Gauss-Legendre per span."""
    n_basis = knots.shape[0] - degree - 1
    eye = np.eye(n_basis, dtype=np.float64)
    d2_spl = BSpline(knots, eye, degree).derivative(2)
    gl_xi = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)], dtype=np.float64)

    omega = np.zeros((n_basis, n_basis), dtype=np.float64)
    for s in range(knots.shape[0] - 1):
        a = float(knots[s])
        b = float(knots[s + 1])
        if b - a <= 1e-15:
            continue
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        pts = mid + half * gl_xi
        vals = np.asarray(d2_spl(pts), dtype=np.float64)  # (2, n_basis)
        omega += half * (vals.T @ vals)
    return 0.5 * (omega + omega.T)


def _hac_bartlett_sandwich(
    x: np.ndarray,
    resid: np.ndarray,
    bread: np.ndarray,
    effective_rank: float,
    maxlags: int = 24,
) -> np.ndarray:
    """Vectorized Newey-West Bartlett HAC sandwich covariance: c_dof * H @ S_T @ H."""
    n = x.shape[0]
    scores = x * resid[:, None]
    meat = scores.T @ scores
    denom = float(maxlags + 1)
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / denom
        if abs(w) <= 1e-15:
            continue
        gamma = scores[lag:].T @ scores[:-lag]
        meat += w * (gamma + gamma.T)
    c_dof = float(n) / (float(n) - effective_rank)
    vcov = c_dof * (bread @ meat @ bread)
    return 0.5 * (vcov + vcov.T)


def _symmetric_psd_sqrt_factor(mat: np.ndarray, rel_tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (mat + mat.T)
    evals, evecs = la.eigh(sym)
    max_ev = float(np.max(evals)) if evals.size else 0.0
    if max_ev <= np.finfo(np.float64).tiny:
        return np.zeros((0, mat.shape[1]), dtype=np.float64), np.zeros(0, dtype=np.float64)
    cutoff = rel_tol * max_ev
    pos = evals > cutoff
    pos_evals = evals[pos]
    pos_vecs = evecs[:, pos]
    r_fac = np.sqrt(pos_evals)[:, None] * pos_vecs.T  # (r_p, p)
    return r_fac, pos_evals


def fit_penalized_spline_python(
    y: np.ndarray,
    temps: np.ndarray,
    knot_mode: str = "uniform",
    n_interior: int = 5,
    fixed_lambda: float | None = 10.0,
    ref_temp_c: float = 18.0,
    hac_lags: int = 24,
) -> dict[str, Any]:
    """Penalized cubic B-spline with Wood sum-to-zero constraint, exact Omega, and REML/fixed lambda."""
    n = y.shape[0]
    knots, lo, hi = _build_clamped_cubic_basis(temps, knot_mode, n_interior)
    raw_b = _eval_bspline_linear_extrap(temps, knots, lo, hi, degree=3)
    raw_p = _exact_integrated_d2_penalty(knots, degree=3)

    c_vec = raw_b.sum(axis=0)
    zc = _householder_nullspace(c_vec)
    b_eff = raw_b @ zc
    p_b = zc.T @ raw_p @ zc
    p_b = 0.5 * (p_b + p_b.T)

    x = np.column_stack([np.ones(n, dtype=np.float64), b_eff])
    p = x.shape[1]
    r_p, pos_evals = _symmetric_psd_sqrt_factor(p_b, rel_tol=1e-12)
    r_p_padded = np.hstack([np.zeros((r_p.shape[0], 1), dtype=np.float64), r_p])

    # Thin QR pre-factorization so each candidate lambda costs only O(p^3).
    q_x, r_x = la.qr(x, mode="economic")
    qty = q_x.T @ y
    y_orth = y - q_x @ qty
    rss_orth = float(np.dot(y_orth, y_orth))
    xtx = r_x.T @ r_x

    def eval_lambda(lam: float, need_inverse: bool = False) -> tuple[np.ndarray, float, float, float, np.ndarray | None]:
        m_stack = np.vstack([r_x, math.sqrt(lam) * r_p_padded]) if lam > 0.0 else r_x
        b_stack = np.concatenate([qty, np.zeros(r_p_padded.shape[0], dtype=np.float64)]) if lam > 0.0 else qty
        q_m, r_fac = la.qr(m_stack, mode="economic")
        theta = la.solve_triangular(r_fac, q_m.T @ b_stack, lower=False)
        diff = qty - r_x @ theta
        rss_val = max(0.0, rss_orth + float(np.dot(diff, diff)))

        m0 = p - pos_evals.shape[0]
        n_m0 = float(n - m0)
        rp_th = r_p_padded @ theta
        rss_pen = max(np.finfo(np.float64).eps, rss_val + lam * float(np.dot(rp_th, rp_th)))
        log_det_a = 2.0 * float(np.sum(np.log(np.abs(np.diag(r_fac)))))
        sum_ln_mu = float(np.sum(np.log(lam * pos_evals))) if lam > 0.0 else 0.0
        reml = 0.5 * n_m0 * math.log(rss_pen / n_m0) + 0.5 * log_det_a - 0.5 * sum_ln_mu

        if not need_inverse:
            return theta, 0.0, 0.0, reml, None

        r_inv = la.solve_triangular(r_fac, np.eye(p, dtype=np.float64), lower=False)
        h_inv = r_inv @ r_inv.T
        h_inv = 0.5 * (h_inv + h_inv.T)
        h_xtx = h_inv @ xtx
        edf_total = float(np.trace(h_xtx))
        edf_spline = float(np.trace(h_xtx[1:, 1:]))
        return theta, edf_total, edf_spline, reml, h_inv

    if fixed_lambda is not None:
        lam_star = float(fixed_lambda)
    else:
        grid = np.linspace(-6.0, 10.0, 33)
        best_l10 = 0.0
        best_val = math.inf
        for l10 in grid:
            _, _, _, crit, _ = eval_lambda(10.0 ** float(l10), need_inverse=False)
            if crit < best_val:
                best_val = crit
                best_l10 = float(l10)
        res_opt = opt.minimize_scalar(
            lambda l10: eval_lambda(10.0 ** float(l10), need_inverse=False)[3],
            bounds=(max(-8.0, best_l10 - 1.0), min(12.0, best_l10 + 1.0)),
            method="bounded",
            options={"xatol": 1e-8, "maxiter": 80},
        )
        lam_star = 10.0 ** float(res_opt.x)

    theta, edf_total, edf_spline, _, h_inv = eval_lambda(lam_star, need_inverse=True)
    assert h_inv is not None
    fitted = x @ theta
    resid = y - fitted
    rss = float(np.dot(resid, resid))
    gcv = float(n) * rss / ((float(n) - edf_total) ** 2)
    vcov_hac = _hac_bartlett_sandwich(x, resid, h_inv, edf_total, maxlags=hac_lags)
    se_hac = np.sqrt(np.maximum(0.0, np.diag(vcov_hac)))

    # Relative response curve f(T) - f(T_ref).
    b_grid = _eval_bspline_linear_extrap(SPLINE_EVAL_GRID, knots, lo, hi, degree=3) @ zc
    b_ref = _eval_bspline_linear_extrap(
        np.array([ref_temp_c], dtype=np.float64), knots, lo, hi, degree=3
    ) @ zc
    diff_b = b_grid - b_ref
    alpha = theta[1:]
    v_alpha = vcov_hac[1:, 1:]
    resp = diff_b @ alpha
    var_resp = np.einsum("ij,jk,ik->i", diff_b, v_alpha, diff_b)
    se_resp = np.sqrt(np.maximum(0.0, var_resp))

    curve = [
        {
            "temp_c": float(SPLINE_EVAL_GRID[i]),
            "response_mw": float(resp[i]),
            "std_error": float(se_resp[i]),
        }
        for i in range(SPLINE_EVAL_GRID.shape[0])
    ]

    return {
        "lambda": lam_star,
        "edf_total": edf_total,
        "edf_spline": edf_spline,
        "rss": rss,
        "gcv": gcv,
        "coefficients": theta,
        "std_errors_hac_l24": se_hac,
        "response_curve": curve,
        # Internal artifacts reused by CMIP6 stress test.
        "_knots": knots,
        "_lo": lo,
        "_hi": hi,
        "_zc": zc,
        "_x": x,
        "_fitted": fitted,
        "_vcov_hac": vcov_hac,
    }


def build_hdd_cdd_quad_matrix(temps: np.ndarray) -> np.ndarray:
    base = STANDARD_DEGREE_DAY_BASE_C
    hdd = np.maximum(0.0, base - temps)
    cdd = np.maximum(0.0, temps - base)
    return np.column_stack([np.ones(temps.shape[0], dtype=np.float64), hdd, hdd * hdd, cdd, cdd * cdd])


def fit_temperature_bins_python(y: np.ndarray, temps: np.ndarray, hac_lags: int = 24) -> dict[str, Any]:
    n = y.shape[0]
    n_bins = TEMP_BIN_EDGES.shape[0] + 1
    b_idx = np.digitize(temps, TEMP_BIN_EDGES, right=False)
    x = np.zeros((n, n_bins), dtype=np.float64)
    x[:, 0] = 1.0
    non_ref = b_idx != TEMP_BIN_REF
    col_idx = 1 + np.where(b_idx[non_ref] < TEMP_BIN_REF, b_idx[non_ref], b_idx[non_ref] - 1)
    x[np.nonzero(non_ref)[0], col_idx] = 1.0

    fit = fit_ols_statsmodels_scaled(x, y, hac_lags=hac_lags, need_hc1=False)
    return {
        "rss": fit["rss"],
        "r_squared": fit["r_squared"],
        "coefficients": fit["coefficients"],
        "std_errors_ols": fit["std_errors_ols"],
        "std_errors_hac_l24": fit["std_errors_hac"],
    }


def solve_quantile_dual_highs(x: np.ndarray, y: np.ndarray, q: float, tol: float = 1e-12) -> dict[str, Any]:
    """Exact quantile regression via bounded dual LP solved by SciPy HiGHS.

    Dual problem (Portnoy & Koenker 1997):
      max_d  y^T d   s.t.  X^T d = (1 - q) X^T 1,   0 <= d <= 1.
    Primal coefficients beta = -marginals of the p equality constraints.
    Only `p` equality constraints -> orders of magnitude faster than primal LP
    while remaining mathematically exact to machine precision (~1e-13).
    """
    _, p = x.shape
    scales = np.linalg.norm(x, axis=0)
    nz = scales > 0.0
    xs = np.zeros_like(x)
    xs[:, nz] = x[:, nz] / scales[nz]
    y_scale = float(np.max(np.abs(y)))
    y_scale = y_scale if y_scale > 0.0 else 1.0
    ys = y / y_scale

    a_eq = xs.T  # (p, n)
    b_eq = (1.0 - q) * np.sum(xs, axis=0)
    feas_tol = max(1e-10, tol)
    res = opt.linprog(
        c=-ys,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
        options={
            "primal_feasibility_tolerance": feas_tol,
            "dual_feasibility_tolerance": feas_tol,
            "ipm_optimality_tolerance": tol,
        },
    )
    if not res.success or res.eqlin is None or res.eqlin.marginals is None:
        raise RuntimeError(f"HiGHS dual LP failed at q={q}: {res.message}")

    beta_s = -np.asarray(res.eqlin.marginals, dtype=np.float64)
    beta = np.zeros(p, dtype=np.float64)
    beta[nz] = beta_s[nz] * y_scale / scales[nz]

    resid = y - x @ beta
    loss = float(np.mean(np.where(resid >= 0.0, q * resid, (q - 1.0) * resid)))
    # Dual optimality residual ||X^T d - (1-q) X^T 1||_inf.
    dual_res = float(np.max(np.abs(xs.T @ res.x - b_eq)))
    return {
        "quantile": float(q),
        "coefficients": beta,
        "pinball_loss": loss,
        "duality_gap": dual_res,
        "converged": bool(res.success),
    }


def fit_multi_quantile_python(
    x: np.ndarray,
    y: np.ndarray,
    quantiles: list[float],
    tol: float = 1e-12,
) -> dict[str, Any]:
    fits = [solve_quantile_dual_highs(x, y, q, tol=tol) for q in quantiles]
    pred_mat = np.column_stack([x @ f["coefficients"] for f in fits])  # (n, M)
    raw_crossings = int(np.sum(np.any(np.diff(pred_mat, axis=1) < -1e-12, axis=1)))
    sorted_mat = np.sort(pred_mat, axis=1)

    q_arr = np.array(quantiles, dtype=np.float64)[None, :]
    resid = y[:, None] - sorted_mat
    check = np.where(resid >= 0.0, q_arr * resid, (q_arr - 1.0) * resid)
    mean_pl = float(np.mean(np.mean(check, axis=0)))
    return {
        "mean_pinball_loss": mean_pl,
        "crps_approx": 2.0 * mean_pl,
        "raw_crossing_count": raw_crossings,
        "quantiles": fits,
    }


def run_dshw_fixed_python(
    y: np.ndarray,
    params: tuple[float, float, float, float, float] = DSHW_FIXED_PARAMS,
    s1: int = 24,
    s2: int = 168,
    horizon: int = 24,
) -> dict[str, Any]:
    """Exact Taylor (2003) multiplicative DSHW (no trend, AR(1) adjustment) filter & forecast."""
    n = y.shape[0]
    alpha, _, delta, omega, phi = params

    # Initialization from first 2 weekly cycles (2 * s2 = 336 hours).
    level = float(np.mean(y[:s2]))
    n_days = (2 * s2) // s1
    blocks = y[: 2 * s2].reshape(n_days, s1)
    day_means = blocks.mean(axis=1, keepdims=True)
    intraday = (blocks / day_means).mean(axis=0)
    intraday /= float(np.mean(intraday))

    y_bar = 0.5 * (y[:s2] + y[s2 : 2 * s2])
    intraweek = y_bar / (level * intraday[np.arange(s2) % s1])
    intraweek /= float(np.mean(intraweek))

    d_buf = intraday.copy()
    w_buf = intraweek.copy()
    fitted = np.empty(n, dtype=np.float64)
    e_raw_prev = 0.0
    one_m_alpha = 1.0 - alpha
    one_m_delta = 1.0 - delta
    one_m_omega = 1.0 - omega

    # Inherently sequential recursive state filter.
    y_list = y.tolist()
    d_list = d_buf.tolist()
    w_list = w_buf.tolist()
    fit_list = [0.0] * n
    i1 = 0
    i2 = 0
    for t in range(n):
        yt = y_list[t]
        d_prev = d_list[i1]
        w_prev = w_list[i2]
        dw = d_prev * w_prev
        base_pred = level * dw
        fit_list[t] = base_pred + phi * e_raw_prev
        e_raw_prev = yt - base_pred
        level = alpha * (yt / dw) + one_m_alpha * level
        d_list[i1] = delta * (yt / (level * w_prev)) + one_m_delta * d_prev
        w_list[i2] = omega * (yt / (level * d_prev)) + one_m_omega * w_prev
        i1 += 1
        if i1 == s1:
            i1 = 0
        i2 += 1
        if i2 == s2:
            i2 = 0

    fitted = np.asarray(fit_list, dtype=np.float64)
    metrics = compute_forecast_metrics(y, fitted)

    # Rotate terminal circular buffers so index 0 corresponds to (n - s + 1).
    d_term = d_list[i1:] + d_list[:i1]
    w_term = w_list[i2:] + w_list[:i2]
    fc = np.empty(horizon, dtype=np.float64)
    phi_pow = 1.0
    for k in range(1, horizon + 1):
        phi_pow *= phi
        fc[k - 1] = level * d_term[(k - 1) % s1] * w_term[(k - 1) % s2] + phi_pow * e_raw_prev

    return {
        "sse": metrics["rss"],
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "mape_pct": metrics["mape_pct"],
        "forecast_24h": fc,
    }


def _standard_twenty_scenarios(hot_p90: float) -> list[tuple[str, str, str, tuple[float, ...]]]:
    scens: list[tuple[str, str, str, tuple[float, ...]]] = []
    for step in range(1, 11):
        delta = step * 0.5
        ssp = "SSP1-2.6" if delta <= 1.5 else ("SSP2-4.5" if delta <= 3.0 else "SSP5-8.5")
        scens.append((f"Uniform +{delta:.1f}C", ssp, "uniform", (delta,)))
    for delta, ssp in [(1.5, "SSP1-2.6"), (2.0, "SSP2-4.5"), (2.5, "SSP2-4.5"), (3.5, "SSP3-7.0"), (4.0, "SSP5-8.5")]:
        scens.append(
            (
                f"Summer-Peak +{delta:.1f}C",
                ssp,
                "seasonal",
                (0.85 * delta, 0.95 * delta, 1.25 * delta, 0.95 * delta, 0.20 * delta, 15.0),
            )
        )
    for delta, scale, ssp in [
        (1.5, 1.15, "SSP1-2.6"),
        (2.5, 1.25, "SSP2-4.5"),
        (3.0, 1.30, "SSP3-7.0"),
        (4.0, 1.40, "SSP5-8.5"),
        (4.5, 1.50, "SSP5-8.5"),
    ]:
        scens.append((f"Extreme-Heat +{delta:.1f}C (x{scale:.2f} tail)", ssp, "extreme", (delta, scale, hot_p90)))
    return scens


def _apply_warming_temps(
    temps: np.ndarray,
    months: np.ndarray,
    hours: np.ndarray,
    kind: str,
    params: tuple[float, ...],
) -> np.ndarray:
    if kind == "uniform":
        return temps + params[0]
    if kind == "seasonal":
        wc, spc, suc, auc, amp, peak_hr = params
        season_shift = np.where(
            np.isin(months, [12, 1, 2]),
            wc,
            np.where(np.isin(months, [3, 4, 5]), spc, np.where(np.isin(months, [6, 7, 8]), suc, auc)),
        )
        angle = 2.0 * np.pi * (hours.astype(np.float64) - peak_hr) / 24.0
        return temps + season_shift + amp * np.cos(angle)
    if kind == "extreme":
        mean_shift, upper_scale, hot_thr = params
        return temps + mean_shift + (upper_scale - 1.0) * np.maximum(0.0, temps - hot_thr)
    raise ValueError(f"unknown scenario transform kind: {kind}")


def run_cmip6_spline_stress(
    sp_fit: dict[str, Any],
    df: pd.DataFrame,
    twenty_scenarios: bool = False,
    n_kr_draws: int = 0,
    seed: int = 20261228,
) -> dict[str, Any]:
    temps = df["temp_c"].to_numpy(dtype=np.float64)
    months = df["month"].to_numpy(dtype=np.int64)
    hours = df["hour"].to_numpy(dtype=np.int64)
    n = temps.shape[0]
    theta = sp_fit["coefficients"]
    knots, lo, hi, zc = sp_fit["_knots"], sp_fit["_lo"], sp_fit["_hi"], sp_fit["_zc"]
    base_pred = sp_fit["_fitted"]
    base_energy = float(np.sum(base_pred))
    base_peak = float(np.max(base_pred))
    base_q95 = float(np.quantile(base_pred, 0.95, method="linear"))
    base_q99 = float(np.quantile(base_pred, 0.99, method="linear"))
    cap_thr = base_q99

    if twenty_scenarios:
        hot_p90 = float(np.quantile(temps, 0.90, method="linear"))
        scens = _standard_twenty_scenarios(hot_p90)
    else:
        scens = [(name, ssp, "uniform", (delta,)) for name, ssp, delta in CORE_SCENARIOS]

    rng = np.random.default_rng(seed)
    theta_draws_t: np.ndarray | None = None
    base_peak_draws: np.ndarray | None = None
    base_q95_draws: np.ndarray | None = None
    base_q99_draws: np.ndarray | None = None
    if n_kr_draws > 0:
        r_fac, _ = _symmetric_psd_sqrt_factor(sp_fit["_vcov_hac"], rel_tol=1e-12)
        z = rng.standard_normal((n_kr_draws, r_fac.shape[0]))
        theta_draws_t = (theta[None, :] + z @ r_fac).T  # (p, D)
        base_mat = sp_fit["_x"] @ theta_draws_t  # (n, D)
        base_peak_draws = np.max(base_mat, axis=0)
        bq = np.quantile(base_mat, [0.95, 0.99], axis=0, method="linear")
        base_q95_draws = bq[0]
        base_q99_draws = bq[1]

    impacts = []
    for name, _, kind, params in scens:
        t_stress = _apply_warming_temps(temps, months, hours, kind, params)
        b_stress = _eval_bspline_linear_extrap(t_stress, knots, lo, hi, degree=3) @ zc
        x_stress = np.column_stack([np.ones(n, dtype=np.float64), b_stress])
        s_pred = x_stress @ theta

        d_energy = float(np.sum(s_pred - base_pred))
        d_peak = float(np.max(s_pred) - base_peak)
        d_q95 = float(np.quantile(s_pred, 0.95, method="linear") - base_q95)
        d_q99 = float(np.quantile(s_pred, 0.99, method="linear") - base_q99)
        exc_hours = int(np.sum(s_pred > cap_thr))

        if theta_draws_t is not None and base_peak_draws is not None and base_q95_draws is not None and base_q99_draws is not None:
            # Analytical HAC delta-method SE for aggregate energy change (matches Rust climate.rs).
            sum_d = np.sum(x_stress - sp_fit["_x"], axis=0)
            var_e = float(sum_d @ sp_fit["_vcov_hac"] @ sum_d)
            _ = math.sqrt(max(0.0, var_e))
            # Vectorized Krinsky-Robb simulation matching Rust (peak, peak_pct, q95, q99 SD & 95% CIs).
            stress_mat = x_stress @ theta_draws_t
            s_peak_draws = np.max(stress_mat, axis=0)
            sq = np.quantile(stress_mat, [0.95, 0.99], axis=0, method="linear")
            d_peak_draws = s_peak_draws - base_peak_draws
            d_peak_pct_draws = 100.0 * d_peak_draws / np.where(np.abs(base_peak_draws) > 1e-15, base_peak_draws, 1.0)
            d_q95_draws = sq[0] - base_q95_draws
            d_q99_draws = sq[1] - base_q99_draws
            for arr in (d_peak_draws, d_peak_pct_draws, d_q95_draws, d_q99_draws):
                _ = (float(np.std(arr, ddof=1)), np.quantile(arr, [0.025, 0.975], method="linear"))

        impacts.append(
            {
                "scenario": name,
                "delta_energy_mwh": d_energy,
                "delta_energy_pct": 100.0 * d_energy / base_energy,
                "delta_peak_mw": d_peak,
                "delta_peak_pct": 100.0 * d_peak / base_peak,
                "delta_q95_mw": d_q95,
                "delta_q99_mw": d_q99,
                "exceedance_hours": exc_hours,
            }
        )

    return {
        "baseline_energy_mwh": base_energy,
        "baseline_peak_mw": base_peak,
        "impacts": impacts,
    }


def _to_json_clean(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return [float(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {k: _to_json_clean(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_to_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    return obj


def run_parity_hourly(csv_path: Path) -> dict[str, Any]:
    """Mirrors `loadfcst parity --input <hourly.csv>` identically."""
    t0 = time.perf_counter()
    df = load_hourly_df(csv_path)
    y = df["load_mw"].to_numpy(dtype=np.float64)
    temps = df["temp_c"].to_numpy(dtype=np.float64)

    x_th = build_tao_hong_vanilla_design(df)
    th = fit_ols_statsmodels_scaled(x_th, y, hac_lags=24, need_hc1=True)
    th_out = {
        "n_features": th["n_features"],
        "rank": th["rank"],
        "rss": th["rss"],
        "sigma2": th["sigma2"],
        "r_squared": th["r_squared"],
        "adj_r_squared": th["adj_r_squared"],
        "rmse": th["rmse"],
        "mae": th["mae"],
        "mape_pct": th["mape_pct"],
        "smape_pct": th["smape_pct"],
        "mbe": th["mbe"],
        "durbin_watson": th["durbin_watson"],
        "aic": th["aic"],
        "bic": th["bic"],
        "coefficients": th["coefficients"],
        "std_errors_ols": th["std_errors_ols"],
        "std_errors_hc1": th["std_errors_hc1"],
        "std_errors_hac_bartlett_l24": th["std_errors_hac"],
    }

    sp_fit = fit_penalized_spline_python(
        y, temps, knot_mode="uniform", n_interior=5, fixed_lambda=10.0, ref_temp_c=18.0, hac_lags=24
    )

    x_hdd = build_hdd_cdd_quad_matrix(temps)
    hdd_fit = fit_ols_statsmodels_scaled(x_hdd, y, hac_lags=24, need_hc1=True)
    hdd_out = {
        "base_heat_c": STANDARD_DEGREE_DAY_BASE_C,
        "base_cool_c": STANDARD_DEGREE_DAY_BASE_C,
        "rss": hdd_fit["rss"],
        "r_squared": hdd_fit["r_squared"],
        "rmse": hdd_fit["rmse"],
        "mae": hdd_fit["mae"],
        "mape_pct": hdd_fit["mape_pct"],
        "coefficients": hdd_fit["coefficients"],
        "std_errors_ols": hdd_fit["std_errors_ols"],
        "std_errors_hc1": hdd_fit["std_errors_hc1"],
        "std_errors_hac_l24": hdd_fit["std_errors_hac"],
    }

    tb_out = fit_temperature_bins_python(y, temps, hac_lags=24)
    q_out = fit_multi_quantile_python(x_hdd, y, PARITY_QUANTILES)
    dshw_out = run_dshw_fixed_python(y) if y.shape[0] >= 336 else None
    cmip6_out = run_cmip6_spline_stress(sp_fit, df, twenty_scenarios=False, n_kr_draws=0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _to_json_clean(
        {
            "dataset_kind": "hourly_load_temp",
            "source": str(csv_path),
            "n_obs": int(y.shape[0]),
            "elapsed_ms": elapsed_ms,
            "tao_hong_vanilla": th_out,
            "penalized_spline_fixed": sp_fit,
            "hdd_cdd_quadratic": hdd_out,
            "temperature_bins": tb_out,
            "multi_quantile_pinball": q_out,
            "dshw_fixed": dshw_out,
            "cmip6_point_stress": cmip6_out,
        }
    )


def run_bench_hourly_once(df: pd.DataFrame) -> dict[str, Any]:
    """Mirrors one iteration of `loadfcst bench --input <hourly.csv>`."""
    t_total = time.perf_counter()
    y = df["load_mw"].to_numpy(dtype=np.float64)
    temps = df["temp_c"].to_numpy(dtype=np.float64)

    t0 = time.perf_counter()
    x_th = build_tao_hong_vanilla_design(df)
    th = fit_ols_statsmodels_scaled(x_th, y, hac_lags=24, need_hc1=False)
    tao_hong_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sp_fit = fit_penalized_spline_python(
        y, temps, knot_mode="quantile", n_interior=8, fixed_lambda=None, ref_temp_c=18.0, hac_lags=24
    )
    spline_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    x_hdd = build_hdd_cdd_quad_matrix(temps)
    q_fit = fit_multi_quantile_python(x_hdd, y, BENCH_QUANTILES, tol=1e-10)
    quantile_19_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    cmip6_rep = run_cmip6_spline_stress(sp_fit, df, twenty_scenarios=True, n_kr_draws=200)
    cmip6_20_ms = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    dshw_mape = run_dshw_fixed_python(y)["mape_pct"] if y.shape[0] >= 336 else 0.0
    dshw_ms = (time.perf_counter() - t4) * 1000.0

    total_ms = (time.perf_counter() - t_total) * 1000.0
    max_delta_peak = max(imp["delta_peak_mw"] for imp in cmip6_rep["impacts"])
    return {
        "total_ms": total_ms,
        "tao_hong_285_hac": tao_hong_ms,
        "penalized_spline_reml": spline_ms,
        "multi_quantile_19": quantile_19_ms,
        "cmip6_20_scenarios_kr200": cmip6_20_ms,
        "dshw_filter": dshw_ms,
        "estimates": {
            "tao_hong_r_squared": th["r_squared"],
            "tao_hong_rmse_mw": th["rmse"],
            "tao_hong_mape_pct": th["mape_pct"],
            "spline_lambda": sp_fit["lambda"],
            "spline_edf": sp_fit["edf_total"],
            "mean_pinball_loss_19q": q_fit["mean_pinball_loss"],
            "cmip6_max_delta_peak_mw": max_delta_peak,
            "dshw_mape_pct": dshw_mape,
        },
    }


def run_bench_hourly(csv_path: Path, runs: int = 3) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    df = load_hourly_df(csv_path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    cold = run_bench_hourly_once(df)
    warm = [run_bench_hourly_once(df) for _ in range(runs)]
    totals = [w["total_ms"] for w in warm]

    comp_keys = [
        "tao_hong_285_hac",
        "penalized_spline_reml",
        "multi_quantile_19",
        "cmip6_20_scenarios_kr200",
        "dshw_filter",
    ]
    comp_med = {k: float(np.median([w[k] for w in warm])) for k in comp_keys}

    return _to_json_clean(
        {
            "dataset_kind": "hourly_load_temp",
            "source": str(csv_path),
            "n_obs": len(df),
            "runs": runs,
            "load_ms": load_ms,
            "cold_ms": cold["total_ms"],
            "warm_runs_ms": totals,
            "median_ms": float(np.median(totals)),
            "min_ms": float(np.min(totals)),
            "max_ms": float(np.max(totals)),
            "mean_ms": float(np.mean(totals)),
            "component_median_ms": comp_med,
            "estimates": warm[-1]["estimates"],
        }
    )


def _driscoll_kraay_se(
    x: np.ndarray,
    resid: np.ndarray,
    bread: np.ndarray,
    time_ids: np.ndarray,
    maxlags: int = 2,
    effective_rank: float = 4.0,
) -> np.ndarray:
    n, p = x.shape
    uniq_t = np.sort(np.unique(time_ids))
    t_min = int(uniq_t[0])
    t_len = int(uniq_t[-1] - t_min + 1)
    h = np.zeros((t_len, p), dtype=np.float64)
    scores = x * resid[:, None]
    np.add.at(h, time_ids - t_min, scores)
    meat = h.T @ h
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / float(maxlags + 1)
        g = h[lag:].T @ h[:-lag]
        meat += w * (g + g.T)
    t_unique = float(uniq_t.shape[0])
    c_dk = ((n - 1.0) / (n - effective_rank)) * (t_unique / (t_unique - 1.0))
    vcov = c_dk * (bread @ meat @ bread)
    return np.sqrt(np.maximum(0.0, np.diag(vcov)))


def _cluster_vcov(
    x: np.ndarray,
    resid: np.ndarray,
    bread: np.ndarray,
    groups: np.ndarray,
    effective_rank: float,
) -> np.ndarray:
    n, p = x.shape
    _, inv = np.unique(groups, return_inverse=True)
    g = int(inv.max()) + 1
    u = np.zeros((g, p), dtype=np.float64)
    np.add.at(u, inv, x * resid[:, None])
    meat = u.T @ u
    scale = (g / (g - 1.0)) * ((n - 1.0) / (n - effective_rank))
    return scale * (bread @ meat @ bread)


def run_parity_eia_panel(csv_path: Path) -> dict[str, Any]:
    """Mirrors `loadfcst parity --input eia_state_monthly_panel_real.csv`."""
    t0 = time.perf_counter()
    df = pd.read_csv(csv_path)
    unit_ids = df["unit_id"].to_numpy(dtype=np.int64)
    time_ids = df["time_id"].to_numpy(dtype=np.int64)
    netgen = np.maximum(df["netgen_mwh"].to_numpy(dtype=np.float64), 1.0)
    mmbtu = np.maximum(df["elec_mmbtu"].to_numpy(dtype=np.float64), 1.0)
    summer = np.maximum(df["summer_cap_mw"].to_numpy(dtype=np.float64), 1.0)
    winter = np.maximum(df["winter_cap_mw"].to_numpy(dtype=np.float64), 1.0)
    derate = df["thermal_derate_mw"].to_numpy(dtype=np.float64)

    n = len(df)
    y = np.log(netgen)
    x = np.column_stack([np.ones(n), np.log(mmbtu), np.log(summer), derate / winter])
    res = sm.OLS(y, x).fit()
    bread = la.inv(x.T @ x)
    resid = res.resid
    p = float(x.shape[1])

    c_dof = n / (n - p)

    def hac_kernel_se(kernel: str, bw: int = 4) -> np.ndarray:
        scores = x * resid[:, None]
        meat = scores.T @ scores
        max_lag = n - 1 if kernel == "qs" else bw
        for lag in range(1, max_lag + 1):
            if kernel == "bartlett":
                w = 1.0 - lag / (bw + 1.0)
            elif kernel == "parzen":
                z = lag / (bw + 1.0)
                if z <= 0.5:
                    w = 1.0 - 6.0 * z * z + 6.0 * z**3
                elif z <= 1.0:
                    w = 2.0 * (1.0 - z) ** 3
                else:
                    w = 0.0
            else:
                z = lag / float(bw)
                xv = 6.0 * math.pi * z / 5.0
                if abs(xv) < 1e-2:
                    w = 1.0 - xv**2 / 10.0 + xv**4 / 280.0 - xv**6 / 15120.0
                else:
                    w = (3.0 / (xv * xv)) * (math.sin(xv) / xv - math.cos(xv))
            if abs(w) <= 1e-15:
                continue
            g = scores[lag:].T @ scores[:-lag]
            meat += w * (g + g.T)
        vcov = c_dof * (bread @ meat @ bread)
        return np.sqrt(np.maximum(0.0, np.diag(vcov)))

    v_unit = _cluster_vcov(x, resid, bread, unit_ids, p)
    v_time = _cluster_vcov(x, resid, bread, time_ids, p)
    pair_ids = unit_ids * 100_000 + time_ids
    v_pair = _cluster_vcov(x, resid, bread, pair_ids, p)
    v_2way = 0.5 * ((v_unit + v_time - v_pair) + (v_unit + v_time - v_pair).T)
    ev, ec = la.eigh(v_2way)
    if np.min(ev) < 0.0:
        v_2way = ec @ np.diag(np.maximum(ev, 0.0)) @ ec.T

    qr_dict = {}
    for q in EIA_QUANTILES:
        qf = solve_quantile_dual_highs(x, y, q)
        qr_dict[f"{q:.2f}"] = {"pinball_loss": qf["pinball_loss"], "beta": qf["coefficients"]}

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _to_json_clean(
        {
            "dataset_kind": "eia_state_panel",
            "source": str(csv_path),
            "n_obs": n,
            "elapsed_ms": elapsed_ms,
            "rss": float(res.ssr),
            "r_squared": float(res.rsquared),
            "beta_ols": res.params,
            "se_ols": res.bse,
            "se_hc0": res.get_robustcov_results(cov_type="HC0").bse,
            "se_hc1": res.get_robustcov_results(cov_type="HC1").bse,
            "se_hc2": res.get_robustcov_results(cov_type="HC2").bse,
            "se_hc3": res.get_robustcov_results(cov_type="HC3").bse,
            "se_nw_bart_L4": res.get_robustcov_results(cov_type="HAC", maxlags=4, use_correction=True).bse,
            "se_nw_parz_L4": hac_kernel_se("parzen", 4),
            "se_nw_qs_L4": hac_kernel_se("qs", 4),
            "se_dk_L2": _driscoll_kraay_se(x, resid, bread, time_ids, maxlags=2, effective_rank=p),
            "se_cluster_state": np.sqrt(np.maximum(0.0, np.diag(v_unit))),
            "se_twoway_cluster": np.sqrt(np.maximum(0.0, np.diag(v_2way))),
            "qr": qr_dict,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python parity oracle & benchmark for loadfcst-rs.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing parity.csv and scale.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "python_results.json",
        help="Output JSON file path.",
    )
    parser.add_argument("--runs", type=int, default=3, help="Warm benchmark repetitions for scale.csv (default: 3).")
    parser.add_argument(
        "--skip-scale-parity",
        action="store_true",
        help="Skip full parity pass on scale.csv (still runs scale bench).",
    )
    args = parser.parse_args()

    parity_csv = args.data_dir / "parity.csv"
    scale_csv = args.data_dir / "scale.csv"
    eia_csv = args.data_dir / "eia_state_monthly_panel_real.csv"

    results: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "statsmodels": statsmodels.__version__,
            "platform": platform.platform(),
        },
        "parity": {},
        "bench": {},
    }

    print(f"[python] Running parity on {parity_csv} ...")
    results["parity"]["parity_csv"] = run_parity_hourly(parity_csv)
    print(f"  done in {results['parity']['parity_csv']['elapsed_ms']:.1f} ms")

    if not args.skip_scale_parity:
        print(f"[python] Running parity on {scale_csv} ...")
        results["parity"]["scale_csv"] = run_parity_hourly(scale_csv)
        print(f"  done in {results['parity']['scale_csv']['elapsed_ms']:.1f} ms")

    if eia_csv.exists():
        print(f"[python] Running parity on real EIA panel {eia_csv} ...")
        results["parity"]["eia_panel"] = run_parity_eia_panel(eia_csv)
        print(f"  done in {results['parity']['eia_panel']['elapsed_ms']:.1f} ms")

    print(f"[python] Running bench on {parity_csv} (cold + {args.runs} warm runs) ...")
    results["bench"]["parity_csv"] = run_bench_hourly(parity_csv, runs=args.runs)
    print(
        f"  median={results['bench']['parity_csv']['median_ms']:.1f} ms "
        f"(cold={results['bench']['parity_csv']['cold_ms']:.1f} ms)"
    )

    print(f"[python] Running bench on {scale_csv} (cold + {args.runs} warm runs) ...")
    results["bench"]["scale_csv"] = run_bench_hourly(scale_csv, runs=args.runs)
    print(
        f"  median={results['bench']['scale_csv']['median_ms']:.1f} ms "
        f"(cold={results['bench']['scale_csv']['cold_ms']:.1f} ms)"
    )

    results["scale_ms_median"] = float(results["bench"]["scale_csv"]["median_ms"])
    results["peak_rss_mb"] = peak_rss_mb()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"[ok] Wrote {args.output} (peak RSS: {results['peak_rss_mb']:.1f} MiB)")


if __name__ == "__main__":
    main()
