# loadfcst-rs

Electricity load forecasting and climate-damage temperature-response econometrics in **pure base Rust** (zero external dependencies).

`loadfcst-rs` implements the core empirical toolkit of modern energy and climate econometrics across two workspace crates—[`crates/loadfcst-core`](crates/loadfcst-core/Cargo.toml) (library) and [`crates/loadfcst-cli`](crates/loadfcst-cli/Cargo.toml) (binary `loadfcst`)—with zero third-party crates, `#![forbid(unsafe_code)]`, and multi-core parallelism built exclusively on `std::thread::scope`.

- **Zero external dependencies:** `[dependencies]` is empty in [`crates/loadfcst-core/Cargo.toml`](crates/loadfcst-core/Cargo.toml); [`crates/loadfcst-cli/Cargo.toml`](crates/loadfcst-cli/Cargo.toml) depends solely on `loadfcst-core` (CLI parsing, CSV I/O, and JSON serialization are written in `std`).
- **Error discipline:** zero `.unwrap()` / `.expect()` calls in `crates/loadfcst-core/src/`; all fallible paths return `Result<T, LoadfcstError>`.
- **Codebase size:** 23,175 lines across `crates/loadfcst-core/src/` (14 modules, 20,367 lines) and `crates/loadfcst-cli/src/main.rs` (2,808 lines).
- **Local verification:** zero `.github/workflows/` files; formatting, `clippy -D warnings`, and release tests run locally via [`scripts/verify.sh`](scripts/verify.sh).

## What Problem This Solves

Applied electricity-demand forecasting and climate-damage valuation routinely combine five numerically demanding operations on multi-year hourly series ($n = 43{,}800$ hours = 5 years):

1. **High-dimensional interaction OLS with HAC inference.** Tao Hong's (2014) GEFCom benchmark carries $p = 285$ calendar/temperature interaction columns (and exceeds $1{,}000$ columns with Wang, Liu & Hong 2016 recency lags). Computing column-pivoted QR alongside lag-$L$ Newey-West HAC covariance requires $O(n p^2 + L T p^2)$ flops with careful column scaling to prevent Vandermonde ill-conditioning in $T^3$.
2. **Smooth penalized temperature-response estimation.** Cubic B-splines with integrated squared second-derivative penalties require exact quadrature of $\Omega_{ij} = \int_a^b B''_i(t) B''_j(t)\,dt$ and repeated REML/GCV solves over smoothing parameter $\lambda$.
3. **Multi-quantile Pinball-Loss regression.** Fitting a 19-quantile probabilistic fan ($q = 0.05, 0.10, \dots, 0.95$) solves 19 independent primal-dual linear programs. In interpreted Python, R, and Stata workflows, sequential LP loops dominate total runtime.
4. **Counterfactual CMIP6 extreme-heat stress projections.** Propagating 20 warming pathways ($+0.5^\circ\text{C}$ to $+5.0^\circ\text{C}$, seasonal-diurnal shifts, and upper-tail heatwave stretches) through fitted nonlinear models with 200 Krinsky-Robb HAC draws or circular moving-block bootstraps compounds runtime and memory footprint (`1,134.11 MB` peak RSS in Python on `m4`).
5. **Rolling 365-day backtests and panel climate regressions.** Daily expanding/sliding forecast evaluation and two-way fixed-effects temperature-bin estimation with Driscoll-Kraay (1998) standard errors multiply wall-clock cost across folds.

**Why zero-dependency pure Rust matters for researchers.** Scientific Python, R, and Stata stacks depend on evolving C/Fortran BLAS/LAPACK binaries, interpreter versions, and platform-specific packages that drift across hosts and complicate archival replication. A zero-dependency Rust workspace compiles offline on any machine with `rustc`/`cargo`, eliminates external ABI drift, enforces deterministic `Xoshiro256PlusPlus`/`SplitMix64` RNG streams, and keeps every solver, kernel weight, and finite-sample degrees-of-freedom (DOF) adjustment auditable in plain source code.

---

## Live Measured Benchmarks

All figures in Tables 1 and 2 come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:32:49Z`, primary host `b1`). No numbers are invented or extrapolated.

**Workload (`benchmarks/data/scale.csv`, $n = 43{,}800$ hourly observations = 5 years).** Every engine executes the same five-component pipeline:

1. `tao_hong_285_hac` — Tao Hong (2014) 285-column hourly load QR + Newey-West Bartlett HAC ($L = 24$, finite-sample DOF).
2. `penalized_spline_reml` — Penalized cubic B-spline (8 quantile interior knots, exact integrated $f''^2$ penalty $\Omega$, REML smoothing) + Newey-West HAC ($L = 24$).
3. `multi_quantile_19` — 19-quantile Pinball-Loss regression ($q = 0.05 \dots 0.95$) on quadratic HDD/CDD via Frisch-Newton primal-dual IPM (`tol = 1e-10`).
4. `cmip6_20_scenarios_kr200` — 20-scenario CMIP6 extreme-heat stress grid (`+0.5°C` to `+5.0°C`) with 200 Krinsky-Robb HAC draws.
5. `dshw_filter` — Double-Seasonal Holt-Winters ($24\text{h} + 168\text{h}$) multiplicative filter pass.

### Table 1 — Same-Host End-to-End Fleet Comparison (`scale.csv`, $n = 43{,}800$)

| Host & Platform | Reference Engine | Ref Cold (ms) | Ref Median Warm (ms) | Rust Threads | Rust Load (ms) | Rust Cold (ms) | Rust Median Warm (ms) | Same-Host Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`m4`** (`macOS-27.3.1-arm64`) | Python 3.12.13 (NumPy 2.6.0, SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0) — 3 warm runs, peak RSS 1,134.11 MB | 18,821.83 | 18,987.34 | 10 | 17.56 | 145.11 | **144.78** | **131.15x** |
| **`m5`** (Apple Silicon macOS) | R 4.6.2 (`data.table 1.18.6.1`, `sandwich 3.1.3`, `splines 4.6.2`) — 3 runs | — | 8,479.00 | 10 | 27.39 | 144.86 | **134.89** | **62.86x** |
| **`mm4`** (Apple Silicon macOS) | StataNow 19.5 SE — 1 warm run (`scale_load_ms = 61.00`)\* | 34,725.00 | 35,049.00 | 10 | 38.01 | 167.39 | **169.99** | **206.18x** |
| **`ms5`** (Apple Silicon macOS) | *(Rust-only scaling node; no reference engine run)* | — | — | 18 | 14.88 | 88.26 | **85.86** | — |
| **`b1`** (primary host) | `engines.python_b1` is `null` in `results.json`\*\* | — | — | — | — | — | *`null` in `results.json`*\*\* | — |

\* *Stata scale note (verbatim from `benchmarks/results.json`):* `"Capped at 1 warm scale iteration (cold pass exceeded 12s threshold to stay within 60s timeout)"`.
\*\* *Honesty note:* In `benchmarks/results.json`, `diagnostics.primary_rc` is `124` (timeout during primary `b1` aggregation), so `engines.rust_b1`, `engines.rust_parity`, and `engines.python_b1` are all `null`. A separate local run of `benchmarks/compare_parity.py` on `b1` (8 Rust threads, 5 warm runs, saved in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)) measured Rust `73.18 ms` vs Python `2,083.36 ms` (**28.47x**) on `parity.csv` ($n = 8{,}760$) and Rust `273.64 ms` vs Python `25,877.54 ms` (**94.57x**, peak RSS `799.29 MB`) on `scale.csv` ($n = 43{,}800$).

Exact unrounded warm run vectors and single-thread Rust baselines recorded in `benchmarks/results.json` (`scale.csv`, ms):
- `rust_m4` (10t): `[144.018708, 146.29175, 144.77875]` (`median = 144.77875`, 1-thread `603.710125 ms`, multi-core scaling `4.17x`)
- `rust_m5` (10t): `[131.72787499999998, 134.887, 138.821208]` (`median = 134.887`, 1-thread `572.933833 ms`, multi-core scaling `4.25x`)
- `rust_mm4` (10t): `[174.429792, 169.991916, 167.023583]` (`median = 169.991916`, 1-thread `668.767083 ms`, multi-core scaling `3.93x`)
- `rust_ms5` (18t): `[85.864333, 87.08420799999999, 83.5335]` (`median = 85.864333`, 1-thread `537.538375 ms`, multi-core scaling `6.26x`)
- `python_m4`: `[18846.145584015176, 18987.339499988593, 20590.482666972093]` (`load_ms = 3.585917060263455`)
- `r_m5`: `[8575.000000000002, 8473, 8479]`
- `stata_mm4`: `[35049.0]`

### Table 2 — Component-by-Component Median Warm Breakdown (`scale.csv`, $n = 43{,}800$, ms)

| Component | `m4` Rust (10t) | `m4` Python | `m4` Speedup | `m5` Rust (10t) | `m5` R 4.6.2 | `m5` Speedup | `mm4` Rust (10t) | `mm4` StataNow 19.5 | `mm4` Speedup | `ms5` Rust (18t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tao_hong_285_hac` | 47.47 | 842.54 | 17.75x | 43.43 | 3,911.00 | 90.05x | 55.63 | 4,055.00 | 72.90x | 24.54 |
| `penalized_spline_reml` | 5.05 | 8.82 | 1.75x | 5.12 | 68.00 | 13.29x | 5.25 | 99.00 | 18.87x | 4.25 |
| `multi_quantile_19` | 67.53 | 16,969.03 | **251.28x** | 62.86 | 1,841.00 | 29.29x | 80.23 | 4,935.00 | 61.51x | 41.48 |
| `cmip6_20_scenarios_kr200` | 25.16 | 1,082.31 | 43.01x | 22.91 | 2,663.00 | **116.23x** | 28.37 | 25,943.00 | **914.60x** | 14.75 |
| `dshw_filter` | 0.48 | 6.31 | 13.21x | 0.52 | 8.00 | 15.26x | 0.46 | 17.00 | 36.58x | 0.49 |

On the 1-year `parity.csv` dataset ($n = 8{,}760$), `benchmarks/results.json` records reference median warm times of `1,252.84 ms` (`python_m4`, cold `1,253.45 ms`, load `0.81 ms`; parity pass `499.74 ms` + `eia_panel` `6.04 ms`), `6,135.00 ms` (`stata_mm4`, 3 warm runs `[6135.0, 6273.0, 6099.0]`, cold `6,084.00 ms`, load `191.00 ms`; parity pass `1,262.00 ms`), and `829 ms` (`r_m5` parity pass), while `engines.rust_parity` is `null` (`primary_rc = 124`).

---

## Mathematical Formulation & Implemented Estimators

Complete matrix dimensions, numerical stability guards, and derivations live in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md). Econometric identification assumptions and empirical guidance live in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md).

### 1. Tao Hong (2014) Vanilla & Recency-Effect Hourly Load (`tao_hong`)

The canonical GEFCom2012/2014 multiple linear regression models hourly electricity load $L_t$ (MW) over $p_{\text{vanilla}} = 285$ columns (intercept $1$, linear trend $1$, month $11$, day-of-week $6$, hour $23$, DOW $\times$ hour $138$, $T^k$ $3$, $T^k \times M$ $33$, $T^k \times H$ $69$):

$$
\begin{aligned}
L_t &= \beta_0 + \beta_{\text{tr}}\,t
+ \sum_{m=2}^{12} \beta_{M,m} M_{t,m}
+ \sum_{d=1}^{6} \beta_{W,d} W_{t,d}
+ \sum_{h=1}^{23} \beta_{H,h} H_{t,h}
+ \sum_{d=1}^{6}\sum_{h=1}^{23} \beta_{WH,d,h} W_{t,d} H_{t,h} \\
&\quad + \sum_{k=1}^{3} \gamma_k T_t^k
+ \sum_{k=1}^{3}\sum_{m=2}^{12} \gamma_{k,m} T_t^k M_{t,m}
+ \sum_{k=1}^{3}\sum_{h=1}^{23} \eta_{k,h} T_t^k H_{t,h} + \varepsilon_t.
\end{aligned}
$$

The Wang, Liu & Hong (2016) recency extension appends lagged hourly temperatures $T_{t-j}$ ($j = 1, \dots, H$) and lagged 24-hour moving averages $\tilde{T}_{t,d} = \frac{1}{24}\sum_{j=24(d-1)+1}^{24d} T_{t-j}$ ($d = 1, \dots, D$) under `FullHourMonth`, `HourOnly`, or `CubicOnly` interaction scopes, with parallel grid search over $(H, D)$. Systems are solved via column-scaled, column-pivoted Householder QR ($X \Pi = Q R$) with exact back-transformation and optional ridge stabilization ($\lambda \ge 0$).

### 2. Penalized Cubic B-Splines, Temperature-Bin FE & HDD/CDD (`spline`)

- **Cubic B-Splines.** Cox-de Boor clamped basis $B_{j,3}(T)$ with `Uniform`, `Quantile` (Hyndman-Fan Type 7), or `Custom` interior knots and `SumToZero` or `AnchorReference` identifiability. Because $B''_{i,3}(t)$ is piecewise linear on each knot interval, two-point Gauss-Legendre quadrature computes the integrated squared second-derivative penalty **exactly**:
  $$\Omega_{ij} = \int_a^b B''_{i,3}(t) B''_{j,3}(t)\,dt = \sum_{s:t_s<t_{s+1}} \frac{t_{s+1}-t_s}{2}\Big[B''_{i,3}(u_-)B''_{j,3}(u_-) + B''_{i,3}(u_+)B''_{j,3}(u_+)\Big].$$
  Second-order Eilers & Marx (1996) difference penalties $P_{\text{diff}} = D_2^\top D_2$ are also supported. Smoothing parameter $\lambda$ minimizes either GCV or Wood (2011) profiled negative log-REML via log-grid search and Brent refinement to $10^{-8}$. Beyond historical support $[a, b]$, `LinearBoundary` provides $C^1$-continuous linear continuation (preserving exact delta-method/HAC linearity) alongside `Clamp`.
- **Deschenes & Greenstone (2011) Temperature Bins.** Supports both high-frequency indicator and aggregated exposure-count specifications with one-way or two-way fixed-effects absorption (closed-form for balanced panels; alternating projections to $10^{-12}$ for unbalanced panels) and exact bipartite connected-component degrees of freedom $\nu = n - p_{\text{slope}} - (G_1 + G_2 - C_{\text{conn}})$.
- **Nonlinear HDD/CDD (Auffhammer & Mansur 2014).** With heating/cooling bases $T_{\text{heat}} \le T_{\text{cool}}$ (default NOAA/EIA $65^\circ\text{F} = 18.333\bar{3}^\circ\text{C}$), $\text{HDD}_t = \max(0, T_{\text{heat}} - T_t)$ and $\text{CDD}_t = \max(0, T_t - T_{\text{cool}})$:
  $$y_t = \beta_0 + \beta_H \text{HDD}_t + \beta_{H2} \text{HDD}_t^2 + \beta_C \text{CDD}_t + \beta_{C2} \text{CDD}_t^2 + Z_t^\top \gamma + \varepsilon_t.$$

### 3. Newey-West HAC, Driscoll-Kraay Panel & Robust Inference (`cov`)

Given scores $s_t = x_t \hat{e}_t$ and bread matrix $H = (X^\top X + \lambda \tilde{P})^{-1}$:
$$\hat{\Omega}_{\text{HAC}} = \hat{\Gamma}_0 + \sum_{\ell=1}^{L_{\max}} w(\ell, b)\left(\hat{\Gamma}_\ell + \hat{\Gamma}_\ell^\top\right), \qquad \hat{V}_{\text{NW}} = c_{\text{dof}} \cdot T \cdot H\,\hat{\Omega}_{\text{HAC}}\,H,$$
supporting **Bartlett**, **Parzen**, and **Andrews (1991) Quadratic Spectral** kernels with fixed, Newey-West (1994) automatic, or Andrews AR(1) plug-in bandwidths and optional finite-sample correction $c_{\text{dof}} = T / (T - r_{\text{eff}})$.

For panel data with cross-sectional score sums $h_t = \sum_{i \in \mathcal{I}_t} x_{it} \hat{e}_{it}$, **Driscoll-Kraay (1998)** applies Bartlett weighting to $\hat{\Omega}_j^{\text{DK}} = \sum_{t=j+1}^T h_t h_{t-j}^\top$, with optional Hoechle (2007) Stata `xtscc` finite-sample adjustment:
$$c_{\text{DK}} = \frac{n - 1}{n - r_{\text{eff}}} \cdot \frac{T}{T - 1}, \qquad \nu_{\text{DK}} = T - 1.$$
White HC0–HC3, one-way and two-way cluster-robust covariance, wild bootstrap, Freedman-Lane permutation tests, joint Wald tests, and exact regularized incomplete-beta Student-$t$ $p$-values are also implemented.

### 4. Double-Seasonal Holt-Winters (`dshw`)

Taylor (2003, 2007) multiplicative and additive recursions for nested intraday ($s_1 = 24\text{h}$) and intraweek ($s_2 = 168\text{h}$) seasonalities with AR(1) residual adjustment:
$$
\begin{aligned}
\tilde{y}_{t|t-1} &= (S_{t-1} + T_{t-1}) D_{t-s_1} W_{t-s_2}, \qquad \hat{y}_{t|t-1} = \tilde{y}_{t|t-1} + \phi\,e_{t-1}^{\text{raw}}, \\
S_t &= \alpha\frac{y_t}{D_{t-s_1} W_{t-s_2}} + (1 - \alpha)(S_{t-1} + T_{t-1}), \qquad T_t = \gamma(S_t - S_{t-1}) + (1 - \gamma)T_{t-1}, \\
D_t &= \delta\frac{y_t}{S_t W_{t-s_2}} + (1 - \delta)D_{t-s_1}, \qquad W_t = \omega\frac{y_t}{S_t D_{t-s_1}} + (1 - \omega)W_{t-s_2},
\end{aligned}
$$
initialized from the first $2 s_2 = 336$ hours and optimized via parallel multi-start Gao-Han (2012) Nelder-Mead simplex with bounded coordinate polish.

### 5. Multi-Quantile Pinball-Loss Forecasting (`quantile`)

For quantile levels $\tau \in \mathcal{Q}$ (default 19 levels $0.05, 0.10, \dots, 0.95$) and check loss $\rho_\tau(u) = u(\tau - \mathbb{I}(u < 0))$:
$$\text{PL}(\tau) = \frac{1}{n}\sum_{t=1}^n \rho_\tau(y_t - \hat{q}_{t,\tau}), \qquad \overline{\text{PL}} = \frac{1}{M}\sum_{m=1}^M \text{PL}(\tau_m), \qquad \widehat{\text{CRPS}} = 2\,\overline{\text{PL}}.$$
Linear quantile programs are solved in parallel across quantiles via the **Portnoy & Koenker (1997) Frisch-Newton Mehrotra predictor-corrector primal-dual interior-point method** (sharing a single scaled full-rank QR basis and OLS warm start across all 19 quantiles), converging to relative duality gap $< 10^{-10}$. Penalized spline-QR uses Huber-smoothed IRLS continuation. Quantile crossings are removed via **Chernozhukov, Fernandez-Val & Galichon (2010)** rearrangement or isotonic PAVA. Winkler scores, empirical coverage, sharpness, and Powell-type `quantile_sandwich_cov` SEs are included.

### 6. CMIP6 Extreme-Heat Stress & Rolling 365-Day Backtest (`climate`, `backtest`)

Applies uniform mean shifts (`SSP1-2.6 +1.5°C`, `SSP2-4.5 +2.5°C`, `SSP5-8.5 +4.0°C`), seasonal-diurnal asymmetric warming, and location-scale upper-tail heatwave amplification $T_t^{(s)} = T_t + \Delta_s + (\kappa_s - 1)\max(0, T_t - T_{\text{hot}})$ (20-scenario preset grid). Reports total energy change $\Delta E^{(s)}$ (MWh, %), peak demand shift $\Delta L_{\max}^{(s)}$ (MW, %), tail quantile shifts $\Delta Q_{0.95}^{(s)}, \Delta Q_{0.99}^{(s)}$, and capacity exceedance hours $N_{\text{exc}}^{(s)}$ with uncertainty from analytical HAC delta method, Krinsky-Robb HAC draws, or Politis-Romano (1992) circular moving-block bootstrap. `backtest` executes expanding or sliding rolling 365-day forecast evaluations in parallel with **Diebold-Mariano (1995) / Harvey-Leybourne-Newbold (1997)** tests (`metrics`).

---

## Quick Start

### Build (Zero External Dependencies)

```bash
cargo build --release --workspace
# Compiled CLI binary: target/release/loadfcst
```

### CLI Commands

```bash
# Self-contained synthetic demonstration
./target/release/loadfcst demo

# Full estimation suite on hourly, daily, or EIA panel CSV
./target/release/loadfcst estimate --input benchmarks/data/parity.csv --output out/estimate.json --threads 0

# Emit machine-readable parity JSON
./target/release/loadfcst parity --input benchmarks/data/parity.csv --output out/parity.json

# Cold + warm multi-core timing benchmark
./target/release/loadfcst bench --input benchmarks/data/scale.csv --runs 3 --threads 0 --output out/bench.json
```

Single-estimator subcommands: `info`, `tao-hong`, `spline`, `temp-bins`, `hdd-cdd`, `dshw`, `quantile`, `climate-stress`, and `backtest`. Run `./target/release/loadfcst help` for flags.

### Rust Library API Example

```rust
use loadfcst_core::calendar::{cdd, hdd, STANDARD_DEGREE_DAY_BASE_C};
use loadfcst_core::climate::{
    run_climate_stress_test, StressResponseModel, StressTestConfig,
};
use loadfcst_core::linalg::Matrix;
use loadfcst_core::quantile::{QuantileConfig, QuantileModel};
use loadfcst_core::rng::{generate_synthetic_hourly_series, SyntheticLoadConfig};
use loadfcst_core::spline::{fit_penalized_spline, PenalizedSplineConfig};
use loadfcst_core::tao_hong::{TaoHongConfig, TaoHongModel};
use loadfcst_core::Result;

fn main() -> Result<()> {
    // Load CSV via loadfcst_core::io::load_hourly_csv(path) or generate deterministically:
    let series = generate_synthetic_hourly_series(&SyntheticLoadConfig::default())?;
    let records = &series.records;
    let y: Vec<f64> = records.iter().map(|r| r.load_mw).collect();
    let temps: Vec<f64> = records.iter().map(|r| r.temp_c).collect();

    // 1. Tao Hong (2014) 285-column hourly load benchmark + Newey-West HAC
    let th_fit = TaoHongModel::fit(records, &TaoHongConfig::default())?;
    println!("Tao Hong R^2={:.6}, MAPE={:.3}%", th_fit.ols.r_squared, th_fit.in_sample_metrics.mape_pct);

    // 2. Penalized cubic B-spline temperature response (exact integrated f''^2 penalty + REML)
    let sp_fit = fit_penalized_spline(&y, &temps, None, &PenalizedSplineConfig::default())?;
    println!("Spline lambda={:.4}, EDF={:.3}", sp_fit.lambda, sp_fit.edf_total);

    // 3. Multi-quantile Pinball-Loss (19 quantiles q=0.05..=0.95) on quadratic HDD/CDD
    let mut rows = Vec::with_capacity(temps.len() * 5);
    for &t in &temps {
        let h = hdd(t, STANDARD_DEGREE_DAY_BASE_C);
        let c = cdd(t, STANDARD_DEGREE_DAY_BASE_C);
        rows.extend_from_slice(&[1.0, h, h * h, c, c * c]);
    }
    let x_hdd = Matrix::from_row_major(temps.len(), 5, rows)?;
    let q_fit = QuantileModel::fit_multi(&x_hdd, &y, None, &QuantileConfig::default())?;
    println!("Mean Pinball Loss (19q)={:.4}", q_fit.in_sample_pinball.mean_pinball_loss);

    // 4. CMIP6 core stress projections (+1.5C / +2.5C / +4.0C)
    let stress = run_climate_stress_test(
        records,
        StressResponseModel::PenalizedSpline(&sp_fit),
        &StressTestConfig::default(),
    )?;
    for imp in &stress.impacts {
        println!("{}: dPeak={:+.1} MW ({:+.2}%)", imp.scenario_name, imp.delta_peak_mw.estimate, imp.delta_peak_pct.estimate);
    }
    Ok(())
}
```

### Foreign-Language Wrappers (Python, R, Stata)

Zero-extra-crate wrappers under `wrappers/` invoke the compiled `loadfcst` binary directly:
- **Python ([`wrappers/python/loadfcst_py.py`](wrappers/python/loadfcst_py.py)):** stdlib + `numpy`; accepts CSV paths, DataFrames, or column dicts and returns `float64` NumPy arrays.
- **R ([`wrappers/r/loadfcst.R`](wrappers/r/loadfcst.R)):** marshals `data.frame` / `data.table` inputs via `data.table::fwrite()` and parses JSON in pure base R.
- **Stata ([`wrappers/stata/loadfcst.ado`](wrappers/stata/loadfcst.ado)):** zero SSC dependencies; exports active data, invokes `loadfcst`, parses JSON in Mata, and writes `e()` / `r()` results.

---

## Numerical Parity & Verification

### Table 3 — Cross-Engine `scale.csv` ($n = 43{,}800$) Estimate Parity vs `rust_m4` (`benchmarks/results.json`)

| Engine | Fixed-Model Max Abs Diff | Fixed-Model Max Rel Diff | All 8 Metrics Max Abs Diff (Field) | All 8 Metrics Max Rel Diff (Field) |
|---|---:|---:|---|---|
| `rust_m5` (Apple Silicon, 10t) | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `rust_mm4` (Apple Silicon, 10t) | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `rust_ms5` (Apple Silicon, 18t) | `0.00e+00` | `0.00e+00` | `1.55e-03` (`cmip6_max_delta_peak_mw`) | `3.35e-06` (`spline_lambda`) |
| `python_m4` (Python 3.12 / SciPy 1.18) | `2.49e-13` (`tao_hong_mape_pct`) | `1.70e-13` (`tao_hong_mape_pct`) | `2.94e-04` (`cmip6_max_delta_peak_mw`) | `6.34e-07` (`spline_lambda`) |
| `r_m5` (R 4.6.2) | `1.14e-13` (`tao_hong_rmse_mw`) | `6.06e-16` (`tao_hong_mape_pct`) | `3.39e-04` (`cmip6_max_delta_peak_mw`) | `7.32e-07` (`spline_lambda`) |
| `stata_mm4` (StataNow 19.5 SE) | `5.33e-15` (`tao_hong_mape_pct`) | `3.63e-15` (`tao_hong_mape_pct`) | `3.20e-05` (`cmip6_max_delta_peak_mw`) | `6.91e-08` (`spline_lambda`) |

*Fixed-model metrics* are `tao_hong_r_squared` (`0.9910084152744789`), `tao_hong_rmse_mw` (`253.8085217729974`), `tao_hong_mape_pct` (`1.466505335984672`), and `dshw_mape_pct` (`1.4662625547045507`). On `mean_pinball_loss_19q`, `rust_m4`, `rust_m5`, `rust_mm4`, `rust_ms5`, and `stata_mm4` match identically to `625.1830375142134`, `python_m4` matches to `2.59e-11` (`4.15e-14` rel), and `r_m5` matches to `2.02e-07` (`3.23e-10` rel). The remaining fields depend on 1D Brent REML optimization of `spline_lambda` (tolerance `1e-8` in $\log_{10}\lambda$), where small stopping differences propagate to `spline_edf` (`<= 1.68e-07` rel) and `cmip6_max_delta_peak_mw` (`<= 2.10e-07` rel).

### Table 4 — Fixed-Hyperparameter Parity Across Reference Engines (`benchmarks/results.json`)

| Estimator Block (`parity.csv` $n=8{,}760$ / Real EIA Panel $n=250$) | Python vs R 4.6.2 Max Abs (Max Rel) | Python vs StataNow 19.5 SE Max Abs (Max Rel) |
|---|---|---|
| `tao_hong_vanilla` (285 cols, OLS/HC1/HAC $L=24$) | `1.67e-06` (`rss`) / `3.90e-10` (`mbe`) | `3.22e-07` / `3.41e-10` (`std_errors_hac_bartlett_l24`) |
| `penalized_spline_fixed` ($\lambda = 10$) | `7.63e-05` (`rss`) / `7.57e-14` (`std_errors_hac_l24`) | `4.36e-11` / `9.29e-14` (`std_errors_hac_l24`) |
| `hdd_cdd_quadratic` (OLS/HC1/HAC $L=24$) | `1.07e-04` (`rss`) / `2.89e-13` (`std_errors_hc1`) | `3.54e-09` (`coefficients`) / `5.83e-12` (`coefficients`) |
| `temperature_bins` (OLS/HAC $L=24$) | `6.10e-05` (`rss`) / `4.85e-13` (`coefficients`) | `2.42e-09` (`coefficients`) / `1.45e-12` (`coefficients`) |
| `multi_quantile_pinball` (7 quantiles) | `6.20e-09` / `2.45e-11` (`quantiles[0].coefficients`) | `1.62e-10` / `1.70e-12` (`quantiles[5].coefficients`) |
| `dshw_fixed` (24h + 168h filter + 24h forecast) | `2.38e-07` (`sse`) / `8.92e-16` (`forecast_24h`) | `1.09e-11` / `8.92e-16` (`forecast_24h`) |
| `cmip6_point_stress` (`+1.5/+2.5/+4.0°C`) | `5.81e-07` (`baseline_energy_mwh`) / `1.68e-14` (`delta_q95_mw`) | `2.38e-07` (`baseline_energy_mwh`) / `9.02e-15` (`delta_peak_mw`) |
| Real EIA Panel (`eia_state_monthly_panel_real.csv`, $n=250$) | — | `4.98e-11` (`qr.0.90.beta`) / `1.49e-11` (`beta_ols`) |

Stata's built-in commands (`regress`, `newey`, `qreg`) recorded in `stata_mm4.stata_builtin_checks` match within `9.32e-12` (`newey` HDD/CDD), `1.80e-12` (`qreg` vs IPM), and `8.90e-13`–`1.49e-11` on the real EIA panel; on the ill-conditioned 285-column cubic Tao Hong design, Stata's unscaled `regress` drifted to `7.09e-07` max relative difference on coefficients (`1.62e-04` OLS SE, `3.10e-04` HC1 SE) relative to column-scaled pivoted QR.

**Direct Rust vs Python Parity Gate ([`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), `b1`, relative-scaled tolerance `1e-9`).** Separate from `results.json`, `benchmarks/compare_parity.py` verified **302 / 302 fields PASS**:
- `parity.csv` ($n = 8{,}760$): 138/138 PASS — `max_rel_diff = 3.19e-10` (`tao_hong_vanilla.std_errors_hac_bartlett_l24`), raw `max_abs_diff = 2.29e-05` (`hdd_cdd_quadratic.rss`).
- `scale.csv` ($n = 43{,}800$): 138/138 PASS — `max_rel_diff = 1.78e-10` (`tao_hong_vanilla.std_errors_hac_bartlett_l24`), raw `max_abs_diff = 3.05e-05` (`penalized_spline_fixed.rss`).
- Real EIA panel ($n = 250$): 26/26 PASS — `max_rel_diff = 9.54e-12` (`qr.0.90.beta`), raw `max_abs_diff = 4.99e-11` (`qr.0.90.beta`).

### Empirical Data Provenance & Results

Documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) and [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) (reproducible via [`examples/real_data_analysis.py`](examples/real_data_analysis.py)):
- **Real U.S. EIA Form 923 + Form 860 State-Month Panel** ([`benchmarks/data/eia_state_monthly_panel_real.csv`](benchmarks/data/eia_state_monthly_panel_real.csv), 17,417 bytes, $N = 50$ states $\times$ $T = 5$ months of 2026 $= 250$ rows): monthly net generation (`netgen_mwh`), electric fuel input (`elec_mmbtu`), operable summer/winter capacity, summer ambient thermal derate, and generator counts.
- **Real U.S. EIA Form 860 Thermal Generator Microdata** ([`crates/loadfcst-core/tests/fixtures/eia_form860_thermal_units_real.csv`](crates/loadfcst-core/tests/fixtures/eia_form860_thermal_units_real.csv), 24,153 bytes, 500 operable generators across 24 states).
- **Hourly Parity & Scale Benchmarks:** Because `noaa_eia_load_temp.csv` was not present in `$REAL_DATA_DIR` on this host, `parity.csv` ($n = 8{,}760$) and `scale.csv` ($n = 43{,}800$) are generated deterministically by [`benchmarks/generate_data.py`](benchmarks/generate_data.py) (`seed = 42`).

### Running Local Verification

```bash
# Full local CI gate: zero .github/workflows check, rustfmt, clippy -D warnings, release tests
bash scripts/verify.sh

# Rust vs Python parity and speedup comparator
python3 benchmarks/compare_parity.py --output benchmarks/parity_summary.json

# PhD Monte Carlo & empirical replication walkthrough
cargo run --release --example phd_replication
```

---

## Honest Limitations & Engineering Notes

- **Missing host entries in `benchmarks/results.json`.** `engines.rust_b1`, `engines.rust_parity`, and `engines.python_b1` are `null` in `benchmarks/results.json` because `diagnostics.primary_rc` returned `124` (timeout during primary `b1` aggregation). Local `b1` Rust vs Python timing and parity are documented separately via [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json). No `docs/AUDIT_REPORT.md` file exists in this repository snapshot.
- **Where pure Rust wins most.** On `scale.csv` ($n = 43{,}800$), Rust beats all reference engines across every component in `benchmarks/results.json`, led by parallel and loop-heavy workloads: `cmip6_20_scenarios_kr200` (**914.60x** vs Stata on `mm4`, **116.23x** vs R on `m5`, **43.01x** vs Python on `m4`), `multi_quantile_19` (**251.28x** vs Python on `m4`, **61.51x** vs Stata on `mm4`, **29.29x** vs R on `m5`), `tao_hong_285_hac` (**90.05x** vs R, **72.90x** vs Stata, **17.75x** vs Python), and `dshw_filter` (**36.58x** vs Stata, **15.26x** vs R, **13.21x** vs Python). On small-matrix `penalized_spline_reml` ($p \approx 10$), Rust's lead is narrower (**1.75x** vs Python on `m4`, `5.05 ms` vs `8.82 ms`) because BLAS/LAPACK dispatch overhead is small relative to `X'X` accumulation.
- **Single-core vs multi-core scaling.** `std::thread::scope` parallelizes across quantiles, CMIP6 scenarios, Krinsky-Robb/bootstrap draws, rolling backtest folds, recency $(H, D)$ candidates, and blocked $X^\top X$/HAC lag accumulations. In `benchmarks/results.json`, Rust scales from `603.71 ms` (1t) to `144.78 ms` (10t, **4.17x**) on `m4`, `572.93 ms` to `134.89 ms` (10t, **4.25x**) on `m5`, `668.77 ms` to `169.99 ms` (10t, **3.93x**) on `mm4`, and `537.54 ms` to `85.86 ms` (18t, **6.26x**) on `ms5`. By contrast, a single DSHW filter pass is a sequential $O(n)$ recurrence (parallelism applies across Nelder-Mead multi-starts).
- **REML optimizer sensitivity.** Fixed-hyperparameter parity holds within `<= 3.90e-10` relative across Python, R, and Stata in `results.json` (`<= 3.19e-10` Rust vs Python in `parity_summary.json`). For unconstrained `spline_lambda` optimization (`1e-8` Brent stopping tolerance in $\log_{10}\lambda$), small stopping differences (`<= 3.35e-06` rel on `rust_ms5`, `<= 7.32e-07` rel across Python/R/Stata) propagate to `spline_edf` (`<= 1.68e-07` rel) and `cmip6_max_delta_peak_mw` (`<= 2.10e-07` rel).
- **Climate extrapolation and panel caveats.** CMIP6 warming projections beyond historical $\max_t T_t$ use `LinearBoundary` $C^1$ continuation (or `Clamp`), holding building stocks and air-conditioning penetration fixed. For very short panels (such as EIA $T = 5$), Driscoll-Kraay SEs can severely understate sampling variance relative to state-clustered SEs (see [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md)).
- **Memory of recency lags and zero-load MAPE.** Tao Hong `FullHourMonth` recency expansion adds $105(H + D)$ dense columns ($O(n_{\text{eff}} p)$ memory, $O(n_{\text{eff}} p^2)$ QR time); use `HourOnly` or `CubicOnly` for large lag horizons. `mape_pct` returns `LoadfcstError::DivisionByZero` if any $|y_t| \le \varepsilon_{\text{mach}}$; use `smape_pct` for zero-crossing net-load series.

---

## Academic Citations

1. **Hong, T., Pinson, P., & Fan, S. (2014).** Global Energy Forecasting Competition 2012. *International Journal of Forecasting*, 30(2), 357–363.
2. **Wang, P., Liu, B., & Hong, T. (2016).** Electric load forecasting with recency effect: A big data approach. *International Journal of Forecasting*, 32(3), 585–597.
3. **Auffhammer, M., & Mansur, E. T. (2014).** Measuring climatic impacts on energy consumption: A review of the empirical literature. *Energy Economics*, 46, 522–530.
4. **Auffhammer, M., Baylis, P., & Hausman, C. H. (2017).** Climate change is projected to have severe impacts on the frequency and intensity of peak electricity demand across the United States. *PNAS*, 114(8), 1886–1891.
5. **Deschenes, O., & Greenstone, M. (2011).** Climate change, mortality, and adaptation: Evidence from annual fluctuations in weather in the US. *American Economic Journal: Applied Economics*, 3(4), 152–185.
6. **Taylor, J. W. (2003).** Short-term electricity demand forecasting using double seasonal exponential smoothing. *Journal of the Operational Research Society*, 54(8), 799–805.
7. **Taylor, J. W., & McSharry, P. E. (2007).** Short-term load forecasting methods: An evaluation based on European data. *IEEE Transactions on Power Systems*, 22(4), 2213–2219.
8. **Newey, W. K., & West, K. D. (1987).** A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
9. **Newey, W. K., & West, K. D. (1994).** Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4), 631–653.
10. **Andrews, D. W. K. (1991).** Heteroskedasticity and autocorrelation consistent covariance matrix estimation. *Econometrica*, 59(3), 817–858.
11. **Driscoll, J. C., & Kraay, A. C. (1998).** Consistent covariance matrix estimation with spatially dependent panel data. *Review of Economics and Statistics*, 80(4), 549–560.
12. **Hoechle, D. (2007).** Robust standard errors for panel regressions with cross-sectional dependence. *The Stata Journal*, 7(3), 281–312.
13. **Koenker, R., & Bassett, G. (1978).** Regression quantiles. *Econometrica*, 46(1), 33–50.
14. **Portnoy, S., & Koenker, R. (1997).** The Gaussian hare and the Laplacian tortoise: Computability of squared-error versus absolute-error estimators. *Statistical Science*, 12(4), 279–300.
15. **Chernozhukov, V., Fernandez-Val, I., & Galichon, A. (2010).** Quantile and probability curves without crossing. *Econometrica*, 78(3), 1093–1125.
16. **Eilers, P. H. C., & Marx, B. D. (1996).** Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2), 89–121.
17. **Wood, S. N. (2011).** Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric generalized linear models. *JRSS: Series B*, 73(1), 3–36.
18. **Politis, D. N., & Romano, J. P. (1992).** A circular block-resampling procedure for stationary data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270.
19. **Diebold, F. X., & Mariano, R. S. (1995).** Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
20. **Harvey, D., Leybourne, S., & Newbold, P. (1997).** Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.

---

## License

MIT — see [`LICENSE`](LICENSE).
