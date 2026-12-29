# loadfcst-rs

Electricity load forecasting and climate-damage temperature-response econometrics in **pure base Rust** (zero external dependencies).

`loadfcst-rs` implements the core empirical toolkit of modern energy and climate econometrics across two workspace crates—`crates/loadfcst-core` (library) and `crates/loadfcst-cli` (binary `loadfcst`)—with zero third-party crates, `#![forbid(unsafe_code)]`, and multi-core parallelism built exclusively on `std::thread::scope`.

- **Core crate dependencies:** `[dependencies]` is empty in [`crates/loadfcst-core/Cargo.toml`](crates/loadfcst-core/Cargo.toml).
- **CLI crate dependencies:** path dependency on `loadfcst-core` only ([`crates/loadfcst-cli/Cargo.toml`](crates/loadfcst-cli/Cargo.toml)); CLI argument parsing, CSV streaming, and JSON serialization are implemented in `std`.
- **Error discipline:** zero `.unwrap()` / `.expect()` calls in `crates/loadfcst-core/src/`; all fallible paths return `Result<T, LoadfcstError>`.
- **Codebase size:** 18,829 lines across `crates/loadfcst-core/src/` (14 modules) and `crates/loadfcst-cli/src/main.rs`.
- **Local verification:** zero `.github/workflows/` files; all formatting, lint, and release tests run locally via [`scripts/verify.sh`](scripts/verify.sh).

## What Problem This Solves

Applied electricity-demand forecasting and climate-damage valuation routinely combine five numerically demanding operations on the same multi-year hourly series ($n = 43{,}800$ hours = 5 years):

1. **High-dimensional interaction OLS with HAC inference.** Tao Hong's (2014) GEFCom benchmark carries $p = 285$ calendar/temperature interaction columns (and exceeds $1{,}000$ columns with Wang, Liu & Hong 2016 recency lags). Computing pivoted QR estimates alongside lag-$L$ Newey-West HAC covariance requires $O(n p^2 + L T p^2)$ flops with careful column scaling to avoid Vandermonde ill-conditioning in $T^3$.
2. **Smooth penalized temperature-response estimation.** Cubic B-splines with integrated squared second-derivative penalties require exact quadrature of $\Omega_{ij} = \int_a^b B''_i(t) B''_j(t)\,dt$ and repeated REML/GCV solves over smoothing parameter $\lambda$.
3. **Multi-quantile Pinball-Loss regression.** Fitting a 19-quantile fan ($q = 0.05, 0.10, \dots, 0.95$) solves 19 independent primal-dual linear programs. In interpreted Python/R/Stata workflows, sequential LP loops dominate total runtime.
4. **Counterfactual CMIP6 extreme-heat stress projections.** Propagating 20 warming pathways ($+0.5^\circ\text{C}$ to $+5.0^\circ\text{C}$, seasonal-diurnal shifts, and upper-tail heatwave stretches) through fitted nonlinear models with 200 Krinsky-Robb HAC draws or circular moving-block bootstraps compounds memory footprint (801–1,140 MB peak RSS in Python).
5. **Rolling 365-day backtests and panel climate regressions.** Daily expanding/sliding forecast evaluation and two-way fixed-effects temperature-bin estimation with Driscoll-Kraay (1998) standard errors multiply wall-clock cost across folds.

**Why zero-dependency pure Rust matters for researchers.** Scientific Python, R, and Stata stacks depend on evolving C/Fortran BLAS/LAPACK binaries, interpreter versions, and platform-specific package builds that drift over time and complicate archival replication. A zero-dependency Rust crate compiles offline in seconds on any machine with `rustc`/`cargo`, eliminates external ABI drift, enforces deterministic `Xoshiro256PlusPlus`/`SplitMix64` RNG streams, and keeps every solver, kernel weight, and finite-sample degrees-of-freedom (DOF) adjustment auditable in plain source code.

---

## Live Measured Benchmarks

All figures in Tables 1 and 2 come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T10:39:30Z`, primary host `b1`). No numbers are extrapolated or estimated.

**Workload (`benchmarks/data/scale.csv`, $n = 43{,}800$ hourly observations = 5 years).** Every engine executes the same five-component pipeline:

1. `tao_hong_285_hac` — Tao Hong (2014) 285-column hourly load QR + Newey-West Bartlett HAC ($L = 24$, finite-sample DOF).
2. `penalized_spline_reml` — Penalized cubic B-spline (8 quantile interior knots, exact integrated $f''^2$ penalty $\Omega$, REML smoothing) + Newey-West HAC ($L = 24$).
3. `multi_quantile_19` — 19-quantile Pinball-Loss regression ($q = 0.05 \dots 0.95$) on quadratic HDD/CDD via Frisch-Newton primal-dual IPM (`tol = 1e-10`).
4. `cmip6_20_scenarios_kr200` — 20-scenario CMIP6 extreme-heat stress grid (`+0.5°C` to `+5.0°C`) with 200 Krinsky-Robb HAC draws.
5. `dshw_filter` — Double-Seasonal Holt-Winters ($24\text{h} + 168\text{h}$) multiplicative filter pass.

### Table 1 — Same-Host End-to-End Fleet Comparison (`scale.csv`, $n = 43{,}800$)

| Host & Hardware | Reference Engine | Ref Cold (ms) | Ref Median Warm (ms) | Rust Threads | Rust Load (ms) | Rust Cold (ms) | Rust Median Warm (ms) | Same-Host Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`m4`** (macOS 27.3.1 arm64, Apple M4) | Python 3.12.13 (NumPy 2.6.0, SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0) — 3 warm runs, peak RSS 1,139.61 MB | 18,482.21 | 18,684.58 | 10 | 18.46 | 704.36 | **707.16** | **26.42x** |
| **`m5`** (macOS arm64, Apple M5) | R 4.6.2 (`data.table 1.18.6.1`, `sandwich 3.1.3`, `splines 4.6.2`) — 3 runs | — | 8,541.00 | 10 | 19.77 | 633.08 | **618.62** | **13.81x** |
| **`mm4`** (macOS arm64, Mac Mini M4) | StataNow 19.5 SE — 1 warm run (`load_ms = 58.00`)\* | 35,261.00 | 34,762.00 | 10 | 41.73 | 861.66 | **850.39** | **40.88x** |
| **`ms5`** (macOS arm64, Apple Silicon) | *(Rust-only scaling node; no reference engine run)* | — | — | 18 | 13.67 | 426.89 | **416.74** | — |
| **`b1`** (Linux 6.8.0 x86_64, AMD Ryzen 7 6800H) | Python 3.12.3 (NumPy 2.6.0, SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0) — 3 warm runs, peak RSS 801.05 MB | 24,311.80 | 24,126.01 | — | — | — | *`null` in `results.json`*\*\* | — |

\* *Stata scale note (verbatim from `benchmarks/results.json`):* `"Capped at 1 warm scale iteration (cold pass exceeded 12s threshold to stay within 60s timeout)"`.
\*\* *Honesty note:* In `benchmarks/results.json`, both `engines.rust_b1` and `engines.rust_parity` are `null` because the fleet aggregator snapshot did not capture the `b1` Rust runs. A separate local run of `benchmarks/compare_parity.py` on `b1` (16 threads, saved in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)) measured Rust `249.91 ms` vs Python `2,165.09 ms` (**8.66x**) on `parity.csv` ($n = 8{,}760$) and Rust `1,689.82 ms` vs Python `26,126.66 ms` (**15.46x**) on `scale.csv` ($n = 43{,}800$).

Warm run vectors recorded in `benchmarks/results.json` (`scale.csv`, ms):
- `rust_m4`: `[700.66, 707.16, 717.15]`
- `rust_m5`: `[618.62, 616.27, 625.77]`
- `rust_mm4`: `[900.64, 828.61, 850.39]`
- `rust_ms5`: `[420.56, 416.74, 404.02]`
- `python_m4`: `[18635.57, 18684.58, 18727.11]`
- `python_b1`: `[24233.21, 24078.81, 24126.01]`
- `r_m5`: `[8541.00, 8517.00, 8556.00]`
- `stata_mm4`: `[34762.00]`

### Table 2 — Component-by-Component Median Warm Breakdown (`scale.csv`, $n = 43{,}800$, ms)

| Component | `m4` Rust (10t) | `m4` Python | `m4` Speedup | `m5` Rust (10t) | `m5` R 4.6.2 | `m5` Speedup | `mm4` Rust (10t) | `mm4` StataNow 19.5 | `mm4` Speedup | `ms5` Rust (18t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tao_hong_285_hac` | 377.06 | 835.43 | 2.22x | 351.68 | 3,916.00 | 11.14x | 439.06 | 4,073.00 | 9.28x | 230.00 |
| `penalized_spline_reml` | 19.98 | 8.85 | **0.44x** | 18.02 | 66.00 | 3.66x | 24.36 | 111.00 | 4.56x | 12.07 |
| `multi_quantile_19` | 139.50 | 16,770.14 | **120.21x** | 104.44 | 1,848.00 | 17.69x | 166.91 | 4,917.00 | 29.46x | 78.40 |
| `cmip6_20_scenarios_kr200` | 167.88 | 1,063.88 | 6.34x | 144.86 | 2,684.00 | 18.53x | 200.39 | 25,644.00 | **127.97x** | 94.58 |
| `dshw_filter` | 0.50 | 6.22 | 12.56x | 0.62 | 8.00 | 12.81x | 0.47 | 17.00 | 36.41x | 0.56 |

On the 1-year `parity.csv` dataset ($n = 8{,}760$), `benchmarks/results.json` records reference median warm times of `1,230.43 ms` (`python_m4`, cold `1,231.15 ms`, parity pass `488.78 ms`), `1,994.56 ms` (`python_b1`, cold `1,981.84 ms`, parity pass `794.80 ms`), `6,100.00 ms` (`stata_mm4`, 3 warm runs `[6100.00, 6107.00, 6052.00]`, cold `6,126.00 ms`, parity pass `1,322.00 ms`), and `857.00 ms` (`r_m5`, parity pass).

---

## Mathematical Formulation & Implemented Estimators

Complete matrix dimensions, stability guards, and derivations live in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Tao Hong (2014) Vanilla & Recency-Effect Hourly Load (`tao_hong`)

The canonical GEFCom2012/2014 regression models hourly electricity load $L_t$ (MW) over $p_{\text{vanilla}} = 285$ columns (intercept $1$, trend $1$, month $11$, day-of-week $6$, hour $23$, DOW$\times$hour $138$, $T^k$ $3$, $T^k \times M$ $33$, $T^k \times H$ $69$):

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

- **Cubic B-Splines.** Cox-de Boor clamped basis $B_{j,3}(T)$ with `Uniform`, `Quantile` (Hyndman-Fan Type 7), or `Custom` interior knots and `SumToZero` or `AnchorReference` identifiability. Because $B''_{i,3}(t)$ is piecewise linear on each knot interval, two-point Gauss-Legendre quadrature computes the exact integrated squared second-derivative penalty:
  $$\Omega_{ij} = \int_a^b B''_{i,3}(t) B''_{j,3}(t)\,dt = \sum_{s:t_s<t_{s+1}} \frac{t_{s+1}-t_s}{2}\Big[B''_{i,3}(u_-)B''_{j,3}(u_-) + B''_{i,3}(u_+)B''_{j,3}(u_+)\Big].$$
  Second-order Eilers-Marx difference penalties $P_{\text{diff}} = D_2^\top D_2$ are also supported. Smoothing parameter $\lambda$ minimizes either GCV or Wood (2011) profiled negative log-REML via log-grid search + Brent refinement. Beyond historical support $[a, b]$, `LinearBoundary` provides $C^1$-continuous linear continuation (preserving exact delta-method/HAC linearity) alongside `Clamp`.
- **Deschenes & Greenstone (2011) Temperature Bins.** Supports both high-frequency indicator and aggregated exposure-count specifications with one-way or two-way fixed-effects absorption (closed-form for balanced panels; alternating projections to $10^{-12}$ for unbalanced panels) and exact bipartite connected-component degrees of freedom $\nu = n - p_{\text{slope}} - (G_1 + G_2 - C_{\text{conn}})$.
- **Nonlinear HDD/CDD (Auffhammer & Mansur 2014).** With heating/cooling bases $T_{\text{heat}} \le T_{\text{cool}}$ (default NOAA/EIA $65^\circ\text{F} = 18.333\bar{3}^\circ\text{C}$), $\text{HDD}_t = \max(0, T_{\text{heat}} - T_t)$ and $\text{CDD}_t = \max(0, T_t - T_{\text{cool}})$:
  $$y_t = \beta_0 + \beta_H \text{HDD}_t + \beta_{H2} \text{HDD}_t^2 + \beta_C \text{CDD}_t + \beta_{C2} \text{CDD}_t^2 + Z_t^\top \gamma + \varepsilon_t.$$

### 3. Newey-West HAC, Driscoll-Kraay Panel & Robust Inference (`cov`)

Given scores $s_t = x_t \hat{e}_t$ and bread matrix $H = (X^\top X + \lambda \tilde{P})^{-1}$:
$$\hat{\Omega}_{\text{HAC}} = \hat{\Gamma}_0 + \sum_{\ell=1}^{L_{\max}} w(\ell, b)\left(\hat{\Gamma}_\ell + \hat{\Gamma}_\ell^\top\right), \qquad \hat{V}_{\text{NW}} = c_{\text{dof}} \cdot T \cdot H\,\hat{\Omega}_{\text{HAC}}\,H,$$
supporting **Bartlett**, **Parzen**, and **Andrews (1991) Quadratic Spectral** kernels with fixed, Newey-West (1994) automatic, or Andrews AR(1) plug-in bandwidths and optional finite-sample correction $c_{\text{dof}} = T / (T - r_{\text{eff}})$.

For panel data with cross-sectional score sums $h_t = \sum_{i \in \mathcal{I}_t} x_{it} \hat{e}_{it}$, **Driscoll-Kraay (1998)** applies Bartlett weighting to $\hat{\Omega}_j^{\text{DK}} = \sum_{t=j+1}^T h_t h_{t-j}^\top$, with optional Hoechle (2007) Stata `xtscc` finite-sample adjustment:
$$c_{\text{DK}} = \frac{n - 1}{n - r_{\text{eff}}} \cdot \frac{T}{T - 1}, \qquad \nu_{\text{DK}} = T - 1.$$
Also implemented: White HC0–HC3, one-way and two-way cluster-robust covariance, wild bootstrap, Freedman-Lane permutation tests, joint Wald tests, and exact regularized incomplete-beta Student-$t$ $p$-values.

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
Linear quantile programs are solved in parallel across quantiles via the **Portnoy & Koenker (1997) Frisch-Newton Mehrotra predictor-corrector primal-dual interior-point method** (sharing a single scaled full-rank QR basis and OLS warm start across all 19 quantiles), converging to relative duality gap $< 10^{-10}$. Penalized spline-QR uses Huber-smoothed IRLS with continuation. Quantile crossings are removed via **Chernozhukov, Fernandez-Val & Galichon (2010)** rearrangement or isotonic PAVA. Winkler scores, empirical coverage, and sharpness are included.

### 6. CMIP6 Extreme-Heat Stress & Rolling 365-Day Backtest (`climate`, `backtest`)

Applies uniform mean shifts (`SSP1-2.6 +1.5°C`, `SSP2-4.5 +2.5°C`, `SSP5-8.5 +4.0°C`), seasonal-diurnal asymmetric warming, and location-scale upper-tail heatwave amplification $T_t^{(s)} = T_t + \Delta_s + (\kappa_s - 1)\max(0, T_t - T_{\text{hot}})$ (20-scenario preset grid). Reports total energy change $\Delta E^{(s)}$ (MWh, %), peak demand shift $\Delta L_{\max}^{(s)}$ (MW, %), tail quantile shifts $\Delta Q_{0.95}^{(s)}, \Delta Q_{0.99}^{(s)}$, and capacity exceedance hours $N_{\text{exc}}^{(s)}$ with uncertainty from analytical HAC delta method, Krinsky-Robb HAC draws, or Politis-Romano (1992) circular moving-block bootstrap. `backtest` executes expanding or sliding rolling 365-day forecast evaluations in parallel with **Diebold-Mariano (1995) / Harvey-Leybourne-Newbold (1997)** tests (`metrics`).

---

## Quick Start

### Build (Zero External Dependencies)

```bash
cargo build --release --workspace
# Binary: target/release/loadfcst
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

Direct single-estimator subcommands: `info`, `tao-hong`, `spline`, `temp-bins`, `hdd-cdd`, `dshw`, `quantile`, `climate-stress`, and `backtest`. Run `./target/release/loadfcst help` for options.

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
    // Load real CSV via loadfcst_core::io::load_hourly_csv(path) or generate deterministically:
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

Zero-extra-crate wrappers under `wrappers/` call the compiled `loadfcst` binary (`crates/loadfcst-cli`) directly with automatic temporary CSV/JSON marshaling. Each wrapper locates `loadfcst` via an explicit path argument, `LOADFCST_BIN`, `CARGO_TARGET_DIR`, repository `target/{release,debug}/loadfcst`, or `PATH` (build once with `cargo build --release --workspace`).

- **Python ([`wrappers/python/loadfcst_py.py`](wrappers/python/loadfcst_py.py))** — stdlib + `numpy` only (duck-types pandas/polars DataFrames, column dicts, structured NumPy arrays, or CSV paths); returns `numpy.ndarray` (`float64`) for numeric vectors and includes runnable doctests.
  ```python
  import sys
  sys.path.insert(0, "wrappers/python")
  import loadfcst_py as lf

  res = lf.estimate("benchmarks/data/parity.csv", threads=4)
  beta_th = res["tao_hong"]["coefficients"]          # np.ndarray, shape (285,)
  se_hac = res["tao_hong"]["std_errors_hac"]         # np.ndarray, shape (285,)
  curve = lf.table_to_arrays(res["penalized_spline"]["response_curve"])
  ```
  Run doctests and example: `python3 -m doctest -v wrappers/python/loadfcst_py.py && python3 wrappers/python/loadfcst_py.py`.

- **R ([`wrappers/r/loadfcst.R`](wrappers/r/loadfcst.R))** — marshals `data.frame` / `data.table` inputs via `data.table::fwrite()`, parses JSON in pure base R (no `jsonlite`), and returns a tidy `loadfcst_result` list with `data.frame` tables (`coef_table`, `response_curve`, `bins`, `impacts`, `summary`).
  ```r
  source("wrappers/r/loadfcst.R")
  fit <- loadfcst(df, command = "estimate", threads = 4L)
  fit$tao_hong$coef_table
  fit$penalized_spline$response_curve
  fit$cmip6_stress$impacts
  ```

- **Stata ([`wrappers/stata/loadfcst.ado`](wrappers/stata/loadfcst.ado))** — zero SSC packages; exports active observations via `export delimited`, invokes `loadfcst` through `shell`, parses JSON in built-in Mata, and populates both `e()` and `r()` scalars, macros, and matrices (`e(b)`, `e(se_hac_tao_hong)`, `e(se_dk_l2)`, `e(response_curve)`, `e(impacts)`).
  ```stata
  adopath + "wrappers/stata"
  import delimited "benchmarks/data/parity.csv", clear varnames(1) asdouble
  loadfcst, model(estimate) threads(4)
  display e(tao_hong_r2) "  " r(tao_hong_r2)
  matrix list e(impacts)
  ```

---

## Numerical Parity & Verification

### Table 3 — Cross-Engine `scale.csv` ($n = 43{,}800$) Estimate Parity (from `benchmarks/results.json`)

| Comparison vs `rust_m4` | Fixed-Model Max Abs Diff | Fixed-Model Max Rel Diff | All 8 Metrics Max Abs Diff (Field) | All 8 Metrics Max Rel Diff (Field) |
|---|---:|---:|---|---|
| `rust_m5` (Apple M5, 10t) | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `rust_mm4` (Mac Mini M4, 10t) | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `rust_ms5` (Apple Silicon, 18t) | `2.84e-14` | `3.03e-16` | `2.84e-14` (`tao_hong_rmse_mw`) | `3.03e-16` (`tao_hong_mape_pct`) |
| `python_m4` (Python 3.12 / SciPy 1.18) | `2.49e-13` | `1.70e-13` | `3.41e-05` (`cmip6_max_delta_peak_mw`) | `7.37e-08` (`spline_lambda`) |
| `python_b1` (Python 3.12 / SciPy 1.18) | `2.84e-14` | `6.06e-15` | `3.41e-05` (`cmip6_max_delta_peak_mw`) | `7.37e-08` (`spline_lambda`) |
| `r_m5` (R 4.6.2) | `1.42e-13` | `9.08e-16` | `1.12e-05` (`cmip6_max_delta_peak_mw`) | `2.41e-08` (`spline_lambda`) |
| `stata_mm4` (StataNow 19.5 SE) | `2.84e-14` | `3.33e-15` | `3.60e-04` (`cmip6_max_delta_peak_mw`) | `7.77e-07` (`spline_lambda`) |

*Fixed-model metrics* are `tao_hong_r_squared`, `tao_hong_rmse_mw`, `tao_hong_mape_pct`, and `dshw_mape_pct`. The remaining four metrics depend on REML 1D Brent optimization of `spline_lambda` (tolerance `1e-8` in $\log_{10}\lambda$), where small solver-stopping differences propagate into `spline_edf` (`<= 3.89e-08` rel) and `cmip6_max_delta_peak_mw` (`<= 4.87e-08` rel). On `mean_pinball_loss_19q`, `rust_m4`, `rust_m5`, `rust_mm4`, `rust_ms5`, and `stata_mm4` agree identically to `625.1830375142134`, `python_m4` matches to `2.59e-11`, and `r_m5` matches to `2.02e-07` (`3.23e-10` rel).

### Table 4 — Fixed-Hyperparameter Cross-Engine Parity (`parity.csv` $n = 8{,}760$ & Real EIA Panel $n = 250$)

| Estimator Block (from `benchmarks/results.json`) | Python vs R 4.6.2 Max Rel Diff | Python vs StataNow 19.5 SE Max Rel Diff |
|---|---:|---:|
| `tao_hong_vanilla` (285 cols, OLS/HC1/HAC $L=24$) | `3.42e-10` (`std_errors_hac_bartlett_l24`) | `5.14e-10` (`std_errors_hac_bartlett_l24`) |
| `penalized_spline_fixed` ($\lambda = 10$) | `6.93e-14` (`coefficients`) | `1.27e-13` (`std_errors_hac_l24`) |
| `hdd_cdd_quadratic` (OLS/HC1/HAC $L=24$) | `3.14e-13` (`std_errors_hc1`) | `5.83e-12` (`coefficients`) |
| `temperature_bins` (OLS/HAC $L=24$) | `3.10e-13` (`std_errors_hac_l24`) | `1.47e-12` (`coefficients`) |
| `multi_quantile_pinball` (7 quantiles) | `2.45e-11` (`quantiles[0].coefficients`) | `1.72e-12` (`quantiles[5].coefficients`) |
| `dshw_fixed` (24h + 168h filter + 24h forecast) | `8.92e-16` (`forecast_24h`) | `8.92e-16` (`forecast_24h`) |
| `cmip6_point_stress` (`+1.5/+2.5/+4.0°C`) | `1.68e-14` (`delta_q95_mw`) | `8.40e-15` (`delta_q95_mw`) |
| Real EIA Panel (`eia_state_monthly_panel_real.csv`, $n = 250$) | — | `1.50e-11` (`beta_ols`; max abs `4.93e-11`) |

Stata's own built-in commands (`regress`, `newey`, `qreg`) recorded in `stata_mm4.stata_builtin_checks` confirm `9.32e-12` (`newey` HDD/CDD), `1.80e-12` (`qreg` vs IPM), and `8.90e-13`–`3.58e-12` on the real EIA panel; on the ill-conditioned 285-column cubic Tao Hong design, Stata's unscaled `regress` drifted to `7.09e-07` max relative difference on coefficients (`1.62e-04` OLS SE, `3.10e-04` HC1 SE) relative to column-scaled pivoted QR.

**Direct Rust vs Python Parity Gate ([`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), `b1`, relative-scaled tolerance `1e-9`).** Separate from `results.json`, `benchmarks/compare_parity.py` verified **302 / 302 fields PASS**:
- `parity.csv` ($n = 8{,}760$): 138/138 PASS — `max_rel_diff = 5.91e-10` (`tao_hong_vanilla.std_errors_hac_bartlett_l24`), raw `max_abs_diff = 1.53e-05` (`hdd_cdd_quadratic.rss`).
- `scale.csv` ($n = 43{,}800$): 138/138 PASS — `max_rel_diff = 3.99e-10` (`tao_hong_vanilla.std_errors_hac_bartlett_l24`), raw `max_abs_diff = 9.51e-05` (`cmip6_point_stress.baseline_energy_mwh`).
- Real EIA panel ($n = 250$): 26/26 PASS — `max_rel_diff = 9.47e-12`, raw `max_abs_diff = 4.95e-11` (`qr.0.90.beta`).

### Empirical Data Provenance

Documented in full in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md):
- **Real U.S. EIA Form 923 + Form 860 State-Month Panel** (`benchmarks/data/eia_state_monthly_panel_real.csv`, 17,417 bytes, $N = 50$ states $\times$ $T = 5$ months of 2026 $= 250$ rows): monthly net generation (`netgen_mwh`), electric fuel input (`elec_mmbtu`), operable summer/winter capacity, summer ambient thermal derate, and generator counts.
- **Real U.S. EIA Form 860 Thermal Generator Microdata** (`crates/loadfcst-core/tests/fixtures/eia_form860_thermal_units_real.csv`, 24,153 bytes, 500 operable generators across 24 states).
- **Hourly Parity & Scale Benchmarks:** Because `noaa_eia_load_temp.csv` was not present in `$REAL_DATA_DIR` on this host, high-frequency hourly benchmarks use the deterministic seeded generator `loadfcst_core::rng::generate_synthetic_hourly_series` (`parity.csv`: $n = 8{,}760$; `scale.csv`: $n = 43{,}800$).

### Running Local Verification

```bash
# Full local CI gate: zero .github/workflows check, rustfmt, clippy -D warnings, release tests (53 tests)
bash scripts/verify.sh

# Rust vs Python parity and speedup comparator
python3 benchmarks/compare_parity.py --output benchmarks/parity_summary.json
```

---

## Honest Limitations & Engineering Notes

- **Where pure Rust loses to BLAS/LAPACK.** On `m4`, Python/SciPy beats Rust on `penalized_spline_reml` (`8.85 ms` vs `19.98 ms`, **`0.44x`**). For tiny parameter dimensions ($p \approx 10$) over $n = 43{,}800$ rows, Apple Accelerate's SIMD/AMX BLAS/LAPACK incurs almost no dispatch overhead and outruns hand-written pure-Rust dense Householder/eigendecomposition loops. Rust dominates whenever parallelism, iterative optimization, or interpreter/loop overhead matters: `multi_quantile_19` (`120.21x` vs Python on `m4`, `29.46x` vs Stata on `mm4`, `17.69x` vs R on `m5`), `cmip6_20_scenarios_kr200` (`127.97x` vs Stata, `18.53x` vs R, `6.34x` vs Python), `dshw_filter` (`12.56x`–`36.41x`), and `tao_hong_285_hac` (`2.22x`–`11.14x`).
- **Single-core vs multi-core scaling.** `std::thread::scope` parallelizes across quantiles, CMIP6 scenarios, Krinsky-Robb/bootstrap draws, rolling backtest folds, recency $(H, D)$ candidates, and blocked $X^\top X$/HAC lag accumulations. Across Apple Silicon Rust runs on `scale.csv`, median runtime scales from `850.39 ms` (`rust_mm4`, 10t) and `707.16 ms` (`rust_m4`, 10t) and `618.62 ms` (`rust_m5`, 10t) down to `416.74 ms` (`rust_ms5`, 18t). By contrast, a single DSHW filter pass is an inherently sequential $O(n)$ recurrence (multi-threading applies across Nelder-Mead multi-starts, not within one pass).
- **REML optimizer sensitivity.** While fixed-hyperparameter parity is `< 1e-13`–`5.9e-10` relative across engines, 1D Brent optimization of `spline_lambda` stops at `1e-8` in $\log_{10}\lambda$, producing `2.4e-8`–`7.8e-7` relative differences in $\hat{\lambda}$ and `1.5e-9`–`4.9e-8` relative differences in peak stress projections.
- **Climate extrapolation assumptions.** CMIP6 warming projections beyond historical $\max_t T_t$ use `LinearBoundary` $C^1$ continuation (or `Clamp`), holding building stocks and air-conditioning penetration fixed rather than modeling long-run adaptation.
- **Memory & scaling of recency lags.** The Tao Hong `FullHourMonth` recency expansion adds $105(H + D)$ dense columns, scaling memory as $O(n_{\text{eff}} p)$ and QR time as $O(n_{\text{eff}} p^2)$. Use `HourOnly` or `CubicOnly` scopes for large lag horizons on RAM-constrained machines.
- **Zero-load series and MAPE.** `mape_pct` returns `LoadfcstError::DivisionByZero` if any $|y_t| \le \varepsilon_{\text{mach}}$; use `smape_pct` for zero-crossing net-load series.
- **Snapshot omissions.** `benchmarks/results.json` currently records `null` for `engines.rust_b1` and `engines.rust_parity` (cross-checked via [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)). No `docs/AUDIT_REPORT.md` file is present in this repository snapshot.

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
