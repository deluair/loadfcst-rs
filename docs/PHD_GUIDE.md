# PhD Econometrics & Energy-Finance Guide — `loadfcst-rs`

This guide documents how to use `loadfcst-rs` (crate `loadfcst-core`, binary `loadfcst`) for publishable empirical energy-economics, climate-damage, and load-forecasting research. It pairs exact econometric specifications with identification assumptions, referee-grade empirical pitfalls, a diagnostic interpretation playbook, verified live results from [`examples/phd_replication.rs`](../examples/phd_replication.rs), and side-by-side migration recipes from Stata, R, and Python.

Run the companion Monte Carlo size/power study and empirical replication directly from the repository root:

```bash
cargo run --release --example phd_replication
```

---

## 1. Why Zero-Dependency Pure Rust for Archival Replication

Empirical replication packages submitted to journals (*AER*, *AEJ: Applied*, *Econometrica*, *Journal of Econometrics*, *Energy Economics*, *IJF*) suffer from three chronic sources of numerical drift:

1. **External BLAS/LAPACK/ABI drift.** Updates to OpenBLAS, MKL, Accelerate, or Fortran runtimes alter condition-number handling, pivoting order, and `qreg`/LP tie-breaking across machines and OS versions.
2. **Hidden defaults and undocumented rescaling.** Package wrappers silently apply different finite-sample degrees-of-freedom (DOF) corrections (e.g., `use_correction=True` vs `False`), rescale spline penalties (e.g., R `mgcv::gam`), or drop collinear columns without reporting exact connected-component counts.
3. **Slow sequential loops for resampling and multi-quantile LPs.** Running 19-quantile pinball regressions, rolling 365-day backtests, or 500-draw Krinsky-Robb / circular block bootstraps across 20 CMIP6 warming pathways routinely takes tens of seconds per iteration in interpreted environments (on `benchmarks/data/scale.csv`, $n = 43{,}800$, median warm runtimes in [`benchmarks/results.json`](../benchmarks/results.json) are `18,684.58 ms` Python on `m4`, `8,541.00 ms` R on `m5`, and `34,762.00 ms` StataNow 19.5 on `mm4`, versus `707.16 ms` / `618.62 ms` / `850.39 ms` in Rust on the same hosts).

`loadfcst-rs` enforces:
- **Zero third-party crates** in `crates/loadfcst-core/Cargo.toml` (`[dependencies]` is empty) and `examples/phd_replication.rs`.
- **`#![forbid(unsafe_code)]`** and zero `.unwrap()` / `.expect()` calls in library and example paths.
- **Deterministic PRNG streams** (`SplitMix64` + `Xoshiro256PlusPlus` / `Xoshiro256StarStar`) with explicit `split_stream(worker_id)` isolation across `std::thread::scope` workers, producing bit-identical results across repeated runs.
- **Explicit, inspectable econometrics**: Neumaier-Kahan compensated sums, column-scaled column-pivoted Householder QR, exact two-point Gauss-Legendre penalty integration, exact bipartite connected-component TWFE DOF, and explicit `SmallSampleCorrection` enums.

---

## 2. Exact Econometric Equations & Implemented Estimators

Full matrix dimensions and algorithmic stability notes are in [`docs/MATH_SPEC.md`](MATH_SPEC.md).

### 2.1 Tao Hong (2014) Vanilla & Recency-Effect Hourly Load (`loadfcst_core::tao_hong`)

For hourly load $L_t$ (MW), temperature $T_t$ ($^\circ\text{C}$), month indicators $M_{t,m}$ ($m \in \{2,\dots,12\}$), day-of-week indicators $W_{t,d}$ ($d \in \{1,\dots,6\}$), and hour indicators $H_{t,h}$ ($h \in \{1,\dots,23\}$), the canonical GEFCom2012/2014 design matrix has $p_{\text{vanilla}} = 285$ columns:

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

The Wang, Liu & Hong (2016) recency extension appends $H$ lagged hourly temperatures $T_{t-j}$ ($j=1,\dots,H$) and $D$ lagged 24-hour moving averages $\tilde{T}_{t,d} = \frac{1}{24}\sum_{j=24(d-1)+1}^{24d} T_{t-j}$ ($d=1,\dots,D$), dropping the first $t_0 = \max(H, 24D)$ rows to prevent forward leakage. Interaction scopes (`RecencyInteractionScope`):
- `FullHourMonth`: $+105(H+D)$ columns (cubic $\times$ month + hour).
- `HourOnly`: $+72(H+D)$ columns.
- `CubicOnly`: $+3(H+D)$ columns.

Columns are scaled by $\|X_{\cdot j}\|_2$ prior to pivoted Householder QR ($X \Pi = Q R$), then back-transformed exactly: $\hat{\beta} = D_s^{-1}\tilde{\beta}$ and $(X^\top X)^{-1} = D_s^{-1}(\tilde{R}^\top \tilde{R})^{-1} D_s^{-1}$.

### 2.2 Penalized Cubic B-Splines (`loadfcst_core::spline::fit_penalized_spline`)

On clamped knot support $[a, b]$ with $K_{\text{int}}$ interior knots (`Uniform`, `Quantile` Hyndman-Fan Type 7, or `Custom`), $J = K_{\text{int}} + 4$ cubic B-splines satisfy $\sum_{j=0}^{J-1} B_{j,3}(T) \equiv 1$. Sum-to-zero identifiability with an intercept is enforced via Householder nullspace $Z_c \in \mathbb{R}^{J \times (J-1)}$ such that $(B^\top \mathbf{1}_n)^\top Z_c = 0$, giving constrained basis $\tilde{B} = B Z_c$ and penalized estimator:

$$
\hat{\theta}(\lambda) = \arg\min_{\theta} \Big\{ \|y - X\theta\|_2^2 + \lambda\,\theta^\top \tilde{P}\theta \Big\}, \qquad X = [Z,\tilde{B}], \quad \tilde{P} = \operatorname{diag}(0_{q\times q}, Z_c^\top \Omega Z_c).
$$

Because $B''_{i,3}(t)$ is piecewise linear on each knot span $[t_s, t_{s+1}]$, two-point Gauss-Legendre quadrature evaluates the integrated squared second-derivative penalty **exactly**:

$$
\Omega_{ij} = \int_a^b B''_{i,3}(t) B''_{j,3}(t)\,dt = \sum_{s:t_s<t_{s+1}} \frac{t_{s+1}-t_s}{2}\Big[B''_{i,3}(u_-)B''_{j,3}(u_-) + B''_{i,3}(u_+)B''_{j,3}(u_+)\Big].
$$

Smoothing parameter $\lambda^*$ minimizes either GCV or Wood (2011) profiled negative log-REML:

$$
\mathcal{V}_{\text{REML}}(\lambda) = \frac{n - M_0}{2}\ln\!\left(\frac{\text{RSS}(\lambda) + \lambda\,\hat{\theta}^\top\tilde{P}\hat{\theta}}{n - M_0}\right) + \frac{1}{2}\ln|X^\top X + \lambda\tilde{P}| - \frac{1}{2}\sum_{j=1}^{r_P}\ln(\lambda\mu_j),
$$

via a 33-point log-grid search on $\log_{10}\lambda \in [-6, 10]$ followed by Brent minimization to $10^{-8}$. For extrapolation beyond $[a, b]$, `SplineExtrapolation::LinearBoundary` applies $C^1$ linear continuation preserving boundary slope and exact linearity in $\alpha$ (so delta-method and HAC variance formulas remain exact).

### 2.3 Deschenes & Greenstone (2011) Temperature Bins (`fit_temperature_bins`, `fit_temperature_bin_counts`)

With mutually exclusive temperature bins $\mathcal{B}_1, \dots, \mathcal{B}_B$ and omitted comfort reference bin $b^*$ (default `[15.0, 20.0) C`):

$$
y_{it} = \sum_{b \neq b^*} \theta_b\,\mathbb{I}(T_{it} \in \mathcal{B}_b) + Z_{it}^\top\gamma + \mu_i + \lambda_t + \varepsilon_{it}.
$$

One-way and balanced two-way fixed effects use closed-form demeaning; unbalanced TWFE uses alternating orthogonal projections to $\|\Delta\|_\infty < 10^{-12}$. Residual degrees of freedom account for bipartite connected components $C_{\text{conn}}$ of the $(i,t)$ incidence graph:

$$
p_{\text{fe}} = G_1 + G_2 - C_{\text{conn}}, \qquad \nu = n - p_{\text{slope}} - p_{\text{fe}}.
$$

For monthly/annual exposure-count panels (`fit_temperature_bin_counts`), replace indicators with day/hour counts $D_{ip,b} = \sum_{d \in p}\mathbb{I}(T_{id} \in \mathcal{B}_b)$; $\theta_b$ is the causal effect of shifting one day/hour from bin $b^*$ into bin $\mathcal{B}_b$.

### 2.4 Auffhammer & Mansur (2014) Piecewise-Linear & Quadratic HDD/CDD (`fit_hdd_cdd`)

With bases $T_{\text{heat}} \le T_{\text{cool}}$ (default NOAA/EIA $65^\circ\text{F} = 18.333\bar{3}^\circ\text{C}$), $\text{HDD}_t = \max(0, T_{\text{heat}} - T_t)$ and $\text{CDD}_t = \max(0, T_t - T_{\text{cool}})$:

$$
y_t = \beta_0 + \beta_H \text{HDD}_t + \beta_{H2}\text{HDD}_t^2 + \beta_C \text{CDD}_t + \beta_{C2}\text{CDD}_t^2 + Z_t^\top\gamma + \varepsilon_t.
$$

Setting `estimate_thresholds = true` performs profile-OLS grid search over $[q_{0.15}, q_{0.85}]$ with $T_{\text{heat}} \le T_{\text{cool}}$.

### 2.5 Multi-Quantile Pinball-Loss Regression (`loadfcst_core::quantile`)

For quantile levels $\tau \in \mathcal{Q}$ (default 19 quantiles $0.05, 0.10, \dots, 0.95$) and check loss $\rho_\tau(u) = u(\tau - \mathbb{I}(u < 0))$:

$$
\hat{\beta}(\tau) = \arg\min_{\beta \in \mathbb{R}^p} \sum_{t=1}^n \rho_\tau(y_t - x_t^\top\beta), \qquad \text{PL}(\tau) = \frac{1}{n}\sum_{t=1}^n \rho_\tau(y_t - \hat{q}_{t,\tau}), \qquad \widehat{\text{CRPS}} = 2\,\overline{\text{PL}}.
$$

Linear quantile programs are solved in parallel via the Portnoy & Koenker (1997) Frisch-Newton Mehrotra predictor-corrector primal-dual interior-point method (`QuantileSolver::FrischNewtonIpm`, tolerance `1e-10`). Penalized spline-QR uses Huber-smoothed IRLS continuation (`QuantileSolver::HuberSmoothedIrls`). Crossing curves are repaired via Chernozhukov, Fernandez-Val & Galichon (2010) order-statistic rearrangement (`NonCrossingMethod::Rearrangement`) or isotonic PAVA (`NonCrossingMethod::IsotonicPava`). Asymptotic standard errors (`quantile_sandwich_cov`) use the Bofinger/Hall-Sheather Gaussian kernel estimator for conditional residual density $f_{u|x}(0)$ inside the Powell-type sandwich $J^{-1}\Omega_{\psi}J^{-1}$.

### 2.6 Double-Seasonal Holt-Winters (`loadfcst_core::dshw`)

Taylor (2003, 2007) multiplicative recursion for nested intraday ($s_1 = 24$) and intraweek ($s_2 = 168$) cycles with AR(1) error correction:

$$
\tilde{y}_{t|t-1} = (S_{t-1} + T_{t-1})D_{t-s_1}W_{t-s_2}, \qquad \hat{y}_{t|t-1} = \tilde{y}_{t|t-1} + \phi\,e_{t-1}^{\text{raw}}.
$$

Parameters $(\alpha, \gamma, \delta, \omega, \phi)$ are fitted by parallel multi-start Gao-Han (2012) Nelder-Mead simplex minimizing one-step-ahead SSE.

### 2.7 Covariance Estimators & Hypothesis Testing (`loadfcst_core::cov`, `metrics`)

Let scores $s_t = x_t \hat{e}_t$ and bread $H = (X^\top X + \lambda \tilde{P})^{-1}$:

- **Newey-West (1987, 1994) HAC (`newey_west_hac`):**
  $$\hat{\Omega}_{\text{HAC}} = \hat{\Gamma}_0 + \sum_{\ell=1}^{L_{\max}} w(\ell, b)\big(\hat{\Gamma}_\ell + \hat{\Gamma}_\ell^\top\big), \qquad \hat{V}_{\text{NW}} = c_{\text{dof}}\cdot T\cdot H\,\hat{\Omega}_{\text{HAC}}\,H,$$
  supporting `Bartlett`, `Parzen`, and `QuadraticSpectral` kernels with `Fixed(L)`, `NeweyWest1994Auto`, `Andrews1991Ar1`, or `RuleOfThumb` bandwidths. `SmallSampleCorrection::FiniteSampleDof` applies $c_{\text{dof}} = T/(T - r_{\text{eff}})$.
- **Driscoll-Kraay (1998) / Hoechle (2007) (`driscoll_kraay_se`):** aggregates cross-sectional score sums $h_t = \sum_{i\in\mathcal{I}_t} x_{it}\hat{e}_{it}$, forms Bartlett-weighted temporal autocovariances $\hat{S}_T^{\text{DK}}$, and sets $\hat{V}_{\text{DK}} = c_{\text{DK}} H \hat{S}_T^{\text{DK}} H$. `FiniteSampleDof` matches Stata `xtscc`: $c_{\text{DK}} = \frac{n-1}{n-r_{\text{eff}}}\frac{T}{T-1}$ with $\nu_{\text{DK}} = T - 1$.
- **Additional estimators:** `white_hc` (HC0–HC3), `cluster_robust_cov` (1-way), `two_way_cluster_cov` (Cameron-Gelbach-Miller), `wild_bootstrap_cov`, `permutation_test_freedman_lane_with_threads` (exact randomization $p = (1 + \#\{|t^*| \ge |t_{\text{obs}}|\})/(B+1)$), `wald_joint_test` ($H_0: R\beta = q$, $\chi^2$ and $F$ forms), and `diebold_mariano_test` with Harvey-Leybourne-Newbold (1997) finite-sample adjustment.

### 2.8 CMIP6 Extreme-Heat Stress Projections (`loadfcst_core::climate`)

Transforms historical temperature $T_t \mapsto T_t^{(s)}$ via `UniformShift`, `SeasonalDiurnalShift`, or `LocationScaleExtreme` ($T_t^{(s)} = T_t + \Delta_s + (\kappa_s - 1)\max(0, T_t - T_{\text{hot}})$), then reports $\Delta E^{(s)}$ (MWh, %), $\Delta L_{\max}^{(s)}$ (MW, %), $\Delta Q_{0.95}^{(s)}, \Delta Q_{0.99}^{(s)}$, and capacity exceedance hours $N_{\text{exc}}^{(s)}$ under:
1. `UncertaintyMethod::PointOnly`
2. `UncertaintyMethod::ParametricHacDraws { n_draws }` (analytical HAC delta method for total energy + Krinsky-Robb multivariate normal draws for non-smooth peak/quantile functionals)
3. `UncertaintyMethod::CircularBlockBootstrap { n_replications, block_len }` (Politis & Romano 1992).

---

## 3. Identification Assumptions & Threat Matrix

| Estimator / Exercise | Key Identification Assumption | Primary Threat to Validity | Mitigation in `loadfcst-rs` / Research Design |
|---|---|---|---|
| **Tao Hong (2014) Hourly Load** | Weather $T_t$ is exogenous conditional on calendar structure and trend; $\mathbb{E}[\varepsilon_t \mid T_t, \text{Cal}_t] = 0$. | Omitted thermal inertia (building-envelope lag), public holidays misclassified as weekdays, serial correlation in $\varepsilon_t$. | Add Wang et al. (2016) lags $(H, D)$, set `HolidayTreatment::MapToSunday` or `AdditiveHourInteraction`, use `NeweyWestConfig` with $L \ge 24$. |
| **Deschenes & Greenstone (2011) Temp Bins** | Short-run weather realizations are quasi-random conditional on unit ($\mu_i$) and time ($\lambda_t$) fixed effects. | Short-run weather elasticity conflated with long-run adaptation (AC penetration, insulation, grid buildout). | Label estimates explicitly as **short-run / fixed-stock responses**; never claim long-run general-equilibrium damages without an adaptation margin. |
| **Penalized Cubic B-Spline + CMIP6 Stress** | Smooth conditional expectation $f(T)$ holds under warming; tail extrapolation behaves linearly beyond $\max_t T_t$. | Explosive cubic runaway above historical $T_{\max}$ (e.g., $+4^\circ\text{C}$ SSP5-8.5 or $+4^\circ\text{C}$ heatwave stretch). | Use `SplineExtrapolation::LinearBoundary` ($C^1$ continuation) or `Clamp`; report share of hours extrapolated above historical support. |
| **Panel TWFE + Driscoll-Kraay** | Strict exogeneity $\mathbb{E}[\varepsilon_{it} \mid X_i, \mu_i, \lambda_t] = 0$; $T$ large enough for temporal kernel consistency. | Synoptic cross-sectional dependence invalidates 1-way unit clustering; very small $T$ (e.g., $T=5$) causes severe DK under-estimation! | Always compare 1-way cluster, 2-way cluster, and DK side-by-side (Section 4 & 6); verify bipartite connectedness $C_{\text{conn}}$. |
| **Multi-Quantile Pinball Regression** | Conditional quantile $Q_\tau(y \mid x) = x^\top\beta(\tau)$ is correctly specified; conditional error density $f_{u|x}(0) > 0$ for `quantile_sandwich_cov`. | Tail sparsity causes crossing curves and noisy density bandwidth estimates; serial dependence biases i.i.d. QR SEs. | Enable `NonCrossingMethod::Rearrangement`; pass `hac_bandwidth = Some(L)` to `quantile_sandwich_cov` or use block bootstrap for extreme tails. |
| **Diebold-Mariano / HLN Test** | Loss differential $d_t = g(e_{1t}) - g(e_{2t})$ is covariance-stationary with finite long-run variance; nested-model caveats apply (Clark-West). | Overly narrow HAC lag for multi-step horizon $h$ inflates false rejections. | Use `diebold_mariano_test(..., horizon = h, bandwidth = None)` which enforces $L \ge h - 1$ and applies the HLN $t_{n-1}$ adjustment. |
| **Freedman-Lane Permutation Test** | Residuals under $H_0: \beta_j = 0$ are exchangeable across observations. | Strong autocorrelation or heteroskedasticity violates exchangeability. | Use primarily on cross-sectional/moderately independent panels (like EIA state-month derating) alongside robust Wald tests. |

---

## 4. Ten Common Empirical Pitfalls & Built-In Guards

1. **Using i.i.d. OLS or White HC1 SEs on autocorrelated hourly load data.**
   In our live Monte Carlo Study 1A ($u_t = 0.75 u_{t-1} + \sigma_t \nu_t$, $T = 4{,}380$), nominal 95% CI coverage for quadratic cooling curvature $\beta_{C2}$ collapses to **`0.687`** (size `0.313`, 6.3× nominal!) under OLS and **`0.747`** (size `0.253`, 5.1× nominal!) under White HC1. Newey-West (1994) auto-bandwidth HAC lifts coverage to **`0.890`**–**`0.920`**.
2. **Expecting asymptotic Bartlett HAC to hit exact 95% coverage under persistent AR(1) weather + errors.**
   Even at $T = 4{,}380$, Bartlett NW-94 auto-bandwidth (`AvgL* = 28.73`) retains mild downward variance bias (`Cov_NW = 0.890`, size `0.110` for $\beta_{C2}$; `0.907` for $\beta_C$). Pre-whitening, longer lag kernels (`Parzen`, `QuadraticSpectral`), or circular block bootstraps should be reported as robustness checks when AR(1) $\hat{\rho}_1 > 0.7$.
3. **Using one-way unit clustering when regions share synoptic weather/macro shocks.**
   In Monte Carlo Study 1C ($N = 50$ states, common factor $f_t^{(u)}$), one-way state clustering achieves only **`0.155–0.200`** coverage (size **`0.810`** at $T = 60$ — *worse* than naive OLS `0.770`!). Driscoll-Kraay restores coverage to **`0.895`** at $T = 60$ (size `0.105`).
4. **Trusting Driscoll-Kraay blindly when $T$ is tiny.**
   In the real U.S. EIA Form 923/860 panel ($N = 50, T = 5$), `SE_DK2` for `ThermalDerateShare` is **`0.1300`** — **9.0× smaller** than the 1-way state-clustered SE (**`1.1760`**) and 8.1× smaller than 2-way clustered SE (**`1.0569`**). Never rely solely on DK when $T < 15$; report state-clustered and 2-way clustered SEs as the conservative baseline.
5. **Unscaled cubic temperature polynomials ($T^3$) causing Vandermonde ill-conditioning.**
   On the 285-column Tao Hong design in `benchmarks/results.json`, StataNow 19.5's unscaled `regress` drifted by `7.09e-07` relative on coefficients and `3.10e-04` relative on HC1 SEs compared to column-scaled pivoted QR (`loadfcst-rs` matches scaled Python/SciPy to `<= 5.91e-10` relative across all 302 parity fields in [`benchmarks/parity_summary.json`](../benchmarks/parity_summary.json)).
6. **Extrapolating unpenalized cubic polynomials beyond historical $T_{\max}$.**
   Cubic terms explode outside the observed temperature support. Prefer `fit_penalized_spline` with `SplineExtrapolation::LinearBoundary` (or `Clamp`) and verify extrapolated grid points explicitly (`evaluate_spline_response_curve` reports points above historical max).
7. **Unbalanced TWFE panels with disconnected bipartite components.**
   If you manually demean and compute `n - p - (G_1 + G_2 - 1)` when a panel splits into $C_{\text{conn}} > 1$ components, your DOF and $\hat{\sigma}^2$ are wrong. `fit_temperature_bins` automatically finds $C_{\text{conn}}$ via graph traversal and sets `absorbed_fe_dof = G_1 + G_2 - C_conn`.
8. **Recency-lag forward leakage at train/test boundaries.**
   Always pass `history_tail` (at least `max(H, 24*D)` hours immediately preceding the test window) into `TaoHongModel::predict(&fit, history_tail, future_records)` rather than zero-padding or dropping early test hours.
9. **Comparing R `mgcv::gam` $\hat{\lambda}$ directly against unscaled $\Omega$ solvers.**
   `mgcv::gam` internally rescales penalty matrix $S$ before optimizing $\lambda$. To match `loadfcst-rs` to machine precision in R, use `splines::splineDesign()` plus the exact unscaled two-point Gauss-Legendre $\Omega$ (see [`benchmarks/bench_r.R`](../benchmarks/bench_r.R)).
10. **Calling `mape_pct` on net-load series that hit zero or turn negative (high rooftop solar).**
    `compute_forecast_metrics` returns `LoadfcstError::DivisionByZero` if any $|y_t| \le \varepsilon_{\text{mach}}$. Use `smape_pct`, `rmse`, or `mae` for net-load / duck-curve series.

---

## 5. Diagnostic Interpretation Playbook

| Struct & Field | Healthy Range / Target | Warning Sign | Remediation |
|---|---|---|---|
| `RegressionDiagnostics::durbin_watson` | $\approx 2.0$ | $< 1.2$ (positive autocorrelation; e.g., `0.4188` in Tao Hong, `0.4362` in EIA panel) | Switch to `newey_west_hac` ($L \ge 24$ hourly) or add dynamic / recency lags (`lag_hours`, `moving_avg_days`). |
| `RegressionDiagnostics::resid_ar1` | $\|\hat{\rho}_1\| < 0.15$ | $\hat{\rho}_1 > 0.7$ (e.g., `0.7899` in Tao Hong) | Use HAC with `NeweyWest1994Auto` or `Andrews1991Ar1`, compare `Parzen`/`QuadraticSpectral`, or check circular block bootstrap. |
| `RegressionDiagnostics::jarque_bera_p_value` | $> 0.05$ | $\ll 0.01$ (heavy tails/skew; `JB = 27416.79` hourly) | Expected with large $n$ and extreme heat shocks; pair mean OLS with `QuantileModel::fit_multi` and avoid Gaussian-only PIs. |
| `CovarianceEstimate::is_psd` | `true` | `false` (eigenvalue clamping fired) | Check two-way clustering subtraction or small-$T$ kernel truncation; inspect `bandwidth_used` and `df_inference`. |
| `PenalizedSplineFit::edf_total` | Strictly inside $(q + 1, q + J_c)$ | Near lower bound (`~q+1`, over-smoothed line) or upper bound (under-smoothed wiggle) | Inspect REML vs GCV (`SmoothingSelection::Gcv` vs `Reml`) and increase `KnotPlacement::Quantile(K)`. |
| `MultiQuantileFit::raw_crossing_count` | `0` or small % of $n$ | High fraction of observations crossing (e.g., $> 10\%$) | Keep `NonCrossingMethod::Rearrangement`; check sparse extreme tails or collinear covariates; consider Huber-smoothed penalized spline-QR. |
| `PinballSummary::empirical_cdf` | $\hat{F}(q_m) \approx q_m$ | Systematic tail bias ($\hat{F}(0.95) < 0.92$) | Check heteroskedasticity specification and out-of-sample drift; re-evaluate with `WinklerSummary`. |
| `WinklerSummary::empirical_coverage` | $\approx 1 - \alpha$ (e.g., `0.901` vs `0.900`) | Far below $1 - \alpha$ (undercoverage) or far above (wastefully wide) | Compare `mean_width` (sharpness) and `winkler_score` (lower is better) across candidate models. |
| `DieboldMarianoResult::hln_stat`, `p_value` | Negative favors Model 1; $\|p\| < 0.05$ rejects equal accuracy | Very large $h$ with tiny sample $m$ | Inspect `bandwidth` ($\ge h - 1$); use `DieboldMarianoLoss::Pinball(q)` to test upper-tail accuracy specifically. |
| `WaldTestResult` & `PermutationTestResult` | Consistent inference between $F$, $\chi^2$, and exact permutation $p$ | Asymptotic $\chi^2$ rejects while finite-sample $F$ or permutation does not | Trust finite-sample $F(m, \text{df})$ and permutation $p$ when $n$ or cluster count $G$ is small. |

---

## 6. Worked Replication Walkthrough (Verified Live Outputs)

All figures below come directly from running `cargo run --release --example phd_replication` (`1.90s` total wall-clock on 16 threads, pure base Rust).

### 6.1 Monte Carlo Study 1A — Time-Series Quadratic HDD/CDD (`AR(1) phi=0.75`, heteroskedastic errors, `R=300`)

For the convex cooling curvature $\beta_{C2} = 8.5$ (and linear slope $\beta_C = 140.0$):

| $T$ | $\beta_{C2}$ Bias | $\beta_{C2}$ RMSE | Emp. SD | `SE_OLS` | `SE_HC1` | `SE_NW` | OLS Cov. | HC1 Cov. | NW Cov. | Mean $L^*$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 168 | `+0.0378` | `2.4896` | `2.4934` | `1.4619` | `1.4861` | `1.7006` | `0.753` | `0.757` | `0.807` | `5.95` |
| 720 | `-0.0056` | `1.0204` | `1.0221` | `0.5654` | `0.6216` | `0.8216` | `0.753` | `0.787` | `0.877` | `13.09` |
| 2160 | `+0.0753` | `0.5541` | `0.5499` | `0.3052` | `0.3590` | `0.5149` | `0.727` | `0.787` | `0.920` | `21.29` |
| 4380 | `-0.0072` | `0.4147` | `0.4153` | `0.2131` | `0.2558` | `0.3787` | `0.687` | `0.747` | `0.890` | `28.73` |

For the linear slope $\beta_C = 140.0$, coverage across $T \in \{168, 720, 2160, 4380\}$ is `0.850, 0.797, 0.813, 0.750` (OLS) vs **`0.903, 0.910, 0.953, 0.907`** (NW-1994 Auto HAC). At $T = 4{,}380$ for $\beta_{C2}$, empirical rejection size at nominal $\alpha = 0.05$ is `OLS = 0.313`, `HC1 = 0.253`, and `NW = 0.110`.

### 6.2 Monte Carlo Study 1B — Finite-Sample Power Curve ($H_0: \beta_{C2} = 0$, NW-94 Auto HAC, `R=200`)

| $T$ | $\beta_{C2}=0.0$ (size) | `0.3` | `0.6` | `1.2` | `2.5` | `5.0` |
|---:|---:|---:|---:|---:|---:|---:|
| 720 | `0.140` | `0.100` | `0.215` | `0.385` | `0.750` | `1.000` |
| 2160 | `0.070` | `0.140` | `0.315` | `0.595` | `0.990` | `1.000` |
| 4380 | `0.075` | `0.165` | `0.355` | `0.820` | `1.000` | `1.000` |

### 6.3 Monte Carlo Study 1C — Cross-Sectionally Dependent Panel (`N=50`, `beta=1.50`, `R=200`)

| $T$ | Bias | RMSE | Emp. SD | `SE_OLS` | `SE_Cl` | `SE_DK` | OLS Cov. | Cl. Cov. | DK Cov. | Avg $L$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | `-0.0143` | `0.3858` | `0.3865` | `0.0560` | `0.0425` | `0.2174` | `0.260` | `0.200` | `0.770` | `2.00` |
| 24 | `-0.0168` | `0.2686` | `0.2687` | `0.0399` | `0.0285` | `0.1981` | `0.195` | `0.155` | `0.835` | `2.00` |
| 60 | `+0.0157` | `0.1854` | `0.1852` | `0.0267` | `0.0191` | `0.1537` | `0.230` | `0.190` | `0.895` | `3.00` |

At $T = 60$, empirical rejection size at $\alpha = 0.05$ is `OLS = 0.770`, `StateCl = 0.810`, and `DK = 0.105`.

### 6.4 Exercise 2A — Real U.S. EIA Form 923/860 State-Month Panel (`N=50 x T=5 = 250`)

- **Model:** $\ln(\text{NetGen}_{it}) = \beta_0 + \beta_1 \ln(\text{Elec\_MMBtu}_{it}) + \beta_2 \ln(\text{SummerCap}_i) + \beta_3 (\text{ThermalDerate}_i / \text{WinterCap}_i) + \varepsilon_{it}$ ($R^2 = 0.97057$, Adj. $R^2 = 0.97021$, $\text{DW} = 0.4362$, $\text{JB} = 5.076, p = 0.0790$).
- **OLS coefficients & SE comparison:**
  - `ln(Elec_MMBtu)` = `+0.69792` (`SE_OLS = 0.03383`, `SE_HC3 = 0.04747`, `SE_1WCl = 0.08883`, `SE_2WCl = 0.07855`, `SE_DK2 = 0.01414`).
  - `ln(SummerCap)` = `+0.29493` (`SE_OLS = 0.03843`, `SE_HC3 = 0.04945`, `SE_1WCl = 0.09300`, `SE_2WCl = 0.08224`, `SE_DK2 = 0.01615`).
  - `ThermalDerateShare` = `-2.22197` (`SE_OLS = 0.55002`, `SE_HC3 = 0.54673`, `SE_1WCl = 1.17604`, `SE_2WCl = 1.05693`, `SE_DK2 = 0.12998`).
- **Hypothesis tests:** State-clustered joint Wald $H_0: (\beta_2 = 0, \beta_3 = 0)$ gives $F = 6.4244$ ($p = 0.003328$), $\chi^2 = 12.8488$ ($p = 0.001622$). Freedman-Lane permutation ($B = 999$) on $\beta_3 = 0$ gives $t_{\text{obs}} = -4.0398$ ($p_{\text{exact}} = 0.0010$).
- **Quantile heterogeneity (`FrischNewtonIpm`, Bofinger sandwich SE):** `ThermalDerateShare` moves from `+1.0889 (0.3905)` at $q = 0.10$ to `-2.0822 (0.6537)` at $q = 0.50$ to `-5.2308 (0.9288)` at $q = 0.90$.

### 6.5 Exercise 2B — Hourly Load, Nonlinear Curves, DM Test & CMIP6 Stress (`parity.csv`, `n=8,760`)

- **Tao Hong (285 cols):** $R^2 = 0.991115$, RMSE = `249.88` MW, MAPE = `1.446%`, DW = `0.4188`, AR(1) = `0.7899`, AIC = `122157.5`, BIC = `124174.7`, JB = `27416.79`.
- **Quadratic HDD/CDD ($65^\circ\text{F} = 18.3333^\circ\text{C}$):** $R^2 = 0.41620$, $\beta_H = 388.87$, $\beta_{H2} = -14.875$, $\beta_C = 392.06$, $\beta_{C2} = 11.941$.
- **Temperature bins (ref `[15, 20) C`):** $R^2 = 0.38560$; `<0C` = `+917.3` MW, `[25,30)C` = `+4013.3` MW, `[30,35)C` = `+6741.1` MW, `>=35C` = `+9804.9` MW.
- **Penalized cubic B-spline (REML):** $\lambda^* = 222.2344$, EDF = `10.578`, $\sqrt{\hat{\sigma}^2} = 2008.38$ MW; $f(35^\circ\text{C}) - f(18^\circ\text{C}) = +8853.0$ MW `[8439.1, 9266.9]`, extrapolated $f(40^\circ\text{C}) = +12596.9$ MW.
- **19-quantile Pinball fan:** MeanPL = `597.3912`, CRPS$\approx$ `1194.7824`, `199` raw crossings fixed by rearrangement, 90% PI coverage = **`0.901`**, mean width = `6233.0` MW, Winkler = `6955.4`.
- **Out-of-sample holdout (`train=7200`, `test=1560`) & DM/HLN (`h=24, L=23`):** Tao Hong RMSE = `279.69` MW (MAPE `1.481%`) vs HDD/CDD RMSE = `2025.55` MW (MAPE `13.572%`). MSE diff = `-4024643.3` (`HLN = -23.632`, $p = 8.7883\times 10^{-106}$); MAE diff = `-1565.9` (`HLN = -31.633`, $p = 4.5378\times 10^{-170}$).
- **CMIP6 stress (500 Krinsky-Robb HAC draws; baseline $E = 118{,}152.9$ GWh, peak = `22,915.0` MW, `cap_p99 = 19,530.3` MW, `88` baseline exceedance hrs, `hot_p90 = 27.70°C`):**
  - `SSP1-2.6 (+1.5C)`: $\Delta E = +2.16\%$ `[+2.02, +2.29]`, $\Delta L_{\max} = +1216.7$ MW `[+911.0, +1527.8]`, `+100` exceedance hrs.
  - `SSP2-4.5 (+2.5C)`: $\Delta E = +3.72\%$ `[+3.51, +3.94]`, $\Delta L_{\max} = +2027.9$ MW `[+1518.3, +2546.3]`, `+203` exceedance hrs.
  - `SSP5-8.5 (+4.0C)`: $\Delta E = +6.23\%$ `[+5.90, +6.57]`, $\Delta L_{\max} = +3244.6$ MW `[+2429.4, +4074.1]`, `+403` exceedance hrs.
  - `Extreme-Heat +4.0C (x1.40 tail)`: $\Delta E = +6.81\%$ `[+6.45, +7.16]`, $\Delta L_{\max} = +6718.4$ MW `[+5030.2, +8435.8]`, `+495` exceedance hrs (peak impact more than doubles relative to uniform `+4.0°C` for only `+0.11°C` higher mean warming).

---

## 7. Migration Guide: Stata, R & Python → `loadfcst-rs`

### 7.1 API Rosetta Stone

| Econometric Task | Stata | R | Python | `loadfcst` CLI / Wrapper | `loadfcst-core` Rust API |
|---|---|---|---|---|---|
| OLS (pivoted QR) | `regress y x1 x2` | `lm(y ~ x1 + x2)` | `sm.OLS(y, X).fit()` | `loadfcst estimate` | `linalg::solve_ols_qr(&x, &y)` |
| White HC0–HC3 | `regress y x, vce(hc3)` | `sandwich::vcovHC(m, "HC3")` | `res.get_robustcov_results("HC3")` | `loadfcst estimate` | `cov::white_hc(..., WhiteHcType::Hc3)` |
| Newey-West HAC | `newey y x, lag(24)` | `sandwich::NeweyWest(m, lag=24)` | `sm.OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags":24})` | `loadfcst tao-hong` | `cov::newey_west_hac(..., &NeweyWestConfig)` |
| Driscoll-Kraay SE | `xtscc y x, lag(2)` | `plm::vcovSCC(m, maxlag=2)` | `PanelOLS(...).fit(cov_type="kernel")` | `loadfcst estimate` | `cov::driscoll_kraay_se(..., &DriscollKraayConfig)` |
| 1-Way / 2-Way Cluster | `reghdfe y x, vce(cl u t)` | `fixest::feols(..., vcov=~u+t)` | `sm.OLS(...).fit(cov_type="cluster", ...)` | `loadfcst estimate` | `cov::cluster_robust_cov` / `two_way_cluster_cov` |
| Tao Hong 285-col | `regress load c.t ...` | `lm(...)` + `sandwich::NeweyWest` | `benchmarks/bench_python.py` | `loadfcst tao-hong --lag-hours H --ma-days D` | `tao_hong::TaoHongModel::fit(&records, &cfg)` |
| Penalized B-Spline | Mata `bspline` + `Omega` | `splines::splineDesign` + `Omega` | `scipy.interpolate.BSpline` + `Omega` | `loadfcst spline --knots 8` | `spline::fit_penalized_spline(&y, &t, None, &cfg)` |
| Temp-Bin TWFE | `reghdfe y i.bin, absorb(i t)` | `fixest::feols(y ~ i(bin) \| i+t)` | `PanelOLS(y, bins, entity_effects=True, time_effects=True)` | `loadfcst temp-bins` | `spline::fit_temperature_bins(&y, &t, None, Some(&panel), &cfg)` |
| HDD / CDD Quadratic | `regress y c.hdd##c.hdd c.cdd##c.cdd` | `lm(y ~ poly(hdd,2) + poly(cdd,2))` | `sm.OLS(y, X_hdd).fit()` | `loadfcst hdd-cdd` | `spline::fit_hdd_cdd(&y, &t, None, &cfg)` |
| Multi-Quantile LP | `qreg y x, quantile(0.5)` | `quantreg::rq(y ~ x, tau=qs)` | `sm.QuantReg(y, X).fit(q=q)` | `loadfcst quantile` | `quantile::QuantileModel::fit_multi(&x, &y, None, &cfg)` |
| DSHW (24h + 168h) | Mata recursion | `forecast::dshw(y, 24, 168)` | custom filter | `loadfcst dshw --horizon 24` | `dshw::DshwModel::fit(&y, &cfg)` |
| Joint Wald Test | `test x2 x3` | `car::linearHypothesis` | `res.wald_test(R)` | — | `cov::wald_joint_test(&beta, &vcov, &r, &q, df)` |
| Freedman-Lane Perm. | `permute` | `lmPerm` / custom | custom | — | `cov::permutation_test_freedman_lane` |
| Diebold-Mariano / HLN | `dmariano e1 e2` | `forecast::dm.test(e1, e2, h=24)` | custom | — | `metrics::diebold_mariano_test(&e1, &e2, loss, 24, None)` |
| CMIP6 Stress Test | custom loop | custom loop | custom loop | `loadfcst climate-stress --scenarios 20` | `climate::run_climate_stress_test(&rec, model, &cfg)` |

### 7.2 Migrating from Stata (`regress`, `newey`, `xtscc`, `qreg`)

**Before (Stata):**
```stata
import delimited "benchmarks/data/eia_state_monthly_panel_real.csv", clear varnames(1) asdouble
gen double ln_netgen = ln(max(netgen_mwh, 1))
gen double ln_mmbtu  = ln(max(elec_mmbtu, 1))
gen double ln_cap    = ln(max(summer_cap_mw, 1))
gen double derate    = thermal_derate_mw / max(winter_cap_mw, 1)
xtset unit_id time_id
xtscc ln_netgen ln_mmbtu ln_cap derate, lag(2)
qreg  ln_netgen ln_mmbtu ln_cap derate, quantile(0.50)
```

**After (Stata zero-SSC wrapper [`wrappers/stata/loadfcst.ado`](../wrappers/stata/loadfcst.ado)):**
```stata
adopath + "wrappers/stata"
import delimited "benchmarks/data/parity.csv", clear varnames(1) asdouble
loadfcst, model(estimate) threads(4)
display e(tao_hong_r2) "  " r(tao_hong_r2)
matrix list e(impacts)
```

**Parity note:** To match Stata `xtscc` finite-sample scaling exactly, set `small_sample: SmallSampleCorrection::FiniteSampleDof` in `DriscollKraayConfig` (the default; `df_inference = T - 1`). For Stata `newey ..., lag(L)`, use `KernelType::Bartlett`, `BandwidthSelection::Fixed(L)`, and `SmallSampleCorrection::FiniteSampleDof` (matches `use_correction=True` / Stata `newey` small-sample scaling).

### 7.3 Migrating from R (`lm`, `sandwich`, `splines`, `plm`, `quantreg`)

**Before (R):**
```r
library(sandwich); library(quantreg)
m <- lm(load_mw ~ hdd + I(hdd^2) + cdd + I(cdd^2), data = df)
se_nw <- sqrt(diag(NeweyWest(m, lag = 24, prewhite = FALSE, adjust = TRUE)))
rq_fit <- rq(load_mw ~ hdd + I(hdd^2) + cdd + I(cdd^2), tau = seq(0.05, 0.95, by = 0.05), data = df)
```

**After (R pure-base wrapper [`wrappers/r/loadfcst.R`](../wrappers/r/loadfcst.R)):**
```r
source("wrappers/r/loadfcst.R")
fit <- loadfcst(df, command = "estimate", threads = 4L)
fit$tao_hong$coef_table
fit$penalized_spline$response_curve
fit$cmip6_stress$impacts
```

**Parity note:** R `sandwich::NeweyWest(..., prewhite = FALSE, adjust = TRUE)` corresponds to `KernelType::Bartlett`, `SmallSampleCorrection::FiniteSampleDof`. For `plm::vcovSCC` asymptotic defaults, set `SmallSampleCorrection::None`. Do **not** compare `mgcv::gam` $\hat{\lambda}$ directly against `fit_penalized_spline` without undoing `mgcv`'s internal penalty-matrix norm rescaling.

### 7.4 Migrating from Python (`statsmodels`, `scipy`, `linearmodels`)

**Before (Python):**
```python
import statsmodels.api as sm
ols = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 24, "use_correction": True})
q50 = sm.QuantReg(y, X).fit(q=0.50)
```

**After (Python wrapper [`wrappers/python/loadfcst_py.py`](../wrappers/python/loadfcst_py.py)):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import loadfcst_py as lf

res = lf.estimate("benchmarks/data/parity.csv", threads=4)
beta_th = res["tao_hong"]["coefficients"]          # np.ndarray, shape (285,)
se_hac  = res["tao_hong"]["std_errors_hac"]        # np.ndarray, shape (285,)
curve   = lf.table_to_arrays(res["penalized_spline"]["response_curve"])
```

### 7.5 Direct Rust Workflow (`loadfcst-core`)

For maximum performance, zero marshaling overhead, and compile-time type safety in Monte Carlo sweeps or production forecasting pipelines, copy the pattern in [`examples/phd_replication.rs`](../examples/phd_replication.rs):

- Build design matrices via `Matrix::from_row_major(n, p, data)?`.
- Solve via `solve_ols_qr(&x, &y)?`, `fit_penalized_spline`, `fit_temperature_bins`, `fit_hdd_cdd`, `TaoHongModel::fit_with_threads`, or `QuantileModel::fit_multi`.
- Select inference explicitly (`newey_west_hac`, `driscoll_kraay_se`, `cluster_robust_cov`, `two_way_cluster_cov`, `white_hc`, `quantile_sandwich_cov`, `wald_joint_test`, `permutation_test_freedman_lane_with_threads`).
- Run stress tests via `run_climate_stress_test(&records, StressResponseModel::PenalizedSpline(&sp_fit), &stress_cfg)?`.
