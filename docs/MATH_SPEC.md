# Mathematical Specification — `loadfcst-rs`

**Electricity Load Forecasting & Climate-Damage Temperature-Response Econometrics in Pure Base Rust**

This document defines the exact statistical models, optimization formulations, matrix dimensions, covariance estimators, degrees-of-freedom (DOF) adjustments, numerical stability guarantees, edge cases, algorithmic complexities, and academic references implemented in `loadfcst-core`. Every estimator is designed for IEEE-754 `f64` parity within $10^{-9}$ against reference implementations (SciPy/statsmodels, R `mgcv`/`quantreg`/`sandwich`/`plm`, and Stata `xtscc`).

---

## 1. Notation & Numerical Precision Foundations

### 1.1 Conventions

- Observations are indexed by $t \in \{1, \dots, n\}$ for single-series hourly or daily data (with $n = 8{,}760$ for 1-year hourly parity datasets and $n = 43{,}800$ for 5-year hourly benchmarks), or by $(i, t)$ with $i \in \mathcal{I}_t \subseteq \{1, \dots, N\}$ and $t \in \{1, \dots, T\}$ ($n = \sum_{t=1}^T |\mathcal{I}_t|$) for balanced or unbalanced panel data.
- Design matrices are stored in row-major dense `f64` layout: $X \in \mathbb{R}^{n \times p}$, response vector $y \in \mathbb{R}^n$, parameter vector $\beta \in \mathbb{R}^p$, residual vector $\hat{e} = y - X\hat{\beta} \in \mathbb{R}^n$.
- Machine epsilon for IEEE-754 `f64` is $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.220446049250313 \times 10^{-16}$.
- Temperatures $T_t$ are represented in degrees Celsius ($^\circ\text{C}$) by default (with explicit conversion utilities $T_{^\circ\text{C}} = \frac{5}{9}(T_{^\circ\text{F}} - 32)$ when working with US NOAA/EIA Fahrenheit conventions such as the $65^\circ\text{F} = 18.333\bar{3}^\circ\text{C}$ degree-day base).

### 1.2 Compensated Accumulation & Stability Primitives

1. **Neumaier-Kahan Compensated Summation**:
   For sequences $\{a_i\}_{i=1}^n$ (long inner products, SSE, score accumulations over $n = 43{,}800$ observations):
   $$s_i = s_{i-1} + a_i, \qquad c_i = c_{i-1} + \begin{cases} (s_{i-1} - s_i) + a_i, & |s_{i-1}| \ge |a_i|, \\ (a_i - s_i) + s_{i-1}, & |s_{i-1}| < |a_i|, \end{cases}$$
   returning $s_n + c_n$, reducing worst-case rounding error from $O(n \varepsilon_{\text{mach}})$ to $O(\varepsilon_{\text{mach}} + n \varepsilon_{\text{mach}}^2)$.

2. **Welford Online Mean & Variance**:
   $$\mu_i = \mu_{i-1} + \frac{a_i - \mu_{i-1}}{i}, \qquad M_{2,i} = M_{2,i-1} + (a_i - \mu_{i-1})(a_i - \mu_i),$$
   yielding unbiased sample variance $s^2 = M_{2,n} / (n - 1)$ for $n \ge 2$ without catastrophic cancellation.

3. **Log-Sum-Exp**:
   $$\text{LSE}(x_1, \dots, x_n) = m + \ln \sum_{i=1}^n \exp(x_i - m), \qquad m = \max_{1 \le i \le n} x_i.$$

4. **Linear Solvers & Rank Determination**:
   - **Column-Pivoted Householder QR** ($X \Pi = Q R$, $\Pi$ permutation matrix, $Q^\top Q = I$, $R \in \mathbb{R}^{p \times p}$ upper triangular): Primary solver for OLS and stacked penalized least squares. Avoids forming $X^\top X$ and squaring the condition number $\kappa(X^\top X) = \kappa(X)^2$. Numerical rank $r$ is determined by:
     $$r = \max \left\{ j \in \{1,\dots,p\} : |R_{jj}| > \tau_{\text{rank}} \right\}, \qquad \tau_{\text{rank}} = \max(n, p) \cdot \varepsilon_{\text{mach}} \cdot |R_{11}|.$$
     Complexity: $O(2 n p^2 - \frac{2}{3} p^3)$ flops, $O(n p)$ memory.
   - **Cholesky Factorization ($A = L L^\top$)**: Primary solver for strictly symmetric positive definite (SPD) systems ($p \times p$ penalized normal equations, IPM Newton systems $X^\top W X$, covariance draws). Complexity: $O(\frac{1}{3} p^3)$ flops. If a diagonal pivot satisfies $d_j \le \tau_{\text{spd}} \max_k A_{kk}$, fallback to pivoted $L D L^\top$ or Jacobi eigendecomposition.
   - **LU Factorization with Partial Pivoting ($P A = L U$)**: General non-symmetric square linear systems. Complexity: $O(\frac{2}{3} p^3)$ flops.
   - **Symmetric Jacobi Eigendecomposition** ($A = V \Lambda V^\top$): Used for spline penalty matrix square-root factorization $P = R_P^\top R_P$, pseudo-determinant $\log |\lambda P|_+$ in REML, and PSD verification of HAC matrices. Complexity: $O(p^3)$ for moderate $p$.

---

## 2. Tao Hong (2014, GEFCom) Vanilla & Recency-Effect Hourly Load Benchmark

**Primary References**: Hong, Gui, Baran & Willis (2010); Hong, Pinson & Fan (2014, *IJF*); Wang, Liu & Hong (2016, *IJF*).

### 2.1 Vanilla Benchmark Model

The canonical GEFCom2012/2014 multiple linear regression benchmark models hourly electricity load $L_t$ (MW) as a function of a linear time trend, calendar indicators, day-of-week by hour-of-day interactions, and a cubic temperature polynomial interacted with month-of-year and hour-of-day:

$$
\begin{aligned}
L_t &= \beta_0 + \beta_{\text{tr}} \cdot t
+ \sum_{m=2}^{12} \beta_{M,m} M_{t,m}
+ \sum_{d=1}^{6} \beta_{W,d} W_{t,d}
+ \sum_{h=1}^{23} \beta_{H,h} H_{t,h}
+ \sum_{d=1}^{6} \sum_{h=1}^{23} \beta_{WH,d,h} W_{t,d} H_{t,h} \\
&\quad + \sum_{k=1}^{3} \gamma_k T_t^k
+ \sum_{k=1}^{3} \sum_{m=2}^{12} \gamma_{k,m} T_t^k M_{t,m}
+ \sum_{k=1}^{3} \sum_{h=1}^{23} \eta_{k,h} T_t^k H_{t,h}
+ \varepsilon_t,
\end{aligned}
$$

where:
- $t \in \{1, \dots, n\}$ is the hourly time index (scaled internally to $\tilde{t} = t / n$ during QR to keep column norms balanced, then back-transformed to $\hat{\beta}_{\text{tr}} = \tilde{\beta}_{\text{tr}} / n$);
- $M_{t,m} = \mathbb{I}(\text{month}(t) = m)$ for $m \in \{2,\dots,12\}$ (reference category: January, $m = 1$);
- $W_{t,d} = \mathbb{I}(\text{dow}(t) = d)$ for $d \in \{1,\dots,6\}$ (reference category: Monday, $d = 0$; convention $0 = \text{Mon}, \dots, 6 = \text{Sun}$);
- $H_{t,h} = \mathbb{I}(\text{hour}(t) = h)$ for $h \in \{1,\dots,23\}$ (reference category: hour $0$);
- $T_t$ is concurrent dry-bulb temperature at hour $t$.

#### Exact Matrix Dimensions (Vanilla Full-Rank)

| Feature Block | Formula | Column Count |
|---|---|---:|
| Intercept | $1$ | $1$ |
| Linear trend | $t$ | $1$ |
| Month main effects | $M_{t,2},\dots,M_{t,12}$ | $11$ |
| Day-of-week main effects | $W_{t,1},\dots,W_{t,6}$ | $6$ |
| Hour-of-day main effects | $H_{t,1},\dots,H_{t,23}$ | $23$ |
| Day-of-week $\times$ Hour interactions | $W_{t,d} H_{t,h}$ | $6 \times 23 = 138$ |
| Temperature polynomial | $T_t, T_t^2, T_t^3$ | $3$ |
| Temperature polynomial $\times$ Month | $T_t^k M_{t,m}$ | $3 \times 11 = 33$ |
| Temperature polynomial $\times$ Hour | $T_t^k H_{t,h}$ | $3 \times 23 = 69$ |
| **Total ($p_{\text{vanilla}}$)** | | **$285$** |

Optional holiday block: either remap public holidays to Sunday ($W_{t,6} = 1$, adding $0$ columns) or include an additive holiday indicator interacted with hour-of-day ($I_{\text{hol},t}$ and $I_{\text{hol},t} H_{t,h}$, adding $24$ columns).

### 2.2 Recency-Effect Extension (Wang, Liu & Hong 2016)

Thermal inertia of building envelopes causes electricity demand at hour $t$ to respond to recent temperature history. For hourly lag order $H \in \{0, \dots, 24\}$ and daily moving-average lag order $D \in \{0, \dots, 7\}$, define:

1. **Lagged hourly temperatures**: $T_{t-j}$ for $j = 1, \dots, H$.
2. **Lagged 24-hour moving-average temperatures**:
   $$\tilde{T}_{t,d} = \frac{1}{24} \sum_{j = 24(d-1)+1}^{24d} T_{t-j}, \qquad d = 1, \dots, D.$$

Let $\mathcal{Z}_t = \{T_{t-1}, \dots, T_{t-H}, \tilde{T}_{t,1}, \dots, \tilde{T}_{t,D}\}$ denote the $K_{\text{rec}} = H + D$ recency temperature variables. The full recency-effect model appends:

$$\sum_{Z \in \mathcal{Z}_t} f_{\text{rec}}(Z_t, M_t, H_t)$$

with three configurable interaction scopes per recency variable $Z \in \mathcal{Z}_t$:
- `FullHourMonth` (Wang, Liu & Hong 2016 full specification): $\sum_{k=1}^3 \left(a_k Z_t^k + \sum_{m=2}^{12} a_{k,m} Z_t^k M_{t,m} + \sum_{h=1}^{23} b_{k,h} Z_t^k H_{t,h}\right)$ ($105$ columns per lag; total $p = 285 + 105(H+D)$).
- `HourOnly`: $\sum_{k=1}^3 \left(a_k Z_t^k + \sum_{h=1}^{23} b_{k,h} Z_t^k H_{t,h}\right)$ ($72$ columns per lag; total $p = 285 + 72(H+D)$).
- `CubicOnly`: $\sum_{k=1}^3 a_k Z_t^k$ ($3$ columns per lag; total $p = 285 + 3(H+D)$).

**Lag Truncation**: Effective sample begins at $t_0 = \max(H, 24D) + 1$, giving $n_{\text{eff}} = n - \max(H, 24D)$ complete observations with zero forward leakage.

**Recency Pair Selection**: Grid search over $(H, D) \in \mathcal{H} \times \mathcal{D}$ selecting:
$$(H^*, D^*) = \arg\min_{(H, D)} \text{MAPE}_{\text{val}}(H, D) \quad (\text{or } \text{RMSE}_{\text{val}}(H, D))$$
evaluated on a chronological validation holdout or rolling backtest, parallelized over $(H, D)$ candidates using `std::thread::scope`.

### 2.3 Estimation, Conditioning & Degrees of Freedom

- **Column Scaling & Exact Back-Transformation**: Before QR factorization, non-zero columns are scaled by $s_j = \|X_{\cdot j}\|_2 > 0$, solving $\tilde{X} \tilde{\beta} = y$ with $\tilde{X} = X D_s^{-1}$, then recovering $\hat{\beta} = D_s^{-1} \tilde{\beta}$ and $(X^\top X)^{-1} = D_s^{-1} (\tilde{R}^\top \tilde{R})^{-1} D_s^{-1}$. This eliminates Vandermonde ill-conditioning of $T^3$ and $t$ while remaining algebraically identical to unscaled OLS.
- **Optional Ridge Stabilization ($\lambda \ge 0$)**: For $\lambda = 0$, pure OLS via pivoted QR; for $\lambda > 0$, ridge penalty $\lambda \sum_{j \in \mathcal{P}} \beta_j^2$ applied to non-intercept coefficients via stacked QR.
- **Exact DOF**: $\nu = n_{\text{eff}} - r$ where $r = \text{rank}(X)$. Unbiased error variance $\hat{\sigma}^2 = \frac{1}{\nu} \sum_{t=t_0}^n \hat{e}_t^2$.
- **Edge Cases**: Sub-annual samples (fewer than 12 months present) produce zero columns in $M_{t,m}$; pivoted QR automatically detects $r < p$, sets collinear coefficients to $0$ (flagged in `dropped_columns`), and adjusts $\nu = n_{\text{eff}} - r$.
- **Complexity**: $O(n_{\text{eff}} p^2)$ for QR estimation; for $n = 43{,}800$ and $p = 285$, $\approx 3.5 \times 10^9$ flops ($\sim 0.4\text{--}1.0\text{ s}$ single-core or $<0.2\text{ s}$ with blocked multi-threaded accumulation).

---

## 3. Penalized Cubic B-Splines, Temperature-Bin & HDD/CDD Climate-Damage Models

**Primary References**: Auffhammer & Mansur (2014, *Energy Economics*); Deschenes & Greenstone (2011, *AEJ: Applied Economics*); Eilers & Marx (1996, *Statistical Science*); Wood (2011, *JRSS-B*; 2017).

### 3.1 Cubic B-Spline Basis & Exact Derivatives

Let $[a, b]$ be the temperature support (e.g., $[\min_t T_t, \max_t T_t]$ or configured domain bounds) with $K_{\text{int}} \ge 1$ strictly increasing interior knots $a < \xi_1 < \dots < \xi_{K_{\text{int}}} < b$. For spline degree $k = 3$ (order $k + 1 = 4$), form the clamped knot sequence $\mathbf{t} = (t_0, \dots, t_{J+k})$ of length $J + k + 1$ with $J = K_{\text{int}} + k + 1 = K_{\text{int}} + 4$ basis functions:
$$t_0 = \dots = t_k = a, \qquad t_{k+j} = \xi_j \;\;(j=1,\dots,K_{\text{int}}), \qquad t_J = \dots = t_{J+k} = b.$$

Interior knots are placed via one of three deterministic rules:
1. `Uniform`: $\xi_j = a + \frac{j}{K_{\text{int}} + 1}(b - a)$.
2. `Quantile`: $\xi_j = \hat{Q}_T\left(\frac{j}{K_{\text{int}} + 1}\right)$ using Hyndman-Fan Type 7 linear interpolation, deduplicated if ties occur.
3. `Custom(Vec<f64>)`: caller-supplied strictly increasing knots inside $(a, b)$.

**Cox-de Boor Recursion**:
$$B_{j,0}(x) = \begin{cases} 1, & t_j \le x < t_{j+1}, \\ 1, & x = b \text{ and } t_j < t_{j+1} = b, \\ 0, & \text{otherwise}, \end{cases}$$
$$B_{j,d}(x) = \frac{x - t_j}{t_{j+d} - t_j} B_{j,d-1}(x) + \frac{t_{j+d+1} - x}{t_{j+d+1} - t_{j+1}} B_{j+1,d-1}(x), \qquad d = 1, \dots, k,$$
with the convention $0/0 = 0$ whenever a denominator vanishes.

**Analytic Derivatives**:
$$B'_{j,k}(x) = \frac{k}{t_{j+k} - t_j} B_{j,k-1}(x) - \frac{k}{t_{j+k+1} - t_{j+1}} B_{j+1,k-1}(x),$$
$$B''_{j,k}(x) = \frac{k}{t_{j+k} - t_j} B'_{j,k-1}(x) - \frac{k}{t_{j+k+1} - t_{j+1}} B'_{j+1,k-1}(x).$$

**Extrapolation Beyond $[a, b]$** (essential for CMIP6 $+2.5^\circ\text{C} / +4.0^\circ\text{C}$ extreme-heat stress projections):
- `LinearBoundary` (default): $C^1$-continuous linear continuation preserving boundary slope:
  $$B_j^{\text{ext}}(x) = \begin{cases} B_{j,k}(a) + B'_{j,k}(a)(x - a), & x < a, \\ B_{j,k}(x), & a \le x \le b, \\ B_{j,k}(b) + B'_{j,k}(b)(x - b), & x > b. \end{cases}$$
  This avoids explosive cubic polynomial runaway beyond the historical maximum temperature while keeping linearity in spline parameters $\alpha$ (so delta-method and HAC variance formulas remain exact!).
- `Clamp`: evaluate at $\text{clamp}(x, a, b)$ (conservative zero marginal slope outside historical support).

**Identifiability with Intercept / Fixed Effects**:
Since $\sum_{j=0}^{J-1} B_{j,k}(x) \equiv 1$ for all $x \in [a, b]$, including an intercept creates one exact collinearity. We resolve identifiability via either:
- `SumToZero` (Wood `mgcv` standard): enforce $\mathbf{c}^\top \alpha = 0$ where $\mathbf{c} = B^\top \mathbf{1}_n \in \mathbb{R}^J$ via Householder orthogonal complement $Z_c \in \mathbb{R}^{J \times (J-1)}$ satisfying $\mathbf{c}^\top Z_c = 0$, $Z_c^\top Z_c = I_{J-1}$, setting reduced basis $\tilde{B} = B Z_c \in \mathbb{R}^{n \times (J-1)}$ and reduced penalty $\tilde{P}_B = Z_c^\top P Z_c \in \mathbb{R}^{(J-1) \times (J-1)}$.
- `AnchorReference(T_ref)`: reparameterize relative to comfort temperature $T_{\text{ref}}$ so $f(T_{\text{ref}}) = 0$ directly.

### 3.2 Penalty Matrices

1. **Exact Integrated Squared Second-Derivative Penalty ($\Omega$, O-Spline / Smoothing Spline)**:
   $$\Omega_{ij} = \int_a^b B''_{i,3}(t) B''_{j,3}(t)\,dt = \sum_{s : t_s < t_{s+1}} \int_{t_s}^{t_{s+1}} B''_{i,3}(t) B''_{j,3}(t)\,dt.$$
   Because $B''_{i,3}(t)$ is piecewise linear (degree 1) on every non-empty knot interval $[t_s, t_{s+1}]$, the product $B''_{i,3}(t) B''_{j,3}(t)$ is a polynomial of degree $\le 2$ on each span. Two-point Gauss-Legendre quadrature (exact up to degree $2 \cdot 2 - 1 = 3$), with nodes $u_{\pm} = \frac{t_s + t_{s+1}}{2} \pm \frac{t_{s+1} - t_s}{2\sqrt{3}}$ and weights $w_\pm = \frac{t_{s+1} - t_s}{2}$, computes every entry $\Omega_{ij}$ **analytically exact to machine precision**:
   $$\Omega_{ij} = \sum_{s : t_s < t_{s+1}} \frac{t_{s+1} - t_s}{2} \Big[ B''_{i,3}(u_-) B''_{j,3}(u_-) + B''_{i,3}(u_+) B''_{j,3}(u_+) \Big].$$
   Matrix $\Omega \in \mathbb{R}^{J \times J}$ is symmetric positive semidefinite with $\text{rank}(\Omega) = J - 2$ (nullspace spanned by constant and linear functions of $T$).

2. **Second-Order Difference Penalty ($P_{\text{diff}}$, Eilers & Marx 1996 P-Spline)**:
   $$D_2 \in \mathbb{R}^{(J-2) \times J}, \qquad (D_2 \alpha)_r = \alpha_{r+2} - 2\alpha_{r+1} + \alpha_r, \qquad P_{\text{diff}} = D_2^\top D_2.$$
   Also symmetric positive semidefinite with $\text{rank}(P_{\text{diff}}) = J - 2$.

### 3.3 Penalized Least Squares, GCV & REML Smoothing Selection

Let $X = [Z, \tilde{B}] \in \mathbb{R}^{n \times p}$ with $q$ unpenalized covariates $Z$ (intercept, calendar/weather controls, trends, fixed effects) and $J_c$ constrained spline columns $\tilde{B}$ ($p = q + J_c$), and block penalty:
$$\tilde{P} = \begin{pmatrix} 0_{q \times q} & 0_{q \times J_c} \\ 0_{J_c \times q} & \tilde{P}_B \end{pmatrix} \in \mathbb{R}^{p \times p}.$$

For smoothing parameter $\lambda \ge 0$, the penalized estimator solves:
$$\hat{\theta}(\lambda) = \arg\min_{\theta \in \mathbb{R}^p} \left\{ \|y - X\theta\|_2^2 + \lambda \, \theta^\top \tilde{P} \theta \right\} \implies (X^\top X + \lambda \tilde{P}) \hat{\theta}(\lambda) = X^\top y.$$

**Numerically Stable QR Augmentation**: Compute eigendecomposition $\tilde{P}_B = U_P \Lambda_P U_P^\top$ keeping strictly positive eigenvalues $\Lambda_{P,+} = \text{diag}(\mu_1, \dots, \mu_{r_P})$, form square-root factor $R_P = \Lambda_{P,+}^{1/2} U_{P,+}^\top \in \mathbb{R}^{r_P \times J_c}$, pad with $q$ leading zero columns to $\tilde{R}_P = [0_{r_P \times q}, R_P]$, and solve:
$$\min_{\theta} \left\| \begin{pmatrix} y \\ 0_{r_P} \end{pmatrix} - \begin{pmatrix} X \\ \sqrt{\lambda} \tilde{R}_P \end{pmatrix} \theta \right\|_2^2$$
via Householder QR. If $X = Q_X R_X$ is pre-factored once ($O(n p^2)$), each candidate $\lambda$ only requires factoring a tiny $(p + r_P) \times p$ matrix $\begin{pmatrix} R_X \\ \sqrt{\lambda} \tilde{R}_P \end{pmatrix}$ in $O(p^3)$ flops — independent of $n$!

Let $H_\lambda = (X^\top X + \lambda \tilde{P})^{-1}$ and hat matrix $S_\lambda = X H_\lambda X^\top$.
- **Effective Degrees of Freedom**:
  $$\text{edf}(\lambda) = \text{tr}(S_\lambda) = \text{tr}\big(H_\lambda (X^\top X)\big) = \text{tr}(H_\lambda R_X^\top R_X) = \|R_X L_H\|_F^2 \in [q + J_c - r_P, \, p],$$
  where $H_\lambda = L_H L_H^\top$.
- **Residual Sum of Squares**: $\text{RSS}(\lambda) = \|y - X\hat{\theta}(\lambda)\|_2^2 = \|y - Q_X Q_X^\top y\|_2^2 + \|Q_X^\top y - R_X \hat{\theta}(\lambda)\|_2^2$ (evaluated in $O(p^2)$ per $\lambda$!).
- **Generalized Cross-Validation (GCV)**:
  $$\text{GCV}(\lambda) = \frac{n \cdot \text{RSS}(\lambda)}{\big(n - \gamma_{\text{gcv}} \cdot \text{edf}(\lambda)\big)^2}, \qquad \gamma_{\text{gcv}} \ge 1.0 \text{ (default } 1.0\text{)}.$$
- **Restricted Maximum Likelihood (REML, Wood 2011)**:
  Let $M_0 = p - r_P$ be the nullspace dimension of $\tilde{P}$. Profiled negative log-REML (up to constants independent of $\lambda$):
  $$\mathcal{V}_{\text{REML}}(\lambda) = \frac{n - M_0}{2} \ln\left(\frac{\text{RSS}(\lambda) + \lambda \, \hat{\theta}(\lambda)^\top \tilde{P} \hat{\theta}(\lambda)}{n - M_0}\right) + \frac{1}{2} \ln |X^\top X + \lambda \tilde{P}| - \frac{1}{2} \sum_{j=1}^{r_P} \ln(\lambda \mu_j).$$
- **Optimization over $\lambda$**: Coarse grid over $\log_{10} \lambda \in [-6, 10]$ (33 points) followed by Brent's golden-section/parabolic minimization around the global grid minimum to tolerance $10^{-8}$ in $\log_{10} \lambda$.

**Covariance & Confidence Bands for Spline Curve**:
With $\hat{\sigma}^2 = \frac{\text{RSS}(\lambda)}{n - \text{edf}(\lambda)}$:
- Frequentist classical covariance: $\hat{V}_f = \hat{\sigma}^2 H_\lambda (X^\top X) H_\lambda$.
- Bayesian posterior covariance (Marra & Wood 2012): $\hat{V}_b = \hat{\sigma}^2 H_\lambda$.
- HAC / Driscoll-Kraay robust penalized covariance:
  $$\hat{V}_{\text{HAC}} = c_{\text{dof}} \cdot n \cdot H_\lambda \hat{\Omega}_{\text{HAC}} H_\lambda$$
  where $\hat{\Omega}_{\text{HAC}}$ is estimated from scores $s_t = x_t \hat{e}_t$ (Section 4).
For the relative temperature-response curve $\Delta \hat{f}(T) = \big(\tilde{b}(T) - \tilde{b}(T_{\text{ref}})\big)^\top \hat{\alpha}$, its standard error is:
$$\text{SE}\big(\Delta \hat{f}(T)\big) = \sqrt{\big(\tilde{b}(T) - \tilde{b}(T_{\text{ref}})\big)^\top \hat{V}_{\alpha\alpha} \big(\tilde{b}(T) - \tilde{b}(T_{\text{ref}})\big)}.$$

### 3.4 Deschenes & Greenstone (2011) Temperature-Bin Climate-Damage Response Model

For hourly, daily, or panel observations $(i, t)$ with $B$ mutually exclusive temperature bins $\mathcal{B}_1 = (-\infty, c_1), \mathcal{B}_2 = [c_1, c_2), \dots, \mathcal{B}_B = [c_{B-1}, +\infty)$ and omitted comfort reference bin $b^* \in \{1,\dots,B\}$ (e.g., $[15^\circ\text{C}, 20^\circ\text{C})$ or $[60^\circ\text{F}, 65^\circ\text{F})$):

1. **High-Frequency Indicator Specification** (hourly or daily load):
   $$y_{it} = \sum_{b \neq b^*} \theta_b \, \mathbb{I}(T_{it} \in \mathcal{B}_b) + Z_{it}^\top \gamma + \mu_i + \lambda_t + \varepsilon_{it}.$$
2. **Aggregated Exposure-Count Specification** (monthly/annual log load, Deschenes & Greenstone 2011 eq. 2; Auffhammer & Mansur 2014):
   $$Y_{ip} = \sum_{b \neq b^*} \theta_b \, D_{ip,b} + Z_{ip}^\top \gamma + \mu_i + \lambda_p + \varepsilon_{ip}, \qquad D_{ip,b} = \sum_{d \in p} \mathbb{I}(T_{id} \in \mathcal{B}_b).$$
   Because $\sum_{b=1}^B D_{ip,b}$ equals the number of days/hours in period $p$ (absorbed by $\lambda_p$ or constant), $\theta_b$ measures the causal effect on $Y_{ip}$ of replacing one day/hour in the comfort bin $b^*$ with one day/hour in bin $\mathcal{B}_b$.

**Fixed-Effects Absorption (Two-Way Within Transformation)**:
- **One-way FE** ($\mu_i$): $\tilde{w}_{it} = w_{it} - \bar{w}_i$.
- **Balanced Two-Way FE** ($\mu_i + \lambda_t$): exact closed-form projection $\tilde{w}_{it} = w_{it} - \bar{w}_{i\cdot} - \bar{w}_{\cdot t} + \bar{w}_{\cdot\cdot}$.
- **Unbalanced Two-Way FE**: alternating orthogonal projections (Gauss-Seidel / Halperin method) iterating $w \leftarrow w - \bar{w}_{i\cdot}$ and $w \leftarrow w - \bar{w}_{\cdot t}$ until $\max(\|\Delta_i\|_\infty, \|\Delta_t\|_\infty) < 10^{-12}$.
- **Absorbed Degrees of Freedom**: For $G_1$ unit groups, $G_2$ time groups, and $C_{\text{conn}}$ connected bipartite components (found via BFS/union-find over the $(i, t)$ incidence graph):
  $$p_{\text{fe}} = G_1 + G_2 - C_{\text{conn}}, \qquad \nu = n - p_{\text{slope}} - p_{\text{fe}}.$$
  Note: omitting the global intercept when FE are absorbed ensures $p_{\text{slope}} = (B - 1) + q_Z$ without redundant rank deficiency.

### 3.5 Piecewise-Linear & Nonlinear HDD/CDD Response Model

For heating base $T_{\text{heat}}$ and cooling base $T_{\text{cool}}$ ($T_{\text{heat}} \le T_{\text{cool}}$, standard single-kink NOAA/EIA base $T_{\text{heat}} = T_{\text{cool}} = 18.333\bar{3}^\circ\text{C} = 65^\circ\text{F}$):
$$\text{HDD}_t = \max(0, T_{\text{heat}} - T_t), \qquad \text{CDD}_t = \max(0, T_t - T_{\text{cool}}).$$

Linear or quadratic-tail specification:
$$y_t = \beta_0 + \beta_H \text{HDD}_t + \beta_{H2} \text{HDD}_t^2 + \beta_C \text{CDD}_t + \beta_{C2} \text{CDD}_t^2 + Z_t^\top \gamma + \varepsilon_t$$
(with $\beta_{H2} = \beta_{C2} = 0$ in the strictly piecewise-linear kink model). When `estimate_thresholds = true`, optimal $(T_{\text{heat}}^*, T_{\text{cool}}^*)$ are obtained by profile least-squares grid search over the empirical $[q_{0.15}, q_{0.85}]$ temperature range with $T_{\text{heat}} \le T_{\text{cool}}$, minimizing $\text{RSS}(T_{\text{heat}}, T_{\text{cool}})$.

---

## 4. Newey-West HAC & Driscoll-Kraay Covariance Estimators

**Primary References**: Newey & West (1987, *Econometrica*); Newey & West (1994, *ReStud*); Andrews (1991, *Econometrica*); Driscoll & Kraay (1998, *REStat*); Hoechle (2007, *Stata Journal*).

### 4.1 Newey-West HAC Estimator (Time Series)

Given design matrix $X \in \mathbb{R}^{T \times p}$, residuals $\hat{e} \in \mathbb{R}^T$, and inverse Hessian / bread matrix $H = (X^\top X + \lambda \tilde{P})^{-1} \in \mathbb{R}^{p \times p}$ (with $\lambda = 0$ for OLS), define score vectors $s_t = x_t \hat{e}_t \in \mathbb{R}^p$ for $t = 1, \dots, T$.

Sample score autocovariance at lag $\ell \in \{0, 1, \dots, L\}$:
$$\hat{\Gamma}_\ell = \frac{1}{T} \sum_{t=\ell+1}^{T} s_t s_{t-\ell}^\top \in \mathbb{R}^{p \times p}.$$

Long-run variance (meat) matrix:
$$\hat{\Omega}_{\text{HAC}} = \hat{\Gamma}_0 + \sum_{\ell=1}^{L_{\max}} w(\ell, b) \left( \hat{\Gamma}_\ell + \hat{\Gamma}_\ell^\top \right).$$

**Kernel Weight Functions**:
1. **Bartlett (Newey-West 1987, guaranteed PSD for all $L \ge 0$)**:
   $$w_{\text{Bart}}(\ell, L) = \begin{cases} 1 - \dfrac{\ell}{L + 1}, & 1 \le \ell \le L, \\ 0, & \ell > L. \end{cases}$$
2. **Parzen** (guaranteed PSD, higher-order convergence $O(T^{-4/5})$):
   $$w_{\text{Parz}}(z) = \begin{cases} 1 - 6 z^2 + 6 |z|^3, & 0 \le |z| \le \tfrac{1}{2}, \\ 2 (1 - |z|)^3, & \tfrac{1}{2} < |z| \le 1, \\ 0, & |z| > 1, \end{cases} \qquad z = \frac{\ell}{L + 1}.$$
3. **Quadratic Spectral (Andrews 1991, optimal asymptotic MSE, guaranteed PSD)**:
   $$w_{\text{QS}}(z) = \frac{25}{12 \pi^2 z^2} \left( \frac{\sin(6 \pi z / 5)}{6 \pi z / 5} - \cos(6 \pi z / 5) \right), \qquad z = \frac{\ell}{b_T}, \quad L_{\max} = T - 1.$$

**Sandwich Covariance & Small-Sample DOF Correction**:
$$\hat{V}_{\text{NW}} = c_{\text{dof}} \cdot T \cdot H \, \hat{\Omega}_{\text{HAC}} \, H, \qquad c_{\text{dof}} = \begin{cases} 1, & \text{None (asymptotic)}, \\ \dfrac{T}{T - r_{\text{eff}}}, & \text{FiniteSampleDof (matches statsmodels/sandwich)}. \end{cases}$$
Here $r_{\text{eff}} = r$ for OLS (or $\text{edf}(\lambda)$ for penalized splines, or $p_{\text{slope}} + p_{\text{fe}}$ for absorbed FE).

**Newey-West (1994) Automatic Bandwidth Selection (Bartlett Kernel)**:
1. Construct scalar combined score $v_t = \sum_{j \in \mathcal{J}} s_{t,j}$ where $\mathcal{J}$ excludes the constant intercept column (matching Newey & West 1994 §3 and R `sandwich::bwNeweyWest`). If the model has only an intercept, include it.
2. Pilot lag order: $n_T = \left\lfloor 4 (T / 100)^{2/9} \right\rfloor$.
3. Scalar autocovariances: $\hat{\sigma}_j = \frac{1}{T} \sum_{t=j+1}^{T} v_t v_{t-j}$ for $j = 0, 1, \dots, n_T$.
4. Spectral derivatives at zero frequency:
   $$\hat{s}^{(0)} = \hat{\sigma}_0 + 2 \sum_{j=1}^{n_T} \hat{\sigma}_j, \qquad \hat{s}^{(1)} = 2 \sum_{j=1}^{n_T} j \, \hat{\sigma}_j.$$
5. Optimal truncation lag:
   $$\hat{\gamma} = 1.1447 \left( \frac{\hat{s}^{(1)}}{\hat{s}^{(0)}} \right)^{2/3}, \qquad L^* = \min\Big(T - 1, \; \max\big(0, \; \lfloor \hat{\gamma} \, T^{1/3} \rfloor\big)\Big).$$
   (Edge case: if $|\hat{s}^{(0)}| \le \varepsilon_{\text{mach}}$, fall back to rule-of-thumb $L^* = \lfloor 4(T/100)^{2/9} \rfloor$.)

**Andrews (1991) Parametric AR(1) Plug-in Bandwidth** (optional):
Fit AR(1) $s_{t,j} = \hat{\rho}_j s_{t-1,j} + u_{t,j}$ to each non-intercept score component ($j \in \mathcal{J}$), compute $\hat{\sigma}_j^2 = \frac{1}{T-1}\sum u_{t,j}^2$, and plug into:
$$\hat{\alpha}(1) = \frac{\sum_{j \in \mathcal{J}} \frac{4 \hat{\rho}_j^2 \hat{\sigma}_j^4}{(1 - \hat{\rho}_j)^6 (1 + \hat{\rho}_j)^2}}{\sum_{j \in \mathcal{J}} \frac{\hat{\sigma}_j^4}{(1 - \hat{\rho}_j)^4}}, \qquad b_{\text{Bart}}^* = 1.1447 \big(\hat{\alpha}(1) T\big)^{1/3}, \qquad L^* = \lfloor b_{\text{Bart}}^* \rfloor.$$

### 4.2 Driscoll-Kraay (1998) Panel Covariance Estimator

For panel data with cross-sectional regions/utilities $i \in \mathcal{I}_t$ observed at discrete time index $t \in \{1, \dots, T\}$ (allowing unbalanced panels where $|\mathcal{I}_t|$ varies over $t$, total rows $n = \sum_{t=1}^T |\mathcal{I}_t|$):

1. **Cross-Sectional Score Aggregation**:
   $$h_t = \sum_{i \in \mathcal{I}_t} x_{it} \hat{e}_{it} \in \mathbb{R}^p, \qquad t = 1, \dots, T.$$
   (If a time gap exists in the calendar index, missing periods contribute $h_t = \mathbf{0}_p$ so lag $\ell$ respects true elapsed time.)
2. **Temporal Autocovariance of Cross-Sectional Sums**:
   $$\hat{\Omega}_j^{\text{DK}} = \sum_{t=j+1}^{T} h_t h_{t-j}^\top \in \mathbb{R}^{p \times p}, \qquad j = 0, 1, \dots, L.$$
3. **Bartlett-Weighted Meat Matrix**:
   $$\hat{S}_T^{\text{DK}} = \hat{\Omega}_0^{\text{DK}} + \sum_{j=1}^{L} \left(1 - \frac{j}{L + 1}\right) \left(\hat{\Omega}_j^{\text{DK}} + (\hat{\Omega}_j^{\text{DK}})^\top\right).$$
4. **Driscoll-Kraay Sandwich Matrix**:
   $$\hat{V}_{\text{DK}} = c_{\text{DK}} \cdot H \, \hat{S}_T^{\text{DK}} \, H,$$
   with selectable small-sample scaling:
   - `None` (Driscoll & Kraay 1998 asymptotic / R `plm::vcovSCC` default): $c_{\text{DK}} = 1$.
   - `FiniteSampleDof` (Hoechle 2007 Stata `xtscc` finite-sample adjustment):
     $$c_{\text{DK}} = \frac{n - 1}{n - r_{\text{eff}}} \cdot \frac{T}{T - 1}, \qquad \nu_{\text{DK}} = T - 1.$$
   Default lag rule (Hoechle 2007): $L = \lfloor 4 (T / 100)^{2/9} \rfloor$.

### 4.3 White Heteroskedasticity-Consistent Estimators (HC0–HC3)

For diagnostic comparison against HAC:
$$\hat{V}_{\text{HC}} = H \left( \sum_{t=1}^n \omega_t \, x_t x_t^\top \right) H, \qquad \omega_t = \begin{cases} \hat{e}_t^2, & \text{HC0}, \\ \frac{n}{n - r} \hat{e}_t^2, & \text{HC1}, \\ \frac{\hat{e}_t^2}{1 - h_{tt}}, & \text{HC2}, \\ \frac{\hat{e}_t^2}{(1 - h_{tt})^2}, & \text{HC3}, \end{cases}$$
where $h_{tt} = x_t^\top H x_t \in [0, 1)$ is the leverage (capped away from $1$ with error if $1 - h_{tt} \le \varepsilon_{\text{mach}}$).

### 4.4 Exact $t$-Statistics & Two-Sided $p$-Values

Given parameter estimate $\hat{\beta}_j$ and standard error $\text{SE}_j = \sqrt{\hat{V}_{jj}}$:
$$t_j = \frac{\hat{\beta}_j}{\text{SE}_j}, \qquad p_j = I_{\frac{\nu}{\nu + t_j^2}}\left(\frac{\nu}{2}, \frac{1}{2}\right),$$
where $I_x(a, b)$ is the regularized incomplete beta function evaluated via symmetry transformation ($x < \frac{a+1}{a+b+2}$) and Lentz's modified continued fraction to tolerance $10^{-14}$ in pure `std`. For asymptotic normal $z$-tests ($\nu = \infty$), $p_j = \text{erfc}(|z_j| / \sqrt{2})$.

**Complexity**: $O(L \cdot T p^2)$ for Newey-West HAC and $O(n p + L \cdot T p^2)$ for Driscoll-Kraay.

---

## 5. Double-Seasonal Holt-Winters (DSHW) Exponential Smoothing

**Primary References**: Taylor (2003, *JORS* 54(8), 799–805); Taylor, de Menezes & McSharry (2006, *IJF* 22(1), 1–16); Taylor & McSharry (2007, *IEEE TPS* 22(4), 2213–2219); Taylor (2010, *EJOR* 204(1), 139–152).

Hourly electricity load exhibits two nested seasonalities: intraday period $s_1 = 24$ hours and intraweek period $s_2 = 168$ hours ($s_2$ must be an integer multiple of $s_1$, $s_2 = 7 s_1$).

### 5.1 Multiplicative DSHW with AR(1) Adjustment (Taylor 2003)

Requires strictly positive series $y_t > 0$ for all $t = 1, \dots, n$, and minimum length $n \ge 2 s_2$ (336 hours = 2 weeks).

**State Transition Equations** ($t = 1, \dots, n$):
$$
\begin{aligned}
\tilde{y}_{t|t-1} &= (S_{t-1} + T_{t-1}) D_{t-s_1} W_{t-s_2}, \\
\hat{y}_{t|t-1} &= \tilde{y}_{t|t-1} + \phi \, e_{t-1}^{\text{raw}}, \qquad e_t^{\text{raw}} = y_t - \tilde{y}_{t|t-1}, \\
S_t &= \alpha \left( \frac{y_t}{D_{t-s_1} W_{t-s_2}} \right) + (1 - \alpha) (S_{t-1} + T_{t-1}), \\
T_t &= \gamma (S_t - S_{t-1}) + (1 - \gamma) T_{t-1}, \\
D_t &= \delta \left( \frac{y_t}{S_t W_{t-s_2}} \right) + (1 - \delta) D_{t-s_1}, \\
W_t &= \omega \left( \frac{y_t}{S_t D_{t-s_1}} \right) + (1 - \omega) W_{t-s_2}.
\end{aligned}
$$

**$k$-Step-Ahead Point Forecast** ($k \ge 1$):
$$\hat{y}_{t+k|t} = (S_t + k T_t) \, D_{t + k - s_1 \lceil k / s_1 \rceil} \, W_{t + k - s_2 \lceil k / s_2 \rceil} + \phi^k \, e_t^{\text{raw}}.$$

*(Note: Setting $\gamma = 0, T_0 = 0$ gives the no-trend specification often preferred for short-term 24h–168h load forecasting; setting $\phi = 0$ disables the AR(1) residual correction.)*

### 5.2 Additive DSHW with AR(1) Adjustment

Valid for arbitrary real-valued series $y_t \in \mathbb{R}$ ($n \ge 2 s_2$):
$$
\begin{aligned}
\tilde{y}_{t|t-1} &= S_{t-1} + T_{t-1} + D_{t-s_1} + W_{t-s_2}, \\
\hat{y}_{t|t-1} &= \tilde{y}_{t|t-1} + \phi \, e_{t-1}^{\text{raw}}, \qquad e_t^{\text{raw}} = y_t - \tilde{y}_{t|t-1}, \\
S_t &= \alpha (y_t - D_{t-s_1} - W_{t-s_2}) + (1 - \alpha)(S_{t-1} + T_{t-1}), \\
T_t &= \gamma (S_t - S_{t-1}) + (1 - \gamma) T_{t-1}, \\
D_t &= \delta (y_t - S_t - W_{t-s_2}) + (1 - \delta) D_{t-s_1}, \\
W_t &= \omega (y_t - S_t - D_{t-s_1}) + (1 - \omega) W_{t-s_2}, \\
\hat{y}_{t+k|t} &= S_t + k T_t + D_{t + k - s_1 \lceil k / s_1 \rceil} + W_{t + k - s_2 \lceil k / s_2 \rceil} + \phi^k \, e_t^{\text{raw}}.
\end{aligned}
$$

### 5.3 Initialization from First Two Weekly Cycles

Using the first $2 s_2$ observations $\{y_1, \dots, y_{2 s_2}\}$ (following Taylor 2003 §2):
1. **Initial trend**:
   $$T_0 = \begin{cases} \dfrac{1}{s_2^2} \sum_{j=1}^{s_2} (y_{s_2 + j} - y_j), & \text{if } \text{include\_trend}, \\ 0, & \text{otherwise}. \end{cases}$$
2. **Initial level**:
   $$S_0 = \frac{1}{s_2} \sum_{j=1}^{s_2} y_j - \frac{s_2 + 1}{2} T_0.$$
3. **Initial intraday indices** ($h = 1, \dots, s_1$): Let $m_j^{\text{day}}$ be the centered 24-hour moving average (or daily block mean for day $\lfloor (j-1)/s_1 \rfloor$) across the first $2 s_2$ hours. Average $y_j / m_j^{\text{day}}$ (multiplicative) or $y_j - m_j^{\text{day}}$ (additive) across all days for each hour $h$, then normalize so $\frac{1}{s_1}\sum_{h=1}^{s_1} D_{h - s_1} = 1$ (mult) or $\sum_{h=1}^{s_1} D_{h - s_1} = 0$ (add).
4. **Initial intraweek indices** ($j = 1, \dots, s_2$): Compute the 2-week average at hour-of-week $j$, $\bar{y}_j^{(w)} = \frac{1}{2}(y_j + y_{j + s_2})$, remove trend-adjusted level and initial intraday factor $D_{((j-1) \bmod s_1) + 1 - s_1}$ (via division for mult, subtraction for add), and normalize so $\frac{1}{s_2}\sum_{j=1}^{s_2} W_{j - s_2} = 1$ (mult) or $\sum_{j=1}^{s_2} W_{j - s_2} = 0$ (add).
5. **Initial raw error**: $e_0^{\text{raw}} = 0$.

### 5.4 Parameter Optimization & Stability

Objective: minimize one-step-ahead sum of squared forecast errors over parameters $\theta = (\alpha, \gamma, \delta, \omega, \phi)$:
$$\min_{\theta \in \Theta} \; \text{SSE}(\theta) = \sum_{t=1}^{n} \left(y_t - \hat{y}_{t|t-1}(\theta)\right)^2$$
subject to $\alpha, \gamma, \delta, \omega \in [0, 1]$ and $\phi \in [0, 0.999]$ (or $(-0.999, 0.999)$).

- **Unconstrained Reparameterization**: Map $\eta \in \mathbb{R}^d$ via logistic sigmoid $\theta_i = \ell_i + (u_i - \ell_i)/(1 + e^{-\eta_i})$ to enforce strict interior/boundary feasibility.
- **Optimizer**: Multi-start Nelder-Mead simplex with Gao-Han (2012) dimension-adaptive reflection/expansion/contraction parameters, seeded across a structured initial parameter grid (including Taylor 2003's typical power-load optimum $\alpha \approx 0.05, \gamma \approx 0.0, \delta \approx 0.20, \omega \approx 0.25, \phi \approx 0.85$), followed by bounded coordinate polish. Multi-start evaluations run in parallel via `std::thread::scope`.
- **Numerical Guards**: In multiplicative mode, if any state $S_t, D_t, W_t \le 10^{-12}$ during trial optimization, return $+\infty$ penalty to reject unstable parameter vectors.
- **Complexity**: $O(n)$ time and $O(s_1 + s_2)$ working state memory per SSE evaluation; total fit $O(I \cdot n)$ for $I \sim 200\text{--}600$ evaluations.

---

## 6. Multi-Quantile Pinball-Loss Load Forecasting ($q = 0.05, \dots, 0.95$)

**Primary References**: Koenker & Bassett (1978, *Econometrica*); Portnoy & Koenker (1997, *Statistical Science*); Hong et al. (2016, *IJF*, GEFCom2014); Chernozhukov, Fernandez-Val & Galichon (2010, *Econometrica*).

### 6.1 Check Loss, Pinball Score, Winkler Score & CRPS

For quantile level $\tau \in (0, 1)$ and residual $u = y - \hat{q}_\tau$:
$$\rho_\tau(u) = u \big(\tau - \mathbb{I}(u < 0)\big) = \max\big(\tau u, \, (\tau - 1) u\big).$$

Across evaluation sample $t = 1, \dots, n$ and quantile grid $\mathcal{Q} = \{\tau_1 < \dots < \tau_M\}$ (default 19 quantiles $\tau_m = 0.05 m$ for $m = 1, \dots, 19$, spanning $0.05$ to $0.95$):
- **Per-quantile Pinball Loss**: $\text{PL}(\tau_m) = \frac{1}{n} \sum_{t=1}^n \rho_{\tau_m}(y_t - \hat{q}_{t,\tau_m})$.
- **Multi-Quantile Average Pinball Loss**: $\overline{\text{PL}} = \frac{1}{M} \sum_{m=1}^M \text{PL}(\tau_m)$.
- **Discrete CRPS Approximation** (on equally spaced quantile grid): $\widehat{\text{CRPS}} = 2 \cdot \overline{\text{PL}}$.
- **Winkler Score** for central $(1 - \alpha)$ prediction interval $[l_t, u_t] = [\hat{q}_{t,\alpha/2}, \hat{q}_{t,1-\alpha/2}]$:
  $$W_\alpha = \frac{1}{n} \sum_{t=1}^n \left[ (u_t - l_t) + \frac{2}{\alpha}(l_t - y_t)\mathbb{I}(y_t < l_t) + \frac{2}{\alpha}(y_t - u_t)\mathbb{I}(y_t > u_t) \right].$$
- **Empirical Coverage**: $\hat{C}_\alpha = \frac{1}{n} \sum_{t=1}^n \mathbb{I}(l_t \le y_t \le u_t)$ (target $1 - \alpha$) and **Sharpness** $\bar{w}_\alpha = \frac{1}{n}\sum_{t=1}^n (u_t - l_t)$.

### 6.2 Linear Program & Frisch-Newton Primal-Dual Interior Point Solver

Linear quantile regression at level $\tau \in (0, 1)$ solves:
$$\min_{\beta \in \mathbb{R}^p} \; \sum_{t=1}^n \rho_\tau(y_t - x_t^\top \beta).$$

**Primal LP**:
$$\min_{\beta \in \mathbb{R}^p, \, u \ge 0, \, v \ge 0} \; \tau \mathbf{1}_n^\top u + (1 - \tau) \mathbf{1}_n^\top v \qquad \text{s.t.} \quad X\beta + u - v = y.$$

**Shifted Bounded Dual LP** (Portnoy & Koenker 1997):
Let $d \in [0, 1]^n$ with upper-bound slack $s = \mathbf{1}_n - d \ge 0$. Dual problem:
$$\max_{d \in \mathbb{R}^n} \; y^\top d \qquad \text{s.t.} \quad X^\top d = (1 - \tau) X^\top \mathbf{1}_n, \quad d + s = \mathbf{1}_n, \quad d \ge 0, \; s \ge 0.$$

**KKT Optimality Conditions**:
$$
\begin{aligned}
X^\top d &= (1 - \tau) X^\top \mathbf{1}_n && \text{(dual feasibility)}, \\
d + s &= \mathbf{1}_n && \text{(box feasibility)}, \\
X\beta + u - v &= y && \text{(primal feasibility)}, \\
D v = \mathbf{0}, \quad S u &= \mathbf{0}, \quad d, s, u, v \ge 0 && \text{(complementary slackness)},
\end{aligned}
$$
where $D = \text{diag}(d)$, $S = \text{diag}(s)$, $U = \text{diag}(u)$, $V = \text{diag}(v)$. Duality gap is $g = d^\top v + s^\top u \ge 0$.

**Mehrotra Predictor-Corrector Iteration**:
At strictly interior iterate $(d, s, u, v) > 0$ with complementarity measure $\mu = \frac{d^\top v + s^\top u}{2n}$:
1. Define diagonal precision matrix $W = \text{diag}\left( w_1, \dots, w_n \right)$ with:
   $$w_i = \left( \frac{v_i}{d_i} + \frac{u_i}{s_i} \right)^{-1} > 0.$$
2. Form the $p \times p$ SPD normal matrix $A = X^\top W X$ and factor $A = L L^\top$ via Cholesky (reused for both affine predictor and corrector steps!).
3. **Affine-Scaling Predictor Step**: With dual residual $r_d = (1 - \tau) X^\top \mathbf{1}_n - X^\top d$ and primal residual $r_p = y - X\beta - u + v$ (maintaining $d + s = \mathbf{1}_n$ identically via $\Delta s = -\Delta d$), the linearized zero-centering KKT equations give:
   $$\Delta v_{\text{aff}} = -v - D^{-1} V \Delta d_{\text{aff}}, \qquad \Delta u_{\text{aff}} = -u + S^{-1} U \Delta d_{\text{aff}}.$$
   Substituting into $X \Delta \beta_{\text{aff}} + \Delta u_{\text{aff}} - \Delta v_{\text{aff}} = r_p$ cancels $-u + v$ on both sides and yields:
   $$X \Delta \beta_{\text{aff}} + W^{-1} \Delta d_{\text{aff}} = y - X\beta \implies \Delta d_{\text{aff}} = W (y - X\beta - X \Delta \beta_{\text{aff}}).$$
   Enforcing $X^\top \Delta d_{\text{aff}} = r_d$ gives the exact reduced $p \times p$ SPD Cholesky system:
   $$(X^\top W X) \Delta \beta_{\text{aff}} = X^\top W (y - X\beta) - r_d,$$
   from which $\Delta d_{\text{aff}}$, $\Delta s_{\text{aff}} = -\Delta d_{\text{aff}}$, $\Delta u_{\text{aff}}$, and $\Delta v_{\text{aff}}$ follow in $O(n p)$ flops.
4. Compute maximum primal/dual step lengths $\alpha_P^{\text{aff}}, \alpha_D^{\text{aff}} \in (0, 1]$ keeping $(d, s, u, v) > 0$, evaluate affine gap $\mu_{\text{aff}}$, and set Mehrotra centering parameter $\sigma = (\mu_{\text{aff}} / \mu)^3$.
5. **Corrector + Centering Step**: Solve with the SAME Cholesky factor $L$ of $X^\top W X$ using modified right-hand side incorporating second-order Mehrotra cross-terms $\Delta d_{\text{aff}} \odot \Delta v_{\text{aff}}$ and $\Delta s_{\text{aff}} \odot \Delta u_{\text{aff}}$ plus centering $\sigma \mu \mathbf{1}_n$:
   $$\xi_i = y_i - x_i^\top \beta + \frac{\sigma\mu - \Delta d_{\text{aff},i} \Delta v_{\text{aff},i}}{d_i} - \frac{\sigma\mu - \Delta s_{\text{aff},i} \Delta u_{\text{aff},i}}{s_i},$$
   $$(X^\top W X) \Delta \beta = X^\top W \xi - r_d.$$
6. Advance $(\beta, d, s, u, v)$ with fraction-to-boundary damping $\eta_{\text{damp}} = 0.99995$ until relative duality gap $g / (1 + |y^\top d|) < \text{tol}$ (default $\text{tol} = 10^{-10}$) and primal/dual infeasibility $< 10^{-10}$.

**Complexity**: $O(K_{\text{ipm}} (n p^2 + \frac{1}{3} p^3))$ per quantile with typically $K_{\text{ipm}} \in [12, 25]$. Across $M = 19$ quantiles, embarrassingly parallel via `std::thread::scope`.

### 6.3 Huber-Smoothed Penalized Quantile Regression (Optional Spline-QR)

When combining quantile regression with an $L_2$ roughness penalty $\frac{\lambda}{2}\theta^\top \tilde{P} \theta$ (e.g., penalized cubic B-spline quantile curves):
$$\min_{\theta \in \mathbb{R}^p} \; \frac{1}{n} \sum_{t=1}^n \rho_{\tau,\delta}(y_t - x_t^\top \theta) + \frac{\lambda}{2} \theta^\top \tilde{P} \theta,$$
where the smooth Huber-check loss with bandwidth $\delta > 0$ is:
$$\rho_{\tau,\delta}(u) = \begin{cases} \tau u - \frac{1}{2}\tau^2 \delta, & u > \tau \delta, \\ \frac{u^2}{2\delta}, & -(1-\tau)\delta \le u \le \tau \delta, \\ (\tau - 1) u - \frac{1}{2}(1-\tau)^2 \delta, & u < -(1-\tau)\delta. \end{cases}$$
Gradient and IRLS/semi-smooth Newton weights:
$$g(\theta) = -\frac{1}{n} X^\top \psi_{\tau,\delta}(y - X\theta) + \lambda \tilde{P}\theta, \qquad \psi_{\tau,\delta}(u) = \min\big(\tau, \, \max(\tau - 1, \, u / \delta)\big),$$
solved via continuation $\delta \in \{10^{-1}, 10^{-2}, 10^{-4}, 10^{-6}\} \cdot \text{MAD}(y)$ using damped Newton / IRLS iterations with exact line search.

### 6.4 Non-Crossing Quantile Rearrangement (Chernozhukov et al. 2010)

Independent estimation across $\tau_1 < \dots < \tau_M$ can occasionally yield quantile crossing $\hat{q}_{t,\tau_j} > \hat{q}_{t,\tau_{j+1}}$ in sparse extreme-temperature tails. Two remedies are supported:
1. `Rearrangement` (Chernozhukov, Fernandez-Val & Galichon 2010): Replace $(\hat{q}_{t,\tau_1}, \dots, \hat{q}_{t,\tau_M})$ with its non-decreasing order statistics $(\hat{q}_{t,(1)}, \dots, \hat{q}_{t,(M)})$ at each $t$. By Theorem 1 of Chernozhukov et al. (2010), rearrangement weakly dominates the unarranged curve in $L_p$ distance and average pinball loss.
2. `IsotonicPava`: Pool Adjacent Violators Algorithm (PAVA) projecting onto the monotone cone $\mathcal{M} = \{z \in \mathbb{R}^M : z_1 \le \dots \le z_M\}$ in $O(M)$ time per observation.

---

## 7. CMIP6 Extreme-Heat Peak-Demand Stress Projections

**Primary References**: Auffhammer, Baylis & Hausman (2017, *PNAS* 114(8), 1886–1891); Auffhammer & Mansur (2014, *Energy Economics*); Deschenes & Greenstone (2011, *AEJ: Applied Economics*); IPCC AR6 WG1 CMIP6 SSP projections.

### 7.1 Warming Scenario Transformations

Let $\{T_t, Z_t\}_{t=1}^n$ denote the baseline historical weather and calendar series. Each CMIP6 warming scenario $s \in \{1, \dots, S\}$ (including core policy milestones **SSP1-2.6 ($+1.5^\circ\text{C}$)**, **SSP2-4.5 ($+2.5^\circ\text{C}$)**, **SSP5-8.5 ($+4.0^\circ\text{C}$)**, plus a 20-scenario warming-and-heatwave grid spanning $+0.5^\circ\text{C}$ to $+5.0^\circ\text{C}$) maps $T_t \mapsto T_t^{(s)}$ via one of three transformations:

1. **Uniform Mean Shift**:
   $$T_t^{(s)} = T_t + \Delta_s.$$
2. **Seasonal & Diurnal Asymmetric Warming**:
   $$T_t^{(s)} = T_t + \Delta_{s, \text{season}(t)} + \alpha_{\text{diurnal}, s} \cos\left(\frac{2\pi (h(t) - h_{\text{peak}})}{24}\right),$$
   allowing stronger summer afternoon warming (typical mid-latitude continental CMIP6 signature) or nighttime urban heat-island warming.
3. **Location-Scale Extreme-Heat Tail Amplification**:
   $$T_t^{(s)} = T_t + \Delta_s + (\kappa_s - 1) \max(0, T_t - T_{\text{hot}}), \qquad \kappa_s \ge 1,$$
   where $T_{\text{hot}}$ is the empirical hot-tail threshold (e.g., local 90th percentile temperature), modeling both mean shift $\Delta_s$ and extreme-heatwave variance expansion $\kappa_s > 1$.

When recency-effect models (Section 2.2) are stressed, lagged hourly temperatures $T_{t-j}^{(s)}$ and lagged 24h moving averages $\tilde{T}_{t,d}^{(s)}$ are recomputed directly from the stressed series $\{T_t^{(s)}\}$ so thermal buildup during multi-day heatwaves is fully captured.

### 7.2 Peak-Demand & Energy Impact Metrics

Given fitted temperature-response model $\hat{f}$ (any of Tao Hong, Penalized Spline, Temperature-Bin, HDD/CDD, or Multi-Quantile):
- Baseline fitted demand $\hat{L}_t^{(0)} = \hat{f}(T_t, Z_t)$ and counterfactual stressed demand $\hat{L}_t^{(s)} = \hat{f}(T_t^{(s)}, Z_t)$.
- Pointwise climate damage (load delta): $\Delta \hat{L}_t^{(s)} = \hat{L}_t^{(s)} - \hat{L}_t^{(0)}$.
- **Annual / Total Energy Change**:
  $$\Delta E^{(s)} = \sum_{t=1}^n \Delta \hat{L}_t^{(s)} \;\;(\text{MWh}), \qquad \%\Delta E^{(s)} = 100 \cdot \frac{\Delta E^{(s)}}{\sum_{t=1}^n \hat{L}_t^{(0)}}.$$
- **Absolute Peak Demand Stress**:
  $$\Delta L_{\max}^{(s)} = \max_{1 \le t \le n} \hat{L}_t^{(s)} - \max_{1 \le t \le n} \hat{L}_t^{(0)} \;\;(\text{MW}), \qquad \%\Delta L_{\max}^{(s)} = 100 \cdot \frac{\Delta L_{\max}^{(s)}}{\max_t \hat{L}_t^{(0)}}.$$
- **Extreme Tail Peak Load Shifts**: Changes in empirical $95\text{th}$ and $99\text{th}$ percentiles $\Delta Q_{0.95}^{(s)}, \Delta Q_{0.99}^{(s)}$, plus probabilistic upper-quantile demand shift $\Delta \hat{q}_{0.95,\max}^{(s)}$ from Section 6.
- **Peak Capacity Exceedance Hours**: Given threshold $L_{\text{cap}}$ (default historical 99th percentile or $\max_t \hat{L}_t^{(0)}$):
  $$N_{\text{exc}}^{(s)} = \sum_{t=1}^n \mathbb{I}\big(\hat{L}_t^{(s)} > L_{\text{cap}}\big).$$

### 7.3 Uncertainty Quantification (Delta Method & Block Bootstrap)

1. **Analytical HAC Delta Method** (for aggregate/mean energy impact of linear-in-parameters models $\hat{L}_t = x_t^\top \hat{\beta}$):
   Let $\bar{d}_s = \frac{1}{n} \sum_{t=1}^n \big(x(T_t^{(s)}, Z_t) - x(T_t, Z_t)\big) \in \mathbb{R}^p$. Then $\Delta \bar{L}^{(s)} = \bar{d}_s^\top \hat{\beta}$ and:
   $$\text{SE}_{\text{delta}}\big(\Delta \bar{L}^{(s)}\big) = \sqrt{\bar{d}_s^\top \hat{V}_{\text{HAC}} \bar{d}_s}, \qquad \text{SE}_{\text{delta}}\big(\Delta E^{(s)}\big) = n \cdot \text{SE}_{\text{delta}}\big(\Delta \bar{L}^{(s)}\big).$$
2. **Parametric HAC / Krinsky-Robb Simulation** (fast non-smooth tail CI for $\max_t$, $Q_{0.95}$, $Q_{0.99}$, $N_{\text{exc}}$):
   Factor $\hat{V}_{\text{HAC}} = L_V L_V^\top$ (Cholesky / eigendecomposition), draw $\hat{\beta}^{(b)} = \hat{\beta} + L_V z^{(b)}$ with $z^{(b)} \sim \mathcal{N}(0, I_p)$ for $b = 1, \dots, B$, recompute $\hat{L}_t^{(s,b)}$ and $\psi^{(s,b)}$, and take empirical SD and $(\alpha/2, 1-\alpha/2)$ quantiles.
3. **Circular Moving-Block Bootstrap (Politis & Romano 1992)** (nonparametric time-series uncertainty):
   Draw $k_b = \lceil n / \ell \rceil$ starting indices uniformly from $\{1, \dots, n\}$ (wrapping modulo $n$) with block length $\ell$ (default $\ell = 168$ hours = 1 week for hourly data; $\ell = 14$ days for daily data), re-estimate the model on each resampled block series $b = 1, \dots, B$, and evaluate scenario functionals $\psi^{(s,b)}$. Parallelized over scenarios and bootstrap replications using `std::thread::scope` with independent deterministic `Xoshiro256PlusPlus` seeds derived via `SplitMix64`.

---

## 8. Rolling 365-Day Backtest & Forecast Evaluation Metrics

### 8.1 Point & Probabilistic Accuracy Metrics

For realized values $y_t$ and point forecasts $\hat{y}_t$ ($t = 1, \dots, m$):
- **RMSE**: $\sqrt{\frac{1}{m} \sum_{t=1}^m (y_t - \hat{y}_t)^2}$
- **MAE**: $\frac{1}{m} \sum_{t=1}^m |y_t - \hat{y}_t|$
- **MAPE (%)**: $\frac{100}{m} \sum_{t=1}^m \left| \frac{y_t - \hat{y}_t}{y_t} \right|$ (valid for $y_t \neq 0$; returns `LoadfcstError::DivisionByZero` if any $|y_t| \le \varepsilon_{\text{mach}}$)
- **sMAPE (%)**: $\frac{200}{m} \sum_{t=1}^m \frac{|y_t - \hat{y}_t|}{|y_t| + |\hat{y}_t|}$ (terms where $|y_t| + |\hat{y}_t| = 0$ contribute $0$)
- **MBE (Mean Bias Error)**: $\frac{1}{m} \sum_{t=1}^m (\hat{y}_t - y_t)$
- **Out-of-sample $R^2$**: $1 - \frac{\sum_{t=1}^m (y_t - \hat{y}_t)^2}{\sum_{t=1}^m (y_t - \bar{y})^2}$
- **Peak Load Error**: $\max_t \hat{y}_t - \max_t y_t$

### 8.2 Diebold-Mariano (1995) Predictive Accuracy Test with HAC Variance

Given two competing forecast error series $e_{1,t}, e_{2,t}$ ($t = 1, \dots, m$) and loss function $g(\cdot)$ (squared error $e^2$, absolute error $|e|$, or pinball loss $\rho_\tau(e)$), define loss differential $d_t = g(e_{1,t}) - g(e_{2,t})$ and mean $\bar{d} = \frac{1}{m}\sum_{t=1}^m d_t$. For forecast horizon $h \ge 1$, compute Bartlett HAC variance $\hat{\omega}_d^2 = \hat{\gamma}_0 + 2 \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L+1}\right) \hat{\gamma}_\ell$ (default $L = \max(h - 1, \lfloor 4(m/100)^{2/9}\rfloor)$) and Harvey-Leybourne-Newbold (1997) finite-sample adjusted statistic:
$$\text{DM} = \frac{\bar{d}}{\sqrt{\hat{\omega}_d^2 / m}}, \qquad \text{DM}_{\text{HLN}} = \text{DM} \cdot \sqrt{\frac{m + 1 - 2h + h(h - 1)/m}{m}} \sim t_{m - 1}.$$

### 8.3 Rolling 365-Day Benchmark Protocol

- **Full-Scale Dataset**: 5-year hourly series ($n = 43{,}800$ hours = $1{,}825$ days $\times 24$ hours).
- **Rolling Window**: Initial training set = first 4 years ($35{,}040$ hours). Advance forecast origin daily by $\Delta t = 24$ hours across all $365$ days of year 5 ($365$ folds $\times 24$-hour day-ahead horizon = $8{,}760$ out-of-sample hourly forecasts), supporting both `Expanding` and `Sliding(train_hours)` windows and configurable refit cadence (every day or every 7 days).
- **Parity Dataset**: Deterministic 1-year hourly dataset ($n = 8{,}760$ hours) plus real public NOAA GHCN / EIA empirical slices verified against independent Python/R scripts to parity tolerance $\le 10^{-9}$.

---

## 9. Summary of Algorithmic Complexities

| Algorithm | Time Complexity | Memory Complexity | Parallelization (`std::thread::scope`) |
|---|---|---|---|
| Column-Pivoted Householder QR OLS | $O(n p^2)$ | $O(n p)$ | Blocked $X^\top X$ / CV folds |
| Tao Hong Vanilla ($p = 285$) & Recency | $O(n_{\text{eff}} p^2)$ | $O(n_{\text{eff}} p)$ | Recency $(H, D)$ grid search |
| Penalized Cubic B-Spline + GCV/REML | $O(n p^2 + G \cdot p^3)$ | $O(n p + p^2)$ | Grid search over $\log \lambda$ |
| Two-Way FE Temperature-Bin Model | $O(I_{\text{fe}} n p + n p^2)$ | $O(n p)$ | Independent panel/bin models |
| Newey-West HAC / Driscoll-Kraay SE | $O(n p + L \cdot T p^2)$ | $O(T p + p^2)$ | Lag autocovariance accumulation |
| Double-Seasonal Holt-Winters (DSHW) | $O(I_{\text{opt}} \cdot n)$ | $O(n + s_2)$ | Multi-start Nelder-Mead starts |
| Multi-Quantile Frisch-Newton IPM ($M$ quantiles) | $O(M \cdot K_{\text{ipm}} (n p^2 + p^3))$ | $O(n p)$ per thread | Independent across $M$ quantiles |
| CMIP6 Stress Test ($S$ scenarios, $B$ bootstrap) | $O(S \cdot B \cdot n p)$ | $O(n p)$ | Across scenarios & bootstrap draws |
| Rolling 365-Day Backtest ($F$ folds) | $O(F \cdot C_{\text{fit}})$ | $O(n p)$ per worker | Across rolling folds |

---

## 10. Academic Citations

1. **Hong, T., Pinson, P., & Fan, S. (2014).** Global Energy Forecasting Competition 2012. *International Journal of Forecasting*, 30(2), 357–363.
2. **Hong, T., Gui, M., Baran, M. E., & Willis, H. L. (2010).** Modeling and forecasting hourly electric load by multiple linear regression with interactions. *IEEE PES General Meeting*, 1–8.
3. **Wang, P., Liu, B., & Hong, T. (2016).** Electric load forecasting with recency effect: A big data approach. *International Journal of Forecasting*, 32(3), 585–597.
4. **Hong, T., Pinson, P., Fan, S., Zareipour, H., Troccoli, A., & Hyndman, R. J. (2016).** Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond. *International Journal of Forecasting*, 32(3), 896–913.
5. **Auffhammer, M., & Mansur, E. T. (2014).** Measuring climatic impacts on energy consumption: A review of the empirical literature. *Energy Economics*, 46, 522–530.
6. **Auffhammer, M., Baylis, P., & Hausman, C. H. (2017).** Climate change is projected to have severe impacts on the frequency and intensity of peak electricity demand across the United States. *Proceedings of the National Academy of Sciences (PNAS)*, 114(8), 1886–1891.
7. **Deschenes, O., & Greenstone, M. (2011).** Climate change, mortality, and adaptation: Evidence from annual fluctuations in weather in the US. *American Economic Journal: Applied Economics*, 3(4), 152–185.
8. **Taylor, J. W. (2003).** Short-term electricity demand forecasting using double seasonal exponential smoothing. *Journal of the Operational Research Society*, 54(8), 799–805.
9. **Taylor, J. W., de Menezes, L. M., & McSharry, P. E. (2006).** A comparison of univariate methods for forecasting electricity demand up to a day ahead. *International Journal of Forecasting*, 22(1), 1–16.
10. **Taylor, J. W., & McSharry, P. E. (2007).** Short-term load forecasting methods: An evaluation based on European data. *IEEE Transactions on Power Systems*, 22(4), 2213–2219.
11. **Taylor, J. W. (2010).** Triple seasonal methods for short-term electricity demand forecasting. *European Journal of Operational Research*, 204(1), 139–152.
12. **Newey, W. K., & West, K. D. (1987).** A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
13. **Newey, W. K., & West, K. D. (1994).** Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4), 631–653.
14. **Andrews, D. W. K. (1991).** Heteroskedasticity and autocorrelation consistent covariance matrix estimation. *Econometrica*, 59(3), 817–858.
15. **Driscoll, J. C., & Kraay, A. C. (1998).** Consistent covariance matrix estimation with spatially dependent panel data. *Review of Economics and Statistics*, 80(4), 549–560.
16. **Hoechle, D. (2007).** Robust standard errors for panel regressions with cross-sectional dependence. *The Stata Journal*, 7(3), 281–312.
17. **Koenker, R., & Bassett, G. (1978).** Regression quantiles. *Econometrica*, 46(1), 33–50.
18. **Portnoy, S., & Koenker, R. (1997).** The Gaussian hare and the Laplacian tortoise: Computability of squared-error versus absolute-error estimators. *Statistical Science*, 12(4), 279–300.
19. **Chernozhukov, V., Fernandez-Val, I., & Galichon, A. (2010).** Quantile and probability curves without crossing. *Econometrica*, 78(3), 1093–1125.
20. **Eilers, P. H. C., & Marx, B. D. (1996).** Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2), 89–121.
21. **Wood, S. N. (2011).** Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric generalized linear models. *Journal of the Royal Statistical Society: Series B*, 73(1), 3–36.
22. **Wood, S. N. (2017).** *Generalized Additive Models: An Introduction with R* (2nd ed.). Chapman and Hall/CRC.
23. **Politis, D. N., & Romano, J. P. (1992).** A circular block-resampling procedure for stationary data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270.
24. **Diebold, F. X., & Mariano, R. S. (1995).** Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
25. **Harvey, D., Leybourne, S., & Newbold, P. (1997).** Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
