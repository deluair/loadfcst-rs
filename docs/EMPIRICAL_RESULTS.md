# Empirical Results — Real U.S. EIA Power-Sector Replication (`loadfcst-rs`)

Generated directly by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) executing the compiled pure-Rust `loadfcst` binary (`v0.1.0`, `0` external dependencies, `16` logical CPUs) on unmodified federal agency microdata in `$REAL_DATA_DIR`.

- **Execution timestamp (UTC):** `2026-12-29 17:46 UTC`
- **Compiled binary:** `loadfcst` (`crates/loadfcst-cli`, release profile with fat LTO)
- **Verification rule:** Every count, capacity total, regression slope, standard error, quantile estimate, and runtime below is observed directly from real U.S. Energy Information Administration (EIA) filings and `loadfcst` CLI JSON outputs. Zero synthetic or hardcoded estimates.

---

## 1. Federal Agency Provenance & Sample Audit

| Source Dataset | Issuing Agency | Vintage / Coverage | File Size | Raw Rows × Cols | SHA-256 (prefix) |
|---|---|---|---:|---:|---|
| `eia_form923_gen_fuel_real.csv` | U.S. Energy Information Administration (EIA) | Form EIA-923, Reporting Year `2026` (Monthly Schedules Jan–May) | 2,912,549 B | 7,875 × 97 | `65f68d216cb0e6cb` |
| `eia_form860_generators_real.csv` | U.S. Energy Information Administration (EIA) | `2025 Form EIA-860 Data - Schedule 3, 'Generator Data' (Operable Units Only)` | 3,624,966 B | 14,999 × 73 | `7cb5b6ea0ad26099` |

**Dataset selection & audit notes:**
- `$REAL_DATA_DIR` on this host supplies the official U.S. EIA Form 923 and Form 860 power-sector CSVs (it does not contain a separate `noaa_eia_load_temp.csv` hourly weather-load file). Consequently, this empirical replication analyzes real U.S. electric generation, electric fuel consumption, and ambient summer thermal capacity derating directly from EIA-923 and EIA-860.
- **Form EIA-860 coverage:** `14,999` operable generator rows across `50` U.S. states (`4,867` unique plants; `2,778` thermal-combustion plants). `14,918` generators carry non-missing summer and winter ratings (`81` rows lack at least one seasonal rating and are excluded from capacity sums).
- **Form EIA-923 coverage:** `7,875` plant-prime-mover-fuel schedules across `51` jurisdictions (50 states plus `DC`; `DC` is absent from the 50-state EIA-860 extract and excluded from matched panels). Non-zero monthly generation and fuel schedules are published for January–May 2026 (June–December 2026 are unreleased future months in this vintage).
- **Fixture reproducibility:** Verified identical to bundled `crates/loadfcst-core/tests/fixtures/eia_state_monthly_panel_real.csv` (max absolute diff = `0.00e+00` across all 250 rows × 5 numeric columns).

---

## 2. Supply-Side Climate Vulnerability: Summer Ambient Thermal Derating (EIA-860, 2025)

Hot summer air reduces ambient air density and steam-condenser cooling efficiency, lowering the maximum dependable output of thermal power plants precisely when cooling-driven electricity demand peaks. Table 1 quantifies this physical derate (`Winter Capacity − Summer Capacity`) across all rated operable U.S. generators in Form EIA-860 (2025).

| Prime Mover | Description | Rated Units | Winter Cap (GW) | Summer Cap (GW) | Summer Derate (GW) | Derate (%) | Units Derated (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ST` | Steam Turbine (Coal/Gas/Nuclear/Bio) | 1,589 | 368.86 | 364.83 | +4.04 | +1.09% | 29.6% |
| `CT` | Combined-Cycle Combustion Turbine | 1,072 | 157.86 | 143.21 | +14.65 | +9.28% | 84.0% |
| `GT` | Gas Turbine (Simple Cycle) | 2,480 | 156.49 | 138.25 | +18.25 | +11.66% | 80.5% |
| `CA` | Combined-Cycle Steam Part | 595 | 96.79 | 93.70 | +3.09 | +3.19% | 53.4% |
| `HY` | Conventional Hydroelectric | 3,822 | 79.20 | 79.51 | -0.31 | -0.39% | 9.5% |
| `WT` | Onshore Wind Turbine | 671 | 48.00 | 48.00 | -0.00 | -0.00% | 0.1% |
| `PS` | Pumped-Storage Hydroelectric | 150 | 23.06 | 23.04 | +0.02 | +0.09% | 8.7% |
| `CS` | Combined-Cycle Single-Shaft | 46 | 9.92 | 9.26 | +0.67 | +6.72% | 78.3% |
| `IC` | Internal Combustion Engine | 4,081 | 8.29 | 8.25 | +0.04 | +0.45% | 5.1% |
| `PV` | Solar Photovoltaic | 267 | 2.81 | 2.88 | -0.07 | -2.51% | 1.5% |
| `BA` | Battery Energy Storage | 44 | 1.54 | 1.54 | +0.00 | +0.01% | 2.3% |
| `BT` | Binary-Cycle Geothermal Turbine | 69 | 0.91 | 0.63 | +0.28 | +31.19% | 95.7% |
| **Thermal Subtotal** | `ST, CT, GT, CA, CS, IC` | **9,863** | **798.22** | **757.49** | **+40.72** | **+5.10%** | — |
| **All Rated Units** | All prime movers (`14,918` units) | **14,918** | **954.28** | **913.62** | **+40.67** | **+4.26%** | **29.4%** |

**Key physical finding:** Across the 2025 Form EIA-860 operable fleet, **40.67 GW** of net dependable capacity vanishes between winter and summer ratings—and **40.72 GW** originates from thermal combustion units, led by simple-cycle gas turbines (`GT`: **18.25 GW**, **11.66%** derate across 80.5% of units) and combined-cycle combustion turbines (`CT`: **14.65 GW**, **9.28%** derate across 84.0% of units). Binary-cycle air-cooled geothermal units (`BT`) suffer the steepest proportional penalty (**31.19%** across 95.7% of units). Non-combustion wind (`WT`, 0.00%), hydro (`HY`, −0.39%), and solar PV (`PV`, −2.51%) exhibit zero or slightly negative summer derates.

---

## 3. Monthly U.S. Electricity Generation & Implied Heat Rates (EIA-923, Jan–May 2026)

| Month (2026) | All-Fuel NetGen (TWh) | All-Fuel Input (M MMBtu) | All-Fuel Implied HR (MMBtu/MWh) | Thermal NetGen (TWh) | Thermal Input (M MMBtu) | Thermal Implied HR (MMBtu/MWh) |
|---|---:|---:|---:|---:|---:|---:|
| 2026-01 (January) | 399.515 | 3,112.184 | 7.790 | 309.589 | 2,801.897 | 9.050 |
| 2026-02 (February) | 342.785 | 2,623.691 | 7.654 | 259.827 | 2,336.984 | 8.994 |
| 2026-03 (March) | 348.738 | 2,543.239 | 7.293 | 241.236 | 2,172.148 | 9.004 |
| 2026-04 (April) | 330.692 | 2,399.616 | 7.256 | 228.608 | 2,047.390 | 8.956 |
| 2026-05 (May) | 354.676 | 2,645.556 | 7.459 | 255.004 | 2,301.489 | 9.025 |
| **5-Month Total / Avg** | **1,776.407** | **13,324.285** | **7.501** | **1,294.265** | **11,659.909** | **9.009** |

### Top 10 U.S. States by 5-Month Net Electricity Generation (Jan–May 2026)

| Rank | State | 5-Mo NetGen (TWh) | 5-Mo Fuel Input (M MMBtu) | Winter Cap (GW) | Summer Cap (GW) | Summer Derate (MW) | Derate (%) | Operable Units |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `TX` | 235.31 | 1,542.42 | 99.84 | 95.67 | +4,175.0 | +4.18% | 773 |
| 2 | `FL` | 103.86 | 786.13 | 60.63 | 57.36 | +3,267.1 | +5.39% | 455 |
| 3 | `PA` | 99.06 | 841.30 | 38.98 | 37.63 | +1,348.6 | +3.46% | 448 |
| 4 | `IL` | 78.58 | 668.95 | 36.70 | 34.70 | +2,000.6 | +5.45% | 520 |
| 5 | `CA` | 72.42 | 401.21 | 60.31 | 59.24 | +1,071.2 | +1.78% | 1,428 |
| 6 | `OH` | 62.81 | 511.70 | 21.18 | 19.87 | +1,310.1 | +6.19% | 284 |
| 7 | `GA` | 57.29 | 488.71 | 35.96 | 34.10 | +1,861.8 | +5.18% | 370 |
| 8 | `AL` | 56.54 | 476.18 | 31.50 | 30.29 | +1,211.5 | +3.85% | 255 |
| 9 | `NC` | 55.06 | 458.72 | 28.67 | 26.83 | +1,834.3 | +6.40% | 355 |
| 10 | `NY` | 53.97 | 399.50 | 38.30 | 36.07 | +2,235.5 | +5.84% | 845 |

---

## 4. Pure-Rust `loadfcst` CLI Econometric Estimation Across Three Real EIA Panels

We pass three strictly balanced real EIA panels directly to the compiled pure-Rust `loadfcst` binary (`loadfcst estimate` and `loadfcst parity`), estimating the log-log generation and summer thermal-derating specification:

$$
\ln(\text{NetGen}_{it}) = \beta_0 + \beta_1 \ln(\text{Elec\_MMBtu}_{it}) + \beta_2 \ln(\text{SummerCap}_{i}) + \beta_3 \left(\frac{\text{WinterCap}_{i} - \text{SummerCap}_{i}}{\text{WinterCap}_{i}}\right) + \varepsilon_{it}
$$

- **Panel A (National 50-State All-Fuel Panel):** $N = 50$ states $\times$ $T = 5$ months ($n = 250$), summing all prime movers and fuels.
- **Panel B (National 50-State Thermal-Fleet Panel):** $N = 50$ states $\times$ $T = 5$ months ($n = 250$), restricted to thermal-combustion prime movers (`ST`, `GT`, `CT`, `CA`, `CS`, `IC`) in both EIA-923 and EIA-860 to remove non-combustion renewable/hydro/nuclear confounding.
- **Panel C (Plant-Level Balanced Thermal Micro-Panel):** $N = 834$ individual U.S. thermal power plants $\times$ $T = 5$ months ($n = 4,170$), matched directly via `Plant Id == Plant Code` across Form EIA-923 and Form EIA-860 (`512` plants / `61.4%` exhibit strictly positive summer ambient derating).

### Table 4 — OLS Point Estimates, Multi-Way Robust SEs & Model Diagnostics (`loadfcst` CLI)

| Parameter / Metric | Panel A: 50-State All-Fuel ($n=250$) | Panel B: 50-State Thermal ($n=250$) | Panel C: Plant-Level Thermal ($n=4{,}170$) |
|---|---:|---:|---:|
| **`Intercept`** | **+0.5534** | **-2.1270**\*\*\* | **-1.8409**\*\*\* |
| &nbsp;&nbsp;(i.i.d. OLS SE) | (0.2654) | (0.1326) | (0.0451) |
| &nbsp;&nbsp;(White HC3 SE) | (0.4003) | (0.1570) | (0.0593) |
| &nbsp;&nbsp;[1-Way Unit-Cluster SE] | [0.7667] | [0.2805] | [0.1078] |
| &nbsp;&nbsp;[2-Way Unit×Month Cluster SE] | [0.6782] | [0.2554] | [0.0931] |
| &nbsp;&nbsp;$t$-stat / $p$-val (Unit Cluster) | `+0.72` (0.4739) | `-7.58` (<0.0001) | `-17.07` (<0.0001) |
| **`ln(Elec_MMBtu)`** | **+0.6979**\*\*\* | **+0.9163**\*\*\* | **+0.9559**\*\*\* |
| &nbsp;&nbsp;(i.i.d. OLS SE) | (0.0338) | (0.0160) | (0.0054) |
| &nbsp;&nbsp;(White HC3 SE) | (0.0475) | (0.0193) | (0.0088) |
| &nbsp;&nbsp;[1-Way Unit-Cluster SE] | [0.0888] | [0.0330] | [0.0163] |
| &nbsp;&nbsp;[2-Way Unit×Month Cluster SE] | [0.0786] | [0.0299] | [0.0144] |
| &nbsp;&nbsp;$t$-stat / $p$-val (Unit Cluster) | `+7.86` (<0.0001) | `+27.78` (<0.0001) | `+58.67` (<0.0001) |
| **`ln(SummerCap_MW)`** | **+0.2949**\*\* | **+0.1413**\*\*\* | **+0.0387** |
| &nbsp;&nbsp;(i.i.d. OLS SE) | (0.0384) | (0.0178) | (0.0072) |
| &nbsp;&nbsp;(White HC3 SE) | (0.0494) | (0.0226) | (0.0132) |
| &nbsp;&nbsp;[1-Way Unit-Cluster SE] | [0.0930] | [0.0402] | [0.0263] |
| &nbsp;&nbsp;[2-Way Unit×Month Cluster SE] | [0.0822] | [0.0363] | [0.0237] |
| &nbsp;&nbsp;$t$-stat / $p$-val (Unit Cluster) | `+3.17` (0.0026) | `+3.52` (0.0010) | `+1.47` (0.1420) |
| **`ThermalDerateShare`** | **-2.2220**† | **+0.5287** | **+0.5609** |
| &nbsp;&nbsp;(i.i.d. OLS SE) | (0.5500) | (0.2197) | (0.1028) |
| &nbsp;&nbsp;(White HC3 SE) | (0.5467) | (0.2837) | (0.1670) |
| &nbsp;&nbsp;[1-Way Unit-Cluster SE] | [1.1760] | [0.5823] | [0.3583] |
| &nbsp;&nbsp;[2-Way Unit×Month Cluster SE] | [1.0569] | [0.5187] | [0.3184] |
| &nbsp;&nbsp;$t$-stat / $p$-val (Unit Cluster) | `-1.89` (0.0648) | `+0.91` (0.3683) | `+1.57` (0.1178) |
| Cross-sectional units ($N$) | 50 states | 50 states | 834 plants |
| Monthly periods ($T$, Jan–May 2026) | 5 | 5 | 5 |
| Observations ($n = N \times T$) | 250 | 250 | 4,170 |
| $R^2$ | 0.970572 | 0.994492 | 0.960385 |
| Adjusted $R^2$ | 0.970213 | 0.994425 | 0.960356 |
| Residual Sum of Squares (RSS) | 8.3412 | 2.3391 | 948.6734 |
| Residual RMSE (log points) | 0.1841 | 0.0975 | 0.4772 |
| AIC | -132.60 | -450.45 | 5667.82 |
| BIC | -118.51 | -436.36 | 5693.16 |
| Mean 5-Quantile Pinball Loss | 0.04635 | 0.02526 | 0.11063 |
| `loadfcst estimate` elapsed (ms) | 0.64 ms | 0.57 ms | 6.11 ms |
| `loadfcst parity` (11 VCV + 5 QR) elapsed (ms) | 1.92 ms | 1.99 ms | 83.27 ms |

*Significance markers reflect two-sided Student-$t$ $p$-values using 1-way unit-clustered standard errors with $\text{df} = N - 1$ (`***` $p < 0.001$, `**` $p < 0.01$, `*` $p < 0.05$, `†` $p < 0.10$).*

---

## 5. Full 11-Estimator Covariance Robustness Matrix (`loadfcst parity`)

Table 5 reports all 11 variance-covariance estimators (i.i.d. OLS plus 10 heteroskedasticity-, autocorrelation-, and cluster-robust estimators) computed by the compiled `loadfcst parity` binary on Panel A ($N=50, T=5$) and Panel C ($N=834, T=5$), demonstrating the dramatic effect of serial and cross-unit error structure on statistical inference.

| Covariance Estimator | Panel A: `ln(Elec_MMBtu)` | Panel A: `ln(SummerCap)` | Panel A: `DerateShare` | Panel C: `ln(Elec_MMBtu)` | Panel C: `ln(SummerCap)` | Panel C: `DerateShare` |
|---|---:|---:|---:|---:|---:|---:|
| Analytic OLS (i.i.d.) | 0.03383 | 0.03843 | 0.55002 | 0.00542 | 0.00720 | 0.10279 |
| White HC0 | 0.04518 | 0.04727 | 0.53207 | 0.00872 | 0.01314 | 0.16556 |
| White HC1 | 0.04555 | 0.04765 | 0.53638 | 0.00873 | 0.01315 | 0.16564 |
| White HC2 | 0.04630 | 0.04834 | 0.53931 | 0.00875 | 0.01318 | 0.16628 |
| White HC3 | 0.04747 | 0.04945 | 0.54673 | 0.00877 | 0.01322 | 0.16700 |
| Newey-West HAC (Bartlett, $L=4$) | 0.07491 | 0.07701 | 0.94076 | 0.01431 | 0.02277 | 0.29681 |
| Newey-West HAC (Parzen, $L=4$) | 0.07023 | 0.07278 | 0.88190 | 0.01338 | 0.02112 | 0.27614 |
| Newey-West HAC (Quadratic Spectral, $L=4$) | 0.07770 | 0.08015 | 0.97800 | 0.01473 | 0.02346 | 0.30794 |
| Driscoll-Kraay ($L=2$, small-$T$ caveat) | 0.01414 | 0.01615 | 0.12998 | 0.00419 | 0.00665 | 0.01339 |
| **1-Way Unit Cluster (Preferred for $T=5$)** | 0.08883 | 0.09300 | 1.17604 | 0.01629 | 0.02631 | 0.35827 |
| **2-Way Unit × Month Cluster** | 0.07855 | 0.08224 | 1.05693 | 0.01439 | 0.02371 | 0.31844 |
| *Ratio: Unit Cluster / i.i.d. OLS* | **2.63x** | **2.42x** | **2.14x** | **3.01x** | **3.66x** | **3.49x** |

**Econometric inference diagnostic (small-$T$ Driscoll-Kraay warning):**
- Clustering by cross-sectional unit inflates SEs by **2.14x–2.63x** in Panel A (states) and **3.01x–3.66x** in Panel C (plants) relative to naive i.i.d. OLS, because state generation mixes and plant-specific thermal heat rates persist strongly across consecutive months.
- Conversely, **Driscoll-Kraay ($L=2$)** produces SEs *smaller* than i.i.d. OLS when $T = 5$ (`0.00419` vs `0.00542` OLS and `0.01629` plant-clustered on Panel C `ln(Elec_MMBtu)`). As established in Hoechle (2007) and verified in `docs/PHD_GUIDE.md`, Driscoll-Kraay asymptotics rely on $T \to \infty$; on short panels ($T = 5$, large $N$), unit-clustered or two-way clustered covariance is the valid inference choice.

---

## 6. Multi-Quantile Pinball-Loss Regression (`loadfcst` Frisch-Newton IPM)

Table 6 reports distributional regression estimates across $q \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$ solved via pure-Rust Frisch-Newton primal-dual interior-point LP (`tol = 1e-11`) with Chernozhukov-Fernandez-Val-Galichon (2010) non-crossing rearrangement.

### Panel A (50-State All-Fuel, $n = 250$) vs Panel C (834-Plant Thermal Micro-Panel, $n = 4{,}170$)

| Quantile ($\tau$) | Panel A: `ln(MMBtu)` | Panel A: `ln(SummerCap)` | Panel A: `DerateShare` | Panel A Pinball | Panel C: `ln(MMBtu)` | Panel C: `ln(SummerCap)` | Panel C: `DerateShare` | Panel C Pinball |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | +0.8696 | +0.1257 | +1.0889 | 0.02398 | +1.0057 | +0.1237 | +0.1464 | 0.07571 |
| `0.25` | +0.8237 | +0.2060 | +0.0848 | 0.05037 | +0.9905 | +0.0665 | +0.6350 | 0.13246 |
| `0.50` | +0.6797 | +0.3037 | -2.0822 | 0.06902 | +0.9927 | -0.0394 | +2.1311 | 0.16541 |
| `0.75` | +0.6510 | +0.3108 | -4.6353 | 0.05755 | +0.9905 | -0.1058 | +0.9322 | 0.11897 |
| `0.90` | +0.6880 | +0.2671 | -5.2308 | 0.03133 | +0.9233 | -0.0569 | +0.8152 | 0.06145 |

---

## 7. Substantive Empirical Findings & Identification Caveats

1. **Returns to Scale & Renewable Composition Confounding (Panel A vs Panel B):** In the all-fuel 50-state aggregate (Panel A), fuel elasticity (`0.6979`) and summer capacity elasticity (`0.2949`) sum to `0.9928` (near-exact constant returns to scale), while the summer derate share enters negatively (`-2.2220`, $p = 0.0648$ state-clustered) and steepens monotonically across conditional quantiles (`+1.0889` at $q=0.10$ to `-5.2308` at $q=0.90$). Restricting both EIA-923 and EIA-860 strictly to thermal-combustion prime movers (Panel B) lifts $R^2$ from `0.9706` to **`0.9945`**, raises fuel elasticity from `0.6979` to **`0.9163`**, and eliminates the negative derate association (`+0.5287`, state-clustered SE `0.5823`, $p = 0.3683$). This proves that the raw all-fuel negative derate slope reflects cross-state fuel-mix composition: hydro/wind/solar-heavy states generate MWh with zero combustion fuel and near-zero ambient derating.
2. **Plant-Level Physical Heat-Rate Proportionality (Panel C):** Across `834` individual U.S. thermal power plants (`n = 4,170` plant-months), OLS fuel elasticity reaches **`0.9559`** (plant-clustered SE `0.0163`) and median ($q = 0.50$) quantile fuel elasticity reaches **`0.9927`**—directly recovering first-law thermodynamic proportionality between fuel heat input and electricity output, with modest scale efficiency in larger plants (`ln(SummerCap)` = `+0.0387`, plant-clustered SE `0.0263`).
3. **Seasonal Scope Caveat (Winter/Spring 2026):** Because Form EIA-923 in this 2026 vintage covers January–May (winter heating and spring shoulder months), plants with higher *summer* ambient derates (modern Brayton-cycle combined-cycle gas turbines `CT/CA`) do not yet face peak July–August ambient derating constraints during Jan–May and instead operate at lower heat rates (~6.8–7.5 MMBtu/MWh) than older coal steam units (~10+ MMBtu/MWh), yielding the positive median derate coefficient (`+2.1311`) in Panel C. Extending this replication once July–August 2026 EIA-923 schedules publish will directly test whether peak summer derating binds generation output.
4. **Pure-Rust Computational Throughput:** Executing the complete 11-covariance + 5-quantile Frisch-Newton IPM suite (`loadfcst parity`) on all `4,170` real plant-month observations completed in **`83.27 ms`** (`loadfcst estimate` in **`6.11 ms`**) with zero external crates.

---

## 8. Reproducing This Empirical Analysis

```bash
# Build compiled pure-Rust CLI binary (release profile)
cargo build --release --bin loadfcst

# Run end-to-end real EIA empirical replication & regenerate docs/EMPIRICAL_RESULTS.md
python3 examples/real_data_analysis.py

# Verify full local CI gate (rustfmt, clippy -D warnings, release tests, zero .github/workflows)
bash scripts/verify.sh
```
