# Data Provenance — `loadfcst-rs`

This document records the exact federal agency sources, raw file counts, cleaning filters, and column schemas for all empirical datasets bundled with `loadfcst-rs` for econometric validation and benchmarking.

---

## 1. Real Empirical Datasets Bundled in This Repository

### 1.1 U.S. EIA Form 923 + Form 860 State-Month Electricity Generation & Thermal Capacity Panel

- **Repository Paths**:
  - `crates/loadfcst-core/tests/fixtures/eia_state_monthly_panel_real.csv` (17,417 bytes, 250 data rows + header)
  - `benchmarks/data/eia_state_monthly_panel_real.csv` (identical copy for CLI/benchmark validation)
- **Primary Agency Sources**:
  1. **U.S. Energy Information Administration (EIA), Form EIA-923** (`eia_form923_gen_fuel_real.csv` in `$REAL_DATA_DIR`, 2,912,549 bytes, 7,875 raw plant-prime-mover-fuel rows, 97 columns, reporting year 2026 monthly schedules `Netgen January`–`Netgen May` and `Elec_MMBtu January`–`Elec_MMBtu May`).
  2. **U.S. Energy Information Administration (EIA), 2025 Form EIA-860 Schedule 3 — Generator Data (Operable Units Only)** (`eia_form860_generators_real.csv` in `$REAL_DATA_DIR`, 3,624,966 bytes, 14,999 raw generator rows across 73 columns).
- **Aggregation & Filtering**:
  - Plant-level monthly net electricity generation (`Netgen`, MWh) and electric-sector fuel input (`Elec_MMBtu`, MMBtu) from Form EIA-923 were summed by U.S. state (`Plant State`) and month (`1..=5` of 2026) across all 50 U.S. states (`AK` through `WY`), forming a strictly balanced panel ($N = 50$ states $\times$ $T = 5$ months $= 250$ rows).
  - Operable generator summer capacity (`Summer Capacity (MW)`), winter capacity (`Winter Capacity (MW)`), ambient summer thermal derate (`Winter Capacity - Summer Capacity`, MW), and operable generator counts from Form EIA-860 were merged by state.
- **Schema**:
  - `unit_id` (`1..=50`, integer state panel ID)
  - `state` (2-letter USPS state code, `AK`..`WY`)
  - `time_id` (`1..=5`, integer monthly period index)
  - `year` (`2026`)
  - `month` (`1..=5`)
  - `netgen_mwh` (state monthly net electricity generation, MWh)
  - `elec_mmbtu` (state monthly electricity-sector fuel input, MMBtu)
  - `summer_cap_mw` (state operable summer capacity, MW)
  - `winter_cap_mw` (state operable winter capacity, MW)
  - `thermal_derate_mw` (`winter_cap_mw - summer_cap_mw`, MW)
  - `n_generators` (count of operable EIA-860 generators in state)
- **Empirical Econometric Use**:
  - Validates two-way fixed-effects panel regressions, Driscoll-Kraay (1998) / Hoechle (2007) spatial-and-temporal robust standard errors, Newey-West HAC, two-way clustering, and multi-quantile Pinball-Loss regression on real U.S. state electricity generation and thermal derating data.

### 1.2 U.S. EIA Form 860 Operable Thermal Generator Heat-Derate Microdata

- **Repository Path**: `crates/loadfcst-core/tests/fixtures/eia_form860_thermal_units_real.csv` (24,153 bytes, 500 data rows + header)
- **Primary Agency Source**:
  - **U.S. Energy Information Administration (EIA), 2025 Form EIA-860 Schedule 3 — Generator Data (Operable Units Only)** (`eia_form860_generators_real.csv` in `$REAL_DATA_DIR`, 14,999 raw operable generator rows).
- **Filtering**:
  - Clean numeric slice of 500 operable thermal generators across 24 U.S. states covering prime movers `IC` (220), `ST` (141), `CT` (89), and `CA` (50), with complete nameplate, summer, and winter capacity fields (`158` units exhibiting strictly positive summer ambient heat derating `winter_mw - summer_mw > 0`).
- **Schema**:
  - `utility_id`, `plant_code`, `state`, `prime_mover`, `fuel_code`, `operating_year`, `nameplate_mw`, `summer_mw`, `winter_mw`, `summer_heat_derate_mw`.
- **Empirical Econometric Use**:
  - Validates penalized cubic B-spline nonlinear capacity-derating curves, White HC0–HC3 & cluster-robust standard errors, quantile regression (`q = 0.10, 0.50, 0.90`), and Freedman-Lane permutation / joint Wald inference on real generator-level microdata.

---

## 2. Deterministic Hourly Parity & Scale Benchmark Datasets

Because `$REAL_DATA_DIR` on this host provides the EIA Form 860 and Form 923 microdata/panel CSVs (and does not contain a separate `noaa_eia_load_temp.csv` hourly file), high-frequency hourly load-forecasting parity and 5-year scale benchmarks use the deterministic physical load-temperature generator `loadfcst_core::rng::generate_synthetic_hourly_series` (seeded via `Xoshiro256PlusPlus` / `SplitMix64`) alongside the real EIA empirical datasets above:

- **1-Year Hourly Parity Dataset**: $n = 8{,}760$ hours ($365 \times 24$) with realistic diurnal, weekly, seasonal, AR(1) weather, U-shaped HDD/CDD nonlinear temperature response, and multi-day thermal inertia, cross-checked directly against independent NumPy 2.5.5 / SciPy 1.18.1 reference computations to $\le 10^{-9}$ tolerance.
- **5-Year Full-Scale Benchmark Dataset**: $n = 43{,}800$ hours ($1{,}825 \times 24$) used for rolling 365-day backtests (`35,040` initial hours + `365` daily 24h folds) and 20-scenario CMIP6 extreme-heat peak-demand stress projections.
- **Size Compliance**: All committed CSV fixtures remain strictly under 25 KB (`< 500 KB` limit).
