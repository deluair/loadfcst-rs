#!/usr/bin/env python3
"""Deterministic hourly electricity load & temperature benchmark data generator.

Generates two CSV datasets into `benchmarks/data/` matching `loadfcst-cli`
(`load_hourly_csv`) canonical schema:

  time_index,year,month,day,day_of_week,hour,is_holiday,load_mw,temp_c

Datasets (fixed seed = 42):
  - `benchmarks/data/parity.csv`: 8,760 hours (1 non-leap year = 365 x 24),
    sized for exact 1e-9 parity verification across Rust, Python, R, and Stata.
  - `benchmarks/data/scale.csv`: 43,800 hours (5 x 365 x 24 = 1,825 days),
    sized for realistic multi-year rolling backtests and CMIP6 stress benchmarks.

Note: On hosts where `$REAL_DATA_DIR/noaa_eia_load_temp.csv` is absent, this
script uses a physical diurnal/weekly/seasonal + AR(1) weather + U-shaped
nonlinear HDD/CDD + thermal-inertia load DGP. Existing real EIA Form 923/860
panel data remains untouched at `benchmarks/data/eia_state_monthly_panel_real.csv`
(documented in `docs/DATA_PROVENANCE.md`).
"""

from __future__ import annotations

import argparse
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np

SEED = 42
PARITY_HOURS = 8_760   # 365 * 24 (1-year parity dataset)
SCALE_HOURS = 43_800   # 1,825 * 24 (5-year scale dataset)
STANDARD_BASE_C = (65.0 - 32.0) * 5.0 / 9.0  # 18.333333333333332 C (65 F)

# Normalized intraday load shape (hour 0..23) and day-of-week multipliers (Mon=0..Sun=6).
HOUR_SHAPE = np.array(
    [
        0.79, 0.75, 0.73, 0.72, 0.74, 0.79, 0.88, 0.97,
        1.04, 1.08, 1.11, 1.13, 1.14, 1.14, 1.15, 1.16,
        1.19, 1.23, 1.24, 1.20, 1.14, 1.06, 0.96, 0.86,
    ],
    dtype=np.float64,
)
DOW_MULT = np.array([1.01, 1.02, 1.02, 1.02, 1.00, 0.92, 0.89], dtype=np.float64)


def _ar1_filter(innovations: np.ndarray, phi: float) -> np.ndarray:
    """Computes x[t] = phi * x[t-1] + innovations[t] with x[-1] = 0."""
    n = innovations.shape[0]
    out = np.empty(n, dtype=np.float64)
    prev = 0.0
    for t in range(n):
        prev = phi * prev + innovations[t]
        out[t] = prev
    return out


def generate_hourly_series(
    n_hours: int,
    seed: int = SEED,
    start_year: int = 2020,
    base_load_mw: float = 12_000.0,
    annual_trend_mw: float = 120.0,
    mean_temp_c: float = 14.5,
    seasonal_temp_amp_c: float = 12.5,
    diurnal_temp_amp_c: float = 4.5,
    weather_phi: float = 0.96,
    weather_sigma: float = 0.78,
    error_ar1: float = 0.75,
    error_std_mw: float = 220.0,
) -> dict[str, np.ndarray]:
    """Deterministically simulates an hourly electricity load and temperature series."""
    if n_hours < 24 or n_hours % 24 != 0:
        raise ValueError(f"n_hours must be a positive multiple of 24, got {n_hours}")

    rng = np.random.default_rng(seed)
    n_days = n_hours // 24
    start = date(start_year, 1, 1)

    years = np.empty(n_days, dtype=np.int32)
    months = np.empty(n_days, dtype=np.int32)
    days = np.empty(n_days, dtype=np.int32)
    dows = np.empty(n_days, dtype=np.int32)
    doys = np.empty(n_days, dtype=np.int32)
    holidays = np.empty(n_days, dtype=np.int32)

    cur_year = start.year
    doy_counter = 0
    for d in range(n_days):
        dt = start + timedelta(days=d)
        if dt.year != cur_year:
            cur_year = dt.year
            doy_counter = 0
        years[d] = dt.year
        months[d] = dt.month
        days[d] = dt.day
        dows[d] = dt.weekday()  # Monday=0 .. Sunday=6 (matches loadfcst-core)
        doys[d] = doy_counter
        holidays[d] = 1 if (dt.month, dt.day) in ((1, 1), (7, 4), (12, 25)) else 0
        doy_counter += 1

    year_h = np.repeat(years, 24)
    month_h = np.repeat(months, 24)
    day_h = np.repeat(days, 24)
    dow_h = np.repeat(dows, 24)
    doy_h = np.repeat(doys, 24)
    hol_h = np.repeat(holidays, 24)
    hour_h = np.tile(np.arange(24, dtype=np.int32), n_days)
    t_idx = np.arange(1, n_hours + 1, dtype=np.int64)

    # Dry-bulb temperature: seasonal + diurnal + AR(1) synoptic weather anomaly.
    weather_innov = weather_sigma * rng.standard_normal(n_hours)
    weather_anom = _ar1_filter(weather_innov, weather_phi)
    seasonal_angle = 2.0 * np.pi * (doy_h.astype(np.float64) - 108.0) / 365.25
    diurnal_angle = 2.0 * np.pi * (hour_h.astype(np.float64) - 15.0) / 24.0
    temp_c = (
        mean_temp_c
        + seasonal_temp_amp_c * np.sin(seasonal_angle)
        + diurnal_temp_amp_c * np.cos(diurnal_angle)
        + weather_anom
    )

    # Thermal recency terms (lag 1h and trailing 24h mean excluding current hour).
    prev_temp = np.empty(n_hours, dtype=np.float64)
    prev_temp[0] = temp_c[0]
    prev_temp[1:] = temp_c[:-1]

    prefix = np.zeros(n_hours + 1, dtype=np.float64)
    np.cumsum(temp_c, out=prefix[1:])
    ma24_temp = temp_c.copy()
    if n_hours > 24:
        ma24_temp[24:] = (prefix[24:n_hours] - prefix[: n_hours - 24]) / 24.0

    # Calendar baseline + trend + holiday mapped to Sunday.
    trend_mw = annual_trend_mw * ((t_idx - 1).astype(np.float64) / 8_760.0)
    eff_dow = np.where(hol_h == 1, 6, dow_h)
    calendar_base = (base_load_mw + trend_mw) * HOUR_SHAPE[hour_h] * DOW_MULT[eff_dow]

    # U-shaped nonlinear HDD/CDD climate response with convex cooling tail and recency.
    cdd_now = np.maximum(0.0, temp_c - STANDARD_BASE_C)
    hdd_now = np.maximum(0.0, 16.0 - temp_c)
    cdd_prev = np.maximum(0.0, prev_temp - STANDARD_BASE_C)
    cdd_ma24 = np.maximum(0.0, ma24_temp - STANDARD_BASE_C)
    hdd_ma24 = np.maximum(0.0, 16.0 - ma24_temp)

    cooling_diurnal = 0.80 + 0.35 * np.cos((hour_h.astype(np.float64) - 16.0) * np.pi / 12.0)
    scale_factor = base_load_mw / 12_000.0
    temp_response = scale_factor * (
        cooling_diurnal * (145.0 * cdd_now + 9.5 * cdd_now * cdd_now)
        + 95.0 * hdd_now
        + 2.4 * hdd_now * hdd_now
        + 35.0 * cdd_prev
        + 45.0 * cdd_ma24
        + 25.0 * hdd_ma24
    )

    floor_mw = 0.15 * base_load_mw
    expected = np.maximum(floor_mw, calendar_base + temp_response)

    innov_scale = error_std_mw * np.sqrt(1.0 - error_ar1 * error_ar1)
    eps = _ar1_filter(innov_scale * rng.standard_normal(n_hours), error_ar1)
    load_mw = np.maximum(floor_mw, expected + eps)

    return {
        "time_index": t_idx,
        "year": year_h,
        "month": month_h,
        "day": day_h,
        "day_of_week": dow_h,
        "hour": hour_h,
        "is_holiday": hol_h,
        "load_mw": load_mw,
        "temp_c": temp_c,
    }


def write_hourly_csv(path: Path, data: dict[str, np.ndarray]) -> None:
    """Writes canonical `loadfcst-cli` hourly CSV using exact `.6f` decimal formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = data["time_index"].shape[0]
    header = "time_index,year,month,day,day_of_week,hour,is_holiday,load_mw,temp_c\n"
    t_idx = data["time_index"]
    year = data["year"]
    month = data["month"]
    day = data["day"]
    dow = data["day_of_week"]
    hour = data["hour"]
    hol = data["is_holiday"]
    load_mw = data["load_mw"]
    temp_c = data["temp_c"]

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(header)
        chunk_size = 4_096
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            lines = [
                f"{t_idx[i]},{year[i]},{month[i]},{day[i]},{dow[i]},{hour[i]},"
                f"{hol[i]},{load_mw[i]:.6f},{temp_c[i]:.6f}\n"
                for i in range(start, end)
            ]
            fh.writelines(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic loadfcst-rs benchmark CSVs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Output directory for parity.csv and scale.csv (default: benchmarks/data).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--parity-hours", type=int, default=PARITY_HOURS, help="Hours in parity.csv.")
    parser.add_argument("--scale-hours", type=int, default=SCALE_HOURS, help="Hours in scale.csv.")
    args = parser.parse_args()

    real_dir = os.environ.get("REAL_DATA_DIR")
    if real_dir:
        candidate = Path(real_dir) / "noaa_eia_load_temp.csv"
        if candidate.exists():
            print(f"[info] Found real NOAA/EIA hourly file: {candidate}")
        else:
            print(
                f"[info] {candidate} not present in REAL_DATA_DIR={real_dir}; "
                "generating deterministic hourly DGP datasets (real EIA panel preserved at "
                "benchmarks/data/eia_state_monthly_panel_real.csv)."
            )

    parity_data = generate_hourly_series(n_hours=args.parity_hours, seed=args.seed)
    parity_path = args.out_dir / "parity.csv"
    write_hourly_csv(parity_path, parity_data)

    scale_data = generate_hourly_series(n_hours=args.scale_hours, seed=args.seed)
    scale_path = args.out_dir / "scale.csv"
    write_hourly_csv(scale_path, scale_data)

    for label, path, d in (("parity", parity_path, parity_data), ("scale", scale_path, scale_data)):
        size_kb = path.stat().st_size / 1024.0
        print(
            f"[ok] {label}: {path} ({d['time_index'].shape[0]:,} rows, {size_kb:.1f} KiB) | "
            f"load=[{d['load_mw'].min():.1f}, {d['load_mw'].max():.1f}] MW | "
            f"temp=[{d['temp_c'].min():.2f}, {d['temp_c'].max():.2f}] C"
        )


if __name__ == "__main__":
    main()
