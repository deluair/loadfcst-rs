//! Calendar utilities, degree-day transforms, and thermal recency feature builders.

use crate::error::{LoadfcstError, Result};

/// Standard NOAA/EIA degree-day base temperature in Celsius (`65°F = 18.3333...°C`).
pub const STANDARD_DEGREE_DAY_BASE_C: f64 = (65.0 - 32.0) * 5.0 / 9.0;

/// Meteorological seasons used in asymmetric CMIP6 warming transforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Season {
    /// December, January, February.
    Winter,
    /// March, April, May.
    Spring,
    /// June, July, August.
    Summer,
    /// September, October, November.
    Autumn,
}

impl Season {
    /// Maps calendar month (`1..=12`) to its northern-hemisphere meteorological season.
    pub fn from_month(month: u8) -> Result<Self> {
        match month {
            12 | 1 | 2 => Ok(Self::Winter),
            3..=5 => Ok(Self::Spring),
            6..=8 => Ok(Self::Summer),
            9..=11 => Ok(Self::Autumn),
            _ => Err(LoadfcstError::InvalidParameter {
                name: "month".to_string(),
                reason: format!("month must be in 1..=12, got {month}"),
            }),
        }
    }
}

/// Temperature scale unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemperatureUnit {
    /// Degrees Celsius (`°C`).
    Celsius,
    /// Degrees Fahrenheit (`°F`).
    Fahrenheit,
}

/// Converts degrees Fahrenheit to degrees Celsius.
#[inline]
pub fn fahrenheit_to_celsius(temp_f: f64) -> f64 {
    (temp_f - 32.0) * (5.0 / 9.0)
}

/// Converts degrees Celsius to degrees Fahrenheit.
#[inline]
pub fn celsius_to_fahrenheit(temp_c: f64) -> f64 {
    temp_c * (9.0 / 5.0) + 32.0
}

/// Computes heating degree days/hours `HDD(T; T_heat) = max(0, T_heat - T)`.
#[inline]
pub fn hdd(temp_c: f64, base_heat_c: f64) -> f64 {
    (base_heat_c - temp_c).max(0.0)
}

/// Computes cooling degree days/hours `CDD(T; T_cool) = max(0, T - T_cool)`.
#[inline]
pub fn cdd(temp_c: f64, base_cool_c: f64) -> f64 {
    (temp_c - base_cool_c).max(0.0)
}

/// Precomputed recency-effect temperature matrix for Tao Hong (2016) hourly models.
#[derive(Debug, Clone)]
pub struct RecencyFeatures {
    /// Starting index `t0 = max(lag_hours, 24 * moving_avg_days)` of complete rows.
    pub start_index: usize,
    /// Number of complete observations `n_eff = n - start_index`.
    pub n_effective: usize,
    /// Lagged hourly temperatures `lag_hourly[h - 1][row]` for `h = 1..=lag_hours`.
    pub lag_hourly: Vec<Vec<f64>>,
    /// Lagged 24-hour moving averages `lag_daily_ma[d - 1][row]` for `d = 1..=moving_avg_days`.
    pub lag_daily_ma: Vec<Vec<f64>>,
}

/// Constructs lagged hourly temperatures `T_{t-1..t-H}` and 24h moving averages `T_tilde_{t,1..D}`
/// with strict truncation (zero look-ahead leakage).
pub fn compute_recency_features(
    temps_c: &[f64],
    lag_hours: usize,
    moving_avg_days: usize,
) -> Result<RecencyFeatures> {
    if temps_c.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "compute_recency_features".to_string(),
        });
    }
    let start_index = lag_hours.max(24 * moving_avg_days);
    if temps_c.len() <= start_index {
        return Err(LoadfcstError::InsufficientObservations {
            required: start_index + 1,
            actual: temps_c.len(),
        });
    }
    let n_effective = temps_c.len() - start_index;

    let mut lag_hourly = Vec::with_capacity(lag_hours);
    for h in 1..=lag_hours {
        let mut col = Vec::with_capacity(n_effective);
        for t in start_index..temps_c.len() {
            col.push(temps_c[t - h]);
        }
        lag_hourly.push(col);
    }

    let mut lag_daily_ma = Vec::with_capacity(moving_avg_days);
    if moving_avg_days > 0 {
        let mut prefix = vec![0.0_f64; temps_c.len() + 1];
        for (i, &val) in temps_c.iter().enumerate() {
            prefix[i + 1] = prefix[i] + val;
        }
        for d in 1..=moving_avg_days {
            let end_lag = 24 * (d - 1);
            let start_lag = 24 * d;
            let mut col = Vec::with_capacity(n_effective);
            for t in start_index..temps_c.len() {
                let sum_24h = prefix[t - end_lag] - prefix[t - start_lag];
                col.push(sum_24h / 24.0);
            }
            lag_daily_ma.push(col);
        }
    }

    Ok(RecencyFeatures {
        start_index,
        n_effective,
        lag_hourly,
        lag_daily_ma,
    })
}
