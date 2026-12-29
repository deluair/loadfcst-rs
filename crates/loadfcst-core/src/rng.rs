//! Deterministic pure-Rust PRNG (`SplitMix64`, `Xoshiro256PlusPlus`, `Xoshiro256StarStar`),
//! statistical distribution samplers (Normal, Gamma, Beta, Dirichlet, Student-t), resampling
//! utilities, and deterministic hourly load-temperature benchmark generator.

use crate::calendar::{cdd, hdd, STANDARD_DEGREE_DAY_BASE_C};
use crate::error::{LoadfcstError, Result};
use crate::io::HourlyLoadRecord;
use crate::linalg::Matrix;

/// SplitMix64 generator used to expand 64-bit seeds into independent PRNG streams.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a `SplitMix64` state from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Fast, statistically strong deterministic PRNG (`xoshiro256++`) for bootstraps and simulations.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    cached_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seeds the generator deterministically via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
            cached_normal: None,
        }
    }

    /// Derives an independent child stream for parallel worker `worker_id`.
    pub fn split_stream(&self, worker_id: u64) -> Self {
        let mixed =
            self.s[0] ^ self.s[1].rotate_left(17) ^ worker_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::seed_from_u64(mixed)
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `[0, 1)` using the top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform integer in `0..upper` using Lemire's rejection-free unbiased scaling.
    pub fn next_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "upper".to_string(),
                reason: "upper bound must be >= 1".to_string(),
            });
        }
        let u = upper as u64;
        let threshold = u.wrapping_neg() % u;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % u) as usize);
            }
        }
    }

    /// Draws an i.i.d. standard normal `N(0, 1)` variate via the Box-Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        let u1 = loop {
            let v = self.next_f64();
            if v > f64::MIN_POSITIVE {
                break v;
            }
        };
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.cached_normal = Some(z1);
        z0
    }

    /// Draws a `Gamma(shape, scale)` variate via Marsaglia-Tsang (2000).
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "shape".to_string(),
                reason: format!("gamma shape must be > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "scale".to_string(),
                reason: format!("gamma scale must be > 0, got {scale}"),
            });
        }
        Ok(sample_gamma_mt(self, Self::next_f64, Self::standard_normal, shape) * scale)
    }

    /// Draws a `Beta(alpha, beta)` variate via normalized independent Gamma draws.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.gamma(alpha, 1.0)?;
        let g2 = self.gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum <= 0.0 {
            return Ok(0.5);
        }
        Ok(g1 / sum)
    }

    /// Draws a `Dirichlet(alphas)` simplex vector via normalized independent Gamma draws.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(LoadfcstError::InvalidParameter {
                name: "alphas".to_string(),
                reason: "Dirichlet concentration vector cannot be empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 {
            let inv = 1.0 / (alphas.len() as f64);
            draws.fill(inv);
        } else {
            for v in &mut draws {
                *v /= total;
            }
        }
        Ok(draws)
    }

    /// Draws a Student-`t(df)` variate via `Z / sqrt(Chi2(df) / df)`.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "df".to_string(),
                reason: format!("Student-t df must be > 0, got {df}"),
            });
        }
        let z = self.standard_normal();
        let chi2 = self.gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> Result<()> {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }

    /// Draws index sequence of length `n` under the circular moving-block bootstrap
    /// (Politis & Romano 1992) with block length `block_len`.
    pub fn circular_block_bootstrap_indices(
        &mut self,
        n: usize,
        block_len: usize,
    ) -> Result<Vec<usize>> {
        if n == 0 {
            return Err(LoadfcstError::InsufficientObservations {
                required: 1,
                actual: 0,
            });
        }
        if block_len == 0 || block_len > n {
            return Err(LoadfcstError::InvalidParameter {
                name: "block_len".to_string(),
                reason: format!("block_len must satisfy 1 <= block_len <= {n}, got {block_len}"),
            });
        }
        let mut indices = Vec::with_capacity(n);
        while indices.len() < n {
            let start = self.next_usize(n)?;
            for offset in 0..block_len {
                if indices.len() == n {
                    break;
                }
                indices.push((start + offset) % n);
            }
        }
        Ok(indices)
    }
}

/// Deterministic `xoshiro256**` PRNG for reproducible Monte Carlo, bootstrap, and PSA simulations.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    cached_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seeds the generator deterministically via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
            cached_normal: None,
        }
    }

    /// Derives an independent child stream for parallel worker `worker_id`.
    pub fn split_stream(&self, worker_id: u64) -> Self {
        let mixed =
            self.s[0] ^ self.s[2].rotate_left(29) ^ worker_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::seed_from_u64(mixed)
    }

    /// Generates the next 64-bit unsigned integer (`xoshiro256**`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `[0, 1)` using the top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Draws an i.i.d. standard normal `N(0, 1)` variate via the Box-Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        let u1 = loop {
            let v = self.next_f64();
            if v > f64::MIN_POSITIVE {
                break v;
            }
        };
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.cached_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Draws a `Gamma(shape, scale)` variate via Marsaglia-Tsang (2000).
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "shape".to_string(),
                reason: format!("gamma shape must be > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "scale".to_string(),
                reason: format!("gamma scale must be > 0, got {scale}"),
            });
        }
        Ok(sample_gamma_mt(self, Self::next_f64, Self::standard_normal, shape) * scale)
    }

    /// Draws a `Beta(alpha, beta)` variate.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.gamma(alpha, 1.0)?;
        let g2 = self.gamma(beta, 1.0)?;
        let sum = g1 + g2;
        Ok(if sum <= 0.0 { 0.5 } else { g1 / sum })
    }

    /// Draws a `Dirichlet(alphas)` simplex vector.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(LoadfcstError::InvalidParameter {
                name: "alphas".to_string(),
                reason: "Dirichlet concentration vector cannot be empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 {
            draws.fill(1.0 / (alphas.len() as f64));
        } else {
            for v in &mut draws {
                *v /= total;
            }
        }
        Ok(draws)
    }

    /// Draws a Student-`t(df)` variate.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "df".to_string(),
                reason: format!("Student-t df must be > 0, got {df}"),
            });
        }
        let z = self.standard_normal();
        let chi2 = self.gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a uniform integer in `0..upper` using Lemire's unbiased rejection method.
    pub fn next_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(LoadfcstError::InvalidParameter {
                name: "upper".to_string(),
                reason: "upper bound must be >= 1".to_string(),
            });
        }
        let u = upper as u64;
        let threshold = u.wrapping_neg() % u;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % u) as usize);
            }
        }
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> Result<()> {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }

    /// Draws index sequence of length `n` under the circular moving-block bootstrap
    /// (Politis & Romano 1992) with block length `block_len`.
    pub fn circular_block_bootstrap_indices(
        &mut self,
        n: usize,
        block_len: usize,
    ) -> Result<Vec<usize>> {
        if n == 0 {
            return Err(LoadfcstError::InsufficientObservations {
                required: 1,
                actual: 0,
            });
        }
        if block_len == 0 || block_len > n {
            return Err(LoadfcstError::InvalidParameter {
                name: "block_len".to_string(),
                reason: format!("block_len must satisfy 1 <= block_len <= {n}, got {block_len}"),
            });
        }
        let mut indices = Vec::with_capacity(n);
        while indices.len() < n {
            let start = self.next_usize(n)?;
            for offset in 0..block_len {
                if indices.len() == n {
                    break;
                }
                indices.push((start + offset) % n);
            }
        }
        Ok(indices)
    }

    /// Draws a multivariate normal vector `mean + chol_lower * z` where `z ~ N(0, I)`.
    pub fn multivariate_normal(&mut self, mean: &[f64], chol_lower: &Matrix) -> Result<Vec<f64>> {
        let p = mean.len();
        if chol_lower.rows() != p || chol_lower.cols() != p {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Xoshiro256StarStar::multivariate_normal".to_string(),
                expected: format!("{p}x{p}"),
                actual: format!("{}x{}", chol_lower.rows(), chol_lower.cols()),
            });
        }
        let mut z = Vec::with_capacity(p);
        for _ in 0..p {
            z.push(self.standard_normal());
        }
        let lz = chol_lower.matvec(&z)?;
        Ok(mean.iter().zip(lz.iter()).map(|(&m, &d)| m + d).collect())
    }
}

fn sample_gamma_mt<R>(
    rng: &mut R,
    next_u: fn(&mut R) -> f64,
    next_n: fn(&mut R) -> f64,
    shape: f64,
) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma_mt(rng, next_u, next_n, shape + 1.0);
        let u = loop {
            let v = next_u(rng);
            if v > f64::MIN_POSITIVE {
                break v;
            }
        };
        return g * u.powf(1.0 / shape);
    }
    let d = shape - (1.0 / 3.0);
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = next_n(rng);
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = next_u(rng);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u > f64::MIN_POSITIVE && u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Configuration for deterministic hourly electricity load & temperature benchmark generation.
#[derive(Debug, Clone)]
pub struct SyntheticLoadConfig {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Number of hours to simulate (e.g., `8_760` for 1-year parity, `43_800` for 5-year scale).
    pub n_hours: usize,
    /// Baseline average load level in MW.
    pub base_load_mw: f64,
    /// Annual demand growth rate in MW per year.
    pub annual_trend_mw: f64,
    /// Mean annual dry-bulb temperature in degrees Celsius.
    pub mean_temp_c: f64,
    /// Seasonal temperature amplitude in degrees Celsius.
    pub seasonal_temp_amp_c: f64,
    /// Diurnal temperature amplitude in degrees Celsius.
    pub diurnal_temp_amp_c: f64,
    /// AR(1) persistence parameter of load residuals (`|phi| < 1`).
    pub error_ar1: f64,
    /// Innovation standard deviation in MW.
    pub error_std_mw: f64,
}

impl Default for SyntheticLoadConfig {
    fn default() -> Self {
        Self {
            seed: 2026_0101,
            n_hours: 8_760,
            base_load_mw: 12_000.0,
            annual_trend_mw: 120.0,
            mean_temp_c: 14.5,
            seasonal_temp_amp_c: 12.5,
            diurnal_temp_amp_c: 4.5,
            error_ar1: 0.75,
            error_std_mw: 220.0,
        }
    }
}

/// Container for a generated deterministic hourly benchmark series.
#[derive(Debug, Clone)]
pub struct SyntheticHourlySeries {
    /// Simulated hourly records.
    pub records: Vec<HourlyLoadRecord>,
    /// True noiseless conditional expectation `E[L_t | T, Calendar]` for oracle checks.
    pub true_expected_load: Vec<f64>,
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Generates a deterministic hourly electricity load & temperature series for parity and scale benchmarks.
pub fn generate_synthetic_hourly_series(
    config: &SyntheticLoadConfig,
) -> Result<SyntheticHourlySeries> {
    if config.n_hours < 24 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 24,
            actual: config.n_hours,
        });
    }
    if config.base_load_mw <= 0.0 || !config.base_load_mw.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "base_load_mw".to_string(),
            reason: "base load must be strictly positive and finite".to_string(),
        });
    }
    if config.error_ar1.abs() >= 1.0 || !config.error_ar1.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "error_ar1".to_string(),
            reason: "AR(1) persistence must satisfy |error_ar1| < 1".to_string(),
        });
    }
    if config.error_std_mw < 0.0 || !config.error_std_mw.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "error_std_mw".to_string(),
            reason: "error_std_mw must be finite and >= 0".to_string(),
        });
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);
    let n = config.n_hours;

    // First generate realistic dry-bulb temperatures with seasonal, diurnal, and AR(1) weather cycles.
    let mut temps = Vec::with_capacity(n);
    let mut cal: Vec<(i32, u8, u8, u8, u8, bool)> = Vec::with_capacity(n);

    let mut year: i32 = 2020;
    let mut month: u8 = 1;
    let mut day: u8 = 1;
    let mut dow: u8 = 2; // 2020-01-01 was a Wednesday (0=Mon..6=Sun).
    let mut doy: usize = 0;

    let mut weather_anom = 0.0_f64;
    let weather_phi = 0.96_f64;
    let weather_sigma = 0.78_f64;

    for t in 0..n {
        let hour = (t % 24) as u8;
        if t > 0 && hour == 0 {
            day += 1;
            doy += 1;
            dow = (dow + 1) % 7;
            if day > days_in_month(year, month) {
                day = 1;
                month += 1;
                if month > 12 {
                    month = 1;
                    year += 1;
                    doy = 0;
                }
            }
        }
        let is_holiday =
            (month == 1 && day == 1) || (month == 7 && day == 4) || (month == 12 && day == 25);
        cal.push((year, month, day, dow, hour, is_holiday));

        let seasonal_angle = 2.0 * std::f64::consts::PI * ((doy as f64) - 108.0) / 365.25;
        let diurnal_angle = 2.0 * std::f64::consts::PI * ((hour as f64) - 15.0) / 24.0;
        weather_anom = weather_phi * weather_anom + weather_sigma * rng.standard_normal();
        let temp_c = config.mean_temp_c
            + config.seasonal_temp_amp_c * seasonal_angle.sin()
            + config.diurnal_temp_amp_c * diurnal_angle.cos()
            + weather_anom;
        temps.push(temp_c);
    }

    // Standard intraday load shape factors (normalized near 1.0).
    const HOUR_SHAPE: [f64; 24] = [
        0.79, 0.75, 0.73, 0.72, 0.74, 0.79, 0.88, 0.97, 1.04, 1.08, 1.11, 1.13, 1.14, 1.14, 1.15,
        1.16, 1.19, 1.23, 1.24, 1.20, 1.14, 1.06, 0.96, 0.86,
    ];
    const DOW_MULT: [f64; 7] = [1.01, 1.02, 1.02, 1.02, 1.00, 0.92, 0.89];

    let mut records = Vec::with_capacity(n);
    let mut true_expected_load = Vec::with_capacity(n);
    let mut eps = 0.0_f64;
    let innov_scale = config.error_std_mw * (1.0 - config.error_ar1 * config.error_ar1).sqrt();

    let mut temp_prefix = vec![0.0_f64; n + 1];
    for (i, &val) in temps.iter().enumerate() {
        temp_prefix[i + 1] = temp_prefix[i] + val;
    }

    for t in 0..n {
        let (yr, mo, dy, dw, hr, hol) = cal[t];
        let temp_c = temps[t];
        let prev_temp = if t > 0 { temps[t - 1] } else { temp_c };
        let ma24_temp = if t >= 24 {
            (temp_prefix[t] - temp_prefix[t - 24]) / 24.0
        } else {
            temp_c
        };

        let trend_mw = config.annual_trend_mw * ((t as f64) / 8_760.0);
        let eff_dow = if hol { 6 } else { dw as usize };
        let calendar_base =
            (config.base_load_mw + trend_mw) * HOUR_SHAPE[hr as usize] * DOW_MULT[eff_dow];

        // U-shaped nonlinear climate response (convex cooling tail + heating slope) + recency.
        let cdd_now = cdd(temp_c, STANDARD_DEGREE_DAY_BASE_C);
        let hdd_now = hdd(temp_c, 16.0);
        let cdd_prev = cdd(prev_temp, STANDARD_DEGREE_DAY_BASE_C);
        let cdd_ma24 = cdd(ma24_temp, STANDARD_DEGREE_DAY_BASE_C);
        let hdd_ma24 = hdd(ma24_temp, 16.0);

        let cooling_diurnal =
            0.80 + 0.35 * ((hr as f64 - 16.0) * std::f64::consts::PI / 12.0).cos();
        let scale_factor = config.base_load_mw / 12_000.0;
        let temp_response = scale_factor
            * (cooling_diurnal * (145.0 * cdd_now + 9.5 * cdd_now * cdd_now)
                + 95.0 * hdd_now
                + 2.4 * hdd_now * hdd_now
                + 35.0 * cdd_prev
                + 45.0 * cdd_ma24
                + 25.0 * hdd_ma24);

        let expected = (calendar_base + temp_response).max(0.15 * config.base_load_mw);
        eps = config.error_ar1 * eps + innov_scale * rng.standard_normal();
        let load_mw = (expected + eps).max(0.15 * config.base_load_mw);

        true_expected_load.push(expected);
        records.push(HourlyLoadRecord {
            time_index: t + 1,
            year: yr,
            month: mo,
            day: dy,
            day_of_week: dw,
            hour: hr,
            is_holiday: hol,
            load_mw,
            temp_c,
        });
    }

    Ok(SyntheticHourlySeries {
        records,
        true_expected_load,
    })
}
