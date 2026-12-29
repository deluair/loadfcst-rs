//! # `loadfcst-core`
//!
//! Pure base-Rust library (zero external dependencies) for high-precision electricity load
//! forecasting and climate-damage temperature-response econometrics.
//!
//! ## Core Methodology
//!
//! - [`tao_hong`]: Tao Hong (2014, GEFCom) vanilla multiple linear regression benchmark and
//!   recency-effect hourly load models (Hong, Pinson & Fan 2014; Wang, Liu & Hong 2016).
//! - [`spline`]: Penalized cubic B-spline (GCV/REML) response curves, Deschenes & Greenstone
//!   (2011) temperature-bin fixed-effects models, and piecewise-linear / nonlinear HDD-CDD
//!   climate-damage specifications (Auffhammer & Mansur 2014).
//! - [`cov`]: Newey-West (1987, 1994) HAC, Driscoll-Kraay (1998) spatial-and-temporal panel
//!   covariance, and White HC0–HC3 estimators with exact finite-sample DOF inference.
//! - [`dshw`]: Double-Seasonal Holt-Winters (intraday 24h + intraweek 168h) additive and
//!   multiplicative exponential smoothing with AR(1) error adjustment (Taylor 2003, 2007).
//! - [`quantile`]: Multi-quantile Pinball-Loss load forecasting ($q = 0.05 \dots 0.95$) via
//!   Frisch-Newton primal-dual interior-point LP and Huber-smoothed penalized solvers, with
//!   non-crossing rearrangement (Chernozhukov, Fernandez-Val & Galichon 2010).
//! - [`climate`]: CMIP6 $+1.5^\circ\text{C} / +2.5^\circ\text{C} / +4.0^\circ\text{C}$ and
//!   20-scenario extreme-heat peak-demand stress projections with delta-method and circular
//!   moving-block bootstrap confidence intervals.
//! - [`backtest`]: Rolling 365-day expanding/sliding origin backtesting harness parallelized
//!   across CPU cores using `std::thread::scope`.
//!
//! See `docs/MATH_SPEC.md` for complete equations, matrix dimensions, degrees-of-freedom
//! adjustments, and bibliographic references.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod backtest;
pub mod calendar;
pub mod climate;
pub mod cov;
pub mod dshw;
pub mod error;
pub mod io;
pub mod linalg;
pub mod metrics;
pub mod quantile;
pub mod rng;
pub mod spline;
pub mod tao_hong;

pub use error::{LoadfcstError, Result};
pub use linalg::Matrix;
