//! Error types and `Result` alias for `loadfcst-core`.

use std::fmt;

/// Convenience result alias used throughout `loadfcst-core`.
pub type Result<T> = std::result::Result<T, LoadfcstError>;

/// Structured error enumeration for all numerical, statistical, I/O, and validation failures.
#[derive(Debug)]
pub enum LoadfcstError {
    /// Matrix or vector dimensions are incompatible for the requested operation.
    DimensionMismatch {
        /// Human-readable context describing the operation.
        context: String,
        /// Expected dimension or shape.
        expected: String,
        /// Observed dimension or shape.
        actual: String,
    },
    /// Supplied dataset has too few observations for the requested estimator or lag order.
    InsufficientObservations {
        /// Minimum observations required.
        required: usize,
        /// Number of observations provided.
        actual: usize,
    },
    /// Invalid configuration or mathematical parameter value.
    InvalidParameter {
        /// Name of the offending parameter.
        name: String,
        /// Explanation of why the value is invalid.
        reason: String,
    },
    /// Quantile level falls outside the open unit interval `(0, 1)` or grid is unsorted.
    InvalidQuantile {
        /// Offending quantile value.
        value: f64,
    },
    /// Matrix is singular or numerically rank-deficient where full rank is required.
    SingularMatrix {
        /// Context where singularity was encountered.
        context: String,
    },
    /// Matrix failed symmetric positive definiteness (e.g., non-positive Cholesky pivot).
    NotPositiveDefinite {
        /// Context of the Cholesky or covariance operation.
        context: String,
        /// Zero-based pivot index where failure occurred.
        pivot_index: usize,
        /// Value of the offending pivot.
        pivot_value: f64,
    },
    /// Non-finite IEEE-754 floating-point value (`NaN` or `±Inf`) detected.
    NonFiniteValue {
        /// Context or field name where the non-finite value appeared.
        context: String,
    },
    /// Strictly positive data required (e.g., multiplicative DSHW or log-load response).
    NonPositiveValues {
        /// Context requiring strictly positive values.
        context: String,
        /// Minimum observed value.
        min_value: f64,
    },
    /// Division by zero encountered (e.g., zero actual load in MAPE).
    DivisionByZero {
        /// Context where division by zero occurred.
        context: String,
    },
    /// Iterative optimization or solver failed to converge within the iteration budget.
    ConvergenceFailure {
        /// Name of the iterative solver.
        solver: String,
        /// Number of iterations completed.
        iterations: usize,
        /// Final residual, duality gap, or step norm.
        residual: f64,
    },
    /// CSV or JSON parsing or schema mismatch error.
    ParseError {
        /// Line number (1-indexed) if applicable.
        line: Option<usize>,
        /// Description of the parse failure.
        message: String,
    },
    /// Underlying filesystem or stream I/O error.
    Io(std::io::Error),
    /// Method skeleton not yet implemented (reserved during staged scaffolding).
    NotImplemented {
        /// Qualified function or estimator name.
        feature: &'static str,
    },
}

impl fmt::Display for LoadfcstError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InsufficientObservations { required, actual } => write!(
                f,
                "insufficient observations: required at least {required}, got {actual}"
            ),
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter '{name}': {reason}")
            }
            Self::InvalidQuantile { value } => {
                write!(f, "invalid quantile {value}: must satisfy 0.0 < q < 1.0")
            }
            Self::SingularMatrix { context } => {
                write!(f, "singular or rank-deficient matrix in {context}")
            }
            Self::NotPositiveDefinite {
                context,
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "matrix not positive definite in {context} at pivot {pivot_index} (value {pivot_value:.3e})"
            ),
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value detected in {context}")
            }
            Self::NonPositiveValues { context, min_value } => write!(
                f,
                "strictly positive values required in {context}, found minimum {min_value}"
            ),
            Self::DivisionByZero { context } => write!(f, "division by zero in {context}"),
            Self::ConvergenceFailure {
                solver,
                iterations,
                residual,
            } => write!(
                f,
                "solver '{solver}' failed to converge after {iterations} iterations (residual {residual:.3e})"
            ),
            Self::ParseError { line, message } => match line {
                Some(ln) => write!(f, "parse error at line {ln}: {message}"),
                None => write!(f, "parse error: {message}"),
            },
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { feature } => {
                write!(f, "feature '{feature}' is not yet implemented")
            }
        }
    }
}

impl std::error::Error for LoadfcstError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LoadfcstError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<std::num::ParseFloatError> for LoadfcstError {
    fn from(err: std::num::ParseFloatError) -> Self {
        Self::ParseError {
            line: None,
            message: err.to_string(),
        }
    }
}

impl From<std::num::ParseIntError> for LoadfcstError {
    fn from(err: std::num::ParseIntError) -> Self {
        Self::ParseError {
            line: None,
            message: err.to_string(),
        }
    }
}
