//! Error types for `simind-core`.

use thiserror::Error;

/// Result alias for `simind-core`.
pub type Result<T> = std::result::Result<T, CoreError>;

/// Core domain and validation errors.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid .smc parameter index {index} (valid range: 1..=120)")]
    InvalidSmcIndex { index: usize },

    #[error("invalid .smc flag index {index} (valid range: 1..=30)")]
    InvalidSmcFlag { index: usize },

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid cross-section table: {0}")]
    InvalidCrossSectionTable(String),
}
