//! Error types for `simind-io`.

use std::path::PathBuf;
use thiserror::Error;

/// Result alias for `simind-io`.
pub type Result<T> = std::result::Result<T, IoError>;

/// I/O and file-format parsing errors.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("failed to read '{path}': {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to write '{path}': {source}")]
    WriteFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("parse error in '{file}' at line {line}: {message}")]
    Parse {
        file: String,
        line: usize,
        message: String,
    },

    #[error("core validation error: {0}")]
    Core(#[from] simind_core::CoreError),

    #[error("binary serialization error: {0}")]
    Postcard(#[from] postcard::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}
