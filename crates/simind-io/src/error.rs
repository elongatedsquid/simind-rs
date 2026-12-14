//! Error types for `simind-io`.

use std::path::PathBuf;
use thiserror::Error;

/// Result alias for `simind-io`.
pub type Result<T> = std::result::Result<T, IoError>;

/// I/O and file-format parsing errors.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("parse error in '{path}' at line {line}: {message}")]
    Parse {
        path: PathBuf,
        line: usize,
        message: String,
    },

    #[error("core validation error: {0}")]
    Core(#[from] simind_core::CoreError),
}
