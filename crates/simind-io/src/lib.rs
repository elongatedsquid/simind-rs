//! File format parsers and writers preserving 100% compatibility with SIMIND V8.0.

pub mod aux;
pub mod collim;
pub mod cr4;
pub mod error;
pub mod ini;
pub mod isd;
pub mod output;
pub mod smc;
pub mod voxel;

pub use error::{IoError, Result};
