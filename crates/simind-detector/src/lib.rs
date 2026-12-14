//! Collimators, protective cover, backscatter slab, and scintillation/CZT detectors.

pub mod backscatter;
pub mod collimator;
pub mod crystal;
pub mod layer;
pub mod mc_collimator;

pub use collimator::AnalyticalCollimator;
pub use crystal::{DetectionOutcome, ScintillationDetector};
pub use mc_collimator::{Collimator, MonteCarloCollimator};
