//! Collimators, protective cover, backscatter slab, and scintillation/CZT detectors.

pub mod backscatter;
pub mod collimator;
pub mod crystal;
pub mod czt;
pub mod layer;
pub mod mc_collimator;
pub mod special_collimators;

pub use collimator::AnalyticalCollimator;
pub use crystal::{DetectionOutcome, ScintillationDetector};
pub use czt::{CieGrid, CztDetector};
pub use layer::{transport_cover_layer, transport_cover_layer_bounded};
pub use mc_collimator::{compute_dual_cutoff_kev, Collimator, MonteCarloCollimator};
pub use special_collimators::{
    ConeBeamCollimator, FanBeamCollimator, PinholeCollimator, SlitSlatCollimator,
};
