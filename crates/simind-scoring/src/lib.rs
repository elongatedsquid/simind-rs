//! Trait-based scoring plugin system replacing `score_(code, lun)`.

pub mod backends;
pub mod collim_forced;
pub mod listmode;
pub mod scattwin;

pub use backends::{LukeScorer, PenetrateScorer, PileupScorer, PixSpectraScorer, StdErrorScorer};
pub use collim_forced::CollimForcedScorer;
pub use listmode::{ListmodeEvent, ListmodeScorer};
pub use scattwin::ScattWinScorer;

use simind_core::Photon;

/// Lifecycle hook trait implemented by all scoring backends (`iscore_routine` 1..=11).
///
/// Each worker thread owns an independent `Scorer` instance and merges it into the
/// master accumulator at the end of a projection via [`Scorer::merge`].
pub trait Scorer: Send {
    fn on_phantom_interact(&mut self, _photon: &Photon) {}
    fn on_forced_emit(&mut self, _photon: &Photon) {}
    fn on_detector_entry(&mut self, _photon: &Photon) {}
    fn on_crystal_interact(&mut self, _photon: &Photon) {}
    fn merge(&mut self, _other: Self)
    where
        Self: Sized,
    {
    }
}

/// No-op scorer used when `iscore_routine == 0`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullScorer;

impl Scorer for NullScorer {}
