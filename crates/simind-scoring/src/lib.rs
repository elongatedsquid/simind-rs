//! Trait-based scoring plugin system replacing `score_(code, lun)`.

pub mod backends;
pub mod collim_forced;
pub mod listmode;
pub mod scattwin;

pub use backends::{
    LukeScorer, PenetrateScorer, PileupSample, PileupScorer, PixSpectraScorer, StdErrorScorer,
};
pub use collim_forced::CollimForcedScorer;
pub use listmode::{ListmodeCsvWriter, ListmodeEvent, ListmodeScorer};
pub use scattwin::ScattWinScorer;

use simind_core::Photon;

/// Optional lifecycle hook trait implemented by scoring backends (`iscore_routine` 1..=11).
///
/// Each worker thread owns an independent `Scorer` instance and merges it into the
/// master accumulator at the end of a projection via [`Scorer::merge`]. Note that
/// `simind-engine` calls each built-in scorer's typed `record*` method directly after
/// detector energy/spatial resolution blurring; standalone callers invoking `on_crystal_interact`
/// score unblurred positive crystal energy depositions (`photon.deposited_energy_kev > 0.0`).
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn null_scorer_lifecycle_hooks_are_noops() {
        let mut s = NullScorer;
        let p = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
        s.on_phantom_interact(&p);
        s.on_forced_emit(&p);
        s.on_detector_entry(&p);
        s.on_crystal_interact(&p);
        s.merge(NullScorer);
    }
}
