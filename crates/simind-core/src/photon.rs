//! Per-photon transport state replacing `COMMON /user1_/` and `/user_r8_/`.

use glam::DVec3;

/// Interaction type sampled from cross-section tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionKind {
    Photoelectric,
    Compton,
    Rayleigh,
    PairProduction,
}

/// Complete per-photon live transport state.
///
/// Being `Copy` completely eliminates the legacy `save_state_` / `recall_state_`
/// global-mutation pattern: branching a photon for forced detection is simply
/// `let mut forced = photon;`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Photon {
    /// Current position in cm (phantom or detector frame depending on stage).
    pub pos: DVec3,
    /// Initial emission position in cm.
    pub origin: DVec3,
    /// Unit direction cosines `(u, v, w)`.
    pub dir: DVec3,
    /// Current photon energy in keV (`hv`).
    pub energy_kev: f64,
    /// Initial emitted photon energy in keV (`hv0`).
    pub initial_energy_kev: f64,
    /// Statistical weight (`weight`).
    pub weight: f64,
    /// Phantom scatter order (`iscanr`: 0 = primary, 1..N = scattered).
    pub scatter_order: u32,
    /// Cover-layer scatter order (`iscanr_cov`).
    pub cover_scatter_order: u32,
    /// Backscatter-compartment scatter order (`iscanr_back`).
    pub backscatter_order: u32,
    /// Collimator interaction flag (`icolflg`: 0=geometric, 1=penetrated, 2=scattered).
    pub collimator_flag: i32,
    /// Collimator X-ray flag (`icolxflg`).
    pub collimator_xray_flag: i32,
    /// Crystal interaction counter (`icrynr`).
    pub crystal_interactions: u32,
    /// Characteristic X-ray photon marker (`xray_photon`).
    pub is_xray: bool,
    /// Total deposited energy in the crystal for this history (keV).
    pub deposited_energy_kev: f64,
    /// Energy-weighted interaction position sum in the crystal (for centroid calculation).
    pub centroid_pos_sum: DVec3,
}

impl Photon {
    /// Construct a fresh emitted photon at `origin` with direction `dir`, `energy_kev`, and `weight`.
    pub const fn new(origin: DVec3, dir: DVec3, energy_kev: f64, weight: f64) -> Self {
        Self {
            pos: origin,
            origin,
            dir,
            energy_kev,
            initial_energy_kev: energy_kev,
            weight,
            scatter_order: 0,
            cover_scatter_order: 0,
            backscatter_order: 0,
            collimator_flag: 0,
            collimator_xray_flag: 0,
            crystal_interactions: 0,
            is_xray: false,
            deposited_energy_kev: 0.0,
            centroid_pos_sum: DVec3::ZERO,
        }
    }

    /// Advance photon along its current direction by `distance_cm`.
    #[inline]
    pub fn advance(&mut self, distance_cm: f64) {
        self.pos += self.dir * distance_cm;
    }

    /// Record energy deposition at the current crystal position.
    #[inline]
    pub fn deposit_energy(&mut self, delta_kev: f64) {
        self.deposited_energy_kev += delta_kev;
        self.centroid_pos_sum += self.pos * delta_kev;
        self.crystal_interactions += 1;
    }

    /// Compute energy-weighted interaction centroid in the crystal.
    #[inline]
    pub fn interaction_centroid(&self) -> DVec3 {
        if self.deposited_energy_kev > 0.0 {
            self.centroid_pos_sum / self.deposited_energy_kev
        } else {
            self.pos
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photon_advance_deposition_and_centroid_convex_hull_invariants() {
        let origin = DVec3::new(1.0, 2.0, 3.0);
        let dir = DVec3::new(0.0, 0.0, 1.0);
        let mut p = Photon::new(origin, dir, 140.0, 0.75);
        assert_eq!(p.interaction_centroid(), origin);

        // Zero-energy multiple interactions never divide by zero / produce NaN
        p.advance(2.0);
        p.deposit_energy(0.0);
        p.advance(3.0);
        p.deposit_energy(0.0);
        assert_eq!(p.crystal_interactions, 2);
        let c_zero = p.interaction_centroid();
        assert!(c_zero.is_finite());
        assert_eq!(c_zero, DVec3::new(1.0, 2.0, 8.0));

        // Positive depositions satisfy center-of-mass convex combination invariant
        let mut p2 = Photon::new(DVec3::ZERO, DVec3::X, 140.0, 1.0);
        p2.advance(2.0);
        p2.deposit_energy(30.0);
        p2.advance(8.0); // x = 10.0
        p2.deposit_energy(90.0);
        let c = p2.interaction_centroid();
        // (30 * 2 + 90 * 10) / 120 = 960 / 120 = 8.0, strictly inside [2.0, 10.0]
        assert!((c.x - 8.0).abs() < 1e-12);
        assert!((2.0..=10.0).contains(&c.x));

        // Single depositing Compton interaction followed by transport/escape preserves interaction site
        let mut single = Photon::new(DVec3::new(1.0, -2.0, 10.0), DVec3::Z, 140.0, 1.0);
        single.deposit_energy(40.0);
        single.advance(5.0);
        assert!(
            (single.interaction_centroid() - DVec3::new(1.0, -2.0, 10.0)).length() < 1e-12,
            "single interaction centroid drifted to {:?}",
            single.interaction_centroid()
        );
    }
}
