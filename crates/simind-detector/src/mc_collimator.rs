//! Monte Carlo parallel-hole collimator (`collim_1_` + `outside_hole_`) with septal
//! penetration, Compton/Rayleigh scatter, and K-X-ray fluorescence, plus `Dual` collimator.

use crate::collimator::AnalyticalCollimator;
use simind_core::{
    CollimatorRoutine, CrossSectionTable, HoleShape, IniConfig, InteractionKind, Photon, SimConfig,
    SimRng,
};
use simind_physics::{
    compton_scatter, rayleigh_scatter, rotate_direction, sample_interaction, sample_isotropic,
    sample_k_xray,
};
use std::f64::consts::{PI, TAU};

/// Full Monte Carlo parallel-hole collimator ray-tracer (`collim_1_`).
#[derive(Debug, Clone)]
pub struct MonteCarloCollimator {
    pub z_front_cm: f64,
    pub z_back_cm: f64,
    pub z_detector_cm: f64,
    pub hole_shape: HoleShape,
    pub hole_x_cm: f64,
    pub hole_y_cm: f64,
    pub pitch_x_cm: f64,
    pub pitch_y_cm: f64,
    pub simulate_xrays: bool,
    pub exclude_mask: u8,
    pub cutoff_kev: f64,
}

impl MonteCarloCollimator {
    pub fn from_config(cfg: &SimConfig, ini: &IniConfig) -> Self {
        let p = &cfg.params;
        let length = p.collimator_thickness_cm().max(1.0e-6);
        let gap = p.collimator_to_detector_gap_cm();
        let z_detector_cm = p.distance_to_detector_cm();
        let z_back_cm = z_detector_cm - gap;
        let z_front_cm = z_back_cm - length;

        let hole_x_cm = p.collimator_hole_x_cm();
        let hole_y_cm = if p.collimator_hole_y_cm() > 0.0 {
            p.collimator_hole_y_cm()
        } else {
            hole_x_cm
        };
        let sx = p.collimator_septa_x_cm();
        let sy = p.collimator_septa_y_cm();
        let shx = p.collimator_shift_x_cm();
        let shy = p.collimator_shift_y_cm();

        let (pitch_x_cm, pitch_y_cm) = match p.hole_shape() {
            HoleShape::Hexagonal | HoleShape::HexagonalRotated => {
                let px = if shx > 0.0 { 2.0 * shx } else { hole_x_cm + sx };
                let py = if shy > 0.0 {
                    2.0 * shy
                } else {
                    (hole_x_cm + sx) * 3.0_f64.sqrt()
                };
                (px, py)
            }
            _ => (hole_x_cm + sx, hole_y_cm + sy),
        };

        Self {
            z_front_cm,
            z_back_cm,
            z_detector_cm,
            hole_shape: p.hole_shape(),
            hole_x_cm,
            hole_y_cm,
            pitch_x_cm: pitch_x_cm.max(1.0e-6),
            pitch_y_cm: pitch_y_cm.max(1.0e-6),
            simulate_xrays: cfg.flags.simulate_xrays() && ini.xrays_collimator,
            exclude_mask: ini.exclude_interactions[5],
            cutoff_kev: p.cutoff_energy_kev(),
        }
    }

    /// Return `true` if `(x, y)` lies inside the solid collimator septa (`outside_hole_`).
    #[inline]
    pub fn in_septa(&self, x: f64, y: f64) -> bool {
        match self.hole_shape {
            HoleShape::Hexagonal | HoleShape::HexagonalRotated => {
                // Centered rectangular unit cell containing 2 hex holes:
                // one at (0, 0) and one at (pitch_x/2, pitch_y/2).
                let lx = (x.rem_euclid(self.pitch_x_cm)) - 0.5 * self.pitch_x_cm;
                let ly = (y.rem_euclid(self.pitch_y_cm)) - 0.5 * self.pitch_y_cm;
                let r_in = 0.5 * self.hole_x_cm;
                let inside_hex = |dx: f64, dy: f64| -> bool {
                    let ax = dx.abs();
                    let ay = dy.abs();
                    // Regular hexagon with flat-to-flat diameter = hole_x_cm
                    ax <= r_in && (0.5 * ax + 0.5 * 3.0_f64.sqrt() * ay) <= r_in
                };
                let c2x = if lx >= 0.0 {
                    lx - 0.5 * self.pitch_x_cm
                } else {
                    lx + 0.5 * self.pitch_x_cm
                };
                let c2y = if ly >= 0.0 {
                    ly - 0.5 * self.pitch_y_cm
                } else {
                    ly + 0.5 * self.pitch_y_cm
                };
                !(inside_hex(lx, ly) || inside_hex(c2x, c2y))
            }
            HoleShape::Square => {
                let lx = (x.rem_euclid(self.pitch_x_cm)) - 0.5 * self.pitch_x_cm;
                let ly = (y.rem_euclid(self.pitch_y_cm)) - 0.5 * self.pitch_y_cm;
                !(lx.abs() <= 0.5 * self.hole_x_cm && ly.abs() <= 0.5 * self.hole_y_cm)
            }
            HoleShape::Circular | HoleShape::Other(_) => {
                let lx = (x.rem_euclid(self.pitch_x_cm)) - 0.5 * self.pitch_x_cm;
                let ly = (y.rem_euclid(self.pitch_y_cm)) - 0.5 * self.pitch_y_cm;
                let r = 0.5 * self.hole_x_cm;
                lx * lx + ly * ly > r * r
            }
        }
    }

    /// Track `photon` through the collimator via Woodcock delta-tracking (`collim_1_`).
    ///
    /// Delta-tracking uses $\mu_{\max} = \mu_{\text{septa}}$ across the collimator slab and
    /// accepts a real interaction only when `(x, y)` lies in the septa (`in_septa`), giving
    /// exact septal penetration, Compton/Rayleigh scatter, and lead/tungsten K-X-rays without
    /// expensive per-hex-wall analytical boundary intersections.
    pub fn transmit<R: SimRng>(
        &self,
        photon: &mut Photon,
        collimator_table: &CrossSectionTable,
        rng: &mut R,
    ) -> bool {
        if photon.dir.z <= 1.0e-12 || photon.weight <= 0.0 {
            return false;
        }
        // Advance photon to collimator entrance face z = z_front_cm
        let dz_in = self.z_front_cm - photon.pos.z;
        if dz_in > 0.0 {
            photon.advance(dz_in / photon.dir.z);
        }

        let mut penetrated = false;
        let mut scattered = false;

        for _ in 0..256 {
            if photon.energy_kev <= self.cutoff_kev || photon.weight <= 0.0 {
                return false;
            }
            let cs = collimator_table.lookup(photon.energy_kev, self.exclude_mask);
            if cs.total <= 0.0 {
                break;
            }
            let step = -rng.uniform().max(1.0e-30).ln() / cs.total;
            let next_z = photon.pos.z + photon.dir.z * step;

            // Exited back of collimator toward detector
            if next_z >= self.z_back_cm && photon.dir.z > 0.0 {
                let dz_out = self.z_detector_cm - photon.pos.z;
                photon.advance(dz_out / photon.dir.z);
                photon.collimator_flag = if scattered { 2 } else { i32::from(penetrated) };
                return true;
            }
            // Backscattered out front of collimator
            if next_z <= self.z_front_cm && photon.dir.z < 0.0 {
                return false;
            }

            photon.advance(step);
            if !self.in_septa(photon.pos.x, photon.pos.y) {
                // Fictitious (null) collision in air hole
                continue;
            }

            penetrated = true;
            match sample_interaction(cs, rng) {
                InteractionKind::Photoelectric => {
                    if self.simulate_xrays
                        && let Some(e_xray) =
                            sample_k_xray(photon.energy_kev, collimator_table, rng)
                    {
                        photon.energy_kev = e_xray;
                        photon.dir = sample_isotropic(rng);
                        photon.collimator_xray_flag = 1;
                        scattered = true;
                        continue;
                    }
                    return false;
                }
                InteractionKind::Compton => {
                    let (cos_t, new_e) =
                        compton_scatter(photon.energy_kev, collimator_table, rng);
                    photon.energy_kev = new_e;
                    photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                    scattered = true;
                }
                InteractionKind::Rayleigh => {
                    let cos_t = rayleigh_scatter(photon.energy_kev, collimator_table, rng);
                    photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                    scattered = true;
                }
                InteractionKind::PairProduction => return false,
            }
        }
        false
    }

    /// Maximum polar angle used for emission cone when using MC collimator (wider than geometric
    /// acceptance to allow septal penetration).
    pub fn acceptance_theta_rad(&self, analytical_theta_rad: f64) -> f64 {
        (analytical_theta_rad * 3.0).min(0.45 * PI)
    }
}

/// Unified collimator dispatcher replacing `collim_` (`0x412570`).
#[derive(Debug, Clone)]
pub enum Collimator {
    Analytical(AnalyticalCollimator),
    MonteCarlo {
        analytical: AnalyticalCollimator,
        mc: MonteCarloCollimator,
    },
    Dual {
        analytical: AnalyticalCollimator,
        mc: MonteCarloCollimator,
        cutoff_kev: f64,
    },
    None {
        z_detector_cm: f64,
    },
}

impl Collimator {
    pub fn from_config(cfg: &SimConfig, ini: &IniConfig, cutoff_kev: f64) -> Self {
        if !cfg.flags.use_collimator() {
            return Self::None {
                z_detector_cm: cfg.params.distance_to_detector_cm(),
            };
        }
        let analytical = AnalyticalCollimator::from_config(cfg);
        match cfg.params.collimator_routine() {
            CollimatorRoutine::MonteCarlo => Self::MonteCarlo {
                analytical,
                mc: MonteCarloCollimator::from_config(cfg, ini),
            },
            CollimatorRoutine::Dual => Self::Dual {
                analytical,
                mc: MonteCarloCollimator::from_config(cfg, ini),
                cutoff_kev,
            },
            CollimatorRoutine::Analytical | CollimatorRoutine::PinholeOrExternal(_) => {
                Self::Analytical(analytical)
            }
        }
    }

    pub fn acceptance_angle_deg(&self) -> f64 {
        match self {
            Self::Analytical(a) | Self::MonteCarlo { analytical: a, .. } | Self::Dual { analytical: a, .. } => {
                a.acceptance_angle_deg()
            }
            Self::None { .. } => 90.0,
        }
    }

    pub fn sampling_theta_rad(&self) -> f64 {
        match self {
            Self::Analytical(a) => a.theta_max_rad,
            Self::MonteCarlo { analytical, mc } | Self::Dual { analytical, mc, .. } => {
                mc.acceptance_theta_rad(analytical.theta_max_rad)
            }
            Self::None { .. } => 0.5 * PI,
        }
    }

    /// Transmit `photon` through the selected collimator backend.
    #[inline]
    pub fn transmit<R: SimRng>(
        &self,
        photon: &mut Photon,
        collimator_table: Option<&CrossSectionTable>,
        rng: &mut R,
    ) -> bool {
        match self {
            Self::Analytical(a) => a.transmit(photon),
            Self::MonteCarlo { mc, .. } => {
                collimator_table.is_some_and(|tbl| mc.transmit(photon, tbl, rng))
            }
            Self::Dual {
                analytical,
                mc,
                cutoff_kev,
            } => {
                if photon.energy_kev > *cutoff_kev {
                    collimator_table.is_some_and(|tbl| mc.transmit(photon, tbl, rng))
                } else {
                    analytical.transmit(photon)
                }
            }
            Self::None { z_detector_cm } => {
                if photon.dir.z > 1.0e-12 {
                    let dz = *z_detector_cm - photon.pos.z;
                    photon.advance(dz / photon.dir.z);
                    true
                } else {
                    false
                }
            }
        }
    }
}
