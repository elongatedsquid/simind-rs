//! Monte Carlo parallel-hole collimator (`collim_1_` + `outside_hole_`) with septal
//! penetration, Compton/Rayleigh scatter, and K-X-ray fluorescence, plus `Dual` collimator.

use crate::collimator::AnalyticalCollimator;
use crate::special_collimators::{FanBeamCollimator, PinholeCollimator, SlitSlatCollimator};
use simind_core::{
    fast_ln, CollimatorRoutine, CrossSectionTable, HoleShape, IniConfig, InteractionKind, Photon,
    SimConfig, SimRng,
};
use simind_physics::{
    compton_scatter_trig_lut, kn_inv_cdf_lut, rayleigh_scatter, rotate_direction_trig,
    sample_interaction, sample_isotropic, sample_k_xray,
};
use std::f64::consts::PI;

const HALF_SQRT3: f64 = 0.866_025_403_784_438_6;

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
    inv_pitch_x: f64,
    inv_pitch_y: f64,
    half_hole_x: f64,
    half_hole_y: f64,
    pub simulate_xrays: bool,
    pub exclude_mask: u8,
    pub cutoff_kev: f64,
}

impl MonteCarloCollimator {
    pub fn from_config(cfg: &SimConfig, ini: &IniConfig) -> Self {
        let p = &cfg.params;
        let length = p.collimator_thickness_cm().max(1.0e-6);
        let gap = p.collimator_to_detector_gap_cm();
        let z_front_cm = p.distance_to_detector_cm();
        let z_back_cm = z_front_cm + length;
        let z_detector_cm = z_back_cm + gap;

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

        let pitch_x_cm = pitch_x_cm.max(1.0e-6);
        let pitch_y_cm = pitch_y_cm.max(1.0e-6);
        Self {
            z_front_cm,
            z_back_cm,
            z_detector_cm,
            hole_shape: p.hole_shape(),
            hole_x_cm,
            hole_y_cm,
            pitch_x_cm,
            pitch_y_cm,
            inv_pitch_x: pitch_x_cm.recip(),
            inv_pitch_y: pitch_y_cm.recip(),
            half_hole_x: 0.5 * hole_x_cm,
            half_hole_y: 0.5 * hole_y_cm,
            simulate_xrays: cfg.flags.simulate_xrays() && ini.xrays_collimator,
            exclude_mask: ini.exclude_interactions[5],
            cutoff_kev: p.cutoff_energy_kev(),
        }
    }

    /// Return `Some((hx, hy))` uniquely identifying the open collimator hole containing `(x, y)`,
    /// or `None` if `(x, y)` lies inside the solid collimator septa (`outside_hole_`).
    #[inline(always)]
    pub fn hole_id(&self, x: f64, y: f64) -> Option<(i64, i64)> {
        let fx = (x * self.inv_pitch_x).floor();
        let fy = (y * self.inv_pitch_y).floor();
        let ix = fx as i64;
        let iy = fy as i64;
        // Division-free periodic cell wrap into [-pitch/2, +pitch/2)
        let lx = (x - fx * self.pitch_x_cm) - 0.5 * self.pitch_x_cm;
        let ly = (y - fy * self.pitch_y_cm) - 0.5 * self.pitch_y_cm;

        match self.hole_shape {
            HoleShape::Hexagonal | HoleShape::HexagonalRotated => {
                let r_in = self.half_hole_x;
                let inside_hex = |dx: f64, dy: f64| -> bool {
                    let ax = dx.abs();
                    let ay = dy.abs();
                    ax <= r_in && (0.5 * ax + HALF_SQRT3 * ay) <= r_in
                };
                if inside_hex(lx, ly) {
                    return Some((2 * ix + 1, 2 * iy + 1));
                }
                let (c2x, hx) = if lx >= 0.0 {
                    (lx - 0.5 * self.pitch_x_cm, 2 * (ix + 1))
                } else {
                    (lx + 0.5 * self.pitch_x_cm, 2 * ix)
                };
                let (c2y, hy) = if ly >= 0.0 {
                    (ly - 0.5 * self.pitch_y_cm, 2 * (iy + 1))
                } else {
                    (ly + 0.5 * self.pitch_y_cm, 2 * iy)
                };
                if inside_hex(c2x, c2y) {
                    Some((hx, hy))
                } else {
                    None
                }
            }
            HoleShape::Square => {
                if lx.abs() <= self.half_hole_x && ly.abs() <= self.half_hole_y {
                    Some((ix, iy))
                } else {
                    None
                }
            }
            HoleShape::Circular | HoleShape::Other(_) => {
                if lx * lx + ly * ly <= self.half_hole_x * self.half_hole_x {
                    Some((ix, iy))
                } else {
                    None
                }
            }
        }
    }

    /// Return `true` if `(x, y)` lies inside the solid collimator septa (`outside_hole_`).
    #[inline(always)]
    pub fn in_septa(&self, x: f64, y: f64) -> bool {
        self.hole_id(x, y).is_none()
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

        let entry_hole = self.hole_id(photon.pos.x, photon.pos.y);
        let mut scattered = false;
        let kn_cdf = kn_inv_cdf_lut();

        for _ in 0..256 {
            if photon.energy_kev <= self.cutoff_kev || photon.weight <= 0.0 {
                return false;
            }
            let cs = collimator_table.lookup(photon.energy_kev, self.exclude_mask);
            if cs.total <= 0.0 {
                break;
            }
            let step = -fast_ln(rng.uniform().max(1.0e-30)) * cs.inv_total;
            let next_z = photon.pos.z + photon.dir.z * step;

            // Exited back of collimator toward detector
            if next_z >= self.z_back_cm && photon.dir.z > 0.0 {
                let t_back = (self.z_back_cm - photon.pos.z) / photon.dir.z;
                let x_back = photon.pos.x + photon.dir.x * t_back;
                let y_back = photon.pos.y + photon.dir.y * t_back;
                let exit_hole = self.hole_id(x_back, y_back);
                let dz_out = self.z_detector_cm - photon.pos.z;
                photon.advance(dz_out / photon.dir.z);
                // By hole convexity, an uncollided straight ray stayed purely geometric iff
                // both entrance and exit lie in the same open hole; otherwise it penetrated septa.
                photon.collimator_flag = if scattered {
                    2
                } else {
                    i32::from(entry_hole.is_none() || entry_hole != exit_hole)
                };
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
                    let (cos_t, new_e, c_phi, s_phi) =
                        compton_scatter_trig_lut(photon.energy_kev, collimator_table, kn_cdf, rng);
                    photon.energy_kev = new_e;
                    photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                    scattered = true;
                }
                InteractionKind::Rayleigh => {
                    let cos_t = rayleigh_scatter(photon.energy_kev, collimator_table, rng);
                    let (c_phi, s_phi) = rng.unit_circle();
                    photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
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
    Pinhole(PinholeCollimator),
    FanBeam(FanBeamCollimator),
    SlitSlat(SlitSlatCollimator),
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
            Self::Analytical(a)
            | Self::MonteCarlo { analytical: a, .. }
            | Self::Dual { analytical: a, .. } => a.acceptance_angle_deg(),
            Self::Pinhole(p) => p.half_cone_rad.to_degrees(),
            Self::FanBeam(f) => (2.0 * f.equiv_hole_radius_cm / f.length_cm.max(1.0e-6))
                .atan()
                .to_degrees(),
            Self::SlitSlat(s) => (s.slat_gap_x_cm / s.slat_length_cm.max(1.0e-6))
                .atan()
                .to_degrees(),
            Self::None { .. } => 90.0,
        }
    }

    pub fn sampling_theta_rad(&self) -> f64 {
        match self {
            Self::Analytical(a) => a.theta_max_rad,
            Self::MonteCarlo { analytical, mc } | Self::Dual { analytical, mc, .. } => {
                mc.acceptance_theta_rad(analytical.theta_max_rad)
            }
            Self::Pinhole(p) => p.half_cone_rad.min(0.49 * PI),
            Self::FanBeam(_) | Self::SlitSlat(_) => 0.45 * PI,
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
            Self::Pinhole(p) => p.transmit(photon),
            Self::FanBeam(f) => f.transmit(photon),
            Self::SlitSlat(s) => s.transmit(photon),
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use simind_core::{CrossSectionSample, XoshiroRng};

    fn make_pb_table(photo: f64, compton: f64, coherent: f64, pair: f64) -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: "pb".to_owned(),
            density_g_cm3: 1.0,
            effective_z: 82.0,
            fluorescence_yield: [0.95, 0.0, 0.0],
            k_xray_energy_kev: [74.0, 85.0, 0.0, 0.0, 0.0, 0.0],
            k_xray_rel_prob: [0.8, 0.0, 0.0],
            max_energy_kev: 2000.0,
            is_solid_state: false,
            rel_mass: [1.0, 0.0, 0.0],
            k_binding_energy_kev: [88.0, 0.0, 0.0],
            x_momentum: vec![0.0, 2.0],
            scatter_functions: vec![0.0, 82.0],
            form_factors: vec![82.0, 1.0],
            photo: vec![photo; 4000],
            compton: vec![compton; 4000],
            coherent: vec![coherent; 4000],
            pair: vec![pair; 4000],
            linear_lut: vec![CrossSectionSample::new(photo, compton, coherent, pair); 4000],
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }

    #[test]
    fn mc_collimator_lattice_periodicity_flags_and_unified_dispatcher_invariants() {
        let mut rng = XoshiroRng::from_seed_u64(364);
        let ini = IniConfig::default();

        // Lattice periodicity invariant in_septa(x + k*px, y + m*py) == in_septa(x, y) for Hex, Square, Circular
        for (shape_code, dy, shx, shy) in [
            (3.0, 0.0, 0.0, 0.0),
            (3.0, 0.28, 0.14, 0.24),
            (2.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
        ] {
            let mut cfg = SimConfig::default();
            let _ = cfg.params.set(12, 20.0);
            let _ = cfg.params.set(46, 0.24);
            let _ = cfg.params.set(47, dy);
            let _ = cfg.params.set(48, 0.06);
            let _ = cfg.params.set(49, 0.06);
            let _ = cfg.params.set(50, shx);
            let _ = cfg.params.set(51, shy);
            let _ = cfg.params.set(52, 4.0);
            let _ = cfg.params.set(54, shape_code);
            let _ = cfg.params.set(83, 10.0);
            let _ = cfg.flags.set(6, true);
            let mc = MonteCarloCollimator::from_config(&cfg, &ini);

            // Center of primary cell (0.5*px, 0.5*py) is open hole; test all 4 quadrants + septum walls
            assert!(!mc.in_septa(0.5 * mc.pitch_x_cm, 0.5 * mc.pitch_y_cm));
            for &(fx, fy) in &[
                (0.0, 0.0),
                (0.5, 0.02),
                (0.75, 0.75),
                (0.95, 0.95),
                (0.25, 0.80),
                (0.80, 0.25),
            ] {
                let tx = fx * mc.pitch_x_cm;
                let ty = fy * mc.pitch_y_cm;
                let base = mc.in_septa(tx, ty);
                assert_eq!(mc.in_septa(tx + 3.0 * mc.pitch_x_cm, ty - 2.0 * mc.pitch_y_cm), base);
            }
        }

        // MonteCarloCollimator::transmit guards, geometric/penetration/scatter flags, K-X-rays, and 256-step cap
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(12, 20.0);
        let _ = cfg.params.set(46, 0.25);
        let _ = cfg.params.set(48, 0.08);
        let _ = cfg.params.set(52, 2.0);
        let _ = cfg.params.set(54, 1.0);
        let _ = cfg.params.set(83, 10.0);
        let _ = cfg.flags.set(4, true);
        let _ = cfg.flags.set(6, true);
        let mc = MonteCarloCollimator::from_config(&cfg, &ini);
        let zero_tbl = make_pb_table(0.0, 0.0, 0.0, 0.0);
        let mix_tbl = make_pb_table(0.5, 0.8, 0.6, 0.2);

        assert!(!mc.transmit(&mut Photon::new(DVec3::ZERO, DVec3::NEG_Z, 364.0, 1.0), &mix_tbl, &mut rng));
        assert!(!mc.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 5.0, 1.0), &mix_tbl, &mut rng));
        assert!(!mc.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 364.0, 1.0), &zero_tbl, &mut rng));

        let mut saw_geom = false;
        let mut saw_pen = false;
        let mut saw_scat = false;
        let mut saw_kx = false;
        for i in 0..1500 {
            let x0 = (f64::from(i) * 0.037) % mc.pitch_x_cm;
            let dy_dir = if i % 5 == 2 { 0.0 } else { 0.03 };
            let dir = DVec3::new(0.08 * (f64::from(i % 5) - 2.0), dy_dir, 1.0).normalize();
            let z0 = if i == 0 { mc.z_front_cm } else { 0.0 };
            let mut ph = Photon::new(DVec3::new(x0, 0.5 * mc.pitch_y_cm, z0), dir, 364.0, 1.0);
            if mc.transmit(&mut ph, &mix_tbl, &mut rng) {
                assert!((ph.pos.z - mc.z_detector_cm).abs() < 1e-10);
                saw_geom |= ph.collimator_flag == 0;
                saw_pen |= ph.collimator_flag == 1;
                saw_scat |= ph.collimator_flag == 2;
                saw_kx |= ph.collimator_xray_flag == 1;
            }
        }
        assert!(
            saw_geom && saw_pen && saw_scat && saw_kx,
            "geom={saw_geom}, pen={saw_pen}, scat={saw_scat}, kx={saw_kx}"
        );

        // Unified Collimator enum dispatcher: None, Analytical, MonteCarlo, Dual (above/below cutoff),
        // Pinhole, FanBeam, and SlitSlat
        let _ = cfg.flags.set(4, false);
        let c_none = Collimator::from_config(&cfg, &ini, 200.0);
        assert_eq!(c_none.acceptance_angle_deg(), 90.0);
        assert!((c_none.sampling_theta_rad() - 0.5 * PI).abs() < 1e-12);
        let mut p_ok = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
        assert!(c_none.transmit(&mut p_ok, None, &mut rng) && (p_ok.pos.z - 20.0).abs() < 1e-12);
        assert!(!c_none.transmit(&mut Photon::new(DVec3::ZERO, DVec3::NEG_Z, 140.0, 1.0), None, &mut rng));

        let _ = cfg.flags.set(4, true);
        for (routine_code, energy_hi, energy_lo) in [(0.0, 140.0, 140.0), (1.0, 364.0, 364.0), (2.0, 364.0, 140.0)] {
            let _ = cfg.params.set(53, routine_code);
            let c = Collimator::from_config(&cfg, &ini, 200.0);
            assert!(c.acceptance_angle_deg() > 0.0 && c.sampling_theta_rad() > 0.0);
            let mut p1 = Photon::new(DVec3::new(0.5 * mc.pitch_x_cm, 0.5 * mc.pitch_y_cm, 0.0), DVec3::Z, energy_hi, 1.0);
            let _ = c.transmit(&mut p1, Some(&mix_tbl), &mut rng);
            let mut p2 = Photon::new(DVec3::new(0.5 * mc.pitch_x_cm, 0.5 * mc.pitch_y_cm, 0.0), DVec3::Z, energy_lo, 1.0);
            let _ = c.transmit(&mut p2, Some(&mix_tbl), &mut rng);
        }

        let c_ph = Collimator::Pinhole(PinholeCollimator {
            z_aperture_cm: 10.0,
            z_detector_cm: 25.0,
            aperture_radius_cm: 0.5,
            half_cone_rad: 0.5,
            offset_xy_cm: [0.0, 0.0],
        });
        assert!(c_ph.acceptance_angle_deg() > 20.0 && c_ph.sampling_theta_rad() <= 0.5);
        assert!(c_ph.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0), None, &mut rng));

        let c_fb = Collimator::FanBeam(FanBeamCollimator {
            z_detector_cm: 25.0,
            length_cm: 4.0,
            focal_length_cm: 40.0,
            equiv_hole_radius_cm: 0.15,
            unit_cell_area_cm2: 0.1,
        });
        assert!(c_fb.acceptance_angle_deg() > 0.0 && (c_fb.sampling_theta_rad() - 0.45 * PI).abs() < 1e-12);
        assert!(c_fb.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0), None, &mut rng));

        let c_ss = Collimator::SlitSlat(SlitSlatCollimator {
            z_slit_cm: 10.0,
            z_detector_cm: 25.0,
            slit_half_width_y_cm: 0.5,
            slat_length_cm: 4.0,
            slat_gap_x_cm: 0.2,
            slat_pitch_x_cm: 0.25,
        });
        assert!(c_ss.acceptance_angle_deg() > 0.0 && (c_ss.sampling_theta_rad() - 0.45 * PI).abs() < 1e-12);
        assert!(c_ss.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0), None, &mut rng));
    }
}
