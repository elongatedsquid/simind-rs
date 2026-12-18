//! Monte Carlo parallel-hole collimator (`collim_1_` + `outside_hole_`) with septal
//! penetration, Compton/Rayleigh scatter, and K-X-ray fluorescence, plus `Dual` collimator.

use crate::collimator::AnalyticalCollimator;
use crate::special_collimators::{
    ConeBeamCollimator, FanBeamCollimator, PinholeCollimator, SlitSlatCollimator,
};
use simind_core::{
    fast_ln, tables::CR4_ENERGY_STEP_KEV, CollimatorRoutine, CollimatorType, CrossSectionTable,
    HoleShape, IniConfig, InteractionKind, Photon, SimConfig, SimRng,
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
    staggered: bool,
    pub simulate_xrays: bool,
    pub exclude_mask: u8,
    pub cutoff_kev: f64,
    pub explicit_cone_rad: Option<f64>,
    /// Randomize collimator lattice phase uniformly over `[0, pitch_x) x [0, pitch_y)` per
    /// entering photon (`collim_1_`), preventing artificial septal-crossing shadows or Moiré bias.
    pub dither_lattice: bool,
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
        let sy = if p.collimator_septa_y_cm() > 0.0 {
            p.collimator_septa_y_cm()
        } else {
            sx
        };
        let shx = p.collimator_shift_x_cm();
        let shy = p.collimator_shift_y_cm();

        let (pitch_x_cm, pitch_y_cm, staggered) = match p.hole_shape() {
            HoleShape::Hexagonal => {
                let px = if shx > 0.0 { 2.0 * shx } else { hole_x_cm + sx };
                let py = if shy > 0.0 {
                    2.0 * shy
                } else {
                    (hole_x_cm + sx) * 3.0_f64.sqrt()
                };
                (px, py, true)
            }
            HoleShape::HexagonalRotated => {
                // Rotated 90 deg: flat-to-flat diameter is min(hole_x, hole_y) when both set
                let d_flat = hole_y_cm.min(hole_x_cm);
                let s_flat = if sy > 0.0 { sy } else { sx };
                let px = if shx > 0.0 {
                    2.0 * shx
                } else {
                    (d_flat + s_flat) * 3.0_f64.sqrt()
                };
                let py = if shy > 0.0 {
                    2.0 * shy
                } else {
                    d_flat + s_flat
                };
                (px, py, true)
            }
            HoleShape::Circular if shx > 0.0 && shy > 0.0 => (2.0 * shx, 2.0 * shy, true),
            _ => (hole_x_cm + sx, hole_y_cm + sy, false),
        };

        let pitch_x_cm = pitch_x_cm.max(1.0e-6);
        let pitch_y_cm = pitch_y_cm.max(1.0e-6);
        let tet_raw = p.emission_mode_raw();
        let explicit_cone_rad = (tet_raw.is_finite() && tet_raw < 0.0)
            .then(|| tet_raw.abs().clamp(0.1, 90.0).to_radians());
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
            staggered,
            simulate_xrays: cfg.flags.simulate_xrays() && ini.xrays_collimator,
            exclude_mask: ini.exclude_interactions[5],
            // Index 83 (`cutoff_energy_kev`) only terminates phantom scatter (`MAIN__`), never Pb/W X-rays in `collim_1_`.
            cutoff_kev: 0.0,
            explicit_cone_rad,
            dither_lattice: p.get(59).unwrap_or(0.0) >= 0.0,
        }
    }

    /// Return `Some((hx, hy))` uniquely identifying the open collimator hole containing `(x, y)`,
    /// or `None` if `(x, y)` lies inside the solid collimator septa (`outside_hole_`).
    #[inline(always)]
    pub fn hole_id(&self, x: f64, y: f64) -> Option<(i64, i64)> {
        let fx = (x * self.inv_pitch_x + 0.5).floor();
        let fy = (y * self.inv_pitch_y + 0.5).floor();
        let ix = fx as i64;
        let iy = fy as i64;
        // Division-free periodic cell wrap into [-pitch/2, +pitch/2) centered at (0, 0) (`collim_1_` anint)
        let lx = x - fx * self.pitch_x_cm;
        let ly = y - fy * self.pitch_y_cm;

        let corner_offset = |lx: f64, ly: f64| -> (f64, i64, f64, i64) {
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
            (c2x, hx, c2y, hy)
        };

        match self.hole_shape {
            HoleShape::Hexagonal => {
                let r_in = self.half_hole_x;
                let inside_hex = |dx: f64, dy: f64| -> bool {
                    let ax = dx.abs();
                    let ay = dy.abs();
                    ax <= r_in && (0.5 * ax + HALF_SQRT3 * ay) <= r_in
                };
                if inside_hex(lx, ly) {
                    return Some((2 * ix + 1, 2 * iy + 1));
                }
                let (c2x, hx, c2y, hy) = corner_offset(lx, ly);
                inside_hex(c2x, c2y).then_some((hx, hy))
            }
            HoleShape::HexagonalRotated => {
                let r_in = self.half_hole_x.min(self.half_hole_y);
                let inside_hex_rot = |dx: f64, dy: f64| -> bool {
                    let ax = dx.abs();
                    let ay = dy.abs();
                    ay <= r_in && (HALF_SQRT3 * ax + 0.5 * ay) <= r_in
                };
                if inside_hex_rot(lx, ly) {
                    return Some((2 * ix + 1, 2 * iy + 1));
                }
                let (c2x, hx, c2y, hy) = corner_offset(lx, ly);
                inside_hex_rot(c2x, c2y).then_some((hx, hy))
            }
            HoleShape::Square => {
                (lx.abs() <= self.half_hole_x && ly.abs() <= self.half_hole_y).then_some((ix, iy))
            }
            HoleShape::Circular | HoleShape::Other(_) => {
                let rx2 = (self.half_hole_x * self.half_hole_x).max(1.0e-24);
                let ry2 = (self.half_hole_y * self.half_hole_y).max(1.0e-24);
                let inside_ell = |dx: f64, dy: f64| -> bool {
                    (dx * dx) / rx2 + (dy * dy) / ry2 <= 1.0
                };
                if self.staggered {
                    if inside_ell(lx, ly) {
                        return Some((2 * ix + 1, 2 * iy + 1));
                    }
                    let (c2x, hx, c2y, hy) = corner_offset(lx, ly);
                    inside_ell(c2x, c2y).then_some((hx, hy))
                } else {
                    inside_ell(lx, ly).then_some((ix, iy))
                }
            }
        }
    }

    /// Return `true` when holes use a 2-center staggered periodic cell.
    #[inline(always)]
    pub const fn is_staggered(&self) -> bool {
        self.staggered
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
        // Reject photons emitted behind the collimator entrance face; advance interior photons to z = z_front_cm
        let dz_in = self.z_front_cm - photon.pos.z;
        if dz_in < -1.0e-9 {
            photon.weight = 0.0;
            return false;
        }
        if dz_in > 0.0 {
            photon.advance(dz_in / photon.dir.z);
        }

        let (dx_phase, dy_phase) = if self.dither_lattice {
            (
                rng.uniform() * self.pitch_x_cm,
                rng.uniform() * self.pitch_y_cm,
            )
        } else {
            (0.0, 0.0)
        };
        let entry_hole = self.hole_id(photon.pos.x + dx_phase, photon.pos.y + dy_phase);
        let mut scattered = false;
        let mut real_interactions = 0_u32;
        let kn_cdf = kn_inv_cdf_lut();

        for _ in 0..65_536 {
            if photon.energy_kev <= self.cutoff_kev
                || photon.weight <= 0.0
                || photon.dir.z.abs() < 1.0e-6
                || real_interactions >= 64
            {
                return false;
            }
            let cs = collimator_table.lookup(photon.energy_kev, self.exclude_mask);
            if cs.total <= 0.0 {
                if photon.dir.z > 0.0 {
                    let t_back = (self.z_back_cm - photon.pos.z) / photon.dir.z;
                    let x_back = photon.pos.x + photon.dir.x * t_back;
                    let y_back = photon.pos.y + photon.dir.y * t_back;
                    let exit_hole = self.hole_id(x_back + dx_phase, y_back + dy_phase);
                    let dz_out = self.z_detector_cm - photon.pos.z;
                    photon.advance(dz_out / photon.dir.z);
                    photon.collimator_flag = if scattered {
                        2
                    } else {
                        i32::from(entry_hole.is_none() || entry_hole != exit_hole)
                    };
                    return true;
                }
                return false;
            }
            let step = -fast_ln(rng.uniform().max(1.0e-30)) * cs.inv_total;
            let next_z = photon.pos.z + photon.dir.z * step;

            // Exited back of collimator toward detector
            if next_z >= self.z_back_cm && photon.dir.z > 0.0 {
                let t_back = (self.z_back_cm - photon.pos.z) / photon.dir.z;
                let x_back = photon.pos.x + photon.dir.x * t_back;
                let y_back = photon.pos.y + photon.dir.y * t_back;
                let exit_hole = self.hole_id(x_back + dx_phase, y_back + dy_phase);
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
            if !self.in_septa(photon.pos.x + dx_phase, photon.pos.y + dy_phase) {
                // Fictitious (null) collision in air hole
                continue;
            }
            real_interactions += 1;

            match sample_interaction(cs, rng) {
                InteractionKind::Photoelectric => {
                    if self.simulate_xrays
                        && let Some(e_xray) =
                            sample_k_xray(photon.energy_kev, collimator_table, rng)
                    {
                        photon.energy_kev = e_xray;
                        photon.dir = sample_isotropic(rng);
                        photon.collimator_xray_flag = 1;
                        photon.is_xray = true;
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
    /// acceptance to capture wide-angle septal penetration rays for medium/high-energy isotopes).
    pub fn acceptance_theta_rad(&self, analytical_theta_rad: f64) -> f64 {
        if let Some(theta) = self.explicit_cone_rad {
            return theta.min(0.5 * PI);
        }
        (analytical_theta_rad * 4.5)
            .max(25.0_f64.to_radians())
            .min(0.45 * PI)
    }
}

/// Compute Dual-collimator switching energy threshold in keV (`cutoff_col2` in Fortran SIMIND):
/// uses explicit preset `cutoff_kev` (Index 58) when populated, otherwise solves Anger's oblique
/// single-septum penetration threshold `exp(-mu(E) * w_min) == dual_collimator_penetration_pct / 100`
/// where `w_min = s * L / (2 * d + s)` on the collimator attenuation table.
pub fn compute_dual_cutoff_kev(
    cfg: &SimConfig,
    ini: &IniConfig,
    collimator_table: Option<&CrossSectionTable>,
) -> f64 {
    let preset_cutoff = cfg.params.get(58).unwrap_or(0.0);
    if preset_cutoff > 0.0 {
        return preset_cutoff;
    }
    let Some(tbl) = collimator_table else {
        return 100.0;
    };
    let pct = ini.dual_collimator_penetration_pct.clamp(0.01, 99.0);
    let s = cfg.params.collimator_septa_x_cm().max(1.0e-4);
    let d = cfg.params.collimator_hole_x_cm().max(1.0e-3);
    let l = cfg.params.collimator_thickness_cm().max(s);
    let w_min = ((s * l) / (2.0 * d + s)).max(s);
    let target_mu = -(pct / 100.0).ln() / w_min;
    let excl = ini.exclude_interactions[5];
    let min_e = tbl.k_binding_energy_kev[0].max(20.0);
    let n_bins = tbl.linear_lut.len();
    for idx in (1..n_bins).step_by(2) {
        let e_kev = (idx as f64) * CR4_ENERGY_STEP_KEV;
        if e_kev > min_e && tbl.lookup(e_kev, excl).total <= target_mu {
            return e_kev;
        }
    }
    tbl.max_energy_kev.max(100.0)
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
    ConeBeam(ConeBeamCollimator),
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
        let p = &cfg.params;
        let analytical = AnalyticalCollimator::from_config_with_ini(cfg, ini);
        let is_mc_or_dual = matches!(
            p.collimator_routine(),
            CollimatorRoutine::MonteCarlo | CollimatorRoutine::Dual
        );
        match p.collimator_type() {
            CollimatorType::Pinhole => {
                let z_ap = p.distance_to_detector_cm();
                let focal = p
                    .get(57)
                    .unwrap_or(0.0)
                    .max(p.collimator_thickness_cm())
                    .max(1.0);
                let radius = (0.5 * p.collimator_hole_x_cm()).max(0.01);
                let half_cone_deg = p.get(59).unwrap_or(0.0);
                let half_cone_rad = if half_cone_deg > 0.0 {
                    (0.5 * half_cone_deg).to_radians().min(0.49 * PI)
                } else {
                    30.0_f64.to_radians()
                };
                return Self::Pinhole(PinholeCollimator {
                    z_aperture_cm: z_ap,
                    z_detector_cm: z_ap + focal,
                    aperture_radius_cm: radius,
                    half_cone_rad,
                    offset_xy_cm: [p.collimator_shift_x_cm(), p.collimator_shift_y_cm()],
                    knife_edge_penetration: is_mc_or_dual,
                });
            }
            CollimatorType::FanBeam if !is_mc_or_dual => {
                let focal = p.get(57).unwrap_or(0.0);
                return Self::FanBeam(FanBeamCollimator {
                    z_detector_cm: analytical.z_detector_cm,
                    length_cm: analytical.length_cm,
                    focal_length_cm: focal,
                    equiv_hole_radius_cm: analytical.equiv_hole_radius_cm,
                    unit_cell_area_cm2: analytical.unit_cell_area_cm2,
                });
            }
            CollimatorType::Converging if !is_mc_or_dual => {
                let focal = p.get(57).unwrap_or(0.0).abs();
                return Self::ConeBeam(ConeBeamCollimator {
                    z_detector_cm: analytical.z_detector_cm,
                    length_cm: analytical.length_cm,
                    focal_length_cm: focal,
                    equiv_hole_radius_cm: analytical.equiv_hole_radius_cm,
                    unit_cell_area_cm2: analytical.unit_cell_area_cm2,
                });
            }
            CollimatorType::Diverging if !is_mc_or_dual => {
                let focal = -p.get(57).unwrap_or(0.0).abs();
                return Self::ConeBeam(ConeBeamCollimator {
                    z_detector_cm: analytical.z_detector_cm,
                    length_cm: analytical.length_cm,
                    focal_length_cm: focal,
                    equiv_hole_radius_cm: analytical.equiv_hole_radius_cm,
                    unit_cell_area_cm2: analytical.unit_cell_area_cm2,
                });
            }
            CollimatorType::SlitSlat => {
                let z_slit = p.distance_to_detector_cm();
                let focal = p.get(57).unwrap_or(20.0).max(1.0);
                let gap = p.collimator_hole_x_cm().max(0.01);
                let septa = p.collimator_septa_x_cm().max(0.0);
                return Self::SlitSlat(SlitSlatCollimator {
                    z_slit_cm: z_slit,
                    z_detector_cm: z_slit + focal,
                    slit_half_width_y_cm: (0.5 * p.collimator_hole_y_cm()).max(0.01),
                    slat_length_cm: p.collimator_thickness_cm().max(0.1),
                    slat_gap_x_cm: gap,
                    slat_pitch_x_cm: gap + septa,
                    knife_edge_penetration: is_mc_or_dual,
                });
            }
            _ => {}
        }

        let resolved_cutoff = if cutoff_kev > 0.0 {
            cutoff_kev
        } else {
            p.get(58).ok().filter(|&v| v > 0.0).unwrap_or(100.0)
        };

        match p.collimator_routine() {
            CollimatorRoutine::MonteCarlo => Self::MonteCarlo {
                analytical,
                mc: MonteCarloCollimator::from_config(cfg, ini),
            },
            CollimatorRoutine::Dual => Self::Dual {
                analytical,
                mc: MonteCarloCollimator::from_config(cfg, ini),
                cutoff_kev: resolved_cutoff,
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
            Self::ConeBeam(c) => (2.0 * c.equiv_hole_radius_cm / c.length_cm.max(1.0e-6))
                .atan()
                .to_degrees(),
            Self::SlitSlat(s) => (s.slat_gap_x_cm / s.slat_length_cm.max(1.0e-6))
                .atan()
                .to_degrees(),
            Self::None { .. } => 90.0,
        }
    }

    /// Exit Z coordinate (cm) onto which transmitted photons are placed (entrance of cover or crystal).
    pub const fn exit_z_cm(&self) -> f64 {
        match self {
            Self::Analytical(a)
            | Self::MonteCarlo { analytical: a, .. }
            | Self::Dual { analytical: a, .. } => a.z_detector_cm,
            Self::Pinhole(p) => p.z_detector_cm,
            Self::FanBeam(f) => f.z_detector_cm,
            Self::ConeBeam(c) => c.z_detector_cm,
            Self::SlitSlat(s) => s.z_detector_cm,
            Self::None { z_detector_cm } => *z_detector_cm,
        }
    }

    pub fn sampling_theta_rad(&self) -> f64 {
        match self {
            Self::Analytical(a) => a.theta_max_rad,
            Self::MonteCarlo { analytical, mc } | Self::Dual { analytical, mc, .. } => {
                mc.acceptance_theta_rad(analytical.theta_max_rad)
            }
            Self::Pinhole(p) => p.half_cone_rad.min(0.49 * PI),
            Self::FanBeam(_) | Self::ConeBeam(_) | Self::SlitSlat(_) => 0.45 * PI,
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
            Self::Pinhole(p) => {
                let mu = if p.knife_edge_penetration {
                    collimator_table.map_or(0.0, |tbl| tbl.lookup_unmasked(photon.energy_kev).total)
                } else {
                    0.0
                };
                p.transmit_with_penetration(photon, mu)
            }
            Self::FanBeam(f) => f.transmit(photon),
            Self::ConeBeam(c) => c.transmit(photon),
            Self::SlitSlat(s) => {
                let mu = if s.knife_edge_penetration {
                    collimator_table.map_or(0.0, |tbl| tbl.lookup_unmasked(photon.energy_kev).total)
                } else {
                    0.0
                };
                s.transmit_with_penetration(photon, mu)
            }
            Self::None { z_detector_cm } => {
                let dz = *z_detector_cm - photon.pos.z;
                if photon.dir.z > 1.0e-12 && dz >= 0.0 {
                    photon.advance(dz / photon.dir.z);
                    true
                } else {
                    photon.weight = 0.0;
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

        // Lattice periodicity invariant in_septa(x + k*px, y + m*py) == in_septa(x, y) for Hex=3, Square=4, Circular=2
        for (shape_code, dy, shx, shy) in [
            (3.0, 0.0, 0.0, 0.0),
            (3.0, 0.28, 0.14, 0.24),
            (4.0, 0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0, 0.0),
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
            let mut mc = MonteCarloCollimator::from_config(&cfg, &ini);
        assert_eq!(mc.cutoff_kev, 0.0);
        mc.cutoff_kev = 10.0;

            // Primary open hole is centered at (0, 0) matching Fortran `collim_1_` (`anint(x / pitch)`);
            // test all 4 quadrants + septum walls and periodicity
            assert!(!mc.in_septa(0.0, 0.0));
            if mc.is_staggered() {
                assert!(!mc.in_septa(0.5 * mc.pitch_x_cm, 0.5 * mc.pitch_y_cm));
            } else {
                assert!(mc.in_septa(0.5 * mc.pitch_x_cm, 0.5 * mc.pitch_y_cm));
            }
            for &(fx, fy) in &[
                (0.0, 0.0),
                (0.0, 0.48),
                (0.25, 0.25),
                (0.45, 0.45),
                (-0.25, 0.30),
                (0.30, -0.25),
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
        let _ = cfg.params.set(54, 2.0);
        let _ = cfg.params.set(83, 10.0);
        let _ = cfg.flags.set(4, true);
        let _ = cfg.flags.set(6, true);
        let mut mc = MonteCarloCollimator::from_config(&cfg, &ini);
        assert_eq!(mc.cutoff_kev, 0.0);
        mc.cutoff_kev = 10.0;
        let zero_tbl = make_pb_table(0.0, 0.0, 0.0, 0.0);
        let mix_tbl = make_pb_table(0.5, 0.8, 0.6, 0.2);

        assert!(!mc.transmit(&mut Photon::new(DVec3::ZERO, DVec3::NEG_Z, 364.0, 1.0), &mix_tbl, &mut rng));
        assert!(!mc.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 5.0, 1.0), &mix_tbl, &mut rng));
        assert!(mc.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 364.0, 1.0), &zero_tbl, &mut rng));

        let mut saw_geom = false;
        let mut saw_pen = false;
        let mut saw_scat = false;
        let mut saw_kx = false;
        for i in 0..1500 {
            let x0 = (f64::from(i) * 0.037) % mc.pitch_x_cm;
            let dy_dir = if i % 5 == 2 { 0.0 } else { 0.03 };
            let dir = DVec3::new(0.08 * (f64::from(i % 5) - 2.0), dy_dir, 1.0).normalize();
            let z0 = if i == 0 { mc.z_front_cm } else { 0.0 };
            let mut ph = Photon::new(DVec3::new(x0, 0.0, z0), dir, 364.0, 1.0);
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
            let mut p1 = Photon::new(DVec3::ZERO, DVec3::Z, energy_hi, 1.0);
            let _ = c.transmit(&mut p1, Some(&mix_tbl), &mut rng);
            let mut p2 = Photon::new(DVec3::ZERO, DVec3::Z, energy_lo, 1.0);
            let _ = c.transmit(&mut p2, Some(&mix_tbl), &mut rng);
        }

        let c_ph = Collimator::Pinhole(PinholeCollimator {
            z_aperture_cm: 10.0,
            z_detector_cm: 25.0,
            aperture_radius_cm: 0.5,
            half_cone_rad: 0.5,
            offset_xy_cm: [0.0, 0.0],
            knife_edge_penetration: true,
        });
        assert!(c_ph.acceptance_angle_deg() > 20.0 && c_ph.sampling_theta_rad() <= 0.5);
        assert!(c_ph.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0), Some(&mix_tbl), &mut rng));
        let mut p_pen = Photon::new(DVec3::new(0.55, 0.0, 0.0), DVec3::Z, 364.0, 1.0);
        assert!(c_ph.transmit(&mut p_pen, Some(&mix_tbl), &mut rng) && p_pen.collimator_flag == 1);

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
            knife_edge_penetration: true,
        });
        assert!(c_ss.acceptance_angle_deg() > 0.0 && (c_ss.sampling_theta_rad() - 0.45 * PI).abs() < 1e-12);
        assert!(c_ss.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0), None, &mut rng));

        // 1. High-attenuation septa (mu * L = 600 >> 256, e.g. Pb above 88 keV K-edge) MUST NOT
        //    kill geometric photons traveling straight down an open collimator hole!
        let heavy_pb = make_pb_table(200.0, 0.0, 0.0, 0.0); // mu = 200 cm^-1, L = 3 cm => mu*L = 600!
        let mut hcfg = cfg.clone();
        let _ = hcfg.params.set(52, 3.0);
        let mut hmc = MonteCarloCollimator::from_config(&hcfg, &ini);
        assert!(hmc.dither_lattice);
        hmc.dither_lattice = false;
        let hole_center = DVec3::new(0.0, 0.0, hmc.z_front_cm);
        let septum_corner = DVec3::new(0.5 * hmc.pitch_x_cm, 0.5 * hmc.pitch_y_cm, hmc.z_front_cm);
        let mut survived = 0usize;
        for _ in 0..50 {
            let mut ph = Photon::new(hole_center, DVec3::Z, 90.0, 1.0);
            if hmc.transmit(&mut ph, &heavy_pb, &mut rng) {
                survived += 1;
            }
        }
        assert_eq!(survived, 50, "Woodcock step cap killed {}/50 open-hole geometric photons!", 50 - survived);

        // 1b. With default lattice dithering enabled (`collim_1_`), a normal-incidence beam aimed
        //     at the stationary septum crossing `(0.5 * px, 0.5 * py)` transmits with the exact
        //     geometric open-area fraction instead of hitting a fixed septum bar.
        hmc.dither_lattice = true;
        let n_dither = 4_000usize;
        let mut passed_septum = 0usize;
        for _ in 0..n_dither {
            let mut ph = Photon::new(septum_corner, DVec3::Z, 90.0, 1.0);
            if hmc.transmit(&mut ph, &heavy_pb, &mut rng) {
                assert!((ph.pos.x - septum_corner.x).abs() < 1.0e-12);
                assert!((ph.pos.y - septum_corner.y).abs() < 1.0e-12);
                passed_septum += 1;
            }
        }
        let open_frac = (PI * hmc.half_hole_x * hmc.half_hole_y) / (hmc.pitch_x_cm * hmc.pitch_y_cm);
        let meas_frac = (passed_septum as f64) / (n_dither as f64);
        assert!(
            (meas_frac - open_frac).abs() < 0.03,
            "lattice dithering open fraction {meas_frac:.4} != expected {open_frac:.4}"
        );

        // 2. Transparent collimator (cs.total == 0, e.g. exclude_mask == 4 with zero photo) transmits straight rays
        let mut p_tr = Photon::new(hole_center, DVec3::Z, 140.0, 1.0);
        assert!(hmc.transmit(&mut p_tr, &zero_tbl, &mut rng));

        // 3. Rotated hexagonal holes (Index 54 = -3) have horizontal flat edges (vertex along X, flat along Y)
        let mut rot_cfg = SimConfig::default();
        let _ = rot_cfg.params.set(12, 20.0);
        let _ = rot_cfg.params.set(46, 0.20 / (PI / 6.0).cos()); // vertex-to-vertex along X (~0.2309)
        let _ = rot_cfg.params.set(47, 0.20);                    // flat-to-flat along Y (0.20)
        let _ = rot_cfg.params.set(48, 0.04);
        let _ = rot_cfg.params.set(49, 0.04);
        let _ = rot_cfg.params.set(52, 3.0);
        let _ = rot_cfg.params.set(54, -3.0);
        let rot_mc = MonteCarloCollimator::from_config(&rot_cfg, &ini);
        for &(cx, cy) in &[(0.0, 0.0), (0.5 * rot_mc.pitch_x_cm, 0.5 * rot_mc.pitch_y_cm)] {
            // At dx = 0.108 (> r_in = 0.10, < r_out = 0.11547), dy = 0: INSIDE rotated hex (vertex on X),
            // whereas at dx = 0, dy = 0.108 (> r_in = 0.10): OUTSIDE rotated hex (flat on Y)!
            assert!(!rot_mc.in_septa(cx + 0.108, cy), "rotated hex X-vertex should be open hole");
            assert!(rot_mc.in_septa(cx, cy + 0.108), "rotated hex Y-flat beyond r_in should be septa");
        }

        // 4. Collimator::from_config dispatches CollimatorType (Index 55) for Pinhole (4), FanBeam (3), SlitSlat (5)
        let mut ptype_cfg = cfg.clone();
        let _ = ptype_cfg.flags.set(4, true);
        let _ = ptype_cfg.params.set(53, 3.0);
        let _ = ptype_cfg.params.set(55, 4.0); // Pinhole
        assert!(matches!(Collimator::from_config(&ptype_cfg, &ini, 100.0), Collimator::Pinhole(_)));
        let _ = ptype_cfg.params.set(53, 0.0);
        let _ = ptype_cfg.params.set(55, 3.0); // FanBeam
        assert!(matches!(Collimator::from_config(&ptype_cfg, &ini, 100.0), Collimator::FanBeam(_)));
        let _ = ptype_cfg.params.set(53, 3.0);
        let _ = ptype_cfg.params.set(55, 5.0); // SlitSlat
        assert!(matches!(Collimator::from_config(&ptype_cfg, &ini, 100.0), Collimator::SlitSlat(_)));
        let _ = ptype_cfg.params.set(53, 0.0);
        let _ = ptype_cfg.params.set(55, 1.0); // Converging -> ConeBeam
        assert!(matches!(Collimator::from_config(&ptype_cfg, &ini, 100.0), Collimator::ConeBeam(_)));
        let _ = ptype_cfg.params.set(55, 2.0); // Diverging -> ConeBeam
        assert!(matches!(Collimator::from_config(&ptype_cfg, &ini, 100.0), Collimator::ConeBeam(_)));

        // 5. Behind-collimator / behind-detector emissions (pos.z > z_front) MUST be rejected, never projected backward!
        let mut ph_behind_mc = Photon::new(DVec3::new(0.0, 0.0, hmc.z_detector_cm + 5.0), DVec3::Z, 140.0, 1.0);
        assert!(!hmc.transmit(&mut ph_behind_mc, &zero_tbl, &mut rng));
        let mut ph_behind_none = Photon::new(DVec3::new(0.0, 0.0, 25.0), DVec3::Z, 140.0, 1.0);
        assert!(!Collimator::None { z_detector_cm: 20.0 }.transmit(&mut ph_behind_none, None, &mut rng));

        // 6. Anger oblique compute_dual_cutoff_kev keeps custom LEGP (s=0.03, d=0.25, L=4.1) well above 140 keV
        let mut legp_custom = SimConfig::default();
        let _ = legp_custom.params.set(46, 0.25);
        let _ = legp_custom.params.set(48, 0.03);
        let _ = legp_custom.params.set(52, 4.1);
        let _ = legp_custom.params.set(58, 0.0);
        let mut pb_decay = make_pb_table(60.0, 2.0, 1.0, 0.0);
        for idx in 0..pb_decay.linear_lut.len() {
            let e = (idx as f64) * CR4_ENERGY_STEP_KEV;
            let mu = if e >= 88.0 { 75.0 * (88.0 / e).powi(2) } else { 30.0 };
            pb_decay.photo[idx] = mu;
        }
        pb_decay.rebuild_lut();
        let dual_e = compute_dual_cutoff_kev(&legp_custom, &ini, Some(&pb_decay));
        assert!(dual_e > 180.0, "Anger oblique LEGP dual cutoff collapsed to {dual_e} keV!");
    }
}
