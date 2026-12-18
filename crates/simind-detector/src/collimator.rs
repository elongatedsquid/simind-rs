//! Analytical parallel-hole collimator (`collim_0_` / `grfsetup_` / `cal_thetamax_` / `hole_shape_`).

use glam::DVec3;
use simind_core::{HoleShape, IniConfig, Photon, SimConfig};
use std::f64::consts::PI;

const GTF_LUT_N: usize = 256;

/// Compile-time `sqrt(x)` via Newton-Raphson for `x >= 0`.
const fn const_sqrt(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = if x > 1.0 { x * 0.5 } else { 1.0 };
    let mut i = 0;
    while i < 32 {
        y = f64::midpoint(y, x / y);
        i += 1;
    }
    y
}

/// Compile-time `acos(t) - t * sqrt(1 - t^2)` on `[0, 1]` using A&S 4.4.46 minimax polynomial.
const fn const_gtf_overlap(t: f64) -> f64 {
    if t >= 1.0 {
        return 0.0;
    }
    let sqrt_1mt = const_sqrt(1.0 - t);
    let acos_t = sqrt_1mt
        * (1.570_796_305_0
            + t * (-0.214_598_801_6
                + t * (0.088_978_987_4
                    + t * (-0.050_174_304_6
                        + t * (0.030_891_881_0
                            + t * (-0.017_088_125_6
                                + t * (0.006_670_090_1 - 0.001_262_491_1 * t)))))));
    acos_t - t * const_sqrt(1.0 - t * t)
}

/// Compile-time 257-entry L1d-resident LUT (2 KB) for `acos(t) - t * sqrt(1 - t^2)` on `[0, 1]`.
const GTF_OVERLAP_LUT: [f64; GTF_LUT_N + 1] = {
    let mut table = [0.0_f64; GTF_LUT_N + 1];
    let mut i = 0usize;
    while i <= GTF_LUT_N {
        let t = (i as f64) / (GTF_LUT_N as f64);
        table[i] = const_gtf_overlap(t);
        i += 1;
    }
    table
};

/// Precomputed analytical Geometric Transfer Function (Frey / `collim_0_`) parameters.
#[derive(Debug, Clone, Copy)]
pub struct AnalyticalCollimator {
    /// Z position of the collimator exit / detector front face (cm).
    pub z_detector_cm: f64,
    /// Z position of the collimator entrance face (cm).
    pub z_collimator_front_cm: f64,
    /// Collimator thickness `L` (cm).
    pub length_cm: f64,
    /// Equivalent circular hole radius `R_eff` (cm) matching hole cross-sectional area.
    pub equiv_hole_radius_cm: f64,
    /// Unit-cell area `A_cell` (cm^2) for open-area fraction normalization.
    pub unit_cell_area_cm2: f64,
    /// Precomputed `L / (2 * R_eff)` to convert lateral slope directly into `t` without division.
    pub slope_to_t: f64,
    /// Precomputed `2 * R_eff^2 / A_cell` for single-multiply GTF evaluation.
    pub gtf_scale: f64,
    /// Maximum acceptance polar angle `theta_max` (radians).
    pub theta_max_rad: f64,
}

impl AnalyticalCollimator {
    /// Build precomputed collimator geometry from `SimConfig` using default `IniConfig`.
    pub fn from_config(cfg: &SimConfig) -> Self {
        Self::from_config_with_ini(cfg, &IniConfig::default())
    }

    /// Build precomputed collimator geometry from `SimConfig` and `IniConfig`.
    pub fn from_config_with_ini(cfg: &SimConfig, ini: &IniConfig) -> Self {
        let p = &cfg.params;
        let length_cm = p.collimator_thickness_cm().max(1.0e-6);
        let gap_cm = p.collimator_to_detector_gap_cm();
        // SIMIND Index 12 (`Distance to det`) is the distance from phantom origin to the
        // collimator entrance face; the crystal front face sits behind the collimator + gap.
        let z_collimator_front_cm = p.distance_to_detector_cm();
        let z_detector_cm = z_collimator_front_cm + length_cm + gap_cm;

        let dx = p.collimator_hole_x_cm();
        let dy = p.collimator_hole_y_cm();
        let sx = p.collimator_septa_x_cm();
        let sy = p.collimator_septa_y_cm();
        let shx = p.collimator_shift_x_cm();
        let shy = p.collimator_shift_y_cm();

        let (hole_area, cell_area, max_diam) = match p.hole_shape() {
            HoleShape::Hexagonal => {
                // Flat-to-flat diameter = dx; vertex-to-vertex diameter = dy = dx / cos(30 deg)
                let d_flat = dx;
                let d_vert = if dy > 0.0 { dy } else { dx / (PI / 6.0).cos() };
                let area_hex = 0.5 * 3.0_f64.sqrt() * d_flat * d_flat;
                let pitch = d_flat + sx;
                let area_cell = if shx > 0.0 && shy > 0.0 {
                    2.0 * shx * shy
                } else {
                    0.5 * 3.0_f64.sqrt() * pitch * pitch
                };
                (area_hex, area_cell, d_vert)
            }
            HoleShape::HexagonalRotated => {
                // Rotated 90 deg: flat-to-flat is along Y (dy when set, else dx); vertex-to-vertex is along X
                let d_flat = if dy > 0.0 { dy.min(dx) } else { dx };
                let d_vert = if dx > d_flat {
                    dx
                } else {
                    d_flat / (PI / 6.0).cos()
                };
                let area_hex = 0.5 * 3.0_f64.sqrt() * d_flat * d_flat;
                let s_flat = if sy > 0.0 { sy } else { sx };
                let pitch = d_flat + s_flat;
                let area_cell = if shx > 0.0 && shy > 0.0 {
                    2.0 * shx * shy
                } else {
                    0.5 * 3.0_f64.sqrt() * pitch * pitch
                };
                (area_hex, area_cell, d_vert)
            }
            HoleShape::Square => {
                let d_y = if dy > 0.0 { dy } else { dx };
                let s_y = if sy > 0.0 { sy } else { sx };
                let area_sq = dx * d_y;
                let area_cell = (dx + sx) * (d_y + s_y);
                (area_sq, area_cell, (dx * dx + d_y * d_y).sqrt())
            }
            HoleShape::Other(1) => {
                // SIMIND code 1: Triangular holes (`hole_shape_` 0x45c280)
                let s_y = if sy > 0.0 { sy } else { sx };
                let frey_hole = 0.371_257_624 * dx;
                let frey_septa = (0.353_553_39 * (dx + 0.5 * s_y) - frey_hole).max(0.0);
                let r_cell = frey_hole + frey_septa;
                (PI * frey_hole * frey_hole, PI * r_cell * r_cell, dx)
            }
            HoleShape::Circular | HoleShape::Other(_) => {
                let d_y = if dy > 0.0 { dy } else { dx };
                let s_y = if sy > 0.0 { sy } else { sx };
                let area_circ = 0.25 * PI * dx * d_y;
                let area_cell = if shx > 0.0 && shy > 0.0 {
                    2.0 * shx * shy
                } else if ini.fortran_v8_compat {
                    // Fortran SIMIND V8.0 `hole_shape_` (0x45c395) + `grfsetup_` evaluates all
                    // circular-hole presets (e.g., `*GE-HEGP`, `*SI-HE`) on a hexagonal close-packed lattice.
                    0.5 * 3.0_f64.sqrt() * (dx + sx) * (d_y + s_y)
                } else {
                    (dx + sx) * (d_y + s_y)
                };
                (area_circ, area_cell, dx.max(d_y))
            }
        };

        let equiv_hole_radius_cm = (hole_area / PI).sqrt();
        let theta_max_rad = (max_diam / length_cm).atan();
        let unit_cell_area_cm2 = cell_area.max(1.0e-12);
        let slope_to_t = length_cm / (2.0 * equiv_hole_radius_cm).max(1.0e-12);
        let gtf_scale = (2.0 * equiv_hole_radius_cm * equiv_hole_radius_cm) / unit_cell_area_cm2;

        Self {
            z_detector_cm,
            z_collimator_front_cm,
            length_cm,
            equiv_hole_radius_cm,
            unit_cell_area_cm2,
            slope_to_t,
            gtf_scale,
            theta_max_rad,
        }
    }

    /// Maximum acceptance angle in degrees (reported in `.res` as `AcceptanceAngle`).
    pub fn acceptance_angle_deg(&self) -> f64 {
        self.theta_max_rad.to_degrees()
    }

    /// Evaluate Frey's analytical Geometric Transfer Function for `t in [0, 1]` via 2 KB `const` LUT
    /// (zero `sqrt`, zero `acos`, `< 2e-6` max error; clamps `t >= 1` or `NaN` to `0.0`).
    #[inline(always)]
    pub fn eval_gtf_from_t(&self, t: f64) -> f64 {
        if !t.is_finite() || t >= 1.0 {
            return 0.0;
        }
        let pos = t.max(0.0) * (GTF_LUT_N as f64);
        let i = (pos as usize).min(GTF_LUT_N - 1);
        let frac = pos - (i as f64);
        let v0 = GTF_OVERLAP_LUT[i];
        let v1 = GTF_OVERLAP_LUT[i + 1];
        (self.gtf_scale * (v0 + frac * (v1 - v0))).max(0.0)
    }

    /// Propagate `photon` analytically through the parallel-hole collimator (`collim_0_`).
    ///
    /// Projects `(x, y)` onto the detector face `z = z_detector_cm` and multiplies `photon.weight`
    /// by Eric Frey's analytical Geometric Transfer Function (circle-overlap area / unit-cell area).
    /// Returns `false` if the photon originates behind the collimator entrance face or falls outside
    /// the collimator acceptance cone.
    #[inline]
    pub fn transmit(&self, photon: &mut Photon) -> bool {
        let dz_front = self.z_collimator_front_cm - photon.pos.z;
        let dz = self.z_detector_cm - photon.pos.z;
        if photon.dir.z <= 1.0e-12 || dz_front < -1.0e-9 || dz < 0.0 {
            photon.weight = 0.0;
            return false;
        }

        // Lateral displacement across the collimator length L:
        let inv_w = photon.dir.z.recip();
        let slope_x = photon.dir.x * inv_w;
        let slope_y = photon.dir.y * inv_w;
        let t = self.slope_to_t * (slope_x * slope_x + slope_y * slope_y).sqrt();
        if t >= 1.0 {
            photon.weight = 0.0;
            return false;
        }

        let gtf = self.eval_gtf_from_t(t);

        // Project photon position onto detector front face (z = z_detector_cm)
        photon.pos = DVec3::new(
            photon.pos.x + slope_x * dz,
            photon.pos.y + slope_y * dz,
            self.z_detector_cm,
        );
        photon.weight *= gtf;
        photon.collimator_flag = 0;
        photon.weight > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ge_legp_acceptance_angle_matches_simind_res() {
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(46, 0.25);
        let _ = cfg.params.set(47, 0.28868);
        let _ = cfg.params.set(48, 0.03);
        let _ = cfg.params.set(50, 0.14);
        let _ = cfg.params.set(51, 0.24249);
        let _ = cfg.params.set(52, 4.1);
        let _ = cfg.params.set(54, 3.0); // Hexagonal
        let _ = cfg.params.set(12, 25.0);

        let col = AnalyticalCollimator::from_config(&cfg);
        assert!(
            (col.acceptance_angle_deg() - 4.02754).abs() < 1e-4,
            "got {}",
            col.acceptance_angle_deg()
        );
    }

    #[test]
    fn const_gtf_hole_shapes_and_open_area_transmission_invariants() {
        // Runtime verification of const_sqrt and const_gtf_overlap across full domain
        assert_eq!(const_sqrt(0.0), 0.0);
        assert_eq!(const_sqrt(-1.0), 0.0);
        assert!((const_sqrt(0.25) - 0.5).abs() < 1e-15);
        assert!((const_sqrt(9.0) - 3.0).abs() < 1e-15);
        assert_eq!(const_gtf_overlap(1.0), 0.0);
        assert_eq!(const_gtf_overlap(1.5), 0.0);
        for i in 0..100 {
            let t = f64::from(i) * 0.01;
            let exact = t.acos() - t * (1.0 - t * t).sqrt();
            assert!((const_gtf_overlap(t) - exact).abs() < 2e-7);
        }

        // Test all hole shape configurations (Hex=3, Square=4, Circular=2 shifted & unshifted, Triangular=1)
        for (shape_code, dy, shx, shy) in [
            (3.0, 0.0, 0.0, 0.0),
            (4.0, 0.0, 0.0, 0.0),
            (4.0, 0.25, 0.0, 0.0),
            (2.0, 0.0, 0.0, 0.0),
            (2.0, 0.0, 0.14, 0.24),
            (1.0, 0.0, 0.0, 0.0),
        ] {
            let mut cfg = SimConfig::default();
            let _ = cfg.params.set(12, 20.0);
            let _ = cfg.params.set(46, 0.20);
            let _ = cfg.params.set(47, dy);
            let _ = cfg.params.set(48, 0.04);
            let _ = cfg.params.set(49, 0.04);
            let _ = cfg.params.set(50, shx);
            let _ = cfg.params.set(51, shy);
            let _ = cfg.params.set(52, 4.0);
            let _ = cfg.params.set(54, shape_code);
            let col = AnalyticalCollimator::from_config(&cfg);

            // Normal-incidence invariant: transmitted weight equals exact geometric open-area ratio
            let open_ratio = (PI * col.equiv_hole_radius_cm * col.equiv_hole_radius_cm)
                / col.unit_cell_area_cm2;
            let mut ph_norm = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
            assert!(col.transmit(&mut ph_norm));
            assert!((ph_norm.pos.z - col.z_detector_cm).abs() < 1e-12);
            assert!((ph_norm.weight - open_ratio).abs() < 1e-6);

            // Backward and wide-angle rays are rejected with weight = 0
            let mut ph_back = Photon::new(DVec3::ZERO, DVec3::NEG_Z, 140.0, 1.0);
            assert!(!col.transmit(&mut ph_back) && ph_back.weight == 0.0);

            let mut ph_wide = Photon::new(DVec3::ZERO, DVec3::new(0.8, 0.0, 0.6), 140.0, 1.0);
            assert!(!col.transmit(&mut ph_wide) && ph_wide.weight == 0.0);

            // Public eval_gtf_from_t clamps t >= 1.0 and NaN to 0.0 (never negative) and rejects behind-front emissions
            assert_eq!(col.eval_gtf_from_t(1.0), 0.0);
            assert_eq!(col.eval_gtf_from_t(1.5), 0.0);
            assert_eq!(col.eval_gtf_from_t(f64::NAN), 0.0);
            let mut ph_behind = Photon::new(DVec3::new(0.0, 0.0, col.z_collimator_front_cm + 0.5), DVec3::Z, 140.0, 1.0);
            assert!(!col.transmit(&mut ph_behind) && ph_behind.weight == 0.0);
        }

        // Rotated hexagonal preset (dx = d/cos(30), dy = d, code = -3) must have the exact same
        // hole area and acceptance angle as unrotated hexagonal preset (dx = d, dy = d/cos(30), code = +3)!
        let mut hex_std = SimConfig::default();
        let _ = hex_std.params.set(12, 20.0);
        let _ = hex_std.params.set(46, 0.145);
        let _ = hex_std.params.set(47, 0.145 / (PI / 6.0).cos());
        let _ = hex_std.params.set(48, 0.02);
        let _ = hex_std.params.set(49, 0.02);
        let _ = hex_std.params.set(52, 2.405);
        let _ = hex_std.params.set(54, 3.0);
        let c_std = AnalyticalCollimator::from_config(&hex_std);

        let mut hex_rot = hex_std;
        let _ = hex_rot.params.set(46, 0.145 / (PI / 6.0).cos());
        let _ = hex_rot.params.set(47, 0.145);
        let _ = hex_rot.params.set(54, -3.0);
        let c_rot = AnalyticalCollimator::from_config(&hex_rot);

        assert!((c_rot.equiv_hole_radius_cm - c_std.equiv_hole_radius_cm).abs() < 1e-12);
        assert!((c_rot.acceptance_angle_deg() - c_std.acceptance_angle_deg()).abs() < 1e-12);
    }
}
