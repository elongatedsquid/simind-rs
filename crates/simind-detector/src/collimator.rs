//! Analytical parallel-hole collimator (`collim_0_` / `grfsetup_` / `cal_thetamax_` / `hole_shape_`).

use glam::DVec3;
use simind_core::{HoleShape, Photon, SimConfig};
use std::f64::consts::PI;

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
    /// Maximum acceptance polar angle `theta_max` (radians).
    pub theta_max_rad: f64,
}

impl AnalyticalCollimator {
    /// Build precomputed collimator geometry from `SimConfig`.
    pub fn from_config(cfg: &SimConfig) -> Self {
        let p = &cfg.params;
        let length_cm = p.collimator_thickness_cm().max(1.0e-6);
        let gap_cm = p.collimator_to_detector_gap_cm();
        let z_detector_cm = p.distance_to_detector_cm();
        let z_collimator_front_cm = z_detector_cm - length_cm - gap_cm;

        let dx = p.collimator_hole_x_cm();
        let dy = p.collimator_hole_y_cm();
        let sx = p.collimator_septa_x_cm();
        let sy = p.collimator_septa_y_cm();
        let shx = p.collimator_shift_x_cm();
        let shy = p.collimator_shift_y_cm();

        let (hole_area, cell_area, max_diam) = match p.hole_shape() {
            HoleShape::Hexagonal | HoleShape::HexagonalRotated => {
                // Flat-to-flat diameter = dx; vertex-to-vertex diameter = dy = dx / cos(30 deg)
                let d_flat = dx;
                let d_vert = if dy > 0.0 { dy } else { dx / (PI / 6.0).cos() };
                let area_hex = 0.5 * 3.0_f64.sqrt() * d_flat * d_flat;
                let pitch = d_flat + sx;
                // Hexagonal lattice unit cell area = (sqrt(3)/2) * pitch^2, or 2*shx*shy if given
                let area_cell = if shx > 0.0 && shy > 0.0 {
                    2.0 * shx * shy
                } else {
                    0.5 * 3.0_f64.sqrt() * pitch * pitch
                };
                (area_hex, area_cell, d_vert)
            }
            HoleShape::Square => {
                let d_y = if dy > 0.0 { dy } else { dx };
                let area_sq = dx * d_y;
                let area_cell = (dx + sx) * (d_y + sy);
                (area_sq, area_cell, (dx * dx + d_y * d_y).sqrt())
            }
            HoleShape::Circular | HoleShape::Other(_) => {
                let r = 0.5 * dx;
                let area_circ = PI * r * r;
                let area_cell = if shx > 0.0 && shy > 0.0 {
                    2.0 * shx * shy
                } else {
                    (dx + sx) * (dx + sx)
                };
                (area_circ, area_cell, dx)
            }
        };

        let equiv_hole_radius_cm = (hole_area / PI).sqrt();
        let theta_max_rad = (max_diam / length_cm).atan();

        Self {
            z_detector_cm,
            z_collimator_front_cm,
            length_cm,
            equiv_hole_radius_cm,
            unit_cell_area_cm2: cell_area.max(1.0e-12),
            theta_max_rad,
        }
    }

    /// Maximum acceptance angle in degrees (reported in `.res` as `AcceptanceAngle`).
    pub fn acceptance_angle_deg(&self) -> f64 {
        self.theta_max_rad.to_degrees()
    }

    /// Propagate `photon` analytically through the parallel-hole collimator (`collim_0_`).
    ///
    /// Projects `(x, y)` onto the detector face `z = z_detector_cm` and multiplies `photon.weight`
    /// by Eric Frey's analytical Geometric Transfer Function (circle-overlap area / unit-cell area).
    /// Returns `false` if the photon falls outside the collimator acceptance cone.
    #[inline]
    pub fn transmit(&self, photon: &mut Photon) -> bool {
        if photon.dir.z <= 1.0e-12 {
            photon.weight = 0.0;
            return false;
        }

        // Lateral displacement across the collimator length L:
        // d_lat = L * sqrt((u/w)^2 + (v/w)^2) = L * tan(theta)
        let slope_x = photon.dir.x / photon.dir.z;
        let slope_y = photon.dir.y / photon.dir.z;
        let d_lat = self.length_cm * (slope_x * slope_x + slope_y * slope_y).sqrt();

        let r = self.equiv_hole_radius_cm;
        let t = d_lat / (2.0 * r);
        if t >= 1.0 {
            photon.weight = 0.0;
            return false;
        }

        // Overlap area of two circles of radius R separated by 2*R*t:
        // A_overlap = 2 * R^2 * (acos(t) - t * sqrt(1 - t^2))
        let overlap_area = 2.0 * r * r * (t.acos() - t * (1.0 - t * t).max(0.0).sqrt());
        let gtf = overlap_area / self.unit_cell_area_cm2;

        // Project photon position onto detector front face (z = z_detector_cm)
        let dz = self.z_detector_cm - photon.pos.z;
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
}
