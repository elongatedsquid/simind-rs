//! SPECT camera orbit geometry & frame rotations (`spect1_`, `rotate_xyz_`).

use glam::DVec3;
use simind_core::SimConfig;

/// SPECT projection orbit schedule and frame transformations.
#[derive(Debug, Clone)]
pub struct SpectOrbit {
    /// Projection angles in radians (`psi`).
    pub angles_rad: Vec<f64>,
    /// Optional per-projection radius of rotation (cm) for non-circular (body-contouring) orbits.
    pub radii_cm: Option<Vec<f64>>,
}

impl SpectOrbit {
    /// Build the projection angle list from `SimConfig` (`Flag 5`, `Index 29`, `Index 30`, `Index 41`).
    pub fn from_config(cfg: &SimConfig) -> Self {
        if !cfg.flags.spect_mode() {
            return Self {
                angles_rad: vec![cfg.params.start_angle_deg().to_radians()],
                radii_cm: None,
            };
        }
        let n = cfg.params.num_projections().max(1);
        let start_deg = cfg.params.start_angle_deg();
        let (extent_deg, sign) = match cfg.params.rotation_mode() {
            1 => (360.0, -1.0),
            2 => (180.0, 1.0),
            3 => (180.0, -1.0),
            _ => (360.0, 1.0),
        };
        let step_deg = sign * extent_deg / (n as f64);
        let angles_rad = (0..n)
            .map(|i| (start_deg + (i as f64) * step_deg).to_radians())
            .collect();
        Self {
            angles_rad,
            radii_cm: None,
        }
    }

    /// Attach per-projection detector radii (cm) for a non-circular body-contouring orbit.
    #[must_use]
    pub fn with_radii_cm(mut self, radii_cm: Vec<f64>) -> Self {
        if !radii_cm.is_empty() {
            self.radii_cm = Some(radii_cm);
        }
        self
    }

    /// Radial offset `radius[proj_idx] - base_distance_cm` (cm) for non-circular orbits (`0.0` if circular).
    #[inline]
    pub fn radius_delta_cm(&self, proj_idx: usize, base_distance_cm: f64) -> f64 {
        self.radii_cm
            .as_ref()
            .and_then(|r| r.get(proj_idx).copied())
            .map_or(0.0, |r| r - base_distance_cm)
    }

    /// Rotate a 3D vector around the X (axial) axis using precomputed `(sin_a, cos_a)`.
    #[inline]
    pub fn rotate_around_x_trig(v: DVec3, sin_a: f64, cos_a: f64) -> DVec3 {
        DVec3::new(v.x, v.y * cos_a - v.z * sin_a, v.y * sin_a + v.z * cos_a)
    }

    /// Rotate a 3D vector around the X (axial) axis by `angle_rad` (phantom <-> camera frame).
    #[inline]
    pub fn rotate_around_x(v: DVec3, angle_rad: f64) -> DVec3 {
        if angle_rad == 0.0 {
            return v;
        }
        let (s, c) = angle_rad.sin_cos();
        Self::rotate_around_x_trig(v, s, c)
    }
}
