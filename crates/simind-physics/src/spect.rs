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
    ///
    /// Ignores empty `radii_cm`; panics in debug builds or returns `Err` via [`Self::try_with_radii_cm`]
    /// when `radii_cm.len() != self.angles_rad.len()`.
    #[must_use]
    pub fn with_radii_cm(mut self, radii_cm: Vec<f64>) -> Self {
        if !radii_cm.is_empty() && radii_cm.len() == self.angles_rad.len() {
            self.radii_cm = Some(radii_cm);
        }
        self
    }

    /// Validated per-projection detector radii attachment returning an error on length mismatch or
    /// non-positive/non-finite radii.
    pub fn try_with_radii_cm(mut self, radii_cm: Vec<f64>) -> Result<Self, String> {
        if radii_cm.is_empty() {
            return Ok(self);
        }
        if radii_cm.len() != self.angles_rad.len() {
            return Err(format!(
                "orbit.radii_cm length ({}) must match num_projections ({})",
                radii_cm.len(),
                self.angles_rad.len()
            ));
        }
        if let Some((idx, &r)) = radii_cm
            .iter()
            .enumerate()
            .find(|&(_, &v)| !v.is_finite() || v <= 0.0)
        {
            return Err(format!(
                "orbit.radii_cm[{idx}] must be finite and > 0.0 cm (got {r})"
            ));
        }
        self.radii_cm = Some(radii_cm);
        Ok(self)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spect_orbit_schedules_radii_and_so3_rotation_invariants() {
        // Planar mode -> single angle
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(41, 15.0);
        let planar = SpectOrbit::from_config(&cfg).with_radii_cm(Vec::new());
        assert_eq!(planar.angles_rad.len(), 1);
        assert_eq!(planar.radius_delta_cm(0, 25.0), 0.0);

        // All 4 SPECT rotation modes (0: +360, 1: -360, 2: +180, 3: -180)
        let _ = cfg.flags.set(5, true);
        let _ = cfg.params.set(29, 4.0);
        let _ = cfg.params.set(41, 0.0);
        for (mode, expected_step_deg) in [(0, 90.0_f64), (1, -90.0), (2, 45.0), (3, -45.0)] {
            let _ = cfg.params.set(30, f64::from(mode));
            let orb = SpectOrbit::from_config(&cfg).with_radii_cm(vec![20.0, 23.0, 26.0, 24.0]);
            assert_eq!(orb.angles_rad.len(), 4);
            assert!((orb.angles_rad[1].to_degrees() - expected_step_deg).abs() < 1e-12);
            assert!((orb.radius_delta_cm(1, 25.0) - (-2.0)).abs() < 1e-12);
            assert_eq!(orb.radius_delta_cm(99, 25.0), 0.0);
        }

        // SO(3) rotation around X: identity at 0, norm preservation, X-component invariance, and inverse
        let v = DVec3::new(3.5, -4.0, 7.0);
        assert_eq!(SpectOrbit::rotate_around_x(v, 0.0), v);
        let r = SpectOrbit::rotate_around_x(v, 1.1);
        assert!((r.x - v.x).abs() < 1e-12);
        assert!((r.length() - v.length()).abs() < 1e-12);
        let back = SpectOrbit::rotate_around_x(r, -1.1);
        assert!((back - v).length() < 1e-12);

        // Radii validation rejects mismatched length or non-positive radii
        let orb4 = SpectOrbit::from_config(&cfg);
        assert!(orb4.clone().try_with_radii_cm(vec![20.0, 22.0]).is_err());
        assert!(orb4.clone().try_with_radii_cm(vec![20.0, -5.0, 22.0, 22.0]).is_err());
        assert!(orb4.try_with_radii_cm(vec![20.0, 21.0, 22.0, 23.0]).is_ok());
    }
}
