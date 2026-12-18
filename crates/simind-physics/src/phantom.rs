//! Analytical phantom geometry (`phpath_` analytical branch).

use crate::geometry::{path_to_box, path_to_vert_cylinder, ray_box_interval};
use glam::DVec3;
use simind_core::{PhantomType, SimConfig};

/// Analytical homogeneous phantom centered at the origin.
#[derive(Debug, Clone, Copy)]
pub struct AnalyticalPhantom {
    pub kind: PhantomType,
    pub half_dims_cm: DVec3,
    /// Precomputed `1.0 / half_dims_cm` to replace divisions with multiplications in ray-tracing.
    pub inv_half_dims_cm: DVec3,
}

impl AnalyticalPhantom {
    pub fn from_config(cfg: &SimConfig) -> Self {
        let dims = cfg.params.phantom_half_dims_cm();
        let half_dims_cm = DVec3::new(dims[0], dims[1], dims[2]);
        let inv_half_dims_cm = DVec3::new(
            if dims[0] > 0.0 { dims[0].recip() } else { 0.0 },
            if dims[1] > 0.0 { dims[1].recip() } else { 0.0 },
            if dims[2] > 0.0 { dims[2].recip() } else { 0.0 },
        );
        Self {
            kind: cfg.params.phantom_type(),
            half_dims_cm,
            inv_half_dims_cm,
        }
    }

    /// Test whether `pos` lies inside the phantom volume.
    #[inline]
    pub fn contains(&self, pos: DVec3) -> bool {
        let h = self.half_dims_cm;
        let inv = self.inv_half_dims_cm;
        if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 {
            return false;
        }
        match self.kind {
            PhantomType::Ellipsoid => (pos * inv).length_squared() <= 1.0,
            PhantomType::RectangularBox => {
                pos.x.abs() <= h.x && pos.y.abs() <= h.y && pos.z.abs() <= h.z
            }
            PhantomType::HorizontalCylinder => {
                let ny = pos.y * inv.y;
                let nz = pos.z * inv.z;
                pos.x.abs() <= h.x && ny * ny + nz * nz <= 1.0
            }
            PhantomType::VerticalCylinder => {
                let nx = pos.x * inv.x;
                let ny = pos.y * inv.y;
                pos.z.abs() <= h.z && nx * nx + ny * ny <= 1.0
            }
            _ => pos.x.abs() <= h.x && pos.y.abs() <= h.y && pos.z.abs() <= h.z,
        }
    }

    /// Distance from an interior point `pos` along unit direction `dir` to the phantom boundary (`phpath_`).
    #[inline]
    pub fn path_to_exit(&self, pos: DVec3, dir: DVec3) -> f64 {
        if !self.contains(pos) {
            return 0.0;
        }
        self.path_to_exit_interior(pos, dir)
    }

    /// Ray-phantom intersection `(t_enter, chord_length)` for interior (`t_enter == 0.0`) or
    /// exterior (`t_enter > 0.0`, e.g. transmission / external sources) rays (`phpath_`).
    #[inline]
    pub fn ray_entry_and_chord(&self, pos: DVec3, dir: DVec3) -> Option<(f64, f64)> {
        let h = self.half_dims_cm;
        if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 {
            return None;
        }
        if self.contains(pos) {
            let chord = self.path_to_exit_interior(pos, dir);
            return (chord > 0.0).then_some((0.0, chord));
        }
        let inv = self.inv_half_dims_cm;
        match self.kind {
            PhantomType::Ellipsoid => {
                let p = pos * inv;
                let d = dir * inv;
                let a = d.length_squared();
                if a <= 1.0e-24 {
                    return None;
                }
                let b = p.dot(d);
                let c = p.length_squared() - 1.0;
                let disc = b * b - a * c;
                if disc <= 0.0 {
                    return None;
                }
                let s = disc.sqrt();
                let t0 = ((-b - s) / a).max(0.0);
                let t1 = (-b + s) / a;
                (t1 > t0).then_some((t0, t1 - t0))
            }
            PhantomType::HorizontalCylinder => Self::cyl_interval(pos, dir, h.x, inv.y, inv.z),
            PhantomType::VerticalCylinder => Self::cyl_interval(
                DVec3::new(pos.z, pos.x, pos.y),
                DVec3::new(dir.z, dir.x, dir.y),
                h.z,
                inv.x,
                inv.y,
            ),
            _ => ray_box_interval(pos, dir, h).map(|(t0, t1)| (t0, t1 - t0)),
        }
    }

    #[inline]
    fn cyl_interval(
        pos: DVec3,
        dir: DVec3,
        half_ax: f64,
        inv_b: f64,
        inv_c: f64,
    ) -> Option<(f64, f64)> {
        let mut t0 = 0.0_f64;
        let mut t1 = f64::INFINITY;
        if dir.x.abs() <= 1.0e-15 {
            if pos.x.abs() > half_ax {
                return None;
            }
        } else {
            let ta = (-half_ax - pos.x) / dir.x;
            let tb = (half_ax - pos.x) / dir.x;
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
        }
        let py = pos.y * inv_b;
        let pz = pos.z * inv_c;
        let dy = dir.y * inv_b;
        let dz = dir.z * inv_c;
        let a = dy * dy + dz * dz;
        if a <= 1.0e-24 {
            if py * py + pz * pz > 1.0 {
                return None;
            }
        } else {
            let b = py * dy + pz * dz;
            let c = py * py + pz * pz - 1.0;
            let disc = b * b - a * c;
            if disc <= 0.0 {
                return None;
            }
            let s = disc.sqrt();
            t0 = t0.max((-b - s) / a);
            t1 = t1.min((-b + s) / a);
        }
        (t1.is_finite() && t1 > t0).then_some((t0, t1 - t0))
    }

    /// Distance from a point `pos` already known to be inside the phantom along unit direction `dir`
    /// to the phantom boundary (skips the redundant `contains` check).
    #[inline(always)]
    pub fn path_to_exit_interior(&self, pos: DVec3, dir: DVec3) -> f64 {
        let h = self.half_dims_cm;
        if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 {
            return 0.0;
        }
        match self.kind {
            PhantomType::Ellipsoid => {
                let p = pos * self.inv_half_dims_cm;
                let d = dir * self.inv_half_dims_cm;
                let a = d.length_squared();
                if a <= 0.0 {
                    0.0
                } else {
                    let b = p.dot(d);
                    let c = p.length_squared() - 1.0;
                    let disc = (b * b - a * c).max(0.0);
                    ((-b + disc.sqrt()) / a).max(0.0)
                }
            }
            PhantomType::HorizontalCylinder => {
                // Fast precomputed-inverse horizontal cylinder exit
                let inv = self.inv_half_dims_cm;
                let py = pos.y * inv.y;
                let pz = pos.z * inv.z;
                let dy = dir.y * inv.y;
                let dz = dir.z * inv.z;
                let a = dy * dy + dz * dz;
                let mut t = if a > 1.0e-24 {
                    let b = py * dy + pz * dz;
                    let c = py * py + pz * pz - 1.0;
                    let disc = (b * b - a * c).max(0.0);
                    ((-b + disc.sqrt()) / a).max(0.0)
                } else {
                    f64::INFINITY
                };
                if dir.x.abs() > 1.0e-15 {
                    let x_hit = pos.x + dir.x * t;
                    if !t.is_finite() || x_hit.abs() > self.half_dims_cm.x {
                        let cap = if dir.x > 0.0 {
                            self.half_dims_cm.x
                        } else {
                            -self.half_dims_cm.x
                        };
                        t = ((cap - pos.x) / dir.x).max(0.0);
                    }
                }
                if t.is_finite() { t } else { 0.0 }
            }
            PhantomType::VerticalCylinder => path_to_vert_cylinder(pos, dir, self.half_dims_cm),
            PhantomType::RectangularBox
            | PhantomType::VoxelMap
            | PhantomType::ZubalOrCodeMap
            | PhantomType::Other(_) => path_to_box(pos, dir, self.half_dims_cm),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_phantom_containment_and_exit_boundary_invariants() {
        // Degenerate zero-dimension phantom contains nothing
        let deg = AnalyticalPhantom::from_config(&SimConfig::default());
        assert!(!deg.contains(DVec3::ZERO));
        assert_eq!(deg.path_to_exit(DVec3::ZERO, DVec3::Z), 0.0);
        for code in [1_i32, 2, 3, 4] {
            let mut zcfg = SimConfig::default();
            let _ = zcfg.params.set(14, f64::from(code));
            let zph = AnalyticalPhantom::from_config(&zcfg);
            assert_eq!(zph.path_to_exit_interior(DVec3::ZERO, DVec3::Z), 0.0);
        }

        for code in [1_i32, 2, 3, 4, 99] {
            let mut cfg = SimConfig::default();
            let _ = cfg.params.set(5, 4.0);
            let _ = cfg.params.set(6, 5.0);
            let _ = cfg.params.set(7, 6.0);
            let _ = cfg.params.set(14, f64::from(code));
            let ph = AnalyticalPhantom::from_config(&cfg);

            assert!(ph.contains(DVec3::ZERO));
            assert!(!ph.contains(DVec3::new(100.0, 0.0, 0.0)));
            assert_eq!(ph.path_to_exit(DVec3::new(100.0, 0.0, 0.0), DVec3::Z), 0.0);
            assert_eq!(ph.path_to_exit_interior(DVec3::ZERO, DVec3::ZERO), 0.0);

            for dir in [
                DVec3::X,
                DVec3::NEG_X,
                DVec3::Y,
                DVec3::Z,
                DVec3::new(0.4, -0.5, 0.768_114_57).normalize(),
            ] {
                let p0 = DVec3::new(0.5, -0.5, 0.5);
                let t = ph.path_to_exit(p0, dir);
                assert!(t > 0.0);
                // Stepping slightly short stays inside; stepping slightly past exits!
                assert!(ph.contains(p0 + dir * (t - 1e-7)));
                assert!(!ph.contains(p0 + dir * (t + 1e-7)));
            }

            // Exterior transmission ray along +Z from (0, 0, -20) enters at z = -6 and traverses 12 cm chord!
            let hit = ph.ray_entry_and_chord(DVec3::new(0.0, 0.0, -20.0), DVec3::Z);
            assert_eq!(hit.map(|(t0, ch)| ((t0 - 14.0).abs() < 1e-9, (ch - 12.0).abs() < 1e-9)), Some((true, true)));
            // Exterior missing ray returns None
            assert_eq!(ph.ray_entry_and_chord(DVec3::new(50.0, 50.0, -20.0), DVec3::Z), None);
        }
    }
}
