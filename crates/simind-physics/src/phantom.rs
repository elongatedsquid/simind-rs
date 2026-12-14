//! Analytical phantom geometry (`phpath_` analytical branch).

use crate::geometry::{path_to_box, path_to_vert_cylinder};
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
                let nz = pos.z * inv.z;
                pos.y.abs() <= h.y && nx * nx + nz * nz <= 1.0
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

    /// Distance from a point `pos` already known to be inside the phantom along unit direction `dir`
    /// to the phantom boundary (skips the redundant `contains` check).
    #[inline(always)]
    pub fn path_to_exit_interior(&self, pos: DVec3, dir: DVec3) -> f64 {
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
