//! Analytical phantom geometry (`phpath_` analytical branch).

use crate::geometry::{
    path_to_box, path_to_ellipsoid, path_to_horiz_cylinder, path_to_vert_cylinder,
};
use glam::DVec3;
use simind_core::{PhantomType, SimConfig};

/// Analytical homogeneous phantom centered at the origin.
#[derive(Debug, Clone, Copy)]
pub struct AnalyticalPhantom {
    pub kind: PhantomType,
    pub half_dims_cm: DVec3,
}

impl AnalyticalPhantom {
    pub fn from_config(cfg: &SimConfig) -> Self {
        let dims = cfg.params.phantom_half_dims_cm();
        Self {
            kind: cfg.params.phantom_type(),
            half_dims_cm: DVec3::new(dims[0], dims[1], dims[2]),
        }
    }

    /// Test whether `pos` lies inside the phantom volume.
    #[inline]
    pub fn contains(&self, pos: DVec3) -> bool {
        let h = self.half_dims_cm;
        if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 {
            return false;
        }
        match self.kind {
            PhantomType::Ellipsoid => (pos / h).length_squared() <= 1.0,
            PhantomType::RectangularBox => {
                pos.x.abs() <= h.x && pos.y.abs() <= h.y && pos.z.abs() <= h.z
            }
            PhantomType::HorizontalCylinder => {
                pos.x.abs() <= h.x && (pos.y / h.y).powi(2) + (pos.z / h.z).powi(2) <= 1.0
            }
            PhantomType::VerticalCylinder => {
                pos.y.abs() <= h.y && (pos.x / h.x).powi(2) + (pos.z / h.z).powi(2) <= 1.0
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
        match self.kind {
            PhantomType::Ellipsoid => path_to_ellipsoid(pos, dir, self.half_dims_cm),
            PhantomType::HorizontalCylinder => path_to_horiz_cylinder(pos, dir, self.half_dims_cm),
            PhantomType::VerticalCylinder => path_to_vert_cylinder(pos, dir, self.half_dims_cm),
            PhantomType::RectangularBox
            | PhantomType::VoxelMap
            | PhantomType::ZubalOrCodeMap
            | PhantomType::Other(_) => path_to_box(pos, dir, self.half_dims_cm),
        }
    }
}
