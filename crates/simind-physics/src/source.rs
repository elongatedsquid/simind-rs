//! Analytical source distributions (`source_` / `decay_`).

use glam::DVec3;
use simind_core::{SimConfig, SimRng, SourceType};

/// Analytical radioactive source geometry.
#[derive(Debug, Clone, Copy)]
pub struct AnalyticalSource {
    pub kind: SourceType,
    pub half_dims_cm: DVec3,
    pub shift_cm: DVec3,
}

impl AnalyticalSource {
    pub fn from_config(cfg: &SimConfig) -> Self {
        let dims = cfg.params.source_half_dims_cm();
        let shift = cfg.params.source_shift_cm();
        Self {
            kind: cfg.params.source_type(),
            half_dims_cm: DVec3::new(dims[0], dims[1], dims[2]),
            shift_cm: DVec3::new(shift[0], shift[1], shift[2]),
        }
    }

    /// Sample an emission position `(x, y, z)` in cm.
    #[inline]
    pub fn sample_position<R: SimRng>(&self, rng: &mut R) -> DVec3 {
        let h = self.half_dims_cm;
        let local = match self.kind {
            SourceType::RectangularBox => DVec3::new(
                (2.0 * rng.uniform() - 1.0) * h.x,
                (2.0 * rng.uniform() - 1.0) * h.y,
                (2.0 * rng.uniform() - 1.0) * h.z,
            ),
            SourceType::Ellipsoid => loop {
                let x = 2.0 * rng.uniform() - 1.0;
                let y = 2.0 * rng.uniform() - 1.0;
                let z = 2.0 * rng.uniform() - 1.0;
                if x * x + y * y + z * z <= 1.0 {
                    break DVec3::new(x * h.x, y * h.y, z * h.z);
                }
            },
            SourceType::HorizontalCylinder => {
                let x = (2.0 * rng.uniform() - 1.0) * h.x;
                let (y, z) = sample_unit_disk(rng);
                DVec3::new(x, y * h.y, z * h.z)
            }
            SourceType::VerticalCylinder => {
                let y = (2.0 * rng.uniform() - 1.0) * h.y;
                let (x, z) = sample_unit_disk(rng);
                DVec3::new(x * h.x, y, z * h.z)
            }
            SourceType::Point
            | SourceType::VoxelMap
            | SourceType::Jaszczak
            | SourceType::Myocardium
            | SourceType::Other(_) => DVec3::ZERO,
        };
        local + self.shift_cm
    }
}

#[inline]
fn sample_unit_disk<R: SimRng>(rng: &mut R) -> (f64, f64) {
    loop {
        let a = 2.0 * rng.uniform() - 1.0;
        let b = 2.0 * rng.uniform() - 1.0;
        if a * a + b * b <= 1.0 {
            return (a, b);
        }
    }
}
