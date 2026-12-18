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
                let z = (2.0 * rng.uniform() - 1.0) * h.z;
                let (x, y) = sample_unit_disk(rng);
                DVec3::new(x * h.x, y * h.y, z)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phantom::AnalyticalPhantom;
    use simind_core::XoshiroRng;

    #[test]
    fn analytical_source_shapes_stay_strictly_inside_matching_phantom_and_center_on_shift() {
        let mut rng = XoshiroRng::from_seed_u64(42);
        let shift = DVec3::new(1.5, -2.0, 0.75);

        for code in [1_i32, 2, 3, 4] {
            let mut cfg = SimConfig::default();
            let _ = cfg.params.set(2, 3.0);
            let _ = cfg.params.set(3, 4.0);
            let _ = cfg.params.set(4, 5.0);
            let _ = cfg.params.set(5, 3.0);
            let _ = cfg.params.set(6, 4.0);
            let _ = cfg.params.set(7, 5.0);
            let _ = cfg.params.set(14, f64::from(code));
            let _ = cfg.params.set(15, f64::from(code));
            let _ = cfg.params.set(16, shift.x);
            let _ = cfg.params.set(17, shift.y);
            let _ = cfg.params.set(18, shift.z);

            let src = AnalyticalSource::from_config(&cfg);
            let ph = AnalyticalPhantom::from_config(&cfg);
            let mut mean = DVec3::ZERO;
            for _ in 0..1000 {
                let p = src.sample_position(&mut rng);
                assert!(ph.contains(p - shift));
                mean += p;
            }
            assert!(((mean / 1000.0) - shift).length() < 0.25);
        }

        // Point source always emits at exact shift_cm
        let mut p_cfg = SimConfig::default();
        let _ = p_cfg.params.set(15, 5.0);
        let _ = p_cfg.params.set(16, shift.x);
        let _ = p_cfg.params.set(17, shift.y);
        let _ = p_cfg.params.set(18, shift.z);
        let pt_src = AnalyticalSource::from_config(&p_cfg);
        assert_eq!(pt_src.sample_position(&mut rng), shift);
    }
}
