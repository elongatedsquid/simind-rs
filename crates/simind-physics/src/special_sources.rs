//! Specialized clinical sources & phantoms: Jaszczak spheres (`jaszak_`),
//! Myocardium LV shell (`myocard_`), Transmission SPECT (`tr_decay_`), and Dynamic TAC (`tac_value_`).

use glam::DVec3;
use simind_core::{JaszczakSphere, SimRng};
use std::f64::consts::TAU;

/// Jaszczak multi-sphere/insert source distribution (`.inp` file, `jaszak_`).
#[derive(Debug, Clone)]
pub struct JaszczakSource {
    pub spheres: Vec<JaszczakSphere>,
    cdf: Vec<f64>,
    pub shift_cm: DVec3,
}

impl JaszczakSource {
    /// Build a volume × relative-activity weighted CDF over all positive-activity spheres.
    pub fn new(spheres: Vec<JaszczakSphere>, shift_cm: DVec3) -> Self {
        let mut cdf = Vec::with_capacity(spheres.len());
        let mut sum = 0.0_f64;
        for s in &spheres {
            let vol = (4.0 / 3.0) * std::f64::consts::PI * s.radii_cm[0] * s.radii_cm[1] * s.radii_cm[2];
            let w = (vol * s.activity_rel).max(0.0);
            sum += w;
            cdf.push(sum);
        }
        if sum > 0.0 {
            for v in &mut cdf {
                *v /= sum;
            }
        }
        Self {
            spheres,
            cdf,
            shift_cm,
        }
    }

    /// Sample an emission point uniformly inside one of the active Jaszczak spheres.
    #[inline]
    pub fn sample_position<R: SimRng>(&self, rng: &mut R) -> DVec3 {
        if self.spheres.is_empty() {
            return self.shift_cm;
        }
        let r = rng.uniform();
        let idx = self
            .cdf
            .partition_point(|&c| c < r)
            .min(self.spheres.len() - 1);
        let s = &self.spheres[idx];
        let local = loop {
            let x = 2.0 * rng.uniform() - 1.0;
            let y = 2.0 * rng.uniform() - 1.0;
            let z = 2.0 * rng.uniform() - 1.0;
            if x * x + y * y + z * z <= 1.0 {
                break DVec3::new(x * s.radii_cm[0], y * s.radii_cm[1], z * s.radii_cm[2]);
            }
        };
        DVec3::new(s.center_cm[0], s.center_cm[1], s.center_cm[2]) + local + self.shift_cm
    }
}

/// Ellipsoidal left-ventricular myocardium shell source (`myocard_source_init_`, `myocard_`).
#[derive(Debug, Clone, Copy)]
pub struct MyocardSource {
    pub outer_radii_cm: DVec3,
    pub inner_radii_cm: DVec3,
    pub center_cm: DVec3,
    /// Optional perfusion defect angular wedge `(phi_min, phi_max)` in radians.
    pub defect_phi_range: Option<(f64, f64)>,
}

impl MyocardSource {
    pub const fn new(outer_radii_cm: DVec3, wall_thickness_cm: f64, center_cm: DVec3) -> Self {
        let inner = DVec3::new(
            (outer_radii_cm.x - wall_thickness_cm).max(0.0),
            (outer_radii_cm.y - wall_thickness_cm).max(0.0),
            (outer_radii_cm.z - wall_thickness_cm).max(0.0),
        );
        Self {
            outer_radii_cm,
            inner_radii_cm: inner,
            center_cm,
            defect_phi_range: None,
        }
    }

    /// Sample uniformly within the truncated ellipsoidal myocardial wall (half-ellipsoid `x >= 0`).
    #[inline]
    pub fn sample_position<R: SimRng>(&self, rng: &mut R) -> DVec3 {
        let out = self.outer_radii_cm;
        let inn = self.inner_radii_cm;
        for _ in 0..10_000 {
            let x = rng.uniform() * out.x; // apex half-ellipsoid
            let y = (2.0 * rng.uniform() - 1.0) * out.y;
            let z = (2.0 * rng.uniform() - 1.0) * out.z;
            let r_out = (x / out.x).powi(2) + (y / out.y).powi(2) + (z / out.z).powi(2);
            if r_out > 1.0 {
                continue;
            }
            if inn.x > 0.0 && inn.y > 0.0 && inn.z > 0.0 {
                let r_in = (x / inn.x).powi(2) + (y / inn.y).powi(2) + (z / inn.z).powi(2);
                if r_in < 1.0 {
                    continue;
                }
            }
            if let Some((p0, p1)) = self.defect_phi_range {
                let phi = z.atan2(y).rem_euclid(TAU);
                if phi >= p0 && phi <= p1 {
                    continue;
                }
            }
            return self.center_cm + DVec3::new(x, y, z);
        }
        self.center_cm
    }
}

/// External transmission SPECT line/sheet source (`init_tr_decay_`, `tr_decay_`).
#[derive(Debug, Clone, Copy)]
pub struct TransmissionSource {
    pub energy_kev: f64,
    pub half_length_x_cm: f64,
    pub half_width_y_cm: f64,
    pub shift_cm: DVec3,
    pub polar_angle_rad: f64,
    pub azimuth_angle_rad: f64,
}

impl TransmissionSource {
    /// Sample an emission point on the transmission source plane (`tr_decay_`).
    #[inline]
    pub fn sample_position<R: SimRng>(&self, rng: &mut R) -> DVec3 {
        let x = (2.0 * rng.uniform() - 1.0) * self.half_length_x_cm;
        let y = (2.0 * rng.uniform() - 1.0) * self.half_width_y_cm;
        self.shift_cm + DVec3::new(x, y, 0.0)
    }
}

/// Dynamic SPECT time-activity curve (TAC) interpolator (`init_dynstudy_`, `tac_value_`).
#[derive(Debug, Clone)]
pub struct DynamicTac {
    /// Sample times (seconds, monotonically increasing).
    pub times_s: Vec<f64>,
    /// Relative activity values at each sample time.
    pub activities: Vec<f64>,
}

impl DynamicTac {
    pub fn new(times_s: Vec<f64>, activities: Vec<f64>) -> Self {
        Self {
            times_s,
            activities,
        }
    }

    /// Linearly interpolate activity at `time_s` (`tac_value_`).
    #[inline]
    pub fn value_at(&self, time_s: f64) -> f64 {
        if self.times_s.is_empty() || self.activities.is_empty() {
            return 1.0;
        }
        if time_s <= self.times_s[0] {
            return self.activities[0];
        }
        let last = self.times_s.len().min(self.activities.len()) - 1;
        if time_s >= self.times_s[last] {
            return self.activities[last];
        }
        let idx = self.times_s.partition_point(|&t| t < time_s);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(last);
        let dt = self.times_s[i1] - self.times_s[i0];
        if dt <= 0.0 {
            self.activities[i0]
        } else {
            self.activities[i0]
                + ((time_s - self.times_s[i0]) / dt) * (self.activities[i1] - self.activities[i0])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simind_core::XoshiroRng;

    #[test]
    fn myocard_samples_inside_shell() {
        let m = MyocardSource::new(DVec3::new(4.0, 3.0, 3.0), 1.0, DVec3::ZERO);
        let mut rng = XoshiroRng::from_seed_u64(1);
        for _ in 0..200 {
            let p = m.sample_position(&mut rng);
            let r_out = (p.x / 4.0).powi(2) + (p.y / 3.0).powi(2) + (p.z / 3.0).powi(2);
            let r_in = (p.x / 3.0).powi(2) + (p.y / 2.0).powi(2) + (p.z / 2.0).powi(2);
            assert!(r_out <= 1.0 + 1e-9 && r_in >= 1.0 - 1e-9);
        }
    }

    #[test]
    fn dynamic_tac_interpolates_linearly() {
        let tac = DynamicTac::new(vec![0.0, 10.0, 30.0], vec![0.0, 100.0, 50.0]);
        assert!((tac.value_at(5.0) - 50.0).abs() < 1e-12);
        assert!((tac.value_at(20.0) - 75.0).abs() < 1e-12);
    }

    #[test]
    fn jaszczak_myocard_defect_transmission_and_tac_boundary_invariants() {
        let mut rng = XoshiroRng::from_seed_u64(314);
        let shift = DVec3::new(1.0, -2.0, 3.0);

        // Empty and zero-activity Jaszczak handling + volume-weighted sampling invariant
        let empty_j = JaszczakSource::new(Vec::new(), shift);
        assert_eq!(empty_j.sample_position(&mut rng), shift);

        let zero_j = JaszczakSource::new(
            vec![JaszczakSphere {
                radii_cm: [1.0, 1.0, 1.0],
                center_cm: [0.0, 0.0, 0.0],
                wall_or_param: 0.0,
                activity_rel: 0.0,
            }],
            DVec3::ZERO,
        );
        assert!(zero_j.sample_position(&mut rng).length() <= 1.0 + 1e-9);

        // Sphere B has 2x radius of Sphere A (8x volume) => ~8/9 of samples land in Sphere B
        let two_j = JaszczakSource::new(
            vec![
                JaszczakSphere {
                    radii_cm: [0.5, 0.5, 0.5],
                    center_cm: [-10.0, 0.0, 0.0],
                    wall_or_param: 0.0,
                    activity_rel: 1.0,
                },
                JaszczakSphere {
                    radii_cm: [1.0, 1.0, 1.0],
                    center_cm: [10.0, 0.0, 0.0],
                    wall_or_param: 0.0,
                    activity_rel: 1.0,
                },
            ],
            DVec3::ZERO,
        );
        let mut in_b = 0usize;
        for _ in 0..3600 {
            let p = two_j.sample_position(&mut rng);
            if p.x > 0.0 {
                in_b += 1;
                assert!((p - DVec3::new(10.0, 0.0, 0.0)).length() <= 1.0 + 1e-9);
            } else {
                assert!((p - DVec3::new(-10.0, 0.0, 0.0)).length() <= 0.5 + 1e-9);
            }
        }
        assert!(((in_b as f64) / 3600.0 - (8.0 / 9.0)).abs() < 0.025);

        // Myocardium with solid wall (inn == 0), perfusion defect exclusion invariant, and full-defect fallback
        let mut solid_m = MyocardSource::new(DVec3::new(3.0, 3.0, 3.0), 4.0, shift);
        solid_m.defect_phi_range = Some((0.5, 2.0));
        for _ in 0..300 {
            let p = solid_m.sample_position(&mut rng) - shift;
            let phi = p.z.atan2(p.y).rem_euclid(TAU);
            assert!(!(0.5..=2.0).contains(&phi), "sampled inside perfusion defect: phi={phi}");
        }
        solid_m.defect_phi_range = Some((0.0, TAU + 1.0));
        assert_eq!(solid_m.sample_position(&mut rng), shift);

        // TransmissionSource planar bounds invariant
        let tr = TransmissionSource {
            energy_kev: 122.0,
            half_length_x_cm: 12.0,
            half_width_y_cm: 0.5,
            shift_cm: shift,
            polar_angle_rad: 0.0,
            azimuth_angle_rad: 0.0,
        };
        for _ in 0..200 {
            let p = tr.sample_position(&mut rng) - shift;
            assert!(p.x.abs() <= 12.0 && p.y.abs() <= 0.5 && p.z == 0.0);
        }

        // DynamicTac clamping & NaN safety invariants
        assert_eq!(DynamicTac::new(Vec::new(), Vec::new()).value_at(5.0), 1.0);
        let tac = DynamicTac::new(vec![2.0, 10.0], vec![20.0, 100.0]);
        assert_eq!(tac.value_at(0.0), 20.0);
        assert_eq!(tac.value_at(50.0), 100.0);
        assert_eq!(tac.value_at(f64::NAN), 20.0);
    }
}
