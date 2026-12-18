//! Modern parallel-friendly PRNG (`Xoshiro256PlusPlus`) with compile-time unit-circle LUT
//! and branchless single-draw Box-Muller normals.

use rand::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const TRIG_LUT_SIZE: usize = 4096;
const TRIG_LUT_MASK: usize = TRIG_LUT_SIZE - 1;

/// Compile-time `(cos(phi), sin(phi))` for `phi in [0, TAU)` using quadrant reduction + Taylor series.
const fn const_cos_sin(phi: f64) -> (f32, f32) {
    let (x, sc, ss) = if phi < FRAC_PI_2 {
        (phi, 1.0, 1.0)
    } else if phi < PI {
        (PI - phi, -1.0, 1.0)
    } else if phi < 3.0 * FRAC_PI_2 {
        (phi - PI, -1.0, -1.0)
    } else {
        (TAU - phi, 1.0, -1.0)
    };
    let x2 = x * x;
    let c = 1.0
        + x2 * (-0.5
            + x2 * (1.0 / 24.0
                + x2 * (-1.0 / 720.0
                    + x2 * (1.0 / 40_320.0 + x2 * (-1.0 / 3_628_800.0)))));
    let s = x
        * (1.0
            + x2 * (-1.0 / 6.0
                + x2 * (1.0 / 120.0
                    + x2 * (-1.0 / 5_040.0
                        + x2 * (1.0 / 362_880.0 + x2 * (-1.0 / 39_916_800.0))))));
    ((sc * c) as f32, (ss * s) as f32)
}

/// Compile-time L1-cache-resident 4096-entry `(cos_phi, sin_phi)` table (`0.088 deg` spacing, 32 KB `.rodata`).
static UNIT_CIRCLE_LUT: [(f32, f32); TRIG_LUT_SIZE] = {
    let mut table = [(0.0_f32, 0.0_f32); TRIG_LUT_SIZE];
    let mut i = 0usize;
    while i < TRIG_LUT_SIZE {
        let phi = ((i as f64) + 0.5) * (TAU / (TRIG_LUT_SIZE as f64));
        table[i] = const_cos_sin(phi);
        i += 1;
    }
    table
};

/// Trait implemented by simulation RNG backends.
pub trait SimRng {
    /// Uniform `f64` in `[0, 1)`.
    fn uniform(&mut self) -> f64;

    /// Pair of independent standard normal `N(0, 1)` variates.
    #[inline]
    fn normal_pair(&mut self) -> (f64, f64) {
        let (u, c, s) = self.uniform_and_unit_circle();
        let r = (-2.0 * crate::fast_ln(u.max(1.0e-30))).sqrt();
        (r * c, r * s)
    }

    /// Standard normal `N(0, 1)`.
    #[inline]
    fn normal(&mut self) -> f64 {
        self.normal_pair().0
    }

    /// Uniform unit 2D vector `(cos_phi, sin_phi)` via branchless L1-cached 4096-entry LUT.
    #[inline]
    fn unit_circle(&mut self) -> (f64, f64) {
        let idx = ((self.uniform() * (TRIG_LUT_SIZE as f64)) as usize) & TRIG_LUT_MASK;
        let (c, s) = UNIT_CIRCLE_LUT[idx];
        (f64::from(c), f64::from(s))
    }

    /// Sample an independent uniform `f64` in `[0, 1)` AND a uniform unit 2D vector `(cos_phi, sin_phi)`.
    #[inline]
    fn uniform_and_unit_circle(&mut self) -> (f64, f64, f64) {
        let u = self.uniform();
        let (c, s) = self.unit_circle();
        (u, c, s)
    }

    /// Uniform `f32` in `[0, 1)`.
    #[inline]
    fn uniform_f32(&mut self) -> f32 {
        const MAX_LT_ONE: f32 = f32::from_bits(0x3F7F_FFFF);
        (self.uniform() as f32).min(MAX_LT_ONE)
    }

    /// Sample an independent `f32` uniform in `[0, 1)` AND a unit 2D vector `(cos_phi, sin_phi)`.
    #[inline]
    fn uniform_and_unit_circle_f32(&mut self) -> (f32, f32, f32) {
        const MAX_LT_ONE: f32 = f32::from_bits(0x3F7F_FFFF);
        let (u, c, s) = self.uniform_and_unit_circle();
        ((u as f32).min(MAX_LT_ONE), c as f32, s as f32)
    }

    /// Pair of independent `f32` standard normal `N(0, 1)` variates.
    #[inline]
    fn normal_pair_f32(&mut self) -> (f32, f32) {
        let (u, c, s) = self.uniform_and_unit_circle_f32();
        let r = (-2.0_f32 * crate::fast_ln_f32(u.max(1.0e-30_f32))).sqrt();
        (r * c, r * s)
    }

    /// Standard normal `N(0, 1)` in `f32`.
    #[inline]
    fn normal_f32(&mut self) -> f32 {
        self.normal() as f32
    }
}

/// Modern parallel-friendly RNG wrapping `Xoshiro256PlusPlus` with branchless LUT Box-Muller normals.
#[derive(Debug, Clone)]
pub struct XoshiroRng {
    inner: Xoshiro256PlusPlus,
    spare_normal: f64,
    has_spare: bool,
}

impl XoshiroRng {
    pub fn from_seed_u64(seed: u64) -> Self {
        Self {
            inner: Xoshiro256PlusPlus::seed_from_u64(seed),
            spare_normal: 0.0,
            has_spare: false,
        }
    }

    /// Derive an independent substream for a parallel chunk / thread.
    #[must_use]
    pub fn split_for_chunk(&self, chunk_id: u64) -> Self {
        if chunk_id >= 16 {
            let mixed = chunk_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            return Self::from_seed_u64(self.inner.clone().next_u64() ^ mixed);
        }
        let mut cloned = self.inner.clone();
        for _ in 0..chunk_id {
            cloned.jump();
        }
        Self {
            inner: cloned,
            spare_normal: 0.0,
            has_spare: false,
        }
    }
}

impl SimRng for XoshiroRng {
    #[inline(always)]
    fn uniform(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.inner.next_u64() >> 11) as f64) * SCALE
    }

    #[inline(always)]
    fn unit_circle(&mut self) -> (f64, f64) {
        let idx = (self.inner.next_u64() as usize) & TRIG_LUT_MASK;
        let (c, s) = UNIT_CIRCLE_LUT[idx];
        (f64::from(c), f64::from(s))
    }

    #[inline(always)]
    fn uniform_and_unit_circle(&mut self) -> (f64, f64, f64) {
        // Strictly disjoint 52 + 12 = 64 bit partition: upper 52 bits for `u in [0, 1)`,
        // lower 12 bits for the 4096-entry azimuthal LUT index (`0` bit overlap).
        const SCALE52: f64 = 1.0 / ((1_u64 << 52) as f64);
        let bits = self.inner.next_u64();
        let u = ((bits >> 12) as f64) * SCALE52;
        let idx = (bits as usize) & TRIG_LUT_MASK;
        let (c, s) = UNIT_CIRCLE_LUT[idx];
        (u, f64::from(c), f64::from(s))
    }

    #[inline(always)]
    fn normal_pair(&mut self) -> (f64, f64) {
        let (u, c, s) = self.uniform_and_unit_circle();
        let r = (-2.0 * crate::fast_ln(u.max(1.0e-30))).sqrt();
        (r * c, r * s)
    }

    #[inline(always)]
    fn normal(&mut self) -> f64 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare_normal;
        }
        let (n0, n1) = self.normal_pair();
        self.spare_normal = n1;
        self.has_spare = true;
        n0
    }

    #[inline(always)]
    fn uniform_f32(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / ((1_u32 << 24) as f32);
        ((self.inner.next_u64() >> 40) as f32) * SCALE
    }

    #[inline(always)]
    fn uniform_and_unit_circle_f32(&mut self) -> (f32, f32, f32) {
        const SCALE: f32 = 1.0 / ((1_u32 << 24) as f32);
        let bits = self.inner.next_u64();
        let u = ((bits >> 40) as f32) * SCALE;
        let idx = (bits as usize) & TRIG_LUT_MASK;
        let (c, s) = UNIT_CIRCLE_LUT[idx];
        (u, c, s)
    }

    #[inline(always)]
    fn normal_pair_f32(&mut self) -> (f32, f32) {
        let (u, c, s) = self.uniform_and_unit_circle_f32();
        let r = (-2.0_f32 * crate::fast_ln_f32(u.max(1.0e-30_f32))).sqrt();
        (r * c, r * s)
    }

    #[inline(always)]
    fn normal_f32(&mut self) -> f32 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare_normal as f32;
        }
        let (n0, n1) = self.normal_pair_f32();
        self.spare_normal = f64::from(n1);
        self.has_spare = true;
        n0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xoshiro_produces_unit_interval_values() {
        let mut rng = XoshiroRng::from_seed_u64(42);
        for _ in 0..1000 {
            let v = rng.uniform();
            assert!((0.0..1.0).contains(&v));
        }
    }

    struct LcgTestRng(u64);
    impl SimRng for LcgTestRng {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((self.0 >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
        }
    }

    struct NearOneRng;
    impl SimRng for NearOneRng {
        fn uniform(&mut self) -> f64 {
            1.0 - f64::EPSILON
        }
    }

    #[test]
    fn trig_lut_all_quadrants_and_rng_statistical_invariants() {
        // Test const_cos_sin at runtime across all 4 quadrants [0, TAU)
        for k in 0..64 {
            let phi = (f64::from(k) + 0.25) * (TAU / 64.0);
            let (c, s) = const_cos_sin(phi);
            assert!((f64::from(c) - phi.cos()).abs() < 1e-6);
            assert!((f64::from(s) - phi.sin()).abs() < 1e-6);
            let norm2 = f64::from(c) * f64::from(c) + f64::from(s) * f64::from(s);
            assert!((norm2 - 1.0).abs() < 2e-6);
        }

        // Default SimRng trait methods preserve [0, 1) bounds, unit-circle norm, and finite normals
        let mut def_rng = LcgTestRng(12345);
        for _ in 0..128 {
            let (c, s) = def_rng.unit_circle();
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
            let (u, c2, s2) = def_rng.uniform_and_unit_circle();
            assert!((0.0..1.0).contains(&u));
            assert!((c2 * c2 + s2 * s2 - 1.0).abs() < 1e-5);
            let uf = def_rng.uniform_f32();
            assert!((0.0..=1.0).contains(&uf));
            let (uf2, cf, sf) = def_rng.uniform_and_unit_circle_f32();
            assert!((0.0..=1.0).contains(&uf2));
            assert!((cf * cf + sf * sf - 1.0).abs() < 1e-5);
            let (n0, n1) = def_rng.normal_pair();
            assert!(n0.is_finite() && n1.is_finite());
            assert!(def_rng.normal().is_finite());
            let (nf0, nf1) = def_rng.normal_pair_f32();
            assert!(nf0.is_finite() && nf1.is_finite());
            assert!(def_rng.normal_f32().is_finite());
        }

        // XoshiroRng spare-normal caching, f32/f64 methods, and chunk splitting (< 16 and >= 16)
        let base = XoshiroRng::from_seed_u64(999);
        let mut c0 = base.split_for_chunk(0);
        let mut c3 = base.split_for_chunk(3);
        let mut c20 = base.split_for_chunk(20);
        let mut c21 = base.split_for_chunk(21);
        assert_ne!(c0.uniform(), c3.uniform());
        assert_ne!(c20.uniform(), c21.uniform());

        let mut sum = 0.0;
        let mut sum2 = 0.0;
        let n_samples = 4000;
        for _ in 0..n_samples {
            let z = c0.normal();
            sum += z;
            sum2 += z * z;
            let zf = f64::from(c3.normal_f32());
            assert!(zf.is_finite());
            let (u, cx, sx) = c20.uniform_and_unit_circle();
            assert!((0.0..1.0).contains(&u) && (cx * cx + sx * sx - 1.0).abs() < 1e-5);
            let (uf, cxf, sxf) = c21.uniform_and_unit_circle_f32();
            assert!((0.0..=1.0).contains(&uf) && (cxf * cxf + sxf * sxf - 1.0).abs() < 1e-5);
            let (cx2, sx2) = c20.unit_circle();
            assert!((cx2 * cx2 + sx2 * sx2 - 1.0).abs() < 1e-5);
            assert!((0.0..=1.0).contains(&c21.uniform_f32()));
        }
        let mean = sum / f64::from(n_samples);
        let var = sum2 / f64::from(n_samples) - mean * mean;
        assert!(mean.abs() < 0.08, "normal mean {mean}");
        assert!((var - 1.0).abs() < 0.10, "normal var {var}");

        // Verify 4096-entry LUT angular resolution (< 0.045 deg half-step) and zero u/phi correlation
        assert_eq!(TRIG_LUT_SIZE, 4096);
        let mut cov_uc = 0.0_f64;
        let mut cov_us = 0.0_f64;
        let mut corr_rng = XoshiroRng::from_seed_u64(2026);
        for _ in 0..8192 {
            let (u, c, s) = corr_rng.uniform_and_unit_circle();
            cov_uc += (u - 0.5) * c;
            cov_us += (u - 0.5) * s;
        }
        assert!((cov_uc / 8192.0).abs() < 0.015);
        assert!((cov_us / 8192.0).abs() < 0.015);

        // Default SimRng::uniform_f32 strictly stays in half-open [0.0, 1.0) even near 1.0_f64
        let mut near_one = NearOneRng;
        assert!(near_one.uniform_f32() < 1.0);
        assert!(near_one.uniform_and_unit_circle_f32().0 < 1.0);
    }
}
