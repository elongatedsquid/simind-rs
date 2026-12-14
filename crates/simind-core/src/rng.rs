//! Random number generator abstraction: modern `Xoshiro256PlusPlus` (default, parallel-friendly)
//! plus a faithful Marsaglia-Zaman-Tsang `RanmarRng` for oracle verification against `simind`.

use crate::error::{CoreError, Result};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// CLI/runtime RNG selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RngKind {
    /// Fast, modern splittable PRNG for parallel `rayon` execution (default).
    #[default]
    Xoshiro,
    /// Legacy Marsaglia-Zaman RANMAR matching `ranmarin_` / `ranmar.num`.
    Ranmar,
}

/// Trait implemented by all simulation RNG backends.
pub trait SimRng {
    /// Uniform `f64` in `(0, 1)` or `[0, 1)`.
    fn uniform(&mut self) -> f64;

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1.0e-30);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Modern parallel-friendly RNG wrapping `Xoshiro256PlusPlus`.
#[derive(Debug, Clone)]
pub struct XoshiroRng {
    inner: Xoshiro256PlusPlus,
}

impl XoshiroRng {
    pub fn from_seed_u64(seed: u64) -> Self {
        Self {
            inner: Xoshiro256PlusPlus::seed_from_u64(seed),
        }
    }

    /// Derive an independent substream for a parallel chunk / thread.
    #[must_use]
    pub fn split_for_chunk(&self, chunk_id: u64) -> Self {
        let mut cloned = self.inner.clone();
        for _ in 0..chunk_id.min(16) {
            cloned.jump();
        }
        if chunk_id >= 16 {
            let mixed = chunk_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            return Self::from_seed_u64(self.inner.clone().random::<u64>() ^ mixed);
        }
        Self { inner: cloned }
    }
}

impl SimRng for XoshiroRng {
    #[inline]
    fn uniform(&mut self) -> f64 {
        self.inner.random::<f64>()
    }
}

/// Exact Marsaglia-Zaman-Tsang (1990) RANMAR generator matching `simind`'s `ranmarin_` and `ranmar.num`.
#[derive(Debug, Clone, PartialEq)]
pub struct RanmarRng {
    u: [f64; 97],
    c: f64,
    cd: f64,
    cm: f64,
    i97: usize, // 0-based index into u (Fortran i97 - 1)
    j97: usize, // 0-based index into u (Fortran j97 - 1)
}

impl RanmarRng {
    /// Initialize RANMAR from classic `(ij, kl)` seeds (`0..=31328`, `0..=30081`).
    /// Standard default in literature is `(1802, 9373)`.
    pub fn from_seeds(ij: i32, kl: i32) -> Result<Self> {
        if !(0..=31328).contains(&ij) || !(0..=30081).contains(&kl) {
            return Err(CoreError::InvalidRanmarSeed { ij, kl });
        }
        let mut i = ((ij / 177) % 177) + 2;
        let mut j = (ij % 177) + 2;
        let mut k = ((kl / 169) % 178) + 1;
        let mut l = kl % 169;

        let mut u = [0.0_f64; 97];
        for slot in &mut u {
            let mut s = 0.0_f64;
            let mut t = 0.5_f64;
            for _ in 0..24 {
                let m = (((i * j) % 179) * k) % 179;
                i = j;
                j = k;
                k = m;
                l = (53 * l + 1) % 169;
                if (l * m) % 64 >= 32 {
                    s += t;
                }
                t *= 0.5;
            }
            *slot = s;
        }

        Ok(Self {
            u,
            c: 362_436.0 / 16_777_216.0,
            cd: 7_654_321.0 / 16_777_216.0,
            cm: 16_777_213.0 / 16_777_216.0,
            i97: 96,
            j97: 32,
        })
    }

    /// Construct from a saved `ranmar.num` state (`i97_1based` and `j97_1based` in `1..=97`).
    pub fn from_state(
        u: [f64; 97],
        c: f64,
        cd: f64,
        cm: f64,
        i97_1based: usize,
        j97_1based: usize,
    ) -> Result<Self> {
        if !(1..=97).contains(&i97_1based) || !(1..=97).contains(&j97_1based) {
            return Err(CoreError::InvalidConfig(format!(
                "invalid RANMAR state indices i97={i97_1based}, j97={j97_1based}"
            )));
        }
        Ok(Self {
            u,
            c,
            cd,
            cm,
            i97: i97_1based - 1,
            j97: j97_1based - 1,
        })
    }

    /// Export state in `ranmar.num` format (`(u, c, cd, cm, i97_1based, j97_1based)`).
    pub const fn to_state(&self) -> (&[f64; 97], f64, f64, f64, usize, usize) {
        (&self.u, self.c, self.cd, self.cm, self.i97 + 1, self.j97 + 1)
    }
}

impl SimRng for RanmarRng {
    #[inline]
    fn uniform(&mut self) -> f64 {
        let mut uni = self.u[self.i97] - self.u[self.j97];
        if uni < 0.0 {
            uni += 1.0;
        }
        self.u[self.i97] = uni;
        self.i97 = if self.i97 == 0 { 96 } else { self.i97 - 1 };
        self.j97 = if self.j97 == 0 { 96 } else { self.j97 - 1 };

        self.c -= self.cd;
        if self.c < 0.0 {
            self.c += self.cm;
        }
        uni -= self.c;
        if uni < 0.0 {
            uni += 1.0;
        }
        uni
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranmar_known_marsaglia_test_vector() {
        // Marsaglia-Zaman-Tsang (1990) canonical check: seeds (1802, 9373).
        // After 20,000 draws, the next 6 draws * 4096^2 must equal:
        // 6533892, 14220222, 7275067, 6172232, 8354498, 10633180.
        let mut rng = RanmarRng::from_seeds(1802, 9373).expect("valid seed");
        for _ in 0..20_000 {
            let _ = rng.uniform();
        }
        let scale = 4096.0 * 4096.0;
        let expected = [
            6_533_892_i64,
            14_220_222,
            7_275_067,
            6_172_232,
            8_354_498,
            10_633_180,
        ];
        for exp in expected {
            let got = (rng.uniform() * scale).round() as i64;
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn xoshiro_produces_unit_interval_values() {
        let mut rng = XoshiroRng::from_seed_u64(42);
        for _ in 0..1000 {
            let v = rng.uniform();
            assert!((0.0..1.0).contains(&v));
        }
    }
}
