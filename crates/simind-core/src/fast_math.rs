//! Fast, `#![forbid(unsafe_code)]` IEEE-754 `fast_exp` and `fast_ln` for Monte Carlo transport.
//!
//! `fast_exp` is accurate to `< 2e-7` (`f64`) and `< 2e-6` (`f32`) relative error across physical
//! optical depths; `fast_ln` is accurate to `< 1e-10` (`f64`) and `< 1e-6` (`f32`) on `(0, 1]` uniforms
//! with zero `libm` calls, zero divisions, and a single off-hot-path IEEE-754 domain guard.

use std::f64::consts::LN_2;

/// Compile-time `ln(x)` for `x in [1.0, 2.0]` via `2 * atanh((x - 1) / (x + 1))` (converges to f64 precision).
const fn const_ln_1_to_2(x: f64) -> f64 {
    let y = (x - 1.0) / (x + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    let mut k = 1_u32;
    while k <= 29 {
        sum += term / (k as f64);
        term *= y2;
        k += 2;
    }
    2.0 * sum
}

const LN_LUT_BITS: u32 = 7;
const LN_LUT_SIZE: usize = 1 << LN_LUT_BITS; // 128 entries (2 KB, L1d-resident)

/// Precomputed `(1.0 / c_i, ln(c_i))` for 128 mantissa midpoints `c_i = 1 + (i + 0.5) / 128`.
const LN_LUT: [(f64, f64); LN_LUT_SIZE] = {
    let mut table = [(0.0_f64, 0.0_f64); LN_LUT_SIZE];
    let mut i = 0usize;
    while i < LN_LUT_SIZE {
        let c = 1.0 + ((i as f64) + 0.5) / (LN_LUT_SIZE as f64);
        table[i] = (1.0 / c, const_ln_1_to_2(c));
        i += 1;
    }
    table
};

/// Fast `exp(x)` accurate to `< 1e-7` relative error on `[-700, 700]`.
#[inline(always)]
pub fn fast_exp(x: f64) -> f64 {
    if x < -708.0 {
        return 0.0;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2
    let inv_ln2 = std::f64::consts::LOG2_E;
    let kf = (x * inv_ln2).round();
    let k = kf as i64;
    let r = x - kf * LN_2;

    // Degree-6 Taylor polynomial for exp(r) on [-0.347, 0.347] (max err < 2e-7)
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));

    // Scale by 2^k via IEEE-754 exponent bits
    let scale_bits = ((k + 1023) as u64) << 52;
    p * f64::from_bits(scale_bits)
}

/// Fast `ln(x)` accurate to `< 1e-10` on positive finite floats, with IEEE-754 handling of `<= 0`, subnormals, `Inf`, and `NaN`.
#[inline(always)]
pub fn fast_ln(x: f64) -> f64 {
    let mut bits = x.to_bits();
    if bits == 0x3FF0_0000_0000_0000 {
        return 0.0;
    }
    let mut exp_bias = 1023_i64;
    // Single unsigned check catches negative, zero, subnormal, Inf, and NaN off the hot path.
    if bits.wrapping_sub(0x0010_0000_0000_0000) >= 0x7FE0_0000_0000_0000 {
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == f64::INFINITY {
            return f64::INFINITY;
        }
        // Positive subnormal: normalize by scaling by 2^54.
        bits = (x * ((1_u64 << 54) as f64)).to_bits();
        exp_bias += 54;
    }
    let exp_raw = ((bits >> 52) & 0x7FF) as i64 - exp_bias;
    let idx = ((bits >> (52 - LN_LUT_BITS)) as usize) & (LN_LUT_SIZE - 1);
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023_u64 << 52));

    let (inv_c, ln_c) = LN_LUT[idx];
    // |d| <= 0.5 / 128 = 0.00390625 => degree-3 Taylor has max error < 6e-11
    let d = m * inv_c - 1.0;
    let poly = d * (1.0 + d * (-0.5 + d * (1.0 / 3.0)));

    let res = (exp_raw as f64) * LN_2 + (ln_c + poly);
    if bits <= 0x3FF0_0000_0000_0000 {
        res.min(0.0)
    } else {
        res
    }
}

/// Precomputed `(1.0 / c_i, ln(c_i))` in `f32` (1 KB, L1d-resident) for `fast_ln_f32`.
const LN_LUT_F32: [(f32, f32); LN_LUT_SIZE] = {
    let mut table = [(0.0_f32, 0.0_f32); LN_LUT_SIZE];
    let mut i = 0usize;
    while i < LN_LUT_SIZE {
        let (inv_c, ln_c) = LN_LUT[i];
        table[i] = (inv_c as f32, ln_c as f32);
        i += 1;
    }
    table
};

/// Fast `f32` `exp(x)` accurate to `< 1e-6` relative error on `[-87, 88]` using Cody-Waite range reduction.
#[inline(always)]
pub fn fast_exp_f32(x: f32) -> f32 {
    // Cody-Waite split of ln(2): LN2_HI has 8 zero low mantissa bits so `kf * LN2_HI` is exact for |kf| <= 128.
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    if x < -87.0 {
        return 0.0;
    }
    if x > 88.0 {
        return f32::INFINITY;
    }
    let kf = (x * std::f32::consts::LOG2_E).round();
    let k = kf as i32;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let scale_bits = ((k + 127) as u32) << 23;
    p * f32::from_bits(scale_bits)
}

/// Fast `f32` `ln(x)` accurate to `< 1e-6` on positive finite floats, with IEEE-754 handling of `<= 0`, subnormals, `Inf`, and `NaN`.
#[inline(always)]
pub fn fast_ln_f32(x: f32) -> f32 {
    let mut bits = x.to_bits();
    if bits == 0x3F80_0000 {
        return 0.0;
    }
    let mut exp_bias = 127_i32;
    if bits.wrapping_sub(0x0080_0000) >= 0x7F00_0000 {
        if x.is_nan() || x < 0.0 {
            return f32::NAN;
        }
        if x == 0.0 {
            return f32::NEG_INFINITY;
        }
        if x == f32::INFINITY {
            return f32::INFINITY;
        }
        bits = (x * ((1_u32 << 25) as f32)).to_bits();
        exp_bias += 25;
    }
    let exp_raw = ((bits >> 23) & 0xFF) as i32 - exp_bias;
    let idx = ((bits >> (23 - LN_LUT_BITS)) as usize) & (LN_LUT_SIZE - 1);
    let m = f32::from_bits((bits & 0x007F_FFFF) | (127_u32 << 23));

    let (inv_c, ln_c) = LN_LUT_F32[idx];
    let d = m * inv_c - 1.0;
    let poly = d * (1.0 + d * (-0.5 + d * (1.0 / 3.0)));
    let res = (exp_raw as f32) * std::f32::consts::LN_2 + (ln_c + poly);
    if bits <= 0x3F80_0000 {
        res.min(0.0)
    } else {
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_accuracy() {
        for i in -500..=100 {
            let x = f64::from(i) * 0.05;
            let got = fast_exp(x);
            let exact = x.exp();
            let rel = (got - exact).abs() / exact.max(1e-300);
            assert!(rel < 1e-6, "fast_exp({x}): got {got}, exact {exact}, rel {rel}");
        }
    }

    #[test]
    fn fast_ln_accuracy() {
        for i in 1..=1000 {
            let x = f64::from(i) * 0.001;
            let got = fast_ln(x);
            let exact = x.ln();
            let err = (got - exact).abs();
            assert!(err < 1e-9, "fast_ln({x}): got {got}, exact {exact}, err {err}");
        }
    }

    #[test]
    fn fast_exp_and_ln_f32_accuracy() {
        for i in -400..=100 {
            let x = (i as f32) * 0.05;
            let got = fast_exp_f32(x);
            let exact = x.exp();
            let rel = (got - exact).abs() / exact.max(1e-30);
            assert!(rel < 1e-5, "fast_exp_f32({x}): got {got}, exact {exact}, rel {rel}");
        }
        for i in 1..=1000 {
            let x = (i as f32) * 0.001;
            let got = fast_ln_f32(x);
            let exact = x.ln();
            let err = (got - exact).abs();
            assert!(err < 1e-5, "fast_ln_f32({x}): got {got}, exact {exact}, err {err}");
        }
    }

    #[test]
    fn fast_math_clamping_monotonicity_and_inverse_invariants() {
        // Compile-time LUT generator accuracy at runtime across [1.0, 2.0]
        assert_eq!(const_ln_1_to_2(1.0), 0.0);
        for i in 0..=128 {
            let x = 1.0 + f64::from(i) / 128.0;
            assert!((const_ln_1_to_2(x) - x.ln()).abs() < 1e-14);
        }

        // Underflow / overflow saturation invariants
        assert_eq!(fast_exp(-800.0), 0.0);
        assert_eq!(fast_exp(800.0), f64::INFINITY);
        assert_eq!(fast_exp_f32(-100.0), 0.0);
        assert_eq!(fast_exp_f32(100.0), f32::INFINITY);

        // Monotonicity and exp/ln inverse round-trip invariants
        let mut prev = fast_exp(-50.0);
        for i in -499..=500 {
            let x = f64::from(i) * 0.1;
            let e = fast_exp(x);
            assert!(e >= prev);
            assert!((fast_ln(e) - x).abs() < 2e-6);
            prev = e;
        }
        let mut prev32 = fast_exp_f32(-20.0);
        for i in -199..=200 {
            let x = (i as f32) * 0.1;
            let e = fast_exp_f32(x);
            assert!(e >= prev32);
            assert!((fast_ln_f32(e) - x).abs() < 2e-4);
            prev32 = e;
        }

        // Domain & IEEE-754 edge cases for fast_ln / fast_ln_f32
        assert_eq!(fast_ln(1.0), 0.0);
        assert!(fast_ln(1.0 - f64::EPSILON) <= 0.0);
        assert_eq!(fast_ln(0.0), f64::NEG_INFINITY);
        assert!(fast_ln(-1.0).is_nan());
        assert!(fast_ln(f64::NAN).is_nan());
        assert_eq!(fast_ln(f64::INFINITY), f64::INFINITY);
        let sub64 = 1.0e-315_f64;
        assert!((fast_ln(sub64) - sub64.ln()).abs() < 1e-6);

        assert_eq!(fast_ln_f32(1.0), 0.0);
        assert!(fast_ln_f32(1.0 - f32::EPSILON) <= 0.0);
        assert_eq!(fast_ln_f32(0.0), f32::NEG_INFINITY);
        assert!(fast_ln_f32(-1.0).is_nan());
        assert!(fast_ln_f32(f32::NAN).is_nan());
        assert_eq!(fast_ln_f32(f32::INFINITY), f32::INFINITY);
        let sub32 = 1.0e-41_f32;
        assert!((fast_ln_f32(sub32) - sub32.ln()).abs() < 1e-3);
    }
}
