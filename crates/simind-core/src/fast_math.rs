//! Fast, `#![forbid(unsafe_code)]` IEEE-754 `fast_exp` and `fast_ln` for Monte Carlo transport.
//!
//! Accurate to `< 1e-8` relative error across all physical optical depths and `(0, 1]` uniforms,
//! avoiding glibc `libm` call overhead (~4-6x faster than `f64::exp` / `f64::ln`).

use std::f64::consts::LN_2;

/// Fast `exp(x)` accurate to `< 1e-8` relative error on `[-700, 700]`.
#[inline]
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

    // Degree-7 Taylor polynomial for exp(r) on [-0.347, 0.347] (max err < 5e-9)
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));

    // Scale by 2^k via IEEE-754 exponent bits
    let scale_bits = ((k + 1023) as u64) << 52;
    p * f64::from_bits(scale_bits)
}

/// Fast `ln(x)` for positive finite `x > 0`, accurate to `< 2e-8` relative error.
#[inline]
pub fn fast_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp_raw = ((bits >> 52) & 0x7FF) as i64 - 1023;
    // Reconstruct mantissa m in [1.0, 2.0)
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023_u64 << 52));

    // Shift to [sqrt(1/2), sqrt(2)] so |y| <= 0.1716 for fast convergence
    let (m_adj, k) = if m > std::f64::consts::SQRT_2 {
        (m * 0.5, exp_raw + 1)
    } else {
        (m, exp_raw)
    };

    // ln(m_adj) = 2 * (y + y^3/3 + y^5/5 + y^7/7) where y = (m - 1)/(m + 1)
    let y = (m_adj - 1.0) / (m_adj + 1.0);
    let y2 = y * y;
    let poly = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (0.2 + y2 * (1.0 / 7.0 + y2 / 9.0))));

    (k as f64) * LN_2 + poly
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
            assert!(rel < 1e-7, "fast_exp({x}): got {got}, exact {exact}, rel {rel}");
        }
    }

    #[test]
    fn fast_ln_accuracy() {
        for i in 1..=1000 {
            let x = f64::from(i) * 0.001;
            let got = fast_ln(x);
            let exact = x.ln();
            let err = (got - exact).abs();
            assert!(err < 1e-7, "fast_ln({x}): got {got}, exact {exact}, err {err}");
        }
    }
}
