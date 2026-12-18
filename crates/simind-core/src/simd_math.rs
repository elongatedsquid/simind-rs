//! Pure-safe (`#![forbid(unsafe_code)]`) 8-wide `f32x8` SIMD kernels for lockstep
//! Monte Carlo primary/forced-detection transport (compiles to AVX2/FMA on x86-64).

use wide::{f32x8, i32x8, CmpGt, CmpLt};

/// 8-wide `exp(x)` accurate to `< 1e-6` relative error on `[-87, 88]`, saturating cleanly at
/// `exp(-87)` and `exp(88)` (avoiding `wide::f32x8::exp`'s silent `0.0` wrap-to-zero above `87.3`).
#[inline(always)]
pub fn fast_exp_f32x8(x: f32x8) -> f32x8 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.max(f32x8::splat(-87.0)).min(f32x8::splat(88.0));
    let kf = (xc * f32x8::splat(std::f32::consts::LOG2_E)).round();
    let r = (xc - kf * f32x8::splat(LN2_HI)) - kf * f32x8::splat(LN2_LO);
    let p = f32x8::ONE
        + r * (f32x8::ONE
            + r * (f32x8::splat(0.5)
                + r * (f32x8::splat(1.0 / 6.0)
                    + r * (f32x8::splat(1.0 / 24.0)
                        + r * (f32x8::splat(1.0 / 120.0) + r * f32x8::splat(1.0 / 720.0))))));
    let k_int: i32x8 = kf.round_int();
    let scale_bits: i32x8 = (k_int + i32x8::splat(127)) << 23;
    let scale: f32x8 = bytemuck_cast_i32x8_to_f32x8(scale_bits);
    p * scale
}

#[inline(always)]
fn bytemuck_cast_i32x8_to_f32x8(bits: i32x8) -> f32x8 {
    let arr: [i32; 8] = bits.into();
    f32x8::new(arr.map(|b| f32::from_bits(b as u32)))
}

/// 8-wide Frey analytical Geometric Transfer Function `gtf_scale * (acos(t) - t * sqrt(1 - t^2))`
/// for `t in [0, 1)`. Uses A&S 4.4.46 minimax polynomial (zero gather, pure SIMD FMA + `sqrt`).
#[inline(always)]
pub fn eval_gtf_f32x8(t: f32x8, gtf_scale: f32x8) -> f32x8 {
    let one = f32x8::ONE;
    let zero = f32x8::ZERO;
    let t_clamped = t.max(zero).min(one);
    let sqrt_1mt = (one - t_clamped).max(zero).sqrt();
    let acos_t = sqrt_1mt
        * (f32x8::splat(std::f32::consts::FRAC_PI_2)
            + t_clamped
                * (f32x8::splat(-0.214_598_8)
                    + t_clamped
                        * (f32x8::splat(0.088_978_99)
                            + t_clamped
                                * (f32x8::splat(-0.050_174_305)
                                    + t_clamped
                                        * (f32x8::splat(0.030_891_88)
                                            + t_clamped
                                                * (f32x8::splat(-0.017_088_126)
                                                    + t_clamped
                                                        * (f32x8::splat(0.006_670_09)
                                                            + t_clamped
                                                                * f32x8::splat(
                                                                    -0.001_262_491_1,
                                                                ))))))));
    let sqrt_1mt2 = (one - t_clamped * t_clamped).max(zero).sqrt();
    (gtf_scale * (acos_t - t_clamped * sqrt_1mt2)).max(zero)
}

/// 8-wide ray exit distance from interior point `(px, py, pz)` along unit directions `(dx, dy, dz)`
/// to a horizontal elliptical cylinder (`|x| <= half_x`, `(y*inv_y)^2 + (z*inv_z)^2 <= 1`).
#[expect(clippy::too_many_arguments, reason = "8-wide SoA SIMD ray-cylinder kernel")]
#[inline(always)]
pub fn horiz_cylinder_exit_f32x8(
    px: f32x8,
    py: f32x8,
    pz: f32x8,
    dx: f32x8,
    dy: f32x8,
    dz: f32x8,
    half_x: f32x8,
    inv_y: f32x8,
    inv_z: f32x8,
) -> f32x8 {
    let zero = f32x8::ZERO;
    let py_n = py * inv_y;
    let pz_n = pz * inv_z;
    let dy_n = dy * inv_y;
    let dz_n = dz * inv_z;

    let a = dy_n * dy_n + dz_n * dz_n;
    let b = py_n * dy_n + pz_n * dz_n;
    let c = py_n * py_n + pz_n * pz_n - f32x8::ONE;
    let disc = (b * b - a * c).max(zero);
    let a_safe = a.max(f32x8::splat(1.0e-20));
    let t_cyl = ((-b + disc.sqrt()) / a_safe).max(zero);

    // Check X end-caps branchlessly across all 8 lanes
    let x_hit = px + dx * t_cyl;
    let cap = dx.cmp_gt(zero).blend(half_x, -half_x);
    let dx_safe = dx.abs().max(f32x8::splat(1.0e-12));
    let dx_signed = dx.cmp_gt(zero).blend(dx_safe, -dx_safe);
    let t_cap = ((cap - px) / dx_signed).max(zero);

    let hit_cap = x_hit.abs().cmp_gt(half_x) | a.cmp_lt(f32x8::splat(1.0e-18));
    hit_cap.blend(t_cap, t_cyl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_f32x8_matches_scalar() {
        let xs = [-10.0_f32, -4.5, -1.2, -0.5, -0.01, 0.0, 0.5, 2.0];
        let got = fast_exp_f32x8(f32x8::new(xs)).to_array();
        for i in 0..8 {
            let exact = xs[i].exp();
            let rel = (got[i] - exact).abs() / exact.max(1e-30);
            assert!(rel < 1e-5, "lane {i} x={}: got={}, exact={exact}, rel={rel}", xs[i], got[i]);
        }
    }

    #[test]
    fn horiz_cylinder_exit_f32x8_matches_axis_rays() {
        let px = f32x8::ZERO;
        let py = f32x8::ZERO;
        let pz = f32x8::ZERO;
        let dx = f32x8::new([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let dy = f32x8::new([0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.6, 0.0]);
        let dz = f32x8::new([1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.8, 1.0]);
        let res = horiz_cylinder_exit_f32x8(
            px,
            py,
            pz,
            dx,
            dy,
            dz,
            f32x8::splat(8.32),
            f32x8::splat(1.0 / 11.0),
            f32x8::splat(1.0 / 11.0),
        )
        .to_array();
        assert!((res[0] - 11.0).abs() < 1e-4);
        assert!((res[1] - 8.32).abs() < 1e-4);
        assert!((res[2] - 8.32).abs() < 1e-4);
        assert!((res[3] - 11.0).abs() < 1e-4);
        assert!((res[6] - 11.0).abs() < 1e-4);
    }

    #[test]
    fn eval_gtf_f32x8_monotonicity_bounds_and_accuracy() {
        let ts = [-0.2_f32, 0.0, 0.15, 0.35, 0.55, 0.80, 1.0, 1.4];
        let scale = std::f32::consts::FRAC_2_PI;
        let got = eval_gtf_f32x8(f32x8::new(ts), f32x8::splat(scale)).to_array();

        // Negative t clamps to t=0 -> (2/pi)*(pi/2) == 1.0; t >= 1 clamps to 0.0
        assert!((got[0] - 1.0).abs() < 1e-4);
        assert!((got[1] - 1.0).abs() < 1e-4);
        assert_eq!(got[6], 0.0);
        assert_eq!(got[7], 0.0);

        for i in 1..=6 {
            let t = ts[i].clamp(0.0, 1.0);
            let exact = scale * (t.acos() - t * (1.0 - t * t).sqrt());
            assert!((got[i] - exact).abs() < 2e-4, "lane {i}: got {}, exact {exact}", got[i]);
            if i < 6 {
                assert!(got[i] >= got[i + 1], "GTF must decrease monotonically with tilt t");
            }
        }
    }
}
