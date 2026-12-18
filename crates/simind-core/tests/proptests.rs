//! Property-based (`proptest`) invariant suite for `simind-core`:
//! IEEE-754 `fast_math`, `simd_math` 8-wide kernels, `Photon` convex-hull centroiding,
//! `EnergyResModel` non-negativity across all parametric models, and `XoshiroRng` invariants.

use glam::DVec3;
use proptest::prelude::*;
use simind_core::{
    eval_gtf_f32x8, fast_exp, fast_exp_f32, fast_exp_f32x8, fast_ln, fast_ln_f32,
    horiz_cylinder_exit_f32x8, EnergyResModel, Photon, SimConfig, SimRng, XoshiroRng,
};
use wide::f32x8;

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 512,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    #[test]
    fn prop_fast_exp_f64_accuracy_monotonicity_and_inverse(
        x1 in -700.0_f64..=700.0,
        delta in 0.0_f64..=10.0,
    ) {
        let x2 = (x1 + delta).min(700.0);
        let got1 = fast_exp(x1);
        let got2 = fast_exp(x2);
        let exact1 = x1.exp();

        prop_assert!(got1.is_finite() && got1 >= 0.0);
        prop_assert!(got2 >= got1, "fast_exp not monotonic: f({x1})={got1} > f({x2})={got2}");
        if exact1 > 1.0e-290 {
            let rel = (got1 - exact1).abs() / exact1;
            prop_assert!(rel < 2.5e-7, "fast_exp({x1}) rel_err={rel}");
            if (-650.0..=650.0).contains(&x1) {
                let inv = fast_ln(got1);
                prop_assert!((inv - x1).abs() < 3.0e-6, "fast_ln(fast_exp({x1}))={inv}");
            }
        }
    }

    #[test]
    fn prop_fast_ln_f64_full_ieee754_subnormal_and_normal_bits(
        bits in 1_u64..0x7FF0_0000_0000_0000_u64,
    ) {
        let x = f64::from_bits(bits);
        let got = fast_ln(x);
        let exact = x.ln();
        prop_assert!(got.is_finite(), "fast_ln({x:e}) not finite: {got}");
        let abs_err = (got - exact).abs();
        prop_assert!(abs_err < 2.0e-9, "fast_ln({x:e}) got={got}, exact={exact}, err={abs_err}");
        if x <= 1.0 {
            prop_assert!(got <= 0.0, "fast_ln({x}) = {got} > 0 for x <= 1");
        } else {
            prop_assert!(got >= 0.0, "fast_ln({x}) = {got} < 0 for x > 1");
        }
    }

    #[test]
    fn prop_fast_exp_and_ln_f32_full_positive_bits(
        x in -85.0_f32..=85.0,
        bits in 1_u32..0x7F80_0000_u32,
    ) {
        let ge = fast_exp_f32(x);
        let ee = x.exp();
        prop_assert!(ge.is_finite() && ge >= 0.0);
        if ee > 1.0e-35 {
            let rel = (ge - ee).abs() / ee;
            prop_assert!(rel < 4.0e-6, "fast_exp_f32({x}) rel={rel}");
        }

        let v = f32::from_bits(bits);
        let gl = fast_ln_f32(v);
        let el = v.ln();
        prop_assert!(gl.is_finite());
        let err = (gl - el).abs();
        prop_assert!(err < 1.5e-4, "fast_ln_f32({v:e}) got={gl}, exact={el}, err={err}");
        if v <= 1.0 {
            prop_assert!(gl <= 0.0);
        }
    }

    #[test]
    fn prop_simd_fast_exp_and_gtf_lane_consistency(
        xs in prop::array::uniform8(-95.0_f32..=95.0),
        ts in prop::array::uniform8(-0.5_f32..=1.5),
        scale in 0.01_f32..=5.0,
    ) {
        let exp_lanes = fast_exp_f32x8(f32x8::new(xs)).to_array();
        for i in 0..8 {
            let xc = xs[i].clamp(-87.0, 88.0);
            let exact = xc.exp();
            let rel = (exp_lanes[i] - exact).abs() / exact.max(1.0e-35);
            prop_assert!(rel < 1.0e-5, "lane {i}: got={}, exact={exact}", exp_lanes[i]);
        }

        let mut sorted_ts = ts;
        sorted_ts.sort_by(f32::total_cmp);
        let gtf_lanes = eval_gtf_f32x8(f32x8::new(sorted_ts), f32x8::splat(scale)).to_array();
        for i in 0..8 {
            let tc = sorted_ts[i].clamp(0.0, 1.0);
            let exact = scale * (tc.acos() - tc * (1.0 - tc * tc).max(0.0).sqrt());
            prop_assert!(gtf_lanes[i] >= 0.0);
            prop_assert!(
                (gtf_lanes[i] - exact).abs() <= 3.0e-4 * scale,
                "lane {i} t={tc}: got={}, exact={exact}",
                gtf_lanes[i]
            );
            if i + 1 < 8 {
                prop_assert!(
                    gtf_lanes[i] + 1.0e-5 * scale >= gtf_lanes[i + 1],
                    "GTF non-monotonic: {} < {}",
                    gtf_lanes[i],
                    gtf_lanes[i + 1]
                );
            }
        }
    }

    #[test]
    fn prop_simd_horiz_cylinder_exit_lands_on_surface(
        hx in 0.5_f32..=30.0,
        hy in 0.5_f32..=30.0,
        hz in 0.5_f32..=30.0,
        ux in -0.98_f32..=0.98,
        r_frac in 0.0_f32..=0.98,
        alpha in 0.0_f32..=std::f32::consts::TAU,
        cos_th in -1.0_f32..=1.0,
        phi in 0.0_f32..=std::f32::consts::TAU,
    ) {
        let px = ux * hx;
        let py = r_frac * alpha.cos() * hy;
        let pz = r_frac * alpha.sin() * hz;
        let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
        let dx = sin_th * phi.cos();
        let dy = sin_th * phi.sin();
        let dz = cos_th;

        let t = horiz_cylinder_exit_f32x8(
            f32x8::splat(px),
            f32x8::splat(py),
            f32x8::splat(pz),
            f32x8::splat(dx),
            f32x8::splat(dy),
            f32x8::splat(dz),
            f32x8::splat(hx),
            f32x8::splat(1.0 / hy),
            f32x8::splat(1.0 / hz),
        )
        .to_array()[0];

        prop_assert!(t.is_finite() && t > 0.0, "expected positive exit distance, got {t}");
        let ex = (px + dx * t).abs() / hx;
        let ey = (py + dy * t) / hy;
        let ez = (pz + dz * t) / hz;
        let er = (ey * ey + ez * ez).sqrt();
        let surf_norm = ex.max(er);
        prop_assert!(
            (surf_norm - 1.0).abs() < 2.0e-4,
            "exit point not on cylinder surface: ex={ex}, er={er}, t={t}"
        );
    }

    #[test]
    fn prop_photon_centroid_stays_within_convex_bounding_box(
        ox in -50.0_f64..=50.0,
        oy in -50.0_f64..=50.0,
        oz in -50.0_f64..=50.0,
        cos_th in -1.0_f64..=1.0,
        phi in 0.0_f64..=std::f64::consts::TAU,
        steps in prop::collection::vec((0.0_f64..=5.0, 0.0_f64..=200.0), 1..=12),
    ) {
        let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
        let dir = DVec3::new(sin_th * phi.cos(), sin_th * phi.sin(), cos_th);
        let mut p = Photon::new(DVec3::new(ox, oy, oz), dir, 511.0, 1.0);

        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut total_dep = 0.0;
        for (ds, dep) in steps {
            p.advance(ds);
            p.deposit_energy(dep);
            if dep > 0.0 {
                min_p = min_p.min(p.pos);
                max_p = max_p.max(p.pos);
                total_dep += dep;
            }
        }
        let c = p.interaction_centroid();
        prop_assert!(c.is_finite());
        prop_assert!((p.deposited_energy_kev - total_dep).abs() <= 1.0e-9 * total_dep.max(1.0));
        if total_dep > 0.0 {
            let eps = 1.0e-9;
            prop_assert!(
                c.x >= min_p.x - eps && c.x <= max_p.x + eps
                    && c.y >= min_p.y - eps && c.y <= max_p.y + eps
                    && c.z >= min_p.z - eps && c.z <= max_p.z + eps,
                "centroid {c:?} escaped convex hull [{min_p:?}, {max_p:?}]"
            );
        }
    }

    #[test]
    fn prop_energy_res_models_never_nan_or_negative(
        model_id in -2_i32..=7,
        a in -100.0_f64..=100.0,
        b in -100.0_f64..=100.0,
        c in -100.0_f64..=100.0,
        energy_kev in -10.0_f64..=4000.0,
        pct in -5.0_f64..=50.0,
        ref_kev in -10.0_f64..=1000.0,
    ) {
        let m = EnergyResModel { model_id, a, b, c };
        let fwhm = m.fwhm_kev(energy_kev, pct, ref_kev);
        prop_assert!(!fwhm.is_nan() && fwhm >= 0.0, "EnergyResModel {m:?} produced {fwhm}");
    }

    #[test]
    fn prop_rng_bounds_and_energy_window_resolution(
        seed in any::<u64>(),
        chunk in 0_u64..=64,
        hv in -1000.0_f64..=1000.0,
        w1 in -50.0_f64..=1000.0,
        w2 in -50.0_f64..=1000.0,
    ) {
        let master = XoshiroRng::from_seed_u64(seed);
        let mut rng = master.split_for_chunk(chunk);
        for _ in 0..16 {
            let u = rng.uniform();
            prop_assert!((0.0..1.0).contains(&u));
            let uf = rng.uniform_f32();
            prop_assert!((0.0..1.0).contains(&uf));
            let (u2, cx, sx) = rng.uniform_and_unit_circle();
            prop_assert!((0.0..1.0).contains(&u2));
            prop_assert!((cx * cx + sx * sx - 1.0).abs() < 1.0e-5);
            let (nx, ny) = rng.normal_pair();
            prop_assert!(nx.is_finite() && ny.is_finite());
        }

        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(1, hv);
        let _ = cfg.params.set(20, w1);
        let _ = cfg.params.set(21, w2);
        let (lo, hi) = cfg.params.resolved_energy_window_kev();
        prop_assert!(lo.is_finite() && hi.is_finite());
    }
}
