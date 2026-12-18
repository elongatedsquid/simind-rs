//! Property-based (`proptest`) mathematical, geometric, and physical conservation suite
//! for `simind-physics`: SO(3) rotations, ray-surface chords, Klein-Nishina & Rayleigh
//! 4*pi angular PDF unit normalizations, and 3D Amanatides-Woo / macro-voxel DDA inverse identities.

use glam::{DVec3, Vec3};
use ndarray::Array3;
use proptest::prelude::*;
use simind_core::{PhantomType, SimConfig, XoshiroRng};
use simind_io::PhysicsDatabase;
use simind_physics::{
    compton_scatter, forced_compton_weight, forced_compton_weight_f32,
    forced_rayleigh_weight_physical, kn_inv_4pi_lut, pair_production_photon, path_to_box,
    rotate_direction_trig, rotate_direction_trig_f32, AnalyticalPhantom, VoxelPhantom,
    ELECTRON_REST_MASS_KEV,
};
use std::sync::LazyLock;

static EMBEDDED_DB: LazyLock<Option<PhysicsDatabase>> =
    LazyLock::new(|| PhysicsDatabase::embedded().ok());

fn unit_vec_from_angles(cos_th: f64, phi: f64) -> DVec3 {
    let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
    let (sp, cp) = phi.sin_cos();
    DVec3::new(sin_th * cp, sin_th * sp, cos_th)
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 256,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    #[test]
    fn prop_so3_rotation_preserves_unit_norm_and_exact_scattering_cosine(
        dir_cos in -1.0_f64..=1.0,
        dir_phi in 0.0_f64..=std::f64::consts::TAU,
        scat_cos in -1.0_f64..=1.0,
        scat_phi in 0.0_f64..=std::f64::consts::TAU,
    ) {
        let dir = unit_vec_from_angles(dir_cos, dir_phi);
        let (sp, cp) = scat_phi.sin_cos();
        let out = rotate_direction_trig(dir, scat_cos, cp, sp);

        prop_assert!(
            (out.length() - 1.0).abs() < 1.0e-11,
            "f64 norm drift: len={} for dir={dir:?}",
            out.length()
        );
        prop_assert!(
            (dir.dot(out) - scat_cos).abs() < 1.0e-11,
            "f64 deflection cosine mismatch: got {}, expected {scat_cos}",
            dir.dot(out)
        );

        let dir32 = Vec3::new(dir.x as f32, dir.y as f32, dir.z as f32).normalize();
        let out32 = rotate_direction_trig_f32(dir32, scat_cos as f32, cp as f32, sp as f32);
        prop_assert!((out32.length() - 1.0).abs() < 2.0e-5);
        prop_assert!((dir32.dot(out32) - (scat_cos as f32)).abs() < 5.0e-5);
    }

    #[test]
    fn prop_all_analytical_phantoms_satisfy_semigroup_and_exterior_chord_identities(
        kind_code in 1_i32..=4,
        hx in 0.5_f64..=25.0,
        hy in 0.5_f64..=25.0,
        hz in 0.5_f64..=25.0,
        fx in -0.92_f64..=0.92,
        fy in -0.92_f64..=0.92,
        fz in -0.92_f64..=0.92,
        dir_cos in -1.0_f64..=1.0,
        dir_phi in 0.0_f64..=std::f64::consts::TAU,
        step_frac in 0.05_f64..=0.95,
        ext_backoff in 0.2_f64..=20.0,
    ) {
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(5, hx);
        let _ = cfg.params.set(6, hy);
        let _ = cfg.params.set(7, hz);
        let _ = cfg.params.set(14, f64::from(kind_code));
        let ph = AnalyticalPhantom::from_config(&cfg);

        // Scale (fx, fy, fz) so `pos` is strictly inside even for Ellipsoid / Cylinders
        let scale = match ph.kind {
            PhantomType::Ellipsoid => 0.55,
            PhantomType::HorizontalCylinder | PhantomType::VerticalCylinder => 0.68,
            _ => 1.0,
        };
        let pos = DVec3::new(fx * hx * scale, fy * hy * scale, fz * hz * scale);
        prop_assert!(ph.contains(pos));

        let dir = unit_vec_from_angles(dir_cos, dir_phi);
        let t_fwd = ph.path_to_exit(pos, dir);
        let t_bwd = ph.path_to_exit(pos, -dir);
        prop_assert!(t_fwd > 0.0 && t_bwd > 0.0);

        // Boundary bracket invariant
        prop_assert!(ph.contains(pos + dir * (t_fwd * 0.999_99)));
        prop_assert!(!ph.contains(pos + dir * (t_fwd + 1.0e-5)));

        // Ray semigroup additivity: advancing by `step_frac * t_fwd` leaves `(1 - step_frac) * t_fwd`
        let mid = pos + dir * (step_frac * t_fwd);
        let t_rem = ph.path_to_exit(mid, dir);
        prop_assert!(
            (t_rem - (1.0 - step_frac) * t_fwd).abs() < 1.0e-8 * t_fwd.max(1.0),
            "kind={:?}: t_rem={t_rem} vs expected {}",
            ph.kind,
            (1.0 - step_frac) * t_fwd
        );

        // Exterior ray_entry_and_chord exact chord reconstruction
        let p_ext = pos - dir * (t_bwd + ext_backoff);
        prop_assert!(!ph.contains(p_ext));
        let hit = ph.ray_entry_and_chord(p_ext, dir);
        prop_assert!(hit.is_some(), "exterior ray missed {:?} from {p_ext:?} -> {dir:?}", ph.kind);
        if let Some((t_enter, chord)) = hit {
            let expected_enter = ext_backoff;
            let expected_chord = t_bwd + t_fwd;
            prop_assert!(
                (t_enter - expected_enter).abs() < 1.0e-7 * expected_enter.max(1.0),
                "t_enter={t_enter} vs expected {expected_enter}"
            );
            prop_assert!(
                (chord - expected_chord).abs() < 1.0e-7 * expected_chord.max(1.0),
                "chord={chord} vs expected {expected_chord}"
            );
        }
    }

    #[test]
    fn prop_forced_compton_and_rayleigh_4pi_angular_pdfs_integrate_to_unity(
        energy_kev in 5.0_f64..=3600.0,
        mat_idx in 0_usize..8,
    ) {
        const N: usize = 512;
        let lut = kn_inv_4pi_lut();
        // Midpoint quadrature over [-1, 1] with N = 512 bins
        let dmu = 2.0 / (N as f64);
        let mut sum_kn64 = 0.0;
        let mut sum_kn32 = 0.0;
        let alpha = energy_kev / ELECTRON_REST_MASS_KEV;
        let e_min = energy_kev / (1.0 + 2.0 * alpha);

        for i in 0..N {
            let mu = -1.0 + ((i as f64) + 0.5) * dmu;
            let (e64, w64) = forced_compton_weight(energy_kev, mu);
            let (e32, w32) = forced_compton_weight_f32(energy_kev as f32, mu as f32, lut);
            prop_assert!(w64 >= 0.0 && w32 >= 0.0);
            prop_assert!(e64 >= e_min - 1.0e-7 && e64 <= energy_kev + 1.0e-7);
            prop_assert!((f64::from(e32) - e64).abs() <= 2.0e-4 * energy_kev);
            sum_kn64 += w64;
            sum_kn32 += f64::from(w32);
        }
        let int_kn64 = 0.5 * dmu * sum_kn64;
        let int_kn32 = 0.5 * dmu * sum_kn32;
        prop_assert!(
            (int_kn64 - 1.0).abs() < 5.0e-4,
            "forced_compton_weight({energy_kev}) integral = {int_kn64}"
        );
        prop_assert!(
            (int_kn32 - 1.0).abs() < 1.5e-3,
            "forced_compton_weight_f32({energy_kev}) integral = {int_kn32}"
        );

        if let Some(db) = EMBEDDED_DB.as_ref() {
            let mats = ["h2o", "bone", "al", "nai", "bgo", "pb_sb2", "czt", "pmt"];
            if let Ok(tbl) = db.material(mats[mat_idx]) {
                // Split x-quadrature at x_split = min(4.0, x_max) so the sharp low-x atomic
                // form-factor peak (x < 4 A^-1) has dx <= 0.008 A^-1 even at E = 3600 keV (x_max = 290).
                let x_max = energy_kev / 12.398_419_84;
                let inv_xmax2 = (x_max * x_max).recip();
                let x_split = x_max.min(4.0);
                let mut int_ray = 0.0;
                for (xa, xb) in [(0.0, x_split), (x_split, x_max)] {
                    if xb > xa {
                        let nr = 512_usize;
                        let dx = (xb - xa) / (nr as f64);
                        let mut seg = 0.0;
                        for i in 0..nr {
                            let x = xa + ((i as f64) + 0.5) * dx;
                            let mu = (1.0 - 2.0 * x * x * inv_xmax2).clamp(-1.0, 1.0);
                            let wr = forced_rayleigh_weight_physical(energy_kev, mu, &tbl);
                            prop_assert!(wr >= 0.0 && wr.is_finite());
                            seg += x * wr;
                        }
                        int_ray += 2.0 * inv_xmax2 * dx * seg;
                    }
                }
                prop_assert!(
                    (int_ray - 1.0).abs() < 1.0e-3,
                    "forced_rayleigh_weight_physical({energy_kev}, {}) integral = {int_ray}",
                    mats[mat_idx]
                );
            }
        }
    }

    #[test]
    fn prop_compton_and_pair_production_kinematic_bounds(
        seed in any::<u64>(),
        energy_kev in 1.0_f64..=3800.0,
    ) {
        let mut rng = XoshiroRng::from_seed_u64(seed);
        if let Some(db) = EMBEDDED_DB.as_ref()
            && let Ok(tbl) = db.material("pb_sb2")
        {
            let (cos_t, new_e) = compton_scatter(energy_kev, &tbl, &mut rng);
            let alpha = energy_kev / ELECTRON_REST_MASS_KEV;
            let expected_e = energy_kev / (1.0 + alpha * (1.0 - cos_t));
            prop_assert!((-1.0..=1.0).contains(&cos_t));
            prop_assert!(
                (new_e - expected_e).abs() <= 1.0e-9 * energy_kev,
                "Compton energy {new_e} != {expected_e} at E={energy_kev}, cos_t={cos_t}"
            );
        }

        let (dep_kin, dir1) = pair_production_photon(energy_kev, &mut rng);
        let expected_kin = (energy_kev - 2.0 * ELECTRON_REST_MASS_KEV).max(0.0);
        prop_assert!((dep_kin - expected_kin).abs() < 1.0e-9);
        // `sample_isotropic` uses the 4096-entry f32 `UNIT_CIRCLE_LUT`, so unit-norm holds to f32 precision
        prop_assert!((dir1.length() - 1.0).abs() < 2.0e-5);
    }

    #[test]
    fn prop_voxel_dda_matches_analytical_box_and_satisfies_step_inverse_identity(
        seed in any::<u64>(),
        vx in 0.2_f64..=1.5,
        vy in 0.2_f64..=1.5,
        vz in 0.2_f64..=1.5,
        rho_uni in 0.2_f32..=2.0,
        fx in -0.85_f64..=0.85,
        fy in -0.85_f64..=0.85,
        fz in -0.85_f64..=0.85,
        dir_cos in -1.0_f64..=1.0,
        dir_phi in 0.0_f64..=std::f64::consts::TAU,
        energy_kev in 30.0_f64..=511.0,
        tau_frac in 0.05_f64..=0.92,
    ) {
        if let Some(db) = EMBEDDED_DB.as_ref()
            && let (Ok(h2o), Ok(bone)) = (db.material("h2o"), db.material("bone"))
        {
            // 1. Uniform density 12x10x14 grid (crosses 8x8x8 macro-voxel boundaries!) must equal analytical box optical depth
            let uni_arr = Array3::<f32>::from_elem((12, 10, 14), rho_uni);
            let uni_vp = VoxelPhantom::new(uni_arr, DVec3::new(vx, vy, vz), 99.0, 0.2);
            let pos = DVec3::new(
                fx * uni_vp.half_dims_cm.x,
                fy * uni_vp.half_dims_cm.y,
                fz * uni_vp.half_dims_cm.z,
            );
            let dir = unit_vec_from_angles(dir_cos, dir_phi);
            let tau_dda = uni_vp.optical_depth_to_exit(pos, dir, energy_kev, &h2o, None, 0, 0);
            let mu_h2o = h2o.lookup(energy_kev, 0).total;
            let d_box = path_to_box(pos, dir, uni_vp.half_dims_cm);
            let tau_exact = (f64::from(rho_uni) / h2o.density_g_cm3) * mu_h2o * d_box;
            prop_assert!(
                (tau_dda - tau_exact).abs() <= 2.0e-5 * tau_exact.max(1.0),
                "uniform DDA tau={tau_dda} != box tau={tau_exact}"
            );

            // 2. Heterogeneous air + tissue + bone volume: step_by_optical_depth inverse identity
            let mut rng = XoshiroRng::from_seed_u64(seed);
            let mut het = Array3::<f32>::zeros((12, 10, 14));
            for v in &mut het {
                let r = simind_core::SimRng::uniform_f32(&mut rng);
                *v = if r < 0.35 {
                    0.0 // empty air blocks exercising macro-voxel skipping
                } else if r < 0.75 {
                    0.8 + 0.3 * r // soft tissue
                } else {
                    1.3 + 0.7 * r // bone (> 1.17 threshold)
                };
            }
            let het_vp = VoxelPhantom::new(het, DVec3::new(vx, vy, vz), 1.17, 0.2);
            let tau_total = het_vp.optical_depth_to_exit(
                pos,
                dir,
                energy_kev,
                &h2o,
                Some(&bone),
                0,
                0,
            );
            if tau_total > 1.0e-3 {
                let target_tau = tau_frac * tau_total;
                let stepped = het_vp.step_by_optical_depth(
                    pos,
                    dir,
                    target_tau,
                    energy_kev,
                    &h2o,
                    Some(&bone),
                    0,
                    0,
                );
                prop_assert!(stepped.is_some(), "step_by_optical_depth returned None for target {target_tau} < {tau_total}");
                if let Some((hit_pos, _is_bone)) = stepped {
                    let tau_rem = het_vp.optical_depth_to_exit(
                        hit_pos,
                        dir,
                        energy_kev,
                        &h2o,
                        Some(&bone),
                        0,
                        0,
                    );
                    let traversed = tau_total - tau_rem;
                    prop_assert!(
                        (traversed - target_tau).abs() <= 1.0e-4 * tau_total.max(1.0),
                        "heterogeneous DDA step traversed {traversed} != target {target_tau} (total {tau_total})"
                    );
                }
            }
        }
    }
}
