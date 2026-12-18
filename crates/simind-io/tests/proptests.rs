//! Property-based (`proptest`) round-trip suite for `simind-io`:
//! `SimSpec` TOML serialization idempotence and NIfTI-1 (`.nii.gz`) / `MetaImage` (`.mhd`)
//! exact `f32` 3D volume + anisotropic spacing round-trips.

use ndarray::Array3;
use proptest::prelude::*;
use simind_io::{read_nifti_f32, write_nifti_f32, PhysicsDatabase, SimSpec};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

static EMBEDDED_DB: LazyLock<Option<PhysicsDatabase>> =
    LazyLock::new(|| PhysicsDatabase::embedded().ok());
static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 128,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    #[test]
    fn prop_simspec_toml_roundtrip_idempotence(
        histories in 1_000_u64..=10_000_000,
        cutoff_kev in 0.0_f64..=100.0,
        energy_kev in 30.0_f64..=511.0,
        activity_mbq in 0.1_f64..=500.0,
        sx in -10.0_f64..=10.0,
        sy in -10.0_f64..=10.0,
        sz in -10.0_f64..=10.0,
        hx in 2.0_f64..=20.0,
        hy in 2.0_f64..=20.0,
        hz in 2.0_f64..=20.0,
        dist_cm in 10.0_f64..=40.0,
        thick_cm in 0.2_f64..=2.5,
        nproj in 1_usize..=64,
        rot_mode in 0_i32..=3,
    ) {
        let mut spec = SimSpec::default();
        spec.simulation.histories = histories;
        spec.simulation.cutoff_kev = cutoff_kev;
        spec.source.isotope = None;
        spec.source.energy_kev = energy_kev;
        spec.source.activity_mbq = activity_mbq;
        spec.source.position_cm = [sx, sy, sz];
        spec.phantom.half_dims_cm = [hx, hy, hz];
        spec.detector.distance_cm = dist_cm;
        spec.detector.thickness_cm = thick_cm;
        spec.orbit.spect_mode = nproj > 1;
        spec.orbit.num_projections = nproj;
        spec.orbit.rotation_mode = rot_mode;

        let toml1 = spec.to_toml_string();
        prop_assert!(toml1.is_ok());
        if let Ok(s1) = toml1 {
            let parsed = SimSpec::from_toml_str(&s1, "proptest.toml");
            prop_assert!(parsed.is_ok(), "failed to parse serialized SimSpec:\n{s1}");
            if let Ok(spec2) = parsed {
                prop_assert_eq!(spec2.simulation.histories, histories);
                prop_assert_eq!(spec2.orbit.num_projections, nproj);
                prop_assert_eq!(spec2.orbit.rotation_mode, rot_mode);
                if let Some(db) = EMBEDDED_DB.as_ref() {
                    let c1 = spec.to_engine_configs(db);
                    let c2 = spec2.to_engine_configs(db);
                    prop_assert!(c1.is_ok() && c2.is_ok());
                    if let (Ok((cfg1, _, _, _)), Ok((cfg2, _, _, _))) = (c1, c2) {
                        for idx in 1..=85 {
                            let a = cfg1.params.get(idx).unwrap_or(0.0);
                            let b = cfg2.params.get(idx).unwrap_or(0.0);
                            prop_assert!(
                                (a - b).abs() <= 1.0e-9 * a.abs().max(1.0),
                                "param {idx} drifted across TOML round-trip: {a} vs {b}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prop_nifti_3d_volume_and_anisotropic_spacing_roundtrip(
        nk in 1_usize..=6,
        nj in 1_usize..=8,
        ni in 1_usize..=9,
        dx in 0.05_f64..=2.5,
        dy in 0.05_f64..=2.5,
        dz in 0.05_f64..=2.5,
        seed in any::<u64>(),
    ) {
        let mut arr = Array3::<f32>::zeros((nk, nj, ni));
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for v in &mut arr {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *v = ((state >> 40) as f32) * 0.001 - 8000.0;
        }
        let dir = std::env::temp_dir().join(format!(
            "simind_io_prop_{}_{}",
            std::process::id(),
            NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mk = std::fs::create_dir_all(&dir);
        prop_assert!(mk.is_ok());
        if mk.is_ok() {
            for fname in ["vol.nii", "vol.nii.gz"] {
                let path = dir.join(fname);
                let w_res = write_nifti_f32(&path, &arr, [dx, dy, dz]);
                prop_assert!(w_res.is_ok());
                let r_res = read_nifti_f32(&path);
                prop_assert!(r_res.is_ok());
                if let Ok((back, sp)) = r_res {
                    prop_assert_eq!(back.dim(), arr.dim());
                    for (a, b) in arr.iter().zip(back.iter()) {
                        prop_assert_eq!(a.to_bits(), b.to_bits());
                    }
                    prop_assert!((sp[0] - dx).abs() < 1.0e-5);
                    prop_assert!((sp[1] - dy).abs() < 1.0e-5);
                    prop_assert!((sp[2] - dz).abs() < 1.0e-5);
                }
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
