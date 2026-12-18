//! Property-based (`proptest`) suite for `simind-detector`:
//! Frey analytical GTF bounds & monotonicity, Monte Carlo 2D periodic lattice invariance,
//! Metzler 3D oblique knife-edge pinhole isotropy & monotonicity, and CZT Hecht / multi-anode invariants.

use glam::DVec3;
use proptest::prelude::*;
use simind_core::{IniConfig, Photon, SimConfig, XoshiroRng};
use simind_detector::{
    AnalyticalCollimator, CztDetector, MonteCarloCollimator, PinholeCollimator,
};
use simind_io::PhysicsDatabase;
use std::f64::consts::PI;
use std::sync::LazyLock;

static EMBEDDED_DB: LazyLock<Option<PhysicsDatabase>> =
    LazyLock::new(|| PhysicsDatabase::embedded().ok());

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 256,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    #[test]
    fn prop_analytical_collimator_gtf_bounds_monotonicity_and_normal_open_area(
        shape_idx in 0_usize..5,
        hole_x in 0.08_f64..=0.50,
        septa_x in 0.015_f64..=0.25,
        length in 1.5_f64..=6.5,
        t1 in 0.0_f64..=1.15,
        t2 in 0.0_f64..=1.15,
        phi in 0.0_f64..=std::f64::consts::TAU,
    ) {
        let shape_code = [-3.0_f64, 1.0, 2.0, 3.0, 4.0][shape_idx];
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(12, 20.0);
        let _ = cfg.params.set(46, hole_x);
        let _ = cfg.params.set(47, 0.0);
        let _ = cfg.params.set(48, septa_x);
        let _ = cfg.params.set(49, septa_x);
        let _ = cfg.params.set(52, length);
        let _ = cfg.params.set(54, shape_code);

        let col = AnalyticalCollimator::from_config(&cfg);
        let open_ratio =
            (PI * col.equiv_hole_radius_cm * col.equiv_hole_radius_cm) / col.unit_cell_area_cm2;
        prop_assert!(open_ratio > 0.0 && open_ratio <= 1.0 + 1.0e-9);

        // Normal-incidence transmission equals exact geometric open-area fraction
        let mut ph0 = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
        prop_assert!(col.transmit(&mut ph0));
        prop_assert!((ph0.weight - open_ratio).abs() < 2.0e-6);

        // Monotonic non-increasing in normalized polar slope t
        let (ta, tb) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        let ga = col.eval_gtf_from_t(ta);
        let gb = col.eval_gtf_from_t(tb);
        prop_assert!(ga >= gb - 1.0e-12, "GTF non-monotonic: g({ta})={ga} < g({tb})={gb}");
        prop_assert!(ga <= open_ratio + 1.0e-6 && gb >= 0.0);

        // Oblique ray inside acceptance cone vs outside
        let slope = ta / col.slope_to_t;
        let cos_th = (1.0 + slope * slope).sqrt().recip();
        let sin_th = slope * cos_th;
        let (sp, cp) = phi.sin_cos();
        let dir = DVec3::new(sin_th * cp, sin_th * sp, cos_th);
        let mut ph = Photon::new(DVec3::new(1.0, -0.5, 0.0), dir, 140.0, 1.0);
        let ok = col.transmit(&mut ph);
        if ta >= 1.0 {
            prop_assert!(!ok && ph.weight == 0.0);
        } else {
            prop_assert!(ok || ph.weight == 0.0);
            prop_assert!(ph.weight >= 0.0 && ph.weight <= open_ratio + 1.0e-6);
        }
    }

    #[test]
    fn prop_mc_collimator_lattice_periodicity_and_transport_conservation(
        seed in any::<u64>(),
        shape_idx in 0_usize..5,
        hole_x in 0.12_f64..=0.45,
        septa_x in 0.02_f64..=0.20,
        x in -30.0_f64..=30.0,
        y in -30.0_f64..=30.0,
        kx in -8_i32..=8,
        ky in -8_i32..=8,
        energy_kev in 60.0_f64..=600.0,
        dir_slope_x in -0.25_f64..=0.25,
        dir_slope_y in -0.25_f64..=0.25,
    ) {
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(12, 20.0);
        let _ = cfg.params.set(46, hole_x);
        let _ = cfg.params.set(48, septa_x);
        let _ = cfg.params.set(49, septa_x);
        let _ = cfg.params.set(52, 3.5);
        match shape_idx {
            0 => {
                let _ = cfg.params.set(54, 3.0);
            }
            1 => {
                let _ = cfg.params.set(54, -3.0);
            }
            2 => {
                let _ = cfg.params.set(54, 4.0);
            }
            3 => {
                let _ = cfg.params.set(54, 2.0);
            }
            _ => {
                // Staggered circular lattice
                let pitch = hole_x + septa_x;
                let _ = cfg.params.set(50, 0.5 * pitch);
                let _ = cfg.params.set(51, 0.5 * pitch * 3.0_f64.sqrt());
                let _ = cfg.params.set(54, 2.0);
            }
        }
        let _ = cfg.flags.set(6, true);
        let ini = IniConfig::default();
        let mc = MonteCarloCollimator::from_config(&cfg, &ini);

        // Origin (0, 0) is always centered on an open hole for every hole shape (`collim_1_` anint)
        prop_assert!(!mc.in_septa(0.0, 0.0));

        let x_shifted = x + f64::from(kx) * mc.pitch_x_cm;
        let y_shifted = y + f64::from(ky) * mc.pitch_y_cm;
        // Skip points lying within floating-point rounding of a hole boundary
        let eps = 1.0e-7;
        let same_nbhd = mc.in_septa(x + eps, y + eps) == mc.in_septa(x - eps, y - eps)
            && mc.in_septa(x + eps, y - eps) == mc.in_septa(x - eps, y + eps);
        if same_nbhd {
            prop_assert_eq!(
                mc.in_septa(x_shifted, y_shifted),
                mc.in_septa(x, y),
                "septa periodicity broken at ({}, {}) + ({}, {})*pitch",
                x,
                y,
                kx,
                ky
            );
        }

        if let Some(db) = EMBEDDED_DB.as_ref()
            && let Ok(pb) = db.material("pb_sb2")
        {
            let mut rng = XoshiroRng::from_seed_u64(seed);
            let dir = DVec3::new(dir_slope_x, dir_slope_y, 1.0).normalize();
            let mut ph = Photon::new(DVec3::new(x * 0.1, y * 0.1, 0.0), dir, energy_kev, 2.5);
            if mc.transmit(&mut ph, &pb, &mut rng) {
                prop_assert!((ph.pos.z - mc.z_detector_cm).abs() < 1.0e-9);
                prop_assert!(ph.energy_kev > 0.0 && ph.energy_kev <= energy_kev + 1.0e-9);
                prop_assert!((ph.weight - 2.5).abs() < 1.0e-12);
                prop_assert!((0..=2).contains(&ph.collimator_flag));
            }
        }
    }

    #[test]
    fn prop_pinhole_metzler_knife_edge_chord_isotropy_and_monotonicity(
        r_ap in 0.05_f64..=0.50,
        half_cone_deg in 15.0_f64..=65.0,
        dr1 in 0.002_f64..=0.25,
        dr_extra in 0.002_f64..=0.25,
        theta_frac in 0.0_f64..=0.92,
        impact_phi in 0.0_f64..=std::f64::consts::TAU,
        dir_phi in 0.0_f64..=std::f64::consts::TAU,
        rot_psi in 0.0_f64..=std::f64::consts::TAU,
    ) {
        let half_cone_rad = half_cone_deg.to_radians();
        let ph = PinholeCollimator {
            z_aperture_cm: 12.0,
            z_detector_cm: 28.0,
            aperture_radius_cm: r_ap,
            half_cone_rad,
            offset_xy_cm: [0.0, 0.0],
            knife_edge_penetration: true,
        };

        let theta = theta_frac * half_cone_rad;
        let (st, ct) = theta.sin_cos();
        let (sdp, cdp) = dir_phi.sin_cos();
        let dir = DVec3::new(st * cdp, st * sdp, ct);

        // Inside aperture radius -> 0 chord
        let (sip, cip) = impact_phi.sin_cos();
        let r_in = 0.85 * r_ap;
        prop_assert_eq!(
            ph.metzler_knife_edge_chord(r_in * cip, r_in * sip, dir),
            Some(0.0)
        );

        // Outside aperture radius: strictly positive, strictly increasing with radial overshoot,
        // and strictly SO(2) invariant under joint azimuthal rotation by `rot_psi`!
        let r1 = r_ap + dr1;
        let r2 = r1 + dr_extra;
        let c1 = ph.metzler_knife_edge_chord(r1 * cip, r1 * sip, dir);
        let c2 = ph.metzler_knife_edge_chord(r2 * cip, r2 * sip, dir);
        prop_assert!(c1.is_some() && c2.is_some());
        if let (Some(l1), Some(l2)) = (c1, c2) {
            prop_assert!(l1 > 0.0 && l2 > l1, "expected 0 < l1 ({l1}) < l2 ({l2})");

            let (sr, cr) = rot_psi.sin_cos();
            let x1 = r1 * cip;
            let y1 = r1 * sip;
            let x_rot = x1 * cr - y1 * sr;
            let y_rot = x1 * sr + y1 * cr;
            let dir_rot = DVec3::new(
                dir.x * cr - dir.y * sr,
                dir.x * sr + dir.y * cr,
                dir.z,
            );
            let c_rot = ph.metzler_knife_edge_chord(x_rot, y_rot, dir_rot);
            prop_assert!(c_rot.is_some());
            if let Some(lr) = c_rot {
                prop_assert!(
                    (lr - l1).abs() <= 1.0e-10 * l1.max(1.0),
                    "SO(2) isotropy violated: {lr} vs {l1}"
                );
            }
        }
    }

    #[test]
    fn prop_czt_hecht_bounds_and_multi_pixel_charge_conservation(
        seed in any::<u64>(),
        thickness in 0.2_f64..=1.5,
        lambda_e in 0.5_f64..=20.0,
        lambda_h in 0.05_f64..=5.0,
        depth_frac in 0.0_f64..=1.0,
        cloud_sigma in 0.005_f64..=0.08,
        x0 in -4.0_f64..=4.0,
        y0 in -4.0_f64..=4.0,
    ) {
        let mut czt = CztDetector {
            z_front_cm: 20.0,
            thickness_z_cm: thickness,
            half_length_x_cm: 10.0,
            half_width_y_cm: 10.0,
            pixel_pitch_cm: 0.246,
            electron_mpath_cm: lambda_e,
            hole_mpath_cm: lambda_h,
            cie_grid: None,
            fwhm_electronic_kev: 0.0,
            cloud_sigma_cm: cloud_sigma,
            multi_pixel_readout: false,
            simulate_resolution: false,
            simulate_xrays: false,
            cutoff_kev: 0.0,
            exclude_mask: 0,
        };

        let z = depth_frac * thickness;
        let cce = czt.hecht_cce(z);
        prop_assert!((0.0..=1.0).contains(&cce));

        let cce_cathode = czt.hecht_cce(0.0);
        let expected_cathode = ((lambda_e / thickness) * (1.0 - (-thickness / lambda_e).exp())).clamp(0.0, 1.0);
        prop_assert!((cce_cathode - expected_cathode).abs() < 1.0e-12);

        if let Some(db) = EMBEDDED_DB.as_ref()
            && let Ok(tbl) = db.material("czt")
        {
            let mut rng_single = XoshiroRng::from_seed_u64(seed);
            let mut ph_single = Photon::new(DVec3::new(x0, y0, 20.0), DVec3::Z, 140.0, 1.0);
            let single_out = czt.transport(&mut ph_single, &tbl, &mut rng_single);

            czt.multi_pixel_readout = true;
            let mut rng_multi = XoshiroRng::from_seed_u64(seed);
            let mut ph_multi = Photon::new(DVec3::new(x0, y0, 20.0), DVec3::Z, 140.0, 1.0);
            let mut pads = Vec::new();
            czt.transport_pixels(&mut ph_multi, &tbl, &mut pads, &mut rng_multi);

            match single_out {
                None => prop_assert!(pads.is_empty()),
                Some(s) => {
                    let sum_pads: f64 = pads.iter().map(|p| p.detected_energy_kev).sum();
                    // Each untriggered pad below the 0.05 keV noise discriminator can clip at most 0.05 keV;
                    // summed charge across triggered pads cannot exceed total induced charge and loses < 1.5 keV.
                    prop_assert!(
                        sum_pads <= s.detected_energy_kev + 1.0e-6
                            && s.detected_energy_kev - sum_pads < 1.5,
                        "CZT charge mismatch: single={} vs multi_sum={sum_pads} ({} pads)",
                        s.detected_energy_kev,
                        pads.len()
                    );
                }
            }
        }
    }
}
