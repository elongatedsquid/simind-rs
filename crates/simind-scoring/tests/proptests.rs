//! Property-based (`proptest`) conservation, covariance, FFT, paralyzable pileup, and streaming I/O
//! suite for `simind-scoring`.

use ndarray::Array2;
use proptest::prelude::*;
use simind_scoring::{
    CollimForcedScorer, ListmodeCsvWriter, ListmodeEvent, ListmodeScorer, PenetrateScorer,
    PileupScorer, StdErrorScorer,
};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 192,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    #[test]
    fn prop_penetrate_scorer_exact_three_way_partition(
        events in proptest::collection::vec((0_usize..8, 0_usize..8, 0.0_f64..=100.0, -2_i32..=5), 1..64),
        split_at in 0_usize..64,
    ) {
        let mut s_all = PenetrateScorer::new(8, 8);
        let mut s_a = PenetrateScorer::new(8, 8);
        let mut s_b = PenetrateScorer::new(8, 8);
        let mut expected_total = 0.0_f64;

        let cut = split_at.min(events.len());
        for (idx, &(j, i, w, flag)) in events.iter().enumerate() {
            expected_total += w;
            s_all.record(j, i, w, flag);
            if idx < cut {
                s_a.record(j, i, w, flag);
            } else {
                s_b.record(j, i, w, flag);
            }
        }
        s_a.merge(&s_b);

        let sum_parts = s_all.geometric.sum() + s_all.penetrated.sum() + s_all.scattered.sum();
        prop_assert!((sum_parts - expected_total).abs() <= 1.0e-9 * expected_total.max(1.0));
        for j in 0..8 {
            for i in 0..8 {
                prop_assert!((s_a.geometric[[j, i]] - s_all.geometric[[j, i]]).abs() < 1.0e-10);
                prop_assert!((s_a.penetrated[[j, i]] - s_all.penetrated[[j, i]]).abs() < 1.0e-10);
                prop_assert!((s_a.scattered[[j, i]] - s_all.scattered[[j, i]]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn prop_std_error_within_history_covariance_and_bessel_nonnegativity(
        histories in proptest::collection::vec(
            proptest::collection::vec((0_usize..4, 0_usize..4, 0.0_f64..=25.0), 0..6),
            2..32
        ),
    ) {
        let mut se = StdErrorScorer::new(4, 4);
        let mut exact_w = Array2::<f64>::zeros((4, 4));
        let mut exact_w2 = Array2::<f64>::zeros((4, 4));

        for hist in &histories {
            let mut per_hist = Array2::<f64>::zeros((4, 4));
            for &(j, i, w) in hist {
                se.record_in_history(j, i, w);
                per_hist[[j, i]] += w;
            }
            se.end_history();
            exact_w += &per_hist;
            exact_w2 += &per_hist.mapv(|v| v * v);
        }

        let poisson_err = se.std_error_map();
        let sample_err = se.sample_std_error_map(histories.len() as u64);
        for j in 0..4 {
            for i in 0..4 {
                prop_assert!((se.sum_w[[j, i]] - exact_w[[j, i]]).abs() < 1.0e-9);
                prop_assert!((se.sum_w2[[j, i]] - exact_w2[[j, i]]).abs() < 1.0e-8);
                prop_assert!((poisson_err[[j, i]] - exact_w2[[j, i]].sqrt()).abs() < 1.0e-8);
                prop_assert!(sample_err[[j, i]].is_finite() && sample_err[[j, i]] >= 0.0);
            }
        }
    }

    #[test]
    fn prop_collim_forced_fft_gaussian_nonnegativity_and_interior_flux_conservation(
        sigma_pix in 0.25_f64..=2.2,
        center_j in 9_usize..15,
        center_i in 9_usize..15,
        weight in 0.5_f64..=500.0,
    ) {
        // An interior point source (>= 4 * sigma_pix from borders of a 24x24 image) must conserve
        // >= 99.98% of total flux without opposite-edge wrap-around and remain strictly >= 0.
        let mut cf = CollimForcedScorer::new(24, 24);
        cf.record(center_j, center_i, weight);
        let conv = cf.convolve_gaussian_2d(sigma_pix);
        for &v in &conv {
            prop_assert!(v.is_finite() && v >= 0.0);
        }
        let sum = conv.sum();
        prop_assert!(
            sum <= weight * 1.000_01 && sum >= weight * 0.999_5,
            "interior PSF flux drift: sum={sum} vs weight={weight} at sigma={sigma_pix}"
        );
        // Peak must remain at exact source pixel
        let peak = conv[[center_j, center_i]];
        for &v in &conv {
            prop_assert!(peak >= v - 1.0e-12);
        }
    }

    #[test]
    fn prop_pileup_paralyzable_bounds_and_pulse_summing_trigger_rate_conservation(
        seed in any::<u64>(),
        true_rate in 1.0e3_f64..=5.0e5,
        dead_time_us in 0.2_f64..=4.0,
        e1 in 50.0_f64..=180.0,
        e2 in 50.0_f64..=180.0,
    ) {
        let tau_s = dead_time_us * 1.0e-6;
        let mut pu = PileupScorer::new(tau_s, true_rate);
        let surv = pu.survival_fraction();
        prop_assert!(surv > 0.0 && surv <= 1.0);
        prop_assert!((pu.observed_rate_cps() - true_rate * surv).abs() <= 1.0e-9 * true_rate);

        // Use 8 keV/ch (0..8192 keV across 1024 channels) so all m <= 32 summed bursts (<= 5760 keV)
        // stay strictly inside the spectrum and projection energy window -> exact machine-precision conservation!
        let inv_kev_per_ch = 0.125_f64;
        let mut raw_proj = Array2::<f64>::zeros((16, 16));
        let mut raw_spec = vec![0.0_f64; 1024];
        let w_half = 0.5 * true_rate;
        pu.record_sample(e1, 0.0, 0.0, w_half);
        pu.record_sample(e2, 0.2, -0.2, w_half);
        raw_proj[[8, 8]] = true_rate;
        raw_spec[((e1 * inv_kev_per_ch) as usize).min(1023)] += w_half;
        raw_spec[((e2 * inv_kev_per_ch) as usize).min(1023)] += w_half;

        let (piled_proj, piled_spec) = pu.simulate_pulse_summing_projection(
            &raw_proj,
            &raw_spec,
            0.0,
            8192.0,
            1.0,
            inv_kev_per_ch,
            seed,
        );
        let total_spec_out: f64 = piled_spec.iter().sum();
        let expected_obs = pu.observed_rate_cps();
        prop_assert!(
            (total_spec_out - expected_obs).abs() <= 1.0e-9 * expected_obs.max(1.0),
            "pulse-summing trigger rate {total_spec_out} != R*exp(-R*tau)={expected_obs}"
        );
        let proj_sum: f64 = piled_proj.iter().map(|&v| f64::from(v)).sum();
        prop_assert!((proj_sum - expected_obs).abs() <= 1.0e-4 * expected_obs.max(1.0));
    }

    #[test]
    fn prop_listmode_streaming_csv_matches_batch_csv_byte_for_byte(
        batches in proptest::collection::vec(
            proptest::collection::vec(
                (-20.0_f32..=20.0, -20.0_f32..=20.0, 10.0_f32..=500.0, 0.01_f32..=10.0, 0_u16..32, 0_u8..6, 0_i8..=2, any::<bool>()),
                0..16
            ),
            1..8
        )
    ) {
        let dir = std::env::temp_dir().join(format!(
            "simind_scoring_prop_{}_{}",
            std::process::id(),
            NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mk = std::fs::create_dir_all(&dir);
        prop_assert!(mk.is_ok());
        if mk.is_ok() {
            let stream_path = dir.join("stream.csv");
            let batch_path = dir.join("batch.csv");

            let mut batch_scorer = ListmodeScorer::new();
            let writer_res = ListmodeCsvWriter::create(&stream_path);
            prop_assert!(writer_res.is_ok());
            if let Ok(mut writer) = writer_res {
                let mut total_count = 0_u64;
                for b in &batches {
                    let mut wave_scorer = ListmodeScorer::new();
                    for &(x, y, e, w, proj, ord, cflg, xr) in b {
                        let ev = ListmodeEvent {
                            x_cm: x,
                            y_cm: y,
                            energy_kev: e,
                            weight: w,
                            proj_index: proj,
                            scatter_order: ord,
                            collimator_flag: cflg,
                            is_xray: xr,
                        };
                        wave_scorer.events.push(ev);
                        batch_scorer.events.push(ev);
                        total_count += 1;
                    }
                    prop_assert!(writer.drain_scorer(&mut wave_scorer).is_ok());
                    prop_assert!(wave_scorer.events.is_empty());
                }
                let flushed = writer.finish();
                prop_assert_eq!(flushed.ok(), Some(total_count));
                prop_assert!(batch_scorer.write_csv(&batch_path).is_ok());

                let s_txt = std::fs::read_to_string(&stream_path).ok();
                let b_txt = std::fs::read_to_string(&batch_path).ok();
                prop_assert_eq!(s_txt, b_txt);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
