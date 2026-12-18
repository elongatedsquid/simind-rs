//! Comprehensive engine invariant and branch-coverage tests across all source models,
//! detector backends, extra scoring pipelines, and degenerate/cutoff regimes.

use glam::DVec3;
use ndarray::Array3;
use simind_core::{CrossSectionSample, EnergyResModel};
use simind_detector::{Collimator, CztDetector, ScintillationDetector};
use simind_engine::{
    run_simulation, run_simulation_streaming, ExtraScoringConfig, PhantomModel, RunOptions,
    SimulationContext, SourceModel,
};
use simind_io::{PhysicsDatabase, Result, SimSpec};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, MyocardSource, SpectOrbit,
    TransmissionSource, VoxelPhantom,
};
use simind_scoring::ListmodeCsvWriter;
use std::sync::Arc;

#[test]
fn extra_scorers_myocard_transmission_cover_and_czt_conservation_invariants() -> Result<()> {
    let db = PhysicsDatabase::embedded()?;
    let mut spec = SimSpec::default();
    spec.collimator.mode = "monte_carlo".to_owned();
    spec.orbit.spect_mode = true;
    spec.orbit.num_projections = 2;
    spec.detector.cover_material = Some("al".to_owned());
    spec.detector.cover_thickness_cm = 0.2;
    spec.simulation.cutoff_kev = 135.0; // forces post-Compton cutoff rejection in scatter loop
    let (mut cfg, mut ini, erf, _wins) = spec.to_engine_configs(&db)?;
    let _ = cfg.params.set(26, 0.002); // histories_factor -> 2000 histories when override is None
    ini.exclude_interactions[0] = 0;

    let h2o = db.material("h2o")?;
    let nai = db.material("nai")?;
    let pb = db.material("pb_sb2")?;
    let al = db.material("al")?;
    let pmt = db.material("pmt")?;
    let i131 = db.isotope("i131")?;

    let mut ctx = SimulationContext {
        collimator: Collimator::from_config(&cfg, &ini, 100.0),
        detector: ScintillationDetector::from_config(&cfg, &ini, erf),
        source: SourceModel::Myocard(MyocardSource::new(
            DVec3::new(3.5, 3.0, 3.0),
            1.0,
            DVec3::ZERO,
        )),
        phantom: PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg)),
        isotope: IsotopeSampler::from_table(&i131),
        orbit: SpectOrbit::from_config(&cfg).with_radii_cm(vec![24.0, 26.0]),
        config: cfg,
        ini,
        phantom_table: h2o,
        phantom_secondary_table: None,
        crystal_table: nai,
        collimator_table: Some(pb),
        cover_table: Some(al),
        backscatter_table: Some(pmt),
        czt_detector: None,
        energy_windows: Vec::new(),
        extra_scoring: ExtraScoringConfig {
            listmode: true,
            listmode_full_spectrum: true,
            std_error: true,
            penetrate: true,
            pileup_dead_time_us: 2.5,
            pileup_pulse_summing: true,
            collim_forced_sigma_pix: 1.5,
            pix_spectra: true,
            luke_num_bins: 8,
        },
    };
    // Narrow aperture and small matrix so peripheral scattered rays test both aperture and matrix clipping,
    // and test std_error-only & penetrate-only independently as well as combined
    ctx.detector.half_length_x_cm = 8.0;
    let _ = ctx.config.params.set(76, 4.0);
    let _ = ctx.config.params.set(77, 4.0);

    let opts = RunOptions {
        seed: 77,
        histories_override: None,
        input_name: "extra_test".to_owned(),
        output_name: "extra_out".to_owned(),
        command_line: "cargo test".to_owned(),
    };
    let arc_ctx = Arc::new(ctx);
    let out = run_simulation(&arc_ctx, &opts);
    assert_eq!(out.summary.total_histories, 2000);
    assert!(out.summary.is_all_finite());
    assert!(out.pileup_survival_fraction.is_some_and(|f| f > 0.0 && f <= 1.0));
    assert!(out.pileup_projections.is_some());
    assert!(out.pileup_spectrum.as_ref().is_some_and(|ps| ps.iter().sum::<f64>() > 0.0));
    assert!(out.collim_forced.is_some());
    assert!(out.pix_spectra.as_ref().is_some_and(|ps| ps.spectra.sum() > 0.0));
    assert!(out.luke.as_ref().is_some_and(|lk| lk.radial_bins.iter().sum::<f64>() > 0.0));
    assert!(out.std_error.is_some());
    let expected_lm_count = out.listmode.as_ref().map_or(0_u64, |lm| lm.events.len() as u64);
    assert!(expected_lm_count > 0);

    // Wave-chunked streaming listmode must match non-streaming projections and CSV event rows bit-for-bit
    let tmp_mem_csv = std::env::temp_dir().join(format!("simind_mem_lm_{}.csv", std::process::id()));
    let tmp_stream_csv =
        std::env::temp_dir().join(format!("simind_stream_lm_{}.csv", std::process::id()));
    if let Some(lm) = &out.listmode {
        lm.write_csv(&tmp_mem_csv)?;
    }
    let mut lm_writer = ListmodeCsvWriter::create(&tmp_stream_csv)?;
    let out_stream = run_simulation_streaming(&arc_ctx, &opts, Some(&mut lm_writer))?;
    let streamed_rows = lm_writer.finish()?;
    assert_eq!(streamed_rows, expected_lm_count);
    assert_eq!(out_stream.projections, out.projections);
    assert!(out_stream
        .listmode
        .as_ref()
        .is_some_and(|lm| lm.events.is_empty() && lm.total_recorded() == expected_lm_count));
    let mem_bytes = std::fs::read(&tmp_mem_csv).map_err(|source| simind_io::IoError::Io {
        path: tmp_mem_csv.clone(),
        source,
    })?;
    let stream_bytes = std::fs::read(&tmp_stream_csv).map_err(|source| simind_io::IoError::Io {
        path: tmp_stream_csv.clone(),
        source,
    })?;
    let _ = std::fs::remove_file(&tmp_mem_csv);
    let _ = std::fs::remove_file(&tmp_stream_csv);
    assert_eq!(stream_bytes, mem_bytes);

    // Bit-exact thread-count invariance: 1 worker thread vs 5 worker threads must produce
    // identical projections, spectrum, and per-history std_error!
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| simind_io::IoError::Parse {
            file: "rayon".to_owned(),
            line: 0,
            message: e.to_string(),
        })?;
    let pool_5 = rayon::ThreadPoolBuilder::new()
        .num_threads(5)
        .build()
        .map_err(|e| simind_io::IoError::Parse {
            file: "rayon".to_owned(),
            line: 0,
            message: e.to_string(),
        })?;
    let out_1t = pool_1.install(|| run_simulation(&arc_ctx, &opts));
    let out_5t = pool_5.install(|| run_simulation(&arc_ctx, &opts));
    assert_eq!(out_1t.projections, out_5t.projections);
    assert_eq!(out_1t.spectrum, out_5t.spectrum);
    assert_eq!(out_1t.std_error, out_5t.std_error);

    // Exact penetrate partition additivity invariant: geom + pen + scat == projections
    if let (Some(g), Some(p), Some(s)) = (&out.penetrate_geom, &out.penetrate_pen, &out.penetrate_scat) {
        for (((&gv, &pv), &sv), &tv) in g.iter().zip(p).zip(s).zip(&out.projections) {
            assert!(((gv + pv + sv) - tv).abs() < 1e-4);
        }
    }

    // Exercise std_error-only and penetrate-only flags separately
    for (se_on, pen_on) in [(true, false), (false, true)] {
        let (c2, i2, e2, _) = SimSpec::default().to_engine_configs(&db)?;
        let mut sub_ctx = SimulationContext::new(
            c2,
            i2,
            db.material("h2o")?,
            db.material("nai")?,
            None,
            None,
            e2,
        );
        sub_ctx.extra_scoring.std_error = se_on;
        sub_ctx.extra_scoring.penetrate = pen_on;
        let sub_out = run_simulation(
            &Arc::new(sub_ctx),
            &RunOptions {
                seed: 5,
                histories_override: Some(256),
                input_name: "sub".to_owned(),
                output_name: "sub_out".to_owned(),
                command_line: String::new(),
            },
        );
        assert_eq!(sub_out.std_error.is_some(), se_on);
        assert_eq!(sub_out.penetrate_geom.is_some(), pen_on);
    }

    // TransmissionSource + CZT detector + thick opaque cover branch through general engine loop
    let mut tr_spec = SimSpec::default();
    tr_spec.detector.cover_material = Some("pb_sb2".to_owned());
    tr_spec.detector.cover_thickness_cm = 0.5;
    let (tr_cfg, tr_ini, _, _) = tr_spec.to_engine_configs(&db)?;
    let cdte = db.material("cdte")?;
    let tr_ctx = Arc::new(SimulationContext {
        collimator: Collimator::from_config(&tr_cfg, &tr_ini, 100.0),
        detector: ScintillationDetector::from_config(&tr_cfg, &tr_ini, EnergyResModel::default()),
        source: SourceModel::Transmission(TransmissionSource {
            energy_kev: 140.0,
            half_length_x_cm: 5.0,
            half_width_y_cm: 5.0,
            shift_cm: DVec3::new(0.0, 0.0, -15.0), // outside phantom!
            polar_angle_rad: 0.0,
            azimuth_angle_rad: 0.0,
        }),
        phantom: PhantomModel::Analytical(AnalyticalPhantom::from_config(&tr_cfg)),
        isotope: IsotopeSampler::Monoenergetic(140.0),
        orbit: SpectOrbit::from_config(&tr_cfg),
        config: tr_cfg,
        ini: tr_ini,
        phantom_table: db.material("h2o")?,
        phantom_secondary_table: None,
        crystal_table: cdte.clone(),
        collimator_table: None,
        cover_table: Some(db.material("pb_sb2")?),
        backscatter_table: None,
        czt_detector: Some(CztDetector {
            z_front_cm: 29.1,
            thickness_z_cm: 0.5,
            half_length_x_cm: 20.0,
            half_width_y_cm: 20.0,
            pixel_pitch_cm: 0.25,
            electron_mpath_cm: 5.0,
            hole_mpath_cm: 0.5,
            cie_grid: None,
            fwhm_electronic_kev: 3.0,
            cloud_sigma_cm: 0.03,
            multi_pixel_readout: true,
            simulate_resolution: true,
            simulate_xrays: false,
            cutoff_kev: 5.0,
            exclude_mask: 0,
        }),
        energy_windows: Vec::new(),
        extra_scoring: ExtraScoringConfig::default(),
    });
    let tr_out = run_simulation(
        &tr_ctx,
        &RunOptions {
            seed: 12,
            histories_override: Some(500),
            input_name: "tr_czt".to_owned(),
            output_name: "tr_czt_out".to_owned(),
            command_line: String::new(),
        },
    );
    assert!(tr_out.summary.is_all_finite());
    Ok(())
}

#[test]
fn zero_hit_finiteness_and_analytical_fast_path_edge_regimes() -> Result<()> {
    let db = PhysicsDatabase::embedded()?;
    let h2o = db.material("h2o")?;
    let nai = db.material("nai")?;

    // 1. Zero-activity / zero-hit run with default 1M fallback (histories_factor == 0) & kev_per_channel == 0
    // Must complete in ~1 ms and produce 100% finite summary metrics (zero NaN/Inf divisions)
    let mut z_spec = SimSpec::default();
    z_spec.source.activity_mbq = 0.0;
    z_spec.simulation.simulate_phantom_scatter = false;
    z_spec.scoring.kev_per_channel = 0.0;
    let (mut z_cfg, z_ini, z_erf, _) = z_spec.to_engine_configs(&db)?;
    let _ = z_cfg.params.set(26, 0.0); // exercises histories_factor <= 0 -> 1_000_000 fallback
    let mut z_ctx = SimulationContext::new(z_cfg, z_ini, h2o.clone(), nai.clone(), None, None, z_erf);
    z_ctx.extra_scoring.listmode = true; // routes through general trace_to_detector weight <= 0 fast exit
    let z_out = run_simulation(
        &Arc::new(z_ctx),
        &RunOptions {
            seed: 1,
            histories_override: None,
            input_name: "zero".to_owned(),
            output_name: "zero_out".to_owned(),
            command_line: String::new(),
        },
    );
    assert_eq!(z_out.summary.total_histories, 1_000_000);
    assert_eq!(z_out.summary.detector_hits, 0);
    assert!(z_out.summary.is_all_finite());

    // 2. Analytical fast-path edge regimes:
    // - wide-cone analytical collimator (theta_max > 0.25) with linear_theta = true AND false
    // - multi-angle SPECT rotation + distributed source partly outside phantom + IsotopeSampler::Table
    // - high cutoff (135 keV) + small detector aperture + step-thresholded cross-section table
    let mut custom_tbl = h2o.clone();
    // Make energies < 130 keV have 0 cross-section so 2nd-order scatter hits cs.total == 0 cleanly
    for i in 0..260 {
        custom_tbl.linear_lut[i] = CrossSectionSample::new(0.0, 0.0, 0.0, 0.0);
        custom_tbl.linear_lut_f32[i] = simind_core::CrossSectionSampleF32::from_f64(custom_tbl.linear_lut[i]);
    }

    for linear_theta in [true, false] {
        let mut w_spec = SimSpec::default();
        w_spec.collimator.preset = None;
        w_spec.collimator.hole_x_cm = Some(2.5);
        w_spec.collimator.septa_x_cm = Some(0.1);
        w_spec.collimator.thickness_cm = Some(3.0); // theta_max ~ 0.7 rad > 0.25!
        w_spec.simulation.linear_theta_sampling = linear_theta;
        w_spec.simulation.cutoff_kev = 132.0;
        w_spec.detector.half_length_x_cm = 1.5;
        w_spec.orbit.spect_mode = true;
        w_spec.orbit.num_projections = 2;
        w_spec.source.kind = "box".to_owned();
        w_spec.source.half_dims_cm = [15.0, 15.0, 15.0]; // extends outside phantom!
        let (w_cfg, w_ini, w_erf, _) = w_spec.to_engine_configs(&db)?;
        let mut w_ctx = SimulationContext::new(
            w_cfg,
            w_ini,
            custom_tbl.clone(),
            nai.clone(),
            None,
            None,
            w_erf,
        );
        w_ctx.isotope = IsotopeSampler::i123();
        let w_out = run_simulation(
            &Arc::new(w_ctx),
            &RunOptions {
                seed: 55,
                histories_override: Some(1200),
                input_name: "wide".to_owned(),
                output_name: "wide_out".to_owned(),
                command_line: String::new(),
            },
        );
        assert!(w_out.summary.is_all_finite());
    }

    // 3. SIMD horizontal-cylinder fast path with high cutoff, small aperture, pure-photoelectric table,
    // step-zeroed table, and microscopic cylinder (tau_exit <= 1e-6)
    let mut pure_photo = h2o.clone();
    for s in &mut pure_photo.linear_lut {
        *s = CrossSectionSample::new(0.2, 0.0, 0.0, 0.0);
    }
    for s in &mut pure_photo.linear_lut_f32 {
        *s = simind_core::CrossSectionSampleF32::from_f64(CrossSectionSample::new(0.2, 0.0, 0.0, 0.0));
    }

    let mut ultra_opaque = h2o.clone();
    for s in &mut ultra_opaque.linear_lut {
        *s = CrossSectionSample::new(10.0, 90.0, 0.0, 0.0);
    }
    for s in &mut ultra_opaque.linear_lut_f32 {
        *s = simind_core::CrossSectionSampleF32::from_f64(CrossSectionSample::new(10.0, 90.0, 0.0, 0.0));
    }

    for (tbl, half_dims, cutoff, listmode, act_mbq, scat_on) in [
        (h2o.clone(), [8.32, 11.0, 11.0], 135.0, false, 1.0, true),
        (custom_tbl.clone(), [8.32, 11.0, 11.0], 10.0, false, 1.0, true),
        (pure_photo.clone(), [8.32, 11.0, 11.0], 10.0, false, 1.0, true),
        (pure_photo.clone(), [8.32, 11.0, 11.0], 10.0, true, 1.0, true),
        (ultra_opaque.clone(), [12.0, 12.0, 12.0], 10.0, false, 1.0, true),
        (h2o.clone(), [8.32, 11.0, 11.0], 10.0, false, 0.0, false),
        (h2o.clone(), [1.0e-9, 1.0e-9, 1.0e-9], 10.0, false, 1.0, true),
        (h2o.clone(), [1.0e-14, 1.0e-14, 1.0e-14], 10.0, true, 1.0, true),
    ] {
        let mut s = SimSpec::default();
        s.phantom.half_dims_cm = half_dims;
        s.simulation.cutoff_kev = cutoff;
        s.simulation.simulate_phantom_scatter = scat_on;
        s.source.activity_mbq = act_mbq;
        s.detector.half_length_x_cm = 1.0;
        let (c, i, e, _) = s.to_engine_configs(&db)?;
        let mut ctx = SimulationContext::new(c, i, tbl, nai.clone(), None, None, e);
        ctx.extra_scoring.listmode = listmode;
        // Use 4096 histories so every rayon chunk receives >= 16 histories and enters the f32x8 SIMD loop!
        let out_s = run_simulation(
            &Arc::new(ctx),
            &RunOptions {
                seed: 9,
                histories_override: Some(4096),
                input_name: "simd_edge".to_owned(),
                output_name: "simd_edge_out".to_owned(),
                command_line: String::new(),
            },
        );
        assert!(out_s.summary.is_all_finite());
    }

    // Scalar analytical loop with pure-photoelectric, ultra-opaque, zero-activity, and microscopic ellipsoids
    for (tbl, half_d, act_mbq) in [
        (pure_photo, 5.0_f64, 1.0),
        (ultra_opaque, 12.0, 1.0),
        (h2o.clone(), 5.0, 0.0),
        (h2o.clone(), 1.0e-14, 1.0),
    ] {
        let mut s = SimSpec::default();
        s.phantom.kind = "ellipsoid".to_owned();
        s.phantom.half_dims_cm = [half_d, half_d, half_d];
        s.source.activity_mbq = act_mbq;
        let (c, i, e, _) = s.to_engine_configs(&db)?;
        let mut ctx = SimulationContext::new(c, i, tbl, nai.clone(), None, None, e);
        ctx.source = SourceModel::Analytical(AnalyticalSource {
            kind: simind_core::SourceType::Point,
            half_dims_cm: DVec3::ZERO,
            shift_cm: DVec3::ZERO,
        });
        let out_e = run_simulation(
            &Arc::new(ctx),
            &RunOptions {
                seed: 3,
                histories_override: Some(128),
                input_name: "ellip_edge".to_owned(),
                output_name: "ellip_edge_out".to_owned(),
                command_line: String::new(),
            },
        );
        assert!(out_e.summary.is_all_finite());
    }

    // Voxel phantom with secondary_table = None & bone voxel > threshold (fallback to phantom_table)
    let mut vdens = Array3::<f32>::from_elem((4, 4, 4), 1.9);
    vdens[[0, 0, 0]] = 0.0;
    let vp = VoxelPhantom::new(vdens, DVec3::ONE, 1.17, 0.2);
    let (vc, vi, ve, _) = SimSpec::default().to_engine_configs(&db)?;
    let mut vctx = SimulationContext::new(vc, vi, h2o.clone(), nai.clone(), None, None, ve);
    vctx.phantom = PhantomModel::Voxel(vp);
    let vout = run_simulation(
        &Arc::new(vctx),
        &RunOptions {
            seed: 4,
            histories_override: Some(128),
            input_name: "vox_nosec".to_owned(),
            output_name: "vox_nosec_out".to_owned(),
            command_line: String::new(),
        },
    );
    assert!(vout.summary.is_all_finite());

    // Zero histories (histories_override = Some(0)) must never divide by 0.0 or produce NaN/Inf
    let (zc, zi, ze, _) = SimSpec::default().to_engine_configs(&db)?;
    let zero_hist_ctx = Arc::new(SimulationContext::new(zc, zi, h2o.clone(), nai.clone(), None, None, ze));
    let zero_hist_out = run_simulation(
        &zero_hist_ctx,
        &RunOptions {
            seed: 9,
            histories_override: Some(0),
            input_name: "zero_hist".to_owned(),
            output_name: "zero_hist_out".to_owned(),
            command_line: String::new(),
        },
    );
    assert_eq!(zero_hist_out.summary.total_histories, 0);
    assert_eq!(zero_hist_out.summary.initial_weight, 0.0);
    assert!(zero_hist_out.summary.is_all_finite());

    // External source behind an analytical water phantom must experience Beer-Lambert attenuation
    // AND produce non-zero phantom scatter (both fast analytical path and general path)
    let air = db.material("air")?;
    let mut ext_spec = SimSpec::default();
    ext_spec.phantom.kind = "box".to_owned();
    ext_spec.phantom.half_dims_cm = [10.0, 10.0, 5.0]; // 10 cm Z chord [-5, +5]
    ext_spec.source.kind = "point".to_owned();
    ext_spec.source.position_cm = [0.0, 0.0, -8.0]; // exterior at z = -8 cm!
    let (ec, ei, ee, _) = ext_spec.to_engine_configs(&db)?;
    let ext_air_ctx = Arc::new(SimulationContext::new(
        ec.clone(),
        ei.clone(),
        air,
        nai.clone(),
        None,
        None,
        ee,
    ));
    let ext_h2o_ctx = Arc::new(SimulationContext::new(ec, ei, h2o, nai, None, None, ee));
    let ext_opts = RunOptions {
        seed: 314,
        histories_override: Some(25_000),
        input_name: "ext".to_owned(),
        output_name: "ext_out".to_owned(),
        command_line: String::new(),
    };
    let out_air = run_simulation(&ext_air_ctx, &ext_opts);
    let out_h2o = run_simulation(&ext_h2o_ctx, &ext_opts);
    assert!(
        out_h2o.summary.sensitivity_cps_mbq < 0.45 * out_air.summary.sensitivity_cps_mbq,
        "external source through 10 cm H2O was not attenuated: H2O={}, air={}",
        out_h2o.summary.sensitivity_cps_mbq,
        out_air.summary.sensitivity_cps_mbq
    );
    assert!(
        out_h2o.summary.scatter_to_primary > 0.01,
        "external source produced zero phantom scatter: spr={}",
        out_h2o.summary.scatter_to_primary
    );
    Ok(())
}

#[test]
fn transmission_corotation_behind_detector_rejection_and_czt_aperture_invariants() -> Result<()> {
    let db = PhysicsDatabase::embedded()?;
    let h2o = db.material("h2o")?;
    let nai = db.material("nai")?;

    // 1. TransmissionSource co-rotates with camera head across 0, 90, 180, 270 deg around a spherical phantom
    let mut tr_spec = SimSpec::default();
    tr_spec.phantom.kind = "ellipsoid".to_owned();
    tr_spec.phantom.half_dims_cm = [5.0, 5.0, 5.0];
    tr_spec.orbit.spect_mode = true;
    tr_spec.orbit.num_projections = 4;
    tr_spec.scoring.energy_window_low_kev = 90.0;
    tr_spec.scoring.energy_window_high_kev = 115.0;
    let (tr_cfg, tr_ini, tr_erf, _) = tr_spec.to_engine_configs(&db)?;
    let mut tr_ctx = SimulationContext::new(tr_cfg, tr_ini, h2o.clone(), nai.clone(), None, None, tr_erf);
    // Monoenergetic sampler at 140 keV must be overridden by TransmissionSource.energy_kev = 100 keV!
    tr_ctx.isotope = IsotopeSampler::Monoenergetic(140.0);
    tr_ctx.source = SourceModel::Transmission(TransmissionSource {
        energy_kev: 100.0,
        half_length_x_cm: 2.0,
        half_width_y_cm: 2.0,
        shift_cm: DVec3::new(0.0, 0.0, -12.0),
        polar_angle_rad: 0.0,
        azimuth_angle_rad: 0.0,
    });
    let tr_out = run_simulation(
        &Arc::new(tr_ctx),
        &RunOptions {
            seed: 2026,
            histories_override: Some(15_000),
            input_name: "tr_rot".to_owned(),
            output_name: "tr_rot_out".to_owned(),
            command_line: String::new(),
        },
    );
    let proj_sums: Vec<f64> = (0..4)
        .map(|p| {
            tr_out
                .projections
                .index_axis(ndarray::Axis(0), p)
                .iter()
                .map(|&v| f64::from(v))
                .sum()
        })
        .collect();
    let mean_sum = proj_sums.iter().sum::<f64>() / 4.0;
    assert!(
        mean_sum > 1.0,
        "expected non-zero 100 keV transmission counts in [90, 115] keV window: {proj_sums:?}"
    );
    for (p, &s) in proj_sums.iter().enumerate() {
        assert!(
            (s - mean_sum).abs() / mean_sum < 0.12,
            "transmission projection {p} lost gantry co-rotation: {proj_sums:?}"
        );
    }

    // 2. Behind-collimator / behind-detector point source (z = +35 cm > z_detector) must produce 0 hits
    //    on BOTH specialized analytical fast paths (horizontal cylinder SIMD + ellipsoid scalar) and general path
    for kind in ["horizontal_cylinder", "ellipsoid"] {
        let mut b_spec = SimSpec::default();
        b_spec.phantom.kind = kind.to_owned();
        b_spec.phantom.half_dims_cm = [8.0, 8.0, 40.0];
        b_spec.source.kind = "point".to_owned();
        b_spec.source.position_cm = [0.0, 0.0, 35.0];
        b_spec.simulation.simulate_phantom_scatter = false;
        let (bc, bi, be, _) = b_spec.to_engine_configs(&db)?;
        let b_ctx = Arc::new(SimulationContext::new(
            bc,
            bi,
            h2o.clone(),
            nai.clone(),
            None,
            None,
            be,
        ));
        let b_out = run_simulation(
            &b_ctx,
            &RunOptions {
                seed: 7,
                histories_override: Some(2048),
                input_name: "behind".to_owned(),
                output_name: "behind_out".to_owned(),
                command_line: String::new(),
            },
        );
        assert_eq!(
            b_out.summary.detector_hits, 0,
            "source behind detector ({kind}) leaked backward projections!"
        );
    }

    // 3. Rectangular CztDetector aperture rejects rays outside czt.half_width_y_cm even if circular detector radius is larger
    let mut czt_spec = SimSpec::default();
    czt_spec.source.kind = "point".to_owned();
    czt_spec.source.position_cm = [0.0, 8.0, 0.0]; // y = 8 cm > czt.half_width_y_cm = 3 cm (while detector.half_length_x_cm = 20 cm)
    czt_spec.simulation.simulate_phantom_scatter = false;
    let (cc, ci, ce, _) = czt_spec.to_engine_configs(&db)?;
    let mut czt_ctx = SimulationContext::new(cc, ci, db.material("air")?, db.material("czt")?, None, None, ce);
    czt_ctx.czt_detector = Some(CztDetector {
        z_front_cm: czt_ctx.detector.z_front_cm,
        thickness_z_cm: 0.5,
        half_length_x_cm: 12.0,
        half_width_y_cm: 3.0,
        pixel_pitch_cm: 0.25,
        electron_mpath_cm: 5.0,
        hole_mpath_cm: 0.5,
        cie_grid: None,
        fwhm_electronic_kev: 2.0,
        cloud_sigma_cm: 0.0,
        multi_pixel_readout: false,
        simulate_resolution: true,
        simulate_xrays: false,
        cutoff_kev: 10.0,
        exclude_mask: 0,
    });
    let czt_out = run_simulation(
        &Arc::new(czt_ctx),
        &RunOptions {
            seed: 19,
            histories_override: Some(2000),
            input_name: "czt_ap".to_owned(),
            output_name: "czt_ap_out".to_owned(),
            command_line: String::new(),
        },
    );
    assert_eq!(czt_out.summary.detector_hits, 0);
    Ok(())
}
