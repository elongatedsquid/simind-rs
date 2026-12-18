//! GPU parity tests verifying `wgpu` compute execution matches CPU `simind-engine`
//! across analytical, 3D voxel SPECT, multi-line isotopes, MC collimator, cover layer,
//! and multi-window `ScattWinScorer`.

use glam::DVec3;
use ndarray::Array3;
use simind_core::{EnergyWindow, HoleShape, PhantomType, SourceType};
use simind_detector::{
    AnalyticalCollimator, Collimator, CztDetector, FanBeamCollimator, MonteCarloCollimator,
    PinholeCollimator, ScintillationDetector, SlitSlatCollimator,
};
use simind_engine::{
    run_simulation, ExtraScoringConfig, PhantomModel, RunOptions, SimulationContext, SourceModel,
};
use simind_gpu::{GpuEngine, GpuError};
use simind_io::{PhysicsDatabase, SimSpec};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, JaszczakSource, MyocardSource, SpectOrbit,
    TransmissionSource, VoxelPhantom, VoxelSource,
};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

type TestResult = Result<(), Box<dyn Error>>;

fn test_opts(seed: u64, histories_override: Option<u64>) -> RunOptions {
    RunOptions {
        seed,
        histories_override,
        input_name: "gpu_test".to_owned(),
        output_name: "gpu_test".to_owned(),
        command_line: "cargo test".to_owned(),
    }
}

fn base_context(db: &PhysicsDatabase) -> Result<SimulationContext, Box<dyn Error>> {
    let spec = SimSpec::from_toml_str(
        r#"
[simulation]
histories = 10_000
seed = 42
max_scatter_orders = 2

[source]
kind = "point"
energy_kev = 140.5
activity_mbq = 1.0

[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [6.0, 6.0, 6.0]

[collimator]
preset = "ge-legp"
mode = "analytical"

[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 20.0
distance_cm = 15.0

[scoring]
matrix_i = 32
matrix_j = 32
pixel_size_cm = 0.8
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
"#,
        "unit_base",
    )?;
    let (cfg, ini, erf, _) = spec.to_engine_configs(db)?;
    Ok(SimulationContext::new(
        cfg,
        ini,
        db.material("h2o")?,
        db.material("nai")?,
        None,
        Some(db.material("pmt")?),
        erf,
    ))
}

#[test]
fn gpu_benchmark_matches_golden_oracle() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        eprintln!("No wgpu GPU adapter available; skipping GPU parity test.");
        return Ok(());
    };

    let db = PhysicsDatabase::embedded()?;
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simind.toml");
    let spec = SimSpec::from_file(&spec_path)?;
    let (cfg, mut ini, erf, _wins) = spec.to_engine_configs(&db)?;
    ini.fortran_v8_compat = true;

    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini,
        db.material(&spec.phantom.material)?,
        db.material(&spec.detector.crystal)?,
        None,
        Some(db.material("pmt")?),
        erf,
    ));

    let out = gpu.run_simulation(
        &ctx,
        &RunOptions {
            seed: 2026,
            histories_override: Some(1_000_000),
            input_name: "examples/simind.toml".to_owned(),
            output_name: "gpu_parity".to_owned(),
            command_line: "cargo test".to_owned(),
        },
    )?;

    let s = &out.summary;
    assert!(
        (s.sensitivity_cps_mbq - 47.5869).abs() / 47.5869 < 0.03,
        "GPU sensitivity = {} cps/MBq (adapter: {})",
        s.sensitivity_cps_mbq,
        gpu.adapter_name
    );
    assert!(
        (s.efficiency_spectrum - 0.9658).abs() < 0.01,
        "GPU eff(spec) = {}",
        s.efficiency_spectrum
    );
    assert!(
        (s.scatter_to_primary - 0.64652).abs() / 0.64652 < 0.04,
        "GPU scatter/primary = {}",
        s.scatter_to_primary
    );
    Ok(())
}

#[test]
fn gpu_voxel_spect_matches_cpu() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;
    let spec = SimSpec::from_toml_str(
        r#"
[simulation]
histories = 200_000
seed = 77
max_scatter_orders = 3

[source]
kind = "voxel"
isotope = "tc99m"
activity_mbq = 5.0

[phantom]
kind = "voxel"
material = "h2o"
secondary_material = "bone"

[collimator]
preset = "ge-legp"
mode = "analytical"

[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 22.0
backscatter_material = "pmt"
simulate_xrays = true

[orbit]
spect_mode = true
num_projections = 4
rotation_mode = 0

[scoring]
matrix_i = 64
matrix_j = 64
pixel_size_cm = 0.44
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
extra_windows = [
    { lower_kev = 126.0, upper_kev = 154.0, scatter_flag = 0 },
    { lower_kev = 92.0, upper_kev = 125.0, scatter_flag = 1 },
]
"#,
        "voxel_test",
    )?;

    let (cfg, ini, erf, _wins) = spec.to_engine_configs(&db)?;
    let mut density = Array3::<f32>::zeros((16, 16, 16));
    let mut activity = Array3::<f32>::zeros((16, 16, 16));
    for k in 3..13 {
        for j in 3..13 {
            for i in 3..13 {
                density[[k, j, i]] = if j < 6 { 1.8 } else { 1.0 };
            }
        }
    }
    for k in 6..10 {
        for j in 6..10 {
            for i in 6..10 {
                activity[[k, j, i]] = 1.0;
            }
        }
    }
    let spacing = DVec3::splat(1.0);
    let phantom = PhantomModel::Voxel(VoxelPhantom::new(density, spacing, 1.17, 0.5));
    let source = SourceModel::Voxel(VoxelSource::from_volume(&activity, spacing, DVec3::ZERO));
    let isotope = IsotopeSampler::from_table(&db.isotope("tc99m")?);
    let orbit = SpectOrbit::from_config(&cfg);
    let collimator = Collimator::from_config(&cfg, &ini, 50.0);
    let detector = ScintillationDetector::from_config(&cfg, &ini, erf);

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table: db.material("h2o")?,
        phantom_secondary_table: Some(db.material("bone")?),
        crystal_table: db.material("nai")?,
        collimator_table: Some(db.material("pb_sb2")?),
        cover_table: None,
        backscatter_table: Some(db.material("pmt")?),
        source,
        phantom,
        isotope,
        orbit,
        collimator,
        detector,
        czt_detector: None,
        energy_windows: vec![
            EnergyWindow {
                lower_kev: 126.0,
                upper_kev: 154.0,
                scatter_flag: 0,
            },
            EnergyWindow {
                lower_kev: 92.0,
                upper_kev: 125.0,
                scatter_flag: 1,
            },
        ],
        extra_scoring: ExtraScoringConfig::default(),
    });

    let opts = RunOptions {
        seed: 77,
        histories_override: Some(250_000),
        input_name: "voxel_test".to_owned(),
        output_name: "voxel_test".to_owned(),
        command_line: "cargo test".to_owned(),
    };
    let cpu = run_simulation(&ctx, &opts);
    let gpu_out = gpu.run_simulation(&ctx, &opts)?;
    assert_eq!(gpu_out.summary.total_histories, cpu.summary.total_histories);

    let rel_sens = (gpu_out.summary.sensitivity_cps_mbq - cpu.summary.sensitivity_cps_mbq).abs()
        / cpu.summary.sensitivity_cps_mbq;
    assert!(
        rel_sens < 0.03,
        "Voxel SPECT sensitivity mismatch: CPU={}, GPU={}",
        cpu.summary.sensitivity_cps_mbq,
        gpu_out.summary.sensitivity_cps_mbq
    );
    let rel_spr = (gpu_out.summary.scatter_to_primary - cpu.summary.scatter_to_primary).abs()
        / cpu.summary.scatter_to_primary;
    assert!(
        rel_spr < 0.04,
        "Voxel SPECT scatter/primary mismatch: CPU={}, GPU={}",
        cpu.summary.scatter_to_primary,
        gpu_out.summary.scatter_to_primary
    );
    let cpu_sw = cpu.scattwin.as_ref().ok_or("missing cpu scattwin")?;
    let gpu_sw = gpu_out.scattwin.as_ref().ok_or("missing gpu scattwin")?;
    let cpu_w0: f64 = cpu_sw.total_proj.index_axis(ndarray::Axis(0), 0).sum();
    let gpu_w0: f64 = gpu_sw.total_proj.index_axis(ndarray::Axis(0), 0).sum();
    assert!(
        (gpu_w0 - cpu_w0).abs() / cpu_w0 < 0.03,
        "ScattWin window 0 mismatch: CPU={cpu_w0}, GPU={gpu_w0}"
    );
    Ok(())
}

#[test]
fn gpu_mc_collimator_and_cover_match_cpu() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;
    let spec = SimSpec::from_toml_str(
        r#"
[simulation]
histories = 300_000
seed = 99
max_scatter_orders = 2

[source]
kind = "ellipsoid"
isotope = "i131"
activity_mbq = 2.0
half_dims_cm = [1.0, 1.0, 1.0]

[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.0, 10.0, 10.0]

[collimator]
preset = "ge-hegp"
mode = "monte_carlo"
material = "pb_sb2"

[detector]
crystal = "nai"
thickness_cm = 1.588
half_length_x_cm = 25.0
distance_cm = 25.0
cover_material = "al"
cover_thickness_cm = 0.2
simulate_xrays = true

[scoring]
matrix_i = 64
matrix_j = 64
pixel_size_cm = 0.44
num_energy_channels = 1024
kev_per_channel = 1.0
energy_window_low_kev = 328.0
energy_window_high_kev = 400.0
"#,
        "mc_i131",
    )?;

    let (cfg, ini, erf, wins) = spec.to_engine_configs(&db)?;
    let phantom = PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg));
    let source = SourceModel::Analytical(AnalyticalSource::from_config(&cfg));
    let isotope = IsotopeSampler::from_table(&db.isotope("i131")?);
    let orbit = SpectOrbit::from_config(&cfg);
    let collimator = Collimator::from_config(&cfg, &ini, 50.0);
    let detector = ScintillationDetector::from_config(&cfg, &ini, erf);

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table: db.material("h2o")?,
        phantom_secondary_table: None,
        crystal_table: db.material("nai")?,
        collimator_table: Some(db.material("pb_sb2")?),
        cover_table: Some(db.material("al")?),
        backscatter_table: Some(db.material("pmt")?),
        source,
        phantom,
        isotope,
        orbit,
        collimator,
        detector,
        czt_detector: None,
        energy_windows: wins,
        extra_scoring: ExtraScoringConfig {
            std_error: true,
            penetrate: true,
            ..ExtraScoringConfig::default()
        },
    });

    let opts = RunOptions {
        seed: 99,
        histories_override: Some(4_000_000),
        input_name: "mc_i131".to_owned(),
        output_name: "mc_i131".to_owned(),
        command_line: "cargo test".to_owned(),
    };
    let cpu = run_simulation(&ctx, &opts);
    let gpu_out = gpu.run_simulation(&ctx, &opts)?;
    assert_eq!(gpu_out.summary.total_histories, cpu.summary.total_histories);

    let rel_sens = (gpu_out.summary.sensitivity_cps_mbq - cpu.summary.sensitivity_cps_mbq).abs()
        / cpu.summary.sensitivity_cps_mbq;
    assert!(
        rel_sens < 0.05,
        "MC collimator + cover I-131 sensitivity mismatch: CPU={}, GPU={}",
        cpu.summary.sensitivity_cps_mbq,
        gpu_out.summary.sensitivity_cps_mbq
    );
    assert!(
        (gpu_out.summary.efficiency_spectrum - cpu.summary.efficiency_spectrum).abs() < 0.02,
        "MC collimator + cover eff(spec) mismatch: CPU={}, GPU={}",
        cpu.summary.efficiency_spectrum,
        gpu_out.summary.efficiency_spectrum
    );

    // Native GPU penetrate partition conservation & CPU component parity:
    // geom + pen + scat == projections pixel-by-pixel, and component totals match CPU
    let gpu_g = gpu_out.penetrate_geom.as_ref().ok_or("missing gpu geom")?;
    let gpu_p = gpu_out.penetrate_pen.as_ref().ok_or("missing gpu pen")?;
    let gpu_s = gpu_out.penetrate_scat.as_ref().ok_or("missing gpu scat")?;
    let cpu_g = cpu.penetrate_geom.as_ref().ok_or("missing cpu geom")?;
    let cpu_p = cpu.penetrate_pen.as_ref().ok_or("missing cpu pen")?;
    let cpu_s = cpu.penetrate_scat.as_ref().ok_or("missing cpu scat")?;

    let gpu_proj_sum: f64 = gpu_out.projections.iter().map(|&v| f64::from(v)).sum();
    let gpu_part_sum: f64 = gpu_g
        .iter()
        .zip(gpu_p.iter())
        .zip(gpu_s.iter())
        .map(|((&g, &p), &s)| f64::from(g + p + s))
        .sum();
    assert!(
        (gpu_part_sum - gpu_proj_sum).abs() <= 1.0e-3 * gpu_proj_sum.max(1.0),
        "GPU penetrate partition sum ({gpu_part_sum}) != projection sum ({gpu_proj_sum})"
    );
    for (label, gs, cs) in [
        (
            "geom",
            gpu_g.iter().map(|&v| f64::from(v)).sum::<f64>(),
            cpu_g.iter().map(|&v| f64::from(v)).sum::<f64>(),
        ),
        (
            "pen",
            gpu_p.iter().map(|&v| f64::from(v)).sum::<f64>(),
            cpu_p.iter().map(|&v| f64::from(v)).sum::<f64>(),
        ),
        (
            "scat",
            gpu_s.iter().map(|&v| f64::from(v)).sum::<f64>(),
            cpu_s.iter().map(|&v| f64::from(v)).sum::<f64>(),
        ),
    ] {
        assert!(gs > 0.0, "expected non-zero GPU I-131 {label} component");
        let rel = (gs - cs).abs() / cs.max(1.0e-9);
        assert!(
            rel < 0.08,
            "GPU vs CPU penetrate {label} mismatch: GPU={gs}, CPU={cs}"
        );
    }

    // Native GPU std_error l2 <= l1 norm invariant & CPU parity
    let gpu_se = gpu_out.std_error.as_ref().ok_or("missing gpu std_error")?;
    let cpu_se = cpu.std_error.as_ref().ok_or("missing cpu std_error")?;
    for (&se, &pr) in gpu_se.iter().zip(gpu_out.projections.iter()) {
        assert!(
            se >= 0.0 && se <= pr + 1.0e-3 * pr.max(1.0),
            "pixel std_error ({se}) must satisfy 0 <= l2 <= l1 ({pr})"
        );
    }
    let gpu_se_l2 = gpu_se
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let cpu_se_l2 = cpu_se
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!(
        (gpu_se_l2 - cpu_se_l2).abs() / cpu_se_l2 < 0.05,
        "GPU vs CPU std_error global L2 mismatch: GPU={gpu_se_l2}, CPU={cpu_se_l2}"
    );
    Ok(())
}

#[test]
fn gpu_rejects_cpu_only_modes_cleanly() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;
    let opts = test_opts(1, Some(1_000));

    let mut ctx_czt = base_context(&db)?;
    ctx_czt.czt_detector = Some(CztDetector {
        z_front_cm: 15.0,
        thickness_z_cm: 0.5,
        half_length_x_cm: 10.0,
        half_width_y_cm: 10.0,
        pixel_pitch_cm: 0.25,
        electron_mpath_cm: 10.0,
        hole_mpath_cm: 1.0,
        cie_grid: None,
        fwhm_electronic_kev: 2.0,
        cloud_sigma_cm: 0.0,
        multi_pixel_readout: false,
        simulate_resolution: true,
        simulate_xrays: false,
        cutoff_kev: 20.0,
        exclude_mask: 0,
    });
    assert!(matches!(
        gpu.run_simulation(&Arc::new(ctx_czt), &opts),
        Err(GpuError::Unsupported(_))
    ));

    let mut ctx_lm = base_context(&db)?;
    ctx_lm.extra_scoring = ExtraScoringConfig {
        listmode: true,
        ..ExtraScoringConfig::default()
    };
    assert!(matches!(
        gpu.run_simulation(&Arc::new(ctx_lm), &opts),
        Err(GpuError::Unsupported(_))
    ));

    let ctx_ok = Arc::new(base_context(&db)?);
    let overflow_opts = test_opts(1, Some(u64::from(u32::MAX) + 1));
    assert!(matches!(
        gpu.run_simulation(&ctx_ok, &overflow_opts),
        Err(GpuError::Unsupported(_))
    ));

    for src in [
        SourceModel::Jaszczak(JaszczakSource::new(Vec::new(), DVec3::ZERO)),
        SourceModel::Myocard(MyocardSource::new(DVec3::splat(3.0), 1.0, DVec3::ZERO)),
        SourceModel::Transmission(TransmissionSource {
            energy_kev: 140.5,
            half_length_x_cm: 5.0,
            half_width_y_cm: 5.0,
            shift_cm: DVec3::ZERO,
            polar_angle_rad: 0.0,
            azimuth_angle_rad: 0.0,
        }),
    ] {
        let mut c = base_context(&db)?;
        c.source = src;
        assert!(matches!(
            gpu.run_simulation(&Arc::new(c), &opts),
            Err(GpuError::Unsupported(_))
        ));
    }

    for col in [
        Collimator::Pinhole(PinholeCollimator {
            z_aperture_cm: 10.0,
            z_detector_cm: 20.0,
            aperture_radius_cm: 0.2,
            half_cone_rad: 0.4,
            offset_xy_cm: [0.0, 0.0],
            knife_edge_penetration: false,
        }),
        Collimator::FanBeam(FanBeamCollimator {
            z_detector_cm: 20.0,
            length_cm: 3.5,
            focal_length_cm: 40.0,
            equiv_hole_radius_cm: 0.1,
            unit_cell_area_cm2: 0.04,
        }),
        Collimator::SlitSlat(SlitSlatCollimator {
            z_slit_cm: 10.0,
            z_detector_cm: 20.0,
            slit_half_width_y_cm: 0.1,
            slat_length_cm: 4.0,
            slat_gap_x_cm: 0.15,
            slat_pitch_x_cm: 0.2,
            knife_edge_penetration: false,
        }),
    ] {
        let mut c = base_context(&db)?;
        c.collimator = col;
        assert!(matches!(
            gpu.run_simulation(&Arc::new(c), &opts),
            Err(GpuError::Unsupported(_))
        ));
    }
    Ok(())
}

#[test]
fn gpu_zero_hit_and_edge_flag_finiteness_invariants() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;

    let mut ctx_zero = base_context(&db)?;
    ctx_zero.config.params.set(25, 0.0)?;
    ctx_zero.config.params.set(26, 0.0)?;
    ctx_zero.config.params.set(27, 0.0)?;
    ctx_zero.config.params.set(13, 0.2)?;
    ctx_zero.config.flags.set(10, true)?;
    ctx_zero.config.flags.set(6, true)?;
    ctx_zero.ini.xrays_layer = true;
    ctx_zero.ini.linear_theta_sampling = false;
    ctx_zero.cover_table = None;
    ctx_zero.backscatter_table = None;
    ctx_zero.phantom_table.density_g_cm3 = 0.0;
    let mut sec_tbl = ctx_zero.phantom_table.clone();
    sec_tbl.density_g_cm3 = 0.0;
    ctx_zero.phantom_secondary_table = Some(sec_tbl);
    ctx_zero.detector.simulate_backscatter = false;
    ctx_zero.detector.simulate_resolution = false;
    ctx_zero.detector.forced_interaction = true;
    ctx_zero.detector.half_width_y_cm = Some(15.0);
    if let SourceModel::Analytical(ref mut s) = ctx_zero.source {
        s.shift_cm = DVec3::new(500.0, 500.0, 0.0);
    }

    let out_zero = gpu.run_simulation(&Arc::new(ctx_zero), &test_opts(7, None))?;
    assert_eq!(out_zero.summary.total_histories, 1_000_000);
    assert_eq!(out_zero.summary.detector_hits, 0);
    assert!(out_zero.summary.is_all_finite());
    assert!(out_zero.summary.scatter_to_primary.abs() < 1.0e-12);
    assert!(out_zero.summary.scatter_to_total.abs() < 1.0e-12);
    assert!(out_zero.summary.efficiency_ewindow.abs() < 1.0e-12);
    assert!(out_zero.summary.efficiency_spectrum.abs() < 1.0e-12);
    assert!(out_zero
        .summary
        .scatter_order_pct
        .iter()
        .all(|&p| p.abs() < 1.0e-12));

    let mut ctx_prim = base_context(&db)?;
    ctx_prim.config.params.set(26, 0.01)?;
    ctx_prim.config.flags.set(11, false)?;
    let out_prim = gpu.run_simulation(&Arc::new(ctx_prim), &test_opts(11, None))?;
    assert_eq!(out_prim.summary.total_histories, 10_000);
    assert!(out_prim.summary.detector_hits > 0);
    assert!(out_prim.summary.scatter_to_primary.abs() < 1.0e-12);
    assert!(out_prim.summary.scatter_to_total.abs() < 1.0e-12);
    assert_eq!(out_prim.summary.scatter_order_pct.len(), 0);
    Ok(())
}

#[test]
fn gpu_analytical_shapes_collimators_and_pileup_invariants() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;
    let opts = test_opts(123, Some(30_000));

    for (pk, sk) in [
        (PhantomType::Ellipsoid, SourceType::Ellipsoid),
        (PhantomType::RectangularBox, SourceType::RectangularBox),
        (PhantomType::VerticalCylinder, SourceType::VerticalCylinder),
        (PhantomType::HorizontalCylinder, SourceType::HorizontalCylinder),
    ] {
        let mut ctx = base_context(&db)?;
        // Use strongly anisotropic half-dimensions so any X/Y/Z axis transposition fails immediately
        ctx.phantom = PhantomModel::Analytical(AnalyticalPhantom {
            kind: pk,
            half_dims_cm: DVec3::new(5.0, 9.0, 4.0),
            inv_half_dims_cm: DVec3::new(1.0 / 5.0, 1.0 / 9.0, 1.0 / 4.0),
        });
        ctx.source = SourceModel::Analytical(AnalyticalSource {
            kind: sk,
            half_dims_cm: DVec3::new(1.5, 3.5, 1.0),
            shift_cm: DVec3::new(0.6, -1.2, 0.4),
        });
        let arc_ctx = Arc::new(ctx);
        let cpu = run_simulation(&arc_ctx, &opts);
        let out = gpu.run_simulation(&arc_ctx, &opts)?;
        assert!(out.summary.is_all_finite());
        let rel = (out.summary.sensitivity_cps_mbq - cpu.summary.sensitivity_cps_mbq).abs()
            / cpu.summary.sensitivity_cps_mbq;
        assert!(
            rel < 0.08,
            "shape ({pk:?}, {sk:?}) CPU={} vs GPU={}",
            cpu.summary.sensitivity_cps_mbq,
            out.summary.sensitivity_cps_mbq
        );
    }

    let ctx_anal = Arc::new(base_context(&db)?);
    let out_anal = gpu.run_simulation(&ctx_anal, &opts)?;
    let pb = db.material("pb_sb2")?;

    for shape in [HoleShape::Square, HoleShape::Circular] {
        let mut ctx_dual = base_context(&db)?;
        ctx_dual.collimator_table = Some(pb.clone());
        let analytical = AnalyticalCollimator::from_config(&ctx_dual.config);
        let mut mc = MonteCarloCollimator::from_config(&ctx_dual.config, &ctx_dual.ini);
        mc.hole_shape = shape;
        ctx_dual.collimator = Collimator::Dual {
            analytical,
            mc,
            cutoff_kev: 100.0,
        };
        ctx_dual.extra_scoring.pileup_dead_time_us = 2.0;
        let out_dual = gpu.run_simulation(&Arc::new(ctx_dual), &opts)?;
        assert!(out_dual.summary.sensitivity_cps_mbq > 0.0);
        assert!(out_dual
            .pileup_survival_fraction
            .is_some_and(|s| s > 0.0 && s <= 1.0));
    }

    let mut ctx_none_1 = base_context(&db)?;
    ctx_none_1.collimator = Collimator::None {
        z_detector_cm: 15.0,
    };
    ctx_none_1.extra_scoring.pileup_dead_time_us = 1.0;

    let mut ctx_none_2 = base_context(&db)?;
    ctx_none_2.collimator = Collimator::None {
        z_detector_cm: 15.0,
    };
    ctx_none_2.extra_scoring.pileup_dead_time_us = 25.0;

    let o1 = gpu.run_simulation(&Arc::new(ctx_none_1), &opts)?;
    let o2 = gpu.run_simulation(&Arc::new(ctx_none_2), &opts)?;
    assert!(o1.summary.sensitivity_cps_mbq > out_anal.summary.sensitivity_cps_mbq * 10.0);
    assert!(o2.pileup_survival_fraction < o1.pileup_survival_fraction);
    Ok(())
}

#[test]
fn gpu_exclude_masks_low_weight_lds_overflow_exterior_and_zero_guards() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;

    // 1. Zero-histories & default-channels guards must return finite outputs without wgpu validation panic
    let mut ctx_z = base_context(&db)?;
    ctx_z.config.params.set(80, 0.0)?; // <= 0 resolves to default 512 channels
    let arc_z = Arc::new(ctx_z);
    let out_z0 = gpu.run_simulation(&arc_z, &test_opts(1, Some(0)))?;
    assert_eq!(out_z0.summary.total_histories, 0);
    assert_eq!(out_z0.summary.initial_weight, 0.0);
    assert!(out_z0.summary.is_all_finite());
    assert_eq!(out_z0.spectrum.len(), 512);
    let out_zc = gpu.run_simulation(&arc_z, &test_opts(2, Some(1024)))?;
    assert!(out_zc.summary.is_all_finite() && out_zc.spectrum.len() == 512);

    // 2. ini.exclude_interactions[0] = 4 (exclude coherent + compton + pair in phantom) -> zero scatter
    let mut ctx_excl = base_context(&db)?;
    ctx_excl.ini.exclude_interactions[0] = 4;
    let out_excl = gpu.run_simulation(&Arc::new(ctx_excl), &test_opts(3, Some(40_000)))?;
    assert!(out_excl.summary.sensitivity_cps_mbq > 0.0);
    assert!(
        out_excl.summary.scatter_to_primary.abs() < 1.0e-9,
        "GPU ignored phantom exclude_interactions=4: spr={}",
        out_excl.summary.scatter_to_primary
    );

    // 3. Sub-LSB deep attenuation (110 cm water => exp(-tau) ~ 4e-8 < 2^-20): spectrum & projection
    //    must conserve weight instead of rounding to 0 in fixed-point LDS
    let mut ctx_deep = base_context(&db)?;
    ctx_deep.config.flags.set(11, false)?; // primary only
    ctx_deep.phantom = PhantomModel::Analytical(AnalyticalPhantom {
        kind: PhantomType::RectangularBox,
        half_dims_cm: DVec3::new(20.0, 20.0, 110.0),
        inv_half_dims_cm: DVec3::new(1.0 / 20.0, 1.0 / 20.0, 1.0 / 110.0),
    });
    let deep_col = {
        let mut c = ctx_deep.config.clone();
        c.params.set(12, 115.0)?;
        AnalyticalCollimator::from_config(&c)
    };
    ctx_deep.detector.z_front_cm = deep_col.z_detector_cm;
    ctx_deep.collimator = Collimator::Analytical(deep_col);
    let out_deep = gpu.run_simulation(&Arc::new(ctx_deep), &test_opts(4, Some(50_000)))?;
    let deep_spec_sum: f64 = out_deep.spectrum.iter().sum();
    assert!(
        out_deep.summary.count_rate_spectrum > 0.0
            && (deep_spec_sum - out_deep.summary.count_rate_spectrum).abs()
                / out_deep.summary.count_rate_spectrum
                < 0.02,
        "deep-attenuation spectrum underflowed: spec_sum={deep_spec_sum} vs rate={}",
        out_deep.summary.count_rate_spectrum
    );

    // 4. High-count Collimator::None into 2x2 matrix + 16 channels (> 8000 hits/workgroup in 1 bin > 4096 * 2^20)
    //    must drain LDS without u32 wraparound
    let mut ctx_hi = base_context(&db)?;
    ctx_hi.config.flags.set(11, false)?;
    ctx_hi.config.params.set(76, 2.0)?;
    ctx_hi.config.params.set(77, 2.0)?;
    ctx_hi.config.params.set(28, 25.0)?;
    ctx_hi.config.params.set(80, 16.0)?;
    ctx_hi.config.params.set(27, 20.0)?;
    ctx_hi.collimator = Collimator::None { z_detector_cm: 12.0 };
    ctx_hi.detector.z_front_cm = 12.0;
    ctx_hi.phantom_table = db.material("air")?;
    // 256 workgroups * ~12_000 histories/wg -> each workgroup accumulates > 5000 * w0 in 1 bin!
    let out_hi = gpu.run_simulation(&Arc::new(ctx_hi), &test_opts(5, Some(3_200_000)))?;
    let hi_spec_sum: f64 = out_hi.spectrum.iter().sum();
    let hi_proj_sum: f64 = out_hi.projections.iter().map(|&v| f64::from(v)).sum();
    assert!(
        (hi_spec_sum - out_hi.summary.count_rate_spectrum).abs()
            / out_hi.summary.count_rate_spectrum
            < 0.01,
        "high-count LDS spectrum u32 overflowed: spec_sum={hi_spec_sum} vs rate={}",
        out_hi.summary.count_rate_spectrum
    );
    assert!(
        (hi_proj_sum - out_hi.summary.count_rate_ewindow).abs()
            / out_hi.summary.count_rate_ewindow
            < 0.01,
        "high-count LDS projection u32 overflowed: proj_sum={hi_proj_sum} vs ewin_rate={}",
        out_hi.summary.count_rate_ewindow
    );

    // 5. Exterior source behind analytical water box on GPU matches CPU attenuation & scatter
    let mut ctx_ext = base_context(&db)?;
    ctx_ext.phantom = PhantomModel::Analytical(AnalyticalPhantom {
        kind: PhantomType::RectangularBox,
        half_dims_cm: DVec3::new(10.0, 10.0, 5.0),
        inv_half_dims_cm: DVec3::new(0.1, 0.1, 0.2),
    });
    ctx_ext.source = SourceModel::Analytical(AnalyticalSource {
        kind: SourceType::Point,
        half_dims_cm: DVec3::ZERO,
        shift_cm: DVec3::new(0.0, 0.0, -8.0),
    });
    let arc_ext = Arc::new(ctx_ext);
    let ext_opts = test_opts(6, Some(40_000));
    let cpu_ext = run_simulation(&arc_ext, &ext_opts);
    let gpu_ext = gpu.run_simulation(&arc_ext, &ext_opts)?;
    let rel_ext = (gpu_ext.summary.sensitivity_cps_mbq - cpu_ext.summary.sensitivity_cps_mbq).abs()
        / cpu_ext.summary.sensitivity_cps_mbq;
    assert!(
        rel_ext < 0.08 && gpu_ext.summary.scatter_to_primary > 0.01,
        "exterior source GPU vs CPU mismatch: GPU sens={} spr={}, CPU sens={} spr={}",
        gpu_ext.summary.sensitivity_cps_mbq,
        gpu_ext.summary.scatter_to_primary,
        cpu_ext.summary.sensitivity_cps_mbq,
        cpu_ext.summary.scatter_to_primary
    );

    Ok(())
}

#[test]
fn fortran_v8_compat_flag_matches_cpu_and_gpu_and_defaults_to_physical_phantom() -> TestResult {
    let db = PhysicsDatabase::embedded()?;
    assert!(!simind_core::IniConfig::default().fortran_v8_compat);

    let toml_phys = r#"
[simulation]
histories = 400_000
max_scatter_orders = 3
[source]
kind = "point"
energy_kev = 140.0
photons_per_decay = 0.879
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.32, 11.0, 11.0]
[collimator]
preset = "ge-legp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
distance_cm = 25.0
"#;
    let spec_phys = simind_io::SimSpec::from_toml_str(toml_phys, "phys.toml")?;
    assert!(!spec_phys.simulation.fortran_v8_compat);
    let (cfg_phys, ini_phys, eres_phys, wins_phys) = spec_phys.to_engine_configs(&db)?;
    assert!(!ini_phys.fortran_v8_compat);

    let spec_v8 = simind_io::SimSpec::from_toml_str(
        &toml_phys.replace("max_scatter_orders = 3", "max_scatter_orders = 3\nfortran_v8_compat = true"),
        "v8.toml",
    )?;
    assert!(spec_v8.simulation.fortran_v8_compat);
    let (cfg_v8, ini_v8, eres_v8, wins_v8) = spec_v8.to_engine_configs(&db)?;
    assert!(ini_v8.fortran_v8_compat);

    let build_ctx = |cfg: simind_core::SimConfig,
                     ini: simind_core::IniConfig,
                     eres: simind_core::EnergyResModel,
                     wins: Vec<EnergyWindow>|
     -> Result<Arc<SimulationContext>, Box<dyn Error>> {
        let mut ctx = SimulationContext::new(
            cfg,
            ini,
            db.material("h2o")?,
            db.material("nai")?,
            None,
            Some(db.material("pmt")?),
            eres,
        );
        ctx.energy_windows = wins;
        Ok(Arc::new(ctx))
    };

    let ctx_phys = build_ctx(cfg_phys, ini_phys, eres_phys, wins_phys)?;
    let ctx_v8 = build_ctx(cfg_v8, ini_v8, eres_v8, wins_v8)?;

    let cpu_opts = test_opts(42, Some(800_000));
    let out_cpu_phys = run_simulation(&ctx_phys, &cpu_opts);
    let out_cpu_v8 = run_simulation(&ctx_v8, &cpu_opts);

    // Physical H2O S(x,Z) + continuous unit-normalized Rayleigh phase function (eliminating V8.0's
    // [0, 6 deg] sin(0)=0 dead zone) yields higher photopeak sensitivity and scatter/primary than V8.0 compat.
    assert!(
        out_cpu_phys.summary.sensitivity_cps_mbq > out_cpu_v8.summary.sensitivity_cps_mbq + 0.5,
        "expected physical H2O sensitivity ({}) > Fortran V8 compat ({})",
        out_cpu_phys.summary.sensitivity_cps_mbq,
        out_cpu_v8.summary.sensitivity_cps_mbq
    );
    assert!(
        out_cpu_phys.summary.scatter_to_primary > out_cpu_v8.summary.scatter_to_primary + 0.02,
        "expected physical scatter/primary ({:.4}) > Fortran V8 compat ({:.4})",
        out_cpu_phys.summary.scatter_to_primary,
        out_cpu_v8.summary.scatter_to_primary
    );

    if let Ok(gpu) = GpuEngine::new() {
        let gpu_opts = test_opts(142, Some(2_000_000));
        let out_gpu_v8 = gpu.run_simulation(&ctx_v8, &gpu_opts)?;
        let rel_v8 =
            (out_gpu_v8.summary.sensitivity_cps_mbq - out_cpu_v8.summary.sensitivity_cps_mbq).abs()
                / out_cpu_v8.summary.sensitivity_cps_mbq;
        assert!(
            rel_v8 < 0.015,
            "GPU vs CPU V8 compat sensitivity mismatch: GPU={} vs CPU={}",
            out_gpu_v8.summary.sensitivity_cps_mbq,
            out_cpu_v8.summary.sensitivity_cps_mbq
        );
        let out_gpu_phys = gpu.run_simulation(&ctx_phys, &gpu_opts)?;
        let rel_phys = (out_gpu_phys.summary.sensitivity_cps_mbq
            - out_cpu_phys.summary.sensitivity_cps_mbq)
            .abs()
            / out_cpu_phys.summary.sensitivity_cps_mbq;
        assert!(
            rel_phys < 0.015,
            "GPU vs CPU physical Rayleigh/S(x,Z) sensitivity mismatch: GPU={} vs CPU={}",
            out_gpu_phys.summary.sensitivity_cps_mbq,
            out_cpu_phys.summary.sensitivity_cps_mbq
        );
    }
    Ok(())
}

#[test]
fn gpu_high_energy_compton_extended_scatter_orders_behind_collim_and_limit_guards() -> TestResult {
    let Ok(gpu) = GpuEngine::new() else {
        return Ok(());
    };
    let db = PhysicsDatabase::embedded()?;

    // 1. High-energy (3600 keV > 3023.5 keV LUT ceiling) forced Compton + 6 scatter orders (> 4) CPU vs GPU parity
    let mut hi_ctx = base_context(&db)?;
    hi_ctx.isotope = IsotopeSampler::Monoenergetic(3600.0);
    hi_ctx.config.params.set(1, 3600.0)?;
    hi_ctx.config.params.set(20, 3800.0)?;
    hi_ctx.config.params.set(21, 300.0)?;
    hi_ctx.config.params.set(27, 10.0)?;
    hi_ctx.ini.max_scatter_phantom = 6;
    hi_ctx.collimator = Collimator::None {
        z_detector_cm: 18.0,
    };
    hi_ctx.detector.z_front_cm = 18.0;
    let arc_hi = Arc::new(hi_ctx);
    let hi_opts = test_opts(2027, Some(80_000));
    let cpu_hi = run_simulation(&arc_hi, &hi_opts);
    let gpu_hi = gpu.run_simulation(&arc_hi, &hi_opts)?;
    assert_eq!(gpu_hi.summary.scatter_order_pct.len(), 6);
    assert_eq!(cpu_hi.summary.scatter_order_pct.len(), 6);
    let rel_spr = (gpu_hi.summary.scatter_to_primary - cpu_hi.summary.scatter_to_primary).abs()
        / cpu_hi.summary.scatter_to_primary;
    assert!(
        rel_spr < 0.08,
        "3600 keV (> 3023.5 keV) forced Compton CPU vs GPU scatter/primary mismatch: CPU={}, GPU={}",
        cpu_hi.summary.scatter_to_primary,
        gpu_hi.summary.scatter_to_primary
    );
    let ord_sum: f64 = gpu_hi.summary.scatter_order_pct.iter().sum();
    assert!(
        (ord_sum - 100.0).abs() < 0.5,
        "6-order GPU scatter_order_pct must sum to ~100%: {:?} (sum={ord_sum})",
        gpu_hi.summary.scatter_order_pct
    );

    // 2. max_scatter_orders > 16 and nr_proj > max_compute_workgroups_per_dimension return GpuError::Unsupported
    let mut over_scat = base_context(&db)?;
    over_scat.ini.max_scatter_phantom = 17;
    assert!(matches!(
        gpu.run_simulation(&Arc::new(over_scat), &test_opts(1, Some(500))),
        Err(GpuError::Unsupported(_))
    ));

    let mut over_proj = base_context(&db)?;
    over_proj.orbit.angles_rad = vec![0.0; 100_000];
    assert!(matches!(
        gpu.run_simulation(&Arc::new(over_proj), &test_opts(1, Some(500))),
        Err(GpuError::Unsupported(_))
    ));

    // 3. Behind-collimator source (z = +35 cm > z_detector) produces 0 hits on GPU across Analytical, MC, and None
    let pb = db.material("pb_sb2")?;
    for mode in [0_u8, 1, 2] {
        let mut b_ctx = base_context(&db)?;
        b_ctx.config.flags.set(11, false)?;
        b_ctx.collimator_table = Some(pb.clone());
        if let SourceModel::Analytical(ref mut s) = b_ctx.source {
            s.shift_cm = DVec3::new(0.0, 0.0, 35.0);
        }
        if mode == 1 {
            let analytical = AnalyticalCollimator::from_config(&b_ctx.config);
            let mc = MonteCarloCollimator::from_config(&b_ctx.config, &b_ctx.ini);
            b_ctx.collimator = Collimator::MonteCarlo { analytical, mc };
        } else if mode == 2 {
            b_ctx.collimator = Collimator::None {
                z_detector_cm: 18.0,
            };
        }
        let b_out = gpu.run_simulation(&Arc::new(b_ctx), &test_opts(9, Some(2000)))?;
        assert_eq!(
            b_out.summary.detector_hits, 0,
            "GPU collimator mode {mode} leaked backward-projected rays from behind detector!"
        );
    }

    Ok(())
}
