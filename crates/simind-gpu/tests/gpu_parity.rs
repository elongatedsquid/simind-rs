//! GPU parity tests verifying `wgpu` compute execution matches CPU `simind-engine`
//! across analytical, 3D voxel SPECT, multi-line isotopes, MC collimator, cover layer,
//! and multi-window `ScattWinScorer`.

use glam::DVec3;
use ndarray::Array3;
use simind_core::EnergyWindow;
use simind_detector::{Collimator, ScintillationDetector};
use simind_engine::{
    run_simulation, PhantomModel, RunOptions, SimulationContext, SourceModel,
};
use simind_gpu::GpuEngine;
use simind_io::{PhysicsDatabase, SimSpec};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, SpectOrbit, VoxelPhantom, VoxelSource,
};
use std::path::Path;
use std::sync::Arc;

#[test]
fn gpu_benchmark_matches_golden_oracle() {
    let Ok(gpu) = GpuEngine::new() else {
        eprintln!("No wgpu GPU adapter available; skipping GPU parity test.");
        return;
    };

    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simind.toml");
    let spec = SimSpec::from_file(&spec_path).expect("parse examples/simind.toml");
    let (cfg, ini, erf, _wins) = spec.to_engine_configs(&db).expect("lower spec");

    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini,
        db.material(&spec.phantom.material).expect("h2o"),
        db.material(&spec.detector.crystal).expect("nai"),
        None,
        Some(db.material("pmt").expect("pmt")),
        erf,
    ));

    let out = gpu
        .run_simulation(
            &ctx,
            &RunOptions {
                seed: 2026,
                histories_override: Some(1_000_000),
                input_name: "examples/simind.toml".to_owned(),
                output_name: "gpu_parity".to_owned(),
                command_line: "cargo test".to_owned(),
            },
        )
        .expect("GPU simulation succeeded");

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
}

#[test]
fn gpu_voxel_spect_matches_cpu() {
    let Ok(gpu) = GpuEngine::new() else {
        return;
    };
    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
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
    )
    .expect("parse voxel spec");

    let (cfg, ini, erf, _wins) = spec.to_engine_configs(&db).expect("lower spec");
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
    let isotope = IsotopeSampler::from_table(&db.isotope("tc99m").expect("tc99m"));
    let orbit = SpectOrbit::from_config(&cfg);
    let collimator = Collimator::from_config(&cfg, &ini, 50.0);
    let detector = ScintillationDetector::from_config(&cfg, &ini, erf);

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table: db.material("h2o").expect("h2o"),
        phantom_secondary_table: Some(db.material("bone").expect("bone")),
        crystal_table: db.material("nai").expect("nai"),
        collimator_table: Some(db.material("pb_sb2").expect("pb_sb2")),
        cover_table: None,
        backscatter_table: Some(db.material("pmt").expect("pmt")),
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
        extra_scoring: simind_engine::ExtraScoringConfig::default(),
    });

    let opts = RunOptions {
        seed: 77,
        histories_override: Some(250_000),
        input_name: "voxel_test".to_owned(),
        output_name: "voxel_test".to_owned(),
        command_line: "cargo test".to_owned(),
    };
    let cpu = run_simulation(&ctx, &opts);
    let gpu_out = gpu.run_simulation(&ctx, &opts).expect("GPU voxel SPECT");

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
    let cpu_sw = cpu.scattwin.as_ref().expect("cpu scattwin");
    let gpu_sw = gpu_out.scattwin.as_ref().expect("gpu scattwin");
    let cpu_w0: f64 = cpu_sw.total_proj.index_axis(ndarray::Axis(0), 0).sum();
    let gpu_w0: f64 = gpu_sw.total_proj.index_axis(ndarray::Axis(0), 0).sum();
    assert!(
        (gpu_w0 - cpu_w0).abs() / cpu_w0 < 0.03,
        "ScattWin window 0 mismatch: CPU={cpu_w0}, GPU={gpu_w0}"
    );
}

#[test]
fn gpu_mc_collimator_and_cover_match_cpu() {
    let Ok(gpu) = GpuEngine::new() else {
        return;
    };
    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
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
    )
    .expect("parse mc spec");

    let (cfg, ini, erf, wins) = spec.to_engine_configs(&db).expect("lower spec");
    let phantom = PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg));
    let source = SourceModel::Analytical(AnalyticalSource::from_config(&cfg));
    let isotope = IsotopeSampler::from_table(&db.isotope("i131").expect("i131"));
    let orbit = SpectOrbit::from_config(&cfg);
    let collimator = Collimator::from_config(&cfg, &ini, 50.0);
    let detector = ScintillationDetector::from_config(&cfg, &ini, erf);

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table: db.material("h2o").expect("h2o"),
        phantom_secondary_table: None,
        crystal_table: db.material("nai").expect("nai"),
        collimator_table: Some(db.material("pb_sb2").expect("pb_sb2")),
        cover_table: Some(db.material("al").expect("al")),
        backscatter_table: Some(db.material("pmt").expect("pmt")),
        source,
        phantom,
        isotope,
        orbit,
        collimator,
        detector,
        czt_detector: None,
        energy_windows: wins,
        extra_scoring: simind_engine::ExtraScoringConfig::default(),
    });

    let opts = RunOptions {
        seed: 99,
        histories_override: Some(1_000_000),
        input_name: "mc_i131".to_owned(),
        output_name: "mc_i131".to_owned(),
        command_line: "cargo test".to_owned(),
    };
    let cpu = run_simulation(&ctx, &opts);
    let gpu_out = gpu.run_simulation(&ctx, &opts).expect("GPU MC collimator");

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
}
