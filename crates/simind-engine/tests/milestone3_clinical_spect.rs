//! Voxel SPECT + multi-window NIfTI scoring + Monte Carlo collimator integration tests.

use glam::DVec3;
use ndarray::Array3;
use simind_core::EnergyWindow;
use simind_detector::{Collimator, ScintillationDetector};
use simind_engine::{run_simulation, PhantomModel, RunOptions, SimulationContext, SourceModel};
use simind_io::{read_nifti_f32, write_nifti_f32, PhysicsDatabase, SimSpec};
use simind_physics::{IsotopeSampler, SpectOrbit, VoxelPhantom, VoxelSource};
use std::sync::Arc;

#[test]
fn voxel_nifti_spect_and_scattwin_run_cleanly() {
    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
    let mut spec = SimSpec::default();
    spec.simulation.histories = 15_000;
    spec.orbit.spect_mode = true;
    spec.orbit.num_projections = 4;
    spec.scoring.extra_windows = vec![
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
    ];

    let (cfg, ini, erf, wins) = spec.to_engine_configs(&db).expect("lower spec");

    // Build synthetic 16x16x16 water cylinder + central hot sphere and round-trip via NIfTI
    let mut density = Array3::<f32>::zeros((16, 16, 16));
    let mut activity = Array3::<f32>::zeros((16, 16, 16));
    for z in 2..14 {
        for y in 2..14 {
            for x in 2..14 {
                let dx = (x as f32) - 7.5;
                let dy = (y as f32) - 7.5;
                let dz = (z as f32) - 7.5;
                if dx * dx + dy * dy <= 25.0 {
                    density[[z, y, x]] = 1.0;
                }
                if dx * dx + dy * dy + dz * dz <= 6.25 {
                    activity[[z, y, x]] = 1.0;
                }
            }
        }
    }

    let tmp = std::env::temp_dir().join("simind_rs_voxel_test");
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let spacing = [1.0, 1.0, 1.0];
    let dens_path = tmp.join("density.nii.gz");
    let act_path = tmp.join("activity.nii.gz");
    write_nifti_f32(&dens_path, &density, spacing).expect("write density");
    write_nifti_f32(&act_path, &activity, spacing).expect("write activity");

    let (dens_loaded, sp_d) = read_nifti_f32(&dens_path).expect("read density");
    let (act_loaded, sp_a) = read_nifti_f32(&act_path).expect("read activity");

    let phantom_tbl = db.material("h2o").expect("h2o");
    let bone_tbl = db.material("bone").expect("bone");
    let crystal_tbl = db.material("nai").expect("nai");
    let bs_tbl = db.material("pmt").expect("pmt");
    let tc99m = db.isotope("tc99m").expect("tc99m");

    let orbit = SpectOrbit::from_config(&cfg);
    let collimator = Collimator::from_config(&cfg, &ini, 50.0);
    let detector = ScintillationDetector::from_config(&cfg, &ini, erf);

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table: phantom_tbl,
        phantom_secondary_table: Some(bone_tbl),
        crystal_table: crystal_tbl,
        collimator_table: None,
        cover_table: None,
        backscatter_table: Some(bs_tbl),
        source: SourceModel::Voxel(VoxelSource::from_volume(
            &act_loaded,
            DVec3::from(sp_a),
            DVec3::ZERO,
        )),
        phantom: PhantomModel::Voxel(VoxelPhantom::new(
            dens_loaded,
            DVec3::from(sp_d),
            1.17,
            0.5,
        )),
        isotope: IsotopeSampler::from_table(&tc99m),
        orbit,
        collimator,
        detector,
        czt_detector: None,
        energy_windows: wins,
        extra_scoring: simind_engine::ExtraScoringConfig::default(),
    });

    let opts = RunOptions {
        seed: 7,
        histories_override: Some(15_000),
        input_name: "voxel_test".to_owned(),
        output_name: "voxel_out".to_owned(),
        command_line: "cargo test".to_owned(),
    };

    let out = run_simulation(&ctx, &opts);
    assert_eq!(out.projections.dim().0, 4);
    assert!(out.summary.detector_hits > 1_000);
    let sw = out.scattwin.as_ref().expect("scattwin active");
    assert!(sw.total_proj.sum() > 0.0);
    sw.write_window_nifti(&tmp).expect("write window nifti");
    assert!(tmp.join("window_1_total.nii.gz").exists());
}

#[test]
fn monte_carlo_collimator_transmits_photons() {
    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
    let mut spec = SimSpec::default();
    spec.collimator.mode = "monte_carlo".to_owned();
    spec.simulation.histories = 20_000;
    let (cfg, ini, erf, _wins) = spec.to_engine_configs(&db).expect("lower spec");

    let phantom_tbl = db.material("h2o").expect("h2o");
    let crystal_tbl = db.material("nai").expect("nai");
    let col_tbl = db.material("pb_sb2").expect("pb_sb2");
    let bs_tbl = db.material("pmt").expect("pmt");

    let mut ctx = SimulationContext::new(
        cfg.clone(),
        ini.clone(),
        phantom_tbl,
        crystal_tbl,
        None,
        Some(bs_tbl),
        erf,
    );
    let max_mu = col_tbl.lookup(140.0, 0).total;
    ctx.collimator = Collimator::from_config(&cfg, &ini, max_mu);
    ctx.collimator_table = Some(col_tbl);

    let opts = RunOptions {
        seed: 99,
        histories_override: Some(20_000),
        input_name: "mc_collim".to_owned(),
        output_name: "mc_out".to_owned(),
        command_line: "cargo test".to_owned(),
    };

    let out = run_simulation(&Arc::new(ctx), &opts);
    assert!(out.summary.detector_hits > 500, "MC collimator hits = {}", out.summary.detector_hits);
}
