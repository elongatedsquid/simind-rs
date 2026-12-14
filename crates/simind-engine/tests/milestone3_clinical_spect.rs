//! Milestone 3 integration tests: voxel phantoms/sources, Zubal `.dat`/`.zub`,
//! Monte Carlo & Dual collimators (`collim_1_`), `.isd` isotopes, SPECT rotation, and `scattwin`.

use glam::DVec3;
use simind_core::{EnergyResModel, RngKind};
use simind_detector::{Collimator, ScintillationDetector};
use simind_engine::{
    PhantomModel, RunOptions, SimulationContext, SourceModel, run_simulation,
};
use simind_io::{aux, cr4, ini, isd, smc, voxel};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, SpectOrbit, VoxelPhantom, VoxelSource,
};
use std::path::Path;
use std::sync::Arc;

const ROOT: &str = "/home/malte/Archive/simind";

#[test]
fn zubal_voxel_spect_and_scattwin_run_cleanly() {
    let root = Path::new(ROOT);
    let smc_dir = root.join("smc_dir");
    let tut = root.join("tutorial");

    let mut cfg = smc::read_smc_file(tut.join("mdp_spect.smc")).expect("mdp_spect.smc");
    // Use 4 projections in unit test for fast CI
    cfg.params.set(29, 4.0).expect("set 4 proj");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("simind.ini");

    let tissue = cr4::read_cr4_file(smc_dir.join("tissue.cr4")).expect("tissue.cr4");
    let bone = cr4::read_cr4_file(smc_dir.join("bone.cr4")).expect("bone.cr4");
    let nai = cr4::read_cr4_file(smc_dir.join("nai.cr4")).expect("nai.cr4");
    let al = cr4::read_cr4_file(smc_dir.join("al.cr4")).expect("al.cr4");
    let perspex = cr4::read_cr4_file(smc_dir.join("perspex.cr4")).expect("perspex.cr4");
    let organs = aux::read_zub_file(tut.join("phantom.zub")).expect("phantom.zub");
    let windows = aux::read_win_file(tut.join("jaszak.win")).expect("jaszak.win");
    let tc99m = isd::read_isd_file(smc_dir.join("tc99m.isd")).expect("tc99m.isd");

    let codes = voxel::read_voxel_u8(
        smc_dir.join("vox_man.dat"),
        cfg.params.density_matrix_i(),
        cfg.params.density_matrix_j(),
        cfg.params.ct_start_slice(),
        cfg.params.ct_num_slices(),
    )
    .expect("vox_man.dat");
    let (dens, act) = voxel::decode_zubal_volume(&codes, &organs);
    let dx = (2.0 * cfg.params.phantom_half_dims_cm()[0]) / (cfg.params.ct_num_slices() as f64);
    let pix = cfg.params.ct_pixel_size_cm();
    let vox_size = DVec3::new(dx, pix, pix);

    let phantom = PhantomModel::Voxel(VoxelPhantom::new(
        dens,
        vox_size,
        f64::from(ini_cfg.bone_density_threshold_mg_cm3) * 1.0e-3,
        cfg.params.ct_step_size_cm(),
    ));
    let source = SourceModel::Voxel(VoxelSource::from_volume(&act, vox_size, DVec3::ZERO));
    let orbit = SpectOrbit::from_config(&cfg);
    assert_eq!(orbit.angles_rad.len(), 4);

    let ctx = Arc::new(SimulationContext {
        collimator: Collimator::from_config(&cfg, &ini_cfg, 100.0),
        detector: ScintillationDetector::from_config(&cfg, &ini_cfg, EnergyResModel::default()),
        config: cfg,
        ini: ini_cfg,
        phantom_table: tissue,
        phantom_secondary_table: Some(bone),
        crystal_table: nai,
        collimator_table: None,
        cover_table: Some(al),
        backscatter_table: Some(perspex),
        source,
        phantom,
        isotope: IsotopeSampler::from_table(&tc99m),
        orbit,
        energy_windows: windows,
    });

    let opts = RunOptions {
        rng_kind: RngKind::Xoshiro,
        seed: 777,
        histories_override: Some(10_000),
        input_name: "mdp_spect".to_owned(),
        output_name: "mdp_spect_test".to_owned(),
        command_line: String::new(),
    };

    let out = run_simulation(&ctx, &opts);
    assert_eq!(out.projections.shape(), &[4, 128, 128]);
    assert!(out.summary.detector_hits > 0);
    assert!(out.summary.sensitivity_cps_mbq > 0.0);
    let sw = out.scattwin.expect("scattwin active");
    assert_eq!(sw.windows.len(), 7);
    assert!(sw.total_proj.sum() > 0.0);
}

#[test]
fn monte_carlo_collimator_transmits_photons() {
    let root = Path::new(ROOT);
    let smc_dir = root.join("smc_dir");
    let mut cfg = smc::read_smc_file(root.join("simind.smc")).expect("simind.smc");
    // Switch collimator routine (Index 53) to 1 = MonteCarlo
    cfg.params.set(53, 1.0).expect("set MC collimator");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("simind.ini");

    let h2o = cr4::read_cr4_file(smc_dir.join("h2o.cr4")).expect("h2o.cr4");
    let nai = cr4::read_cr4_file(smc_dir.join("nai.cr4")).expect("nai.cr4");
    let pmt = cr4::read_cr4_file(smc_dir.join("pmt.cr4")).expect("pmt.cr4");
    let pb = cr4::read_cr4_file(smc_dir.join("pb_sb2.cr4")).expect("pb_sb2.cr4");

    let ctx = Arc::new(SimulationContext {
        collimator: Collimator::from_config(&cfg, &ini_cfg, 100.0),
        detector: ScintillationDetector::from_config(&cfg, &ini_cfg, EnergyResModel::default()),
        source: SourceModel::Analytical(AnalyticalSource::from_config(&cfg)),
        phantom: PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg)),
        isotope: IsotopeSampler::Monoenergetic(140.0),
        orbit: SpectOrbit::from_config(&cfg),
        config: cfg,
        ini: ini_cfg,
        phantom_table: h2o,
        phantom_secondary_table: None,
        crystal_table: nai,
        collimator_table: Some(pb),
        cover_table: None,
        backscatter_table: Some(pmt),
        energy_windows: Vec::new(),
    });

    let opts = RunOptions {
        rng_kind: RngKind::Xoshiro,
        seed: 12345,
        histories_override: Some(50_000),
        input_name: "simind_mc".to_owned(),
        output_name: "simind_mc_test".to_owned(),
        command_line: String::new(),
    };

    let out = run_simulation(&ctx, &opts);
    assert!(out.summary.detector_hits > 1000, "hits = {}", out.summary.detector_hits);
    assert!(
        out.summary.sensitivity_cps_mbq > 20.0 && out.summary.sensitivity_cps_mbq < 90.0,
        "MC collimator sensitivity = {}",
        out.summary.sensitivity_cps_mbq
    );
}
