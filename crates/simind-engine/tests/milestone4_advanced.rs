//! Milestone 4 integration tests: Jaszczak spheres, CZT detector, specialized collimators,
//! hardcoded isotopes (I-123/I-131/In-111), and scoring backends.

use glam::DVec3;
use simind_core::{EnergyResModel, Photon, RngKind, XoshiroRng};
use simind_detector::{
    Collimator, CztDetector, FanBeamCollimator, PinholeCollimator, ScintillationDetector,
    SlitSlatCollimator,
};
use simind_engine::{PhantomModel, RunOptions, SimulationContext, SourceModel, run_simulation};
use simind_io::{aux, cr4, ini, smc};
use simind_physics::{AnalyticalPhantom, IsotopeSampler, JaszczakSource, SpectOrbit};
use simind_scoring::{ListmodeScorer, LukeScorer, PenetrateScorer, PixSpectraScorer, StdErrorScorer};
use std::path::Path;
use std::sync::Arc;

const ROOT: &str = "/home/malte/Archive/simind";

#[test]
fn jaszczak_spheres_simulation_runs_and_scores() {
    let root = Path::new(ROOT);
    let smc_dir = root.join("smc_dir");
    let tut = root.join("tutorial");

    let mut cfg = smc::read_smc_file(tut.join("jaszak.smc")).expect("jaszak.smc");
    cfg.params.set(29, 2.0).expect("2 projections");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("simind.ini");
    let spheres = aux::read_jaszak_inp(tut.join("jaszak.inp")).expect("jaszak.inp");
    let h2o = cr4::read_cr4_file(smc_dir.join("h2o.cr4")).expect("h2o.cr4");
    let nai = cr4::read_cr4_file(smc_dir.join("nai.cr4")).expect("nai.cr4");

    let ctx = Arc::new(SimulationContext {
        collimator: Collimator::from_config(&cfg, &ini_cfg, 100.0),
        detector: ScintillationDetector::from_config(&cfg, &ini_cfg, EnergyResModel::default()),
        source: SourceModel::Jaszczak(JaszczakSource::new(spheres, DVec3::ZERO)),
        phantom: PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg)),
        isotope: IsotopeSampler::i131(),
        orbit: SpectOrbit::from_config(&cfg),
        config: cfg,
        ini: ini_cfg,
        phantom_table: h2o,
        phantom_secondary_table: None,
        crystal_table: nai,
        collimator_table: None,
        cover_table: None,
        backscatter_table: None,
        energy_windows: Vec::new(),
    });

    let out = run_simulation(
        &ctx,
        &RunOptions {
            rng_kind: RngKind::Xoshiro,
            seed: 42,
            histories_override: Some(20_000),
            input_name: "jaszak".to_owned(),
            output_name: "jaszak_test".to_owned(),
            command_line: String::new(),
        },
    );
    assert!(out.summary.detector_hits > 0);
}

#[test]
fn czt_detector_and_special_collimators_and_scorers() {
    let smc_dir = Path::new(ROOT).join("smc_dir");
    let czt_tbl = cr4::read_cr4_file(smc_dir.join("cdte.cr4")).expect("cdte.cr4");

    let czt = CztDetector {
        z_front_cm: 20.0,
        thickness_z_cm: 0.5,
        half_length_x_cm: 10.0,
        half_width_y_cm: 10.0,
        pixel_pitch_cm: 0.246,
        electron_mpath_cm: 5.0,
        hole_mpath_cm: 0.5,
        cie_grid: None,
        fwhm_electronic_kev: 3.5,
        simulate_xrays: true,
        cutoff_kev: 5.0,
        exclude_mask: 0,
    };

    let mut rng = XoshiroRng::from_seed_u64(99);
    let mut hits = 0;
    let mut lm = ListmodeScorer::new();
    let mut pen = PenetrateScorer::new(16, 16);
    let mut std_sc = StdErrorScorer::new(16, 16);
    let mut pix_sp = PixSpectraScorer::new(16, 16, 256, 1.0);
    let mut luke = LukeScorer::new(32, 0.5);

    for _ in 0..500 {
        let mut p = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 140.0, 1.0);
        if let Some(det) = czt.transport(&mut p, &czt_tbl, &mut rng) {
            hits += 1;
            lm.record(det.detected_xy_cm[0], det.detected_xy_cm[1], det.detected_energy_kev, det.weight, 0, 0, 0, false);
            pen.record(8, 8, det.weight, 0);
            std_sc.record(8, 8, det.weight);
            pix_sp.record(8, 8, det.detected_energy_kev, det.weight);
            luke.record(det.detected_xy_cm[0], det.detected_xy_cm[1], det.weight);
        }
    }
    assert!(hits > 350, "expected high CdTe/CZT detection efficiency, got {hits}/500");
    assert_eq!(lm.events.len(), hits);
    assert!(std_sc.std_error_map()[[8, 8]] > 0.0);

    // Smoke-test Pinhole, FanBeam, and SlitSlat collimators on an on-axis ray
    let ph = PinholeCollimator {
        z_aperture_cm: 10.0,
        z_detector_cm: 25.0,
        aperture_radius_cm: 0.2,
        half_cone_rad: 1.0,
        offset_xy_cm: [0.0, 0.0],
    };
    let mut p1 = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
    assert!(ph.transmit(&mut p1));

    let fb = FanBeamCollimator {
        z_detector_cm: 25.0,
        length_cm: 4.0,
        focal_length_cm: 35.0,
        equiv_hole_radius_cm: 0.1,
        unit_cell_area_cm2: 0.04,
    };
    let mut p2 = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
    assert!(fb.transmit(&mut p2));

    let ss = SlitSlatCollimator {
        z_slit_cm: 10.0,
        z_detector_cm: 25.0,
        slit_half_width_y_cm: 0.2,
        slat_length_cm: 4.0,
        slat_gap_x_cm: 0.2,
        slat_pitch_x_cm: 0.25,
    };
    let mut p3 = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
    assert!(ss.transmit(&mut p3));
}
