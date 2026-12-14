//! End-to-end determinism and multi-collimator preset suite using `SimSpec` + embedded `physics.pack`.

use simind_engine::{run_simulation, RunOptions, SimulationContext};
use simind_io::{PhysicsDatabase, SimSpec};
use std::sync::Arc;

#[test]
fn deterministic_seed_reproducibility_on_benchmark() {
    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
    let spec = SimSpec::default();
    let (cfg, ini, erf, _wins) = spec.to_engine_configs(&db).expect("lower spec");

    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini,
        db.material("h2o").expect("h2o"),
        db.material("nai").expect("nai"),
        None,
        Some(db.material("pmt").expect("pmt")),
        erf,
    ));

    let opts = RunOptions {
        seed: 2026,
        histories_override: Some(100_000),
        input_name: "det_test".to_owned(),
        output_name: "det_out".to_owned(),
        command_line: "cargo test".to_owned(),
    };

    let out1 = run_simulation(&ctx, &opts);
    let out2 = run_simulation(&ctx, &opts);
    assert_eq!(out1.summary.detector_hits, out2.summary.detector_hits);
    assert!(
        (out1.summary.sensitivity_cps_mbq - out2.summary.sensitivity_cps_mbq).abs() < 1e-12,
        "non-deterministic sensitivity"
    );
}

#[test]
fn collimator_preset_suite_runs_cleanly() {
    let db = PhysicsDatabase::embedded().expect("embedded physics.pack");
    let h2o = db.material("h2o").expect("h2o");
    let nai = db.material("nai").expect("nai");
    let pmt = db.material("pmt").expect("pmt");

    for preset in ["ge-lehr", "ge-legp", "ge-megp", "ge-hegp"] {
        let mut spec = SimSpec::default();
        spec.collimator.preset = Some(preset.to_owned());
        spec.simulation.histories = 15_000;
        let (cfg, ini, erf, _wins) = spec.to_engine_configs(&db).expect("lower spec");

        let ctx = Arc::new(SimulationContext::new(
            cfg,
            ini,
            h2o.clone(),
            nai.clone(),
            None,
            Some(pmt.clone()),
            erf,
        ));
        let out = run_simulation(
            &ctx,
            &RunOptions {
                seed: 42,
                histories_override: Some(15_000),
                input_name: preset.to_owned(),
                output_name: preset.to_owned(),
                command_line: "cargo test".to_owned(),
            },
        );
        assert!(
            out.summary.detector_hits > 500 && out.summary.sensitivity_cps_mbq > 0.0,
            "preset {preset} produced insufficient hits ({})",
            out.summary.detector_hits
        );
    }
}
