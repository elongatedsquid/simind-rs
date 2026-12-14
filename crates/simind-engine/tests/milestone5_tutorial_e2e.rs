//! Milestone 5 end-to-end verification across `tutorial/*.smc` configs and both RNG backends.

use simind_core::{EnergyResModel, RngKind};
use simind_engine::{run_simulation, RunOptions, SimulationContext};
use simind_io::{cr4, ini, smc};
use std::path::Path;
use std::sync::Arc;

const ROOT: &str = "/home/malte/Archive/simind";

#[test]
fn xoshiro_and_ranmar_agree_statistically_on_simind_smc() {
    let root = Path::new(ROOT);
    let smc_dir = root.join("smc_dir");
    let cfg = smc::read_smc_file(root.join("simind.smc")).expect("simind.smc");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("simind.ini");
    let h2o = cr4::read_cr4_file(smc_dir.join("h2o.cr4")).expect("h2o.cr4");
    let nai = cr4::read_cr4_file(smc_dir.join("nai.cr4")).expect("nai.cr4");
    let pmt = cr4::read_cr4_file(smc_dir.join("pmt.cr4")).expect("pmt.cr4");

    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini_cfg,
        h2o,
        nai,
        None,
        Some(pmt),
        EnergyResModel::default(),
    ));

    let out_x = run_simulation(
        &ctx,
        &RunOptions {
            rng_kind: RngKind::Xoshiro,
            seed: 1234,
            histories_override: Some(150_000),
            input_name: "simind".to_owned(),
            output_name: "x".to_owned(),
            command_line: String::new(),
        },
    );
    let out_r = run_simulation(
        &ctx,
        &RunOptions {
            rng_kind: RngKind::Ranmar,
            seed: 1234,
            histories_override: Some(150_000),
            input_name: "simind".to_owned(),
            output_name: "r".to_owned(),
            command_line: String::new(),
        },
    );

    let rel_diff = (out_x.summary.sensitivity_cps_mbq - out_r.summary.sensitivity_cps_mbq).abs()
        / out_x.summary.sensitivity_cps_mbq;
    assert!(
        rel_diff < 0.02,
        "Xoshiro ({}) vs Ranmar ({}) differed by {:.2}%",
        out_x.summary.sensitivity_cps_mbq,
        out_r.summary.sensitivity_cps_mbq,
        rel_diff * 100.0
    );
}

#[test]
fn tutorial_collimator_suite_runs_cleanly() {
    let root = Path::new(ROOT);
    let smc_dir = root.join("smc_dir");
    let tut = root.join("tutorial");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("simind.ini");
    let h2o = cr4::read_cr4_file(smc_dir.join("h2o.cr4")).expect("h2o.cr4");
    let nai = cr4::read_cr4_file(smc_dir.join("nai.cr4")).expect("nai.cr4");
    let al = cr4::read_cr4_file(smc_dir.join("al.cr4")).expect("al.cr4");

    for name in ["point.smc", "lehr.smc", "legp.smc", "megp.smc", "hegp.smc", "nema.smc"] {
        let mut cfg = smc::read_smc_file(tut.join(name)).expect(name);
        // Disable SPECT multi-projection for quick E2E sweep
        let _ = cfg.flags.set(5, false);
        let ctx = Arc::new(SimulationContext::new(
            cfg,
            ini_cfg.clone(),
            h2o.clone(),
            nai.clone(),
            Some(al.clone()),
            None,
            EnergyResModel::default(),
        ));
        let out = run_simulation(
            &ctx,
            &RunOptions {
                rng_kind: RngKind::Xoshiro,
                seed: 7,
                histories_override: Some(10_000),
                input_name: name.to_owned(),
                output_name: "e2e".to_owned(),
                command_line: String::new(),
            },
        );
        assert!(
            out.summary.detector_hits > 0,
            "{name} produced zero detector hits"
        );
        assert!(
            out.summary.sensitivity_cps_mbq > 0.0,
            "{name} produced zero sensitivity"
        );
    }
}
