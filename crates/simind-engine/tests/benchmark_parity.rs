//! Differential verification test comparing `simind-rs` against the golden `simind.res` benchmark.

use simind_core::{EnergyResModel, RngKind};
use simind_engine::{run_simulation, RunOptions, SimulationContext};
use simind_io::{cr4, ini, smc};
use std::path::Path;
use std::sync::Arc;

const ROOT: &str = "/home/malte/Archive/simind";

#[test]
fn simind_smc_benchmark_matches_golden_oracle() {
    let root = Path::new(ROOT);
    let smc_dir = root.join("smc_dir");
    let cfg = smc::read_smc_file(root.join("simind.smc")).expect("read simind.smc");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("read simind.ini");
    let phantom_table = cr4::read_cr4_file(smc_dir.join("h2o.cr4")).expect("h2o.cr4");
    let crystal_table = cr4::read_cr4_file(smc_dir.join("nai.cr4")).expect("nai.cr4");
    let backscatter_table = cr4::read_cr4_file(smc_dir.join("pmt.cr4")).expect("pmt.cr4");

    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini_cfg,
        phantom_table,
        crystal_table,
        None,
        Some(backscatter_table),
        EnergyResModel::default(),
    ));

    // Run 200k histories in debug/test mode for fast CI (<1s) with tight statistical tolerance
    let opts = RunOptions {
        rng_kind: RngKind::Xoshiro,
        seed: 1_802_937_3,
        histories_override: Some(200_000),
        input_name: "simind".to_owned(),
        output_name: "simind_test".to_owned(),
        command_line: String::new(),
    };

    let out = run_simulation(&ctx, &opts);
    let s = &out.summary;

    // Golden reference from /home/malte/Archive/simind/simind.res:
    //   Sensitivity Cps/MBq: 47.5869
    //   Efficiency spectrum: 0.9658
    //   Efficiency E-window: 0.4228
    //   Scatter/Primary....: 0.64652
    assert!(
        (s.sensitivity_cps_mbq - 47.5869).abs() / 47.5869 < 0.03,
        "sensitivity {} vs golden 47.5869",
        s.sensitivity_cps_mbq
    );
    assert!(
        (s.efficiency_spectrum - 0.9658).abs() < 0.01,
        "eff_spec {} vs golden 0.9658",
        s.efficiency_spectrum
    );
    assert!(
        (s.efficiency_ewindow - 0.4228).abs() < 0.02,
        "eff_ewin {} vs golden 0.4228",
        s.efficiency_ewindow
    );
    assert!(
        (s.scatter_to_primary - 0.64652).abs() / 0.64652 < 0.05,
        "scatter/primary {} vs golden 0.64652",
        s.scatter_to_primary
    );
}
