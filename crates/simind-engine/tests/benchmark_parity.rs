//! Statistical parity test for `examples/simind.toml` against SIMIND V8.0 reference values.

use simind_engine::{run_simulation, RunOptions, SimulationContext};
use simind_io::{PhysicsDatabase, SimSpec};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

#[test]
fn simind_toml_benchmark_matches_golden_oracle() -> Result<(), Box<dyn Error>> {
    let db = PhysicsDatabase::embedded()?;
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simind.toml");
    let spec = SimSpec::from_file(&spec_path)?;
    let (cfg, mut ini, erf, _wins) = spec.to_engine_configs(&db)?;
    // Enable Fortran V8.0 compatibility mode when comparing directly against the Fortran V8.0 oracle
    // (31-bin CWEIGHT sin(0)=0 Rayleigh table + IMAT=3 multi-scatter continuation).
    ini.fortran_v8_compat = true;

    let phantom_tbl = db.material(&spec.phantom.material)?;
    let crystal_tbl = db.material(&spec.detector.crystal)?;
    let bs_tbl = db.material("pmt")?;

    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini,
        phantom_tbl,
        crystal_tbl,
        None,
        Some(bs_tbl),
        erf,
    ));

    let opts = RunOptions {
        seed: 2026,
        histories_override: Some(400_000),
        input_name: "examples/simind.toml".to_owned(),
        output_name: "benchmark_parity".to_owned(),
        command_line: "cargo test".to_owned(),
    };

    let out = run_simulation(&ctx, &opts);
    let s = &out.summary;

    // Golden SIMIND V8.0 reference (10M histories):
    //   AcceptanceAngle: 4.02754 deg
    //   Sensitivity:     47.5869 cps/MBq
    //   Eff(Spec):       0.9658
    //   Scatter/Primary: 0.64652
    assert!(
        (s.acceptance_angle_deg - 4.02754).abs() < 0.01,
        "acceptance angle = {}",
        s.acceptance_angle_deg
    );
    assert!(
        (s.sensitivity_cps_mbq - 47.5869).abs() / 47.5869 < 0.03,
        "sensitivity = {} cps/MBq",
        s.sensitivity_cps_mbq
    );
    assert!(
        (s.efficiency_spectrum - 0.9658).abs() < 0.01,
        "eff(spec) = {}",
        s.efficiency_spectrum
    );
    assert!(
        (s.scatter_to_primary - 0.64652).abs() / 0.64652 < 0.04,
        "scatter/primary = {}",
        s.scatter_to_primary
    );
    Ok(())
}
