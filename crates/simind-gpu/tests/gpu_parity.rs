//! GPU parity test verifying `wgpu` compute execution matches CPU & SIMIND V8.0 oracle values.

use simind_engine::{RunOptions, SimulationContext};
use simind_gpu::GpuEngine;
use simind_io::{PhysicsDatabase, SimSpec};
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
