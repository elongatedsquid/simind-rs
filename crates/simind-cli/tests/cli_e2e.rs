//! End-to-end subprocess tests for the `simind-rs` CLI binary (`main()` entrypoint,
//! `RUST_LOG` filter handling, `-j` thread pool initialization, output invariants, and exit codes).

use simind_io::output::SimulationSummary;
use simind_io::read_nifti_f32;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

type TestResult = Result<(), Box<dyn Error>>;

struct TempOut(PathBuf);

impl TempOut {
    fn new(name: &str) -> Result<Self, Box<dyn Error>> {
        let dir = std::env::temp_dir().join(format!(
            "simind_cli_e2e_{}_{}",
            std::process::id(),
            name
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempOut {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn binary_main_cpu_threads_and_spectrum_integral_invariants() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_simind-rs");
    let example_toml = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simind.toml");
    let tmp = TempOut::new("e2e_threads")?;
    let out_dir = tmp.0.join("run_j2");

    // 1. Subprocess with `-j 2` and explicit `RUST_LOG=warn`
    let status_j2 = Command::new(bin)
        .env("RUST_LOG", "warn")
        .arg(&example_toml)
        .arg("-o")
        .arg(&out_dir)
        .arg("-j")
        .arg("2")
        .arg("-n")
        .arg("10000")
        .arg("--seed")
        .arg("42")
        .output()?;
    assert!(
        status_j2.status.success(),
        "simind-rs -j 2 failed: {}",
        String::from_utf8_lossy(&status_j2.stderr)
    );

    let summary: SimulationSummary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json"))?)?;
    assert!(summary.is_all_finite());
    assert_eq!(summary.total_histories, 10_000);

    // Spectrum CSV conservation invariant: sum of spectrum channels == count_rate_spectrum
    let csv = fs::read_to_string(out_dir.join("spectrum.csv"))?;
    let mut csv_sum = 0.0_f64;
    for line in csv.lines().skip(1) {
        if let Some((_, rate_str)) = line.rsplit_once(',') {
            let v: f64 = rate_str.trim().parse()?;
            assert!(v >= 0.0 && v.is_finite());
            csv_sum += v;
        }
    }
    assert!(
        (csv_sum - summary.count_rate_spectrum).abs()
            <= 1.0e-5 * summary.count_rate_spectrum.max(1.0),
        "spectrum.csv sum ({csv_sum}) != summary.count_rate_spectrum ({})",
        summary.count_rate_spectrum
    );

    // Projection NIfTI conservation invariant: sum of photopeak pixels == count_rate_ewindow (within FOV)
    let (proj, _) = read_nifti_f32(out_dir.join("projections.nii.gz"))?;
    let proj_sum: f64 = proj.iter().map(|&v| f64::from(v)).sum();
    assert!(proj.iter().all(|&v| v >= 0.0 && v.is_finite()));
    assert!(
        (proj_sum - summary.count_rate_ewindow).abs()
            <= 1.0e-3 * summary.count_rate_ewindow.max(1.0),
        "projections.nii.gz sum ({proj_sum}) != summary.count_rate_ewindow ({})",
        summary.count_rate_ewindow
    );

    // 2. Subprocess with default threads (`0`) and unset `RUST_LOG`
    let out_dir_def = tmp.0.join("run_default");
    let status_def = Command::new(bin)
        .env_remove("RUST_LOG")
        .arg(&example_toml)
        .arg("-o")
        .arg(&out_dir_def)
        .arg("-n")
        .arg("2000")
        .output()?;
    assert!(status_def.status.success());

    // 3. Subprocess with missing input file exits non-zero
    let status_err = Command::new(bin)
        .env_remove("RUST_LOG")
        .arg(tmp.0.join("does_not_exist.toml"))
        .output()?;
    assert!(!status_err.status.success());

    Ok(())
}
