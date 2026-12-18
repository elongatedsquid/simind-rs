//! End-to-end subprocess and library tests for `simind-cli` (`main.rs` + `lib.rs`).

use ndarray::Array3;
use simind_cli::{compute_hits_per_sec, dispatch_gpu_or_fallback, run_cli, Cli};
use simind_engine::{RunOptions, SimulationContext};
use simind_io::output::SimulationSummary;
use simind_io::{read_nifti_f32, write_nifti_f32, PhysicsDatabase, SimSpec};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

type TestResult = Result<(), Box<dyn Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempOut(PathBuf);

impl TempOut {
    fn new(name: &str) -> Result<Self, Box<dyn Error>> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "simind_cli_e2e_{}_{}_{}",
            std::process::id(),
            name,
            seq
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

fn base_cli(input: PathBuf, output: PathBuf) -> Cli {
    Cli {
        input,
        output,
        physics_pack: None,
        threads: 0,
        seed: None,
        histories: Some(2_000),
        mhd: false,
        gpu: false,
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

#[test]
fn hits_per_sec_and_gpu_error_propagation_invariants() -> TestResult {
    assert_eq!(compute_hits_per_sec(1_000, 0.5), 2_000);
    assert_eq!(compute_hits_per_sec(1_000, 0.0), 0);
    assert_eq!(compute_hits_per_sec(1_000, -2.0), 0);
    assert_eq!(compute_hits_per_sec(1_000, f64::NAN), 0);
    assert_eq!(compute_hits_per_sec(1_000, f64::INFINITY), 0);

    let db = PhysicsDatabase::embedded()?;
    let spec = SimSpec::from_toml_str(
        r#"
[simulation]
histories = 500
seed = 1
[source]
kind = "point"
energy_kev = 140.5
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [4.0, 4.0, 4.0]
[collimator]
preset = "ge-legp"
[detector]
crystal = "nai"
"#,
        "helper_spec",
    )?;
    let (cfg, ini, erf, _) = spec.to_engine_configs(&db)?;
    let ctx = Arc::new(SimulationContext::new(
        cfg,
        ini,
        db.material("h2o")?,
        db.material("nai")?,
        None,
        None,
        erf,
    ));
    let opts = RunOptions {
        seed: 1,
        histories_override: Some(500),
        input_name: "in".to_owned(),
        output_name: "out".to_owned(),
        command_line: "test".to_owned(),
    };

    assert!(dispatch_gpu_or_fallback(Err(simind_gpu::GpuError::NoAdapter), &ctx, &opts).is_err());
    assert!(dispatch_gpu_or_fallback(
        Err(simind_gpu::GpuError::Unsupported("test-mode".to_owned())),
        &ctx,
        &opts,
    )
    .is_ok());
    Ok(())
}

#[test]
fn cli_error_contexts_reject_invalid_inputs_cleanly() -> TestResult {
    let tmp = TempOut::new("errors")?;

    let valid_toml = tmp.0.join("valid.toml");
    fs::write(
        &valid_toml,
        "[source]\nenergy_kev = 140.5\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n",
    )?;
    let mut c_pack = base_cli(valid_toml.clone(), tmp.0.join("out1"));
    c_pack.physics_pack = Some(tmp.0.join("missing.pack"));
    assert!(run_cli(&c_pack).is_err());
    assert!(run_cli(&base_cli(tmp.0.join("missing.toml"), tmp.0.join("out2"))).is_err());

    let invalid_cases = [
        "[collimator]\npreset = \"unknown-preset\"\n",
        "[phantom]\nmaterial = \"unobtanium\"\n",
        "[phantom]\nmaterial = \"h2o\"\nsecondary_material = \"unobtanium\"\n",
        "[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"kryptonite\"\n",
        "[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n[collimator]\nmaterial = \"unobtanium\"\n",
        "[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\ncover_material = \"unobtanium\"\ncover_thickness_cm = 0.2\n",
        "[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\nbackscatter_material = \"unobtanium\"\nsimulate_backscatter = true\n",
        "[source]\nisotope = \"unobtanium-999\"\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n",
        "[phantom]\nkind = \"voxel\"\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n",
        "[phantom]\nkind = \"voxel\"\nfile = \"nope.nii.gz\"\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n",
        "[source]\nkind = \"voxel\"\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n",
        "[source]\nkind = \"voxel\"\nfile = \"nope.nii.gz\"\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n",
    ];
    for (idx, snippet) in invalid_cases.iter().enumerate() {
        let p = tmp.0.join(format!("bad_{idx}.toml"));
        fs::write(&p, snippet)?;
        assert!(run_cli(&base_cli(p, tmp.0.join(format!("out_bad_{idx}")))).is_err());
    }

    let blocker = tmp.0.join("blocker_file");
    fs::write(&blocker, "x")?;
    assert!(run_cli(&base_cli(valid_toml, blocker.join("child"))).is_err());
    Ok(())
}

#[test]
fn cli_voxel_spect_scorers_external_pack_and_conservation_invariants() -> TestResult {
    let tmp = TempOut::new("voxel_full")?;

    let pack_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/physics.pack");
    assert!(pack_path.exists());

    let mut dens = Array3::<f32>::zeros((8, 8, 8));
    let mut act = Array3::<f32>::zeros((8, 8, 8));
    dens.fill(1.0);
    act[[4, 4, 4]] = 1.0;
    write_nifti_f32(tmp.0.join("dens.nii.gz"), &dens, [1.0, 1.0, 1.0])?;
    write_nifti_f32(tmp.0.join("act.nii.gz"), &act, [1.0, 1.0, 1.0])?;

    let spec_toml = tmp.0.join("voxel_mc.toml");
    fs::write(
        &spec_toml,
        r#"
[simulation]
histories = 4_000
seed = 99
max_scatter_orders = 2

[source]
kind = "voxel"
file = "act.nii.gz"
isotope = "tc99m"
activity_mbq = 2.0

[phantom]
kind = "voxel"
file = "dens.nii.gz"
material = "h2o"
secondary_material = "bone"

[collimator]
preset = "ge-legp"
mode = "monte_carlo"
material = "pb_sb2"

[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 20.0
distance_cm = 18.0
cover_material = "al"
cover_thickness_cm = 0.1
backscatter_material = "pmt"
simulate_backscatter = true

[orbit]
spect_mode = true
num_projections = 2
radii_cm = [18.0, 20.0]

[scoring]
matrix_i = 16
matrix_j = 16
pixel_size_cm = 1.2
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
listmode = true
std_error = true
penetrate = true
pileup_dead_time_us = 2.5
extra_windows = [
    { lower_kev = 126.0, upper_kev = 154.0, scatter_flag = 0 },
]
"#,
    )?;

    let out_dir = tmp.0.join("out_voxel");
    let mut cli = base_cli(spec_toml, out_dir.clone());
    cli.physics_pack = Some(pack_path);
    cli.histories = None;
    cli.seed = Some(1234);
    cli.mhd = true;
    run_cli(&cli)?;

    let summary: SimulationSummary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json"))?)?;
    assert!(summary.is_all_finite());
    assert_eq!(summary.total_histories, 4_000);

    assert!(out_dir.join("projections.mhd").exists());
    assert!(out_dir.join("projections.raw").exists());
    assert!(out_dir.join("listmode.csv").exists());
    assert!(out_dir.join("std_error.nii.gz").exists());

    let (proj, _) = read_nifti_f32(out_dir.join("projections.nii.gz"))?;
    let (g, _) = read_nifti_f32(out_dir.join("penetrate_geom.nii.gz"))?;
    let (p, _) = read_nifti_f32(out_dir.join("penetrate_pen.nii.gz"))?;
    let (s, _) = read_nifti_f32(out_dir.join("penetrate_scat.nii.gz"))?;
    let (wt, _) = read_nifti_f32(out_dir.join("window_1_total.nii.gz"))?;
    let (ws, _) = read_nifti_f32(out_dir.join("window_1_scatter.nii.gz"))?;

    let sum_proj: f64 = proj.iter().map(|&v| f64::from(v)).sum();
    let sum_parts: f64 = g
        .iter()
        .zip(p.iter())
        .zip(s.iter())
        .map(|((&gv, &pv), &sv)| f64::from(gv + pv + sv))
        .sum();
    assert!(
        (sum_parts - sum_proj).abs() <= 1.0e-3 * sum_proj.max(1.0),
        "penetration partition sum ({sum_parts}) must match projection integral ({sum_proj})"
    );

    for (&tv, &sv) in wt.iter().zip(ws.iter()) {
        assert!(tv + 1.0e-5 >= sv && sv >= 0.0);
    }
    assert_eq!(wt.dim(), proj.dim(), "ScattWin NIfTI must preserve all SPECT projection slices");
    assert!(out_dir.join("pileup_projections.nii.gz").exists());
    Ok(())
}

#[test]
fn cli_specialized_sources_collimators_czt_and_gpu_modes() -> TestResult {
    let tmp = TempOut::new("special_modes")?;

    let jasz_toml = tmp.0.join("jasz_pinhole_czt.toml");
    fs::write(
        &jasz_toml,
        r#"
[simulation]
histories = 2_000
seed = 7

[source]
kind = "jaszczak"
energy_kev = 140.5
spheres = [
    { center_cm = [0.0, 0.0, 0.0], radii_cm = [1.5, 1.5, 1.5], activity_rel = 1.0 },
]

[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [5.0, 5.0, 5.0]

[collimator]
mode = "pinhole"
focal_length_cm = 12.0
aperture_radius_cm = 0.25
half_cone_deg = 30.0

[detector]
model = "czt"
crystal = "czt"
distance_cm = 12.0
simulate_backscatter = false
"#,
    )?;
    let mut c_jasz = base_cli(jasz_toml, tmp.0.join("out_jasz"));
    c_jasz.gpu = simind_gpu::GpuEngine::new().is_ok();
    run_cli(&c_jasz)?;

    let myo_toml = tmp.0.join("myo_fan.toml");
    fs::write(
        &myo_toml,
        r#"
[simulation]
histories = 2_000
seed = 8
[source]
kind = "myocardium"
energy_kev = 140.5
half_dims_cm = [3.0, 3.0, 4.0]
myocard_wall_thickness_cm = 1.0
myocard_defect_deg = [20.0, 80.0]
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [8.0, 8.0, 8.0]
[collimator]
preset = "ge-legp"
mode = "fan_beam"
focal_length_cm = 40.0
[detector]
crystal = "nai"
"#,
    )?;
    run_cli(&base_cli(myo_toml, tmp.0.join("out_myo")))?;

    let myo2_toml = tmp.0.join("myo_plain.toml");
    fs::write(
        &myo2_toml,
        r#"
[simulation]
histories = 1_000
seed = 9
[source]
kind = "myocard"
energy_kev = 140.5
half_dims_cm = [3.0, 3.0, 4.0]
myocard_wall_thickness_cm = 1.0
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [6.0, 6.0, 6.0]
[collimator]
mode = "slit_slat"
focal_length_cm = 10.0
slit_width_cm = 0.2
slat_height_cm = 3.0
slat_gap_cm = 0.15
slat_septa_cm = 0.05
[detector]
crystal = "nai"
"#,
    )?;
    run_cli(&base_cli(myo2_toml, tmp.0.join("out_myo2")))?;

    let trans_toml = tmp.0.join("trans.toml");
    fs::write(
        &trans_toml,
        r#"
[simulation]
histories = 2_000
seed = 10
[source]
kind = "transmission"
energy_kev = 140.5
half_dims_cm = [4.0, 4.0, 0.1]
position_cm = [0.0, 0.0, -10.0]
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [5.0, 5.0, 5.0]
[collimator]
preset = "ge-legp"
[detector]
crystal = "nai"
distance_cm = 15.0
"#,
    )?;
    run_cli(&base_cli(trans_toml, tmp.0.join("out_trans")))?;

    let anal_toml = tmp.0.join("anal.toml");
    fs::write(
        &anal_toml,
        r#"
[simulation]
histories = 5_000
seed = 55
[source]
kind = "point"
energy_kev = 140.5
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [5.0, 5.0, 5.0]
[collimator]
preset = "ge-legp"
mode = "monte_carlo"
[detector]
crystal = "nai"
[scoring]
penetrate = true
std_error = true
"#,
    )?;
    let out_cpu_a = tmp.0.join("out_cpu_a");
    let out_cpu_b = tmp.0.join("out_cpu_b");
    run_cli(&base_cli(anal_toml.clone(), out_cpu_a.clone()))?;
    run_cli(&base_cli(anal_toml.clone(), out_cpu_b.clone()))?;
    let (va, _) = read_nifti_f32(out_cpu_a.join("projections.nii.gz"))?;
    let (vb, _) = read_nifti_f32(out_cpu_b.join("projections.nii.gz"))?;
    assert_eq!(va, vb, "identical seeds must produce bit-identical projections");

    let mut c_gpu = base_cli(anal_toml, tmp.0.join("out_gpu"));
    c_gpu.gpu = simind_gpu::GpuEngine::new().is_ok();
    run_cli(&c_gpu)?;
    assert!(tmp.0.join("out_gpu/penetrate_geom.nii.gz").exists());
    assert!(tmp.0.join("out_gpu/std_error.nii.gz").exists());

    // Dual collimator (cutoff in keV from preset/penetration, NOT linear mu) + FanBeam hex preset +
    // collim_forced / pix_spectra / luke extra scorers
    let dual_toml = tmp.0.join("dual_scorers.toml");
    fs::write(
        &dual_toml,
        r#"
[simulation]
histories = 2_000
seed = 19
[source]
kind = "point"
energy_kev = 140.5
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [4.0, 4.0, 4.0]
[collimator]
preset = "ge-megp"
mode = "dual"
[detector]
crystal = "nai"
[scoring]
matrix_i = 16
matrix_j = 16
num_energy_channels = 64
kev_per_channel = 4.0
collim_forced_sigma_pix = 1.2
pix_spectra = true
luke_num_bins = 8
"#,
    )?;
    let out_dual = tmp.0.join("out_dual");
    run_cli(&base_cli(dual_toml, out_dual.clone()))?;
    assert!(out_dual.join("collim_forced.nii.gz").exists());
    assert!(out_dual.join("pix_spectra.nii.gz").exists());
    assert!(out_dual.join("luke_radial.csv").exists());
    // At 140.5 keV <= ge-megp cutoff (180 keV), Dual collimator MUST use fast analytical GTF (0 septal penetration!)
    let dual_sum: SimulationSummary =
        serde_json::from_str(&fs::read_to_string(out_dual.join("summary.json"))?)?;
    assert!(dual_sum.sensitivity_cps_mbq > 10.0);

    // Anisotropic NIfTI (nz=4, ny=8, nx=16) with [dx=0.5, dy=1.0, dz=2.0] cm -> physical 8x8x8 cm cube,
    // plus scoped library `cli.threads = 2` execution!
    let mut aniso_dens = Array3::<f32>::zeros((4, 8, 16));
    let mut aniso_act = Array3::<f32>::zeros((4, 8, 16));
    aniso_dens.fill(1.0);
    // Point source near +X corner in NIfTI axis-0 (`nx = 15`, `dx = 0.5 cm`)
    aniso_act[[2, 4, 15]] = 1.0;
    write_nifti_f32(tmp.0.join("aniso_dens.nii.gz"), &aniso_dens, [0.5, 1.0, 2.0])?;
    write_nifti_f32(tmp.0.join("aniso_act.nii.gz"), &aniso_act, [0.5, 1.0, 2.0])?;
    let aniso_toml = tmp.0.join("aniso.toml");
    fs::write(
        &aniso_toml,
        r#"
[simulation]
histories = 4_000
seed = 101
[source]
kind = "voxel"
file = "aniso_act.nii.gz"
energy_kev = 140.5
[phantom]
kind = "voxel"
file = "aniso_dens.nii.gz"
material = "h2o"
[collimator]
preset = "ge-legp"
[detector]
crystal = "nai"
distance_cm = 12.0
[scoring]
matrix_i = 16
matrix_j = 16
pixel_size_cm = 0.75
"#,
    )?;
    let out_aniso = tmp.0.join("out_aniso");
    let mut c_aniso = base_cli(aniso_toml, out_aniso.clone());
    c_aniso.threads = 2;
    c_aniso.histories = None;
    run_cli(&c_aniso)?;
    let (aniso_proj, _) = read_nifti_f32(out_aniso.join("projections.nii.gz"))?;
    // Source at nx=15 (dx=0.5 -> +3.75 cm in Y_cam => upper half j >= 8 of 16x16 matrix, NOT +15 cm out of 12 cm FOV!)
    let total_aniso: f32 = aniso_proj.iter().sum();
    assert!(
        total_aniso > 0.0,
        "anisotropic NIfTI source was mis-scaled outside FOV!"
    );

    // End-to-end Metzler pinhole_penetration + multi-anode CZT + coincident pulse-summing pileup + streaming listmode
    let full_feat_toml = tmp.0.join("full_feat.toml");
    fs::write(
        &full_feat_toml,
        r#"
[simulation]
histories = 3_000
seed = 2027

[source]
kind = "point"
energy_kev = 140.0
activity_mbq = 500.0

[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [4.0, 4.0, 4.0]

[collimator]
mode = "pinhole"
material = "pb_sb2"
focal_length_cm = 12.0
aperture_radius_cm = 0.20
half_cone_deg = 30.0
pinhole_penetration = true

[detector]
model = "czt"
crystal = "czt"
thickness_cm = 0.5
half_length_x_cm = 15.0
half_width_y_cm = 15.0
distance_cm = 10.0
simulate_backscatter = false
simulate_xrays = true
czt_pixel_pitch_cm = 0.25
czt_cloud_sigma_cm = 0.03
czt_multi_pixel = true

[scoring]
matrix_i = 32
matrix_j = 32
pixel_size_cm = 0.5
num_energy_channels = 640
kev_per_channel = 0.5
listmode = true
penetrate = true
std_error = true
pileup_dead_time_us = 3.0
pileup_pulse_summing = true
"#,
    )?;
    let out_full_feat = tmp.0.join("out_full_feat");
    run_cli(&base_cli(full_feat_toml, out_full_feat.clone()))?;
    assert!(out_full_feat.join("listmode.csv").exists());
    assert!(out_full_feat.join("pileup_projections.nii.gz").exists());
    assert!(out_full_feat.join("pileup_spectrum.csv").exists());
    let lm_text = fs::read_to_string(out_full_feat.join("listmode.csv"))?;
    let mut lm_iter = lm_text.lines();
    assert_eq!(
        lm_iter.next(),
        Some("x_cm,y_cm,energy_kev,weight,proj_index,scatter_order,collimator_flag,is_xray")
    );
    let lm_rows: Vec<&str> = lm_iter.collect();
    assert!(
        lm_rows.len() >= 15,
        "expected streamed listmode.csv event rows, got {}",
        lm_rows.len()
    );
    for row in &lm_rows {
        assert_eq!(row.split(',').count(), 8, "malformed listmode CSV row: {row}");
    }
    let pu_spec_lines = fs::read_to_string(out_full_feat.join("pileup_spectrum.csv"))?
        .lines()
        .count();
    assert_eq!(pu_spec_lines, 641);
    Ok(())
}
