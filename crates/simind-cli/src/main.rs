//! Modern CLI entrypoint for `simind-rs` (`sim.toml` + embedded `physics.pack` + NIfTI/MHD/JSON/CSV).

use anyhow::{Context, Result};
use clap::Parser;
use glam::DVec3;
use simind_core::JaszczakSphere;
use simind_detector::{
    Collimator, CztDetector, FanBeamCollimator, PinholeCollimator, ScintillationDetector,
    SlitSlatCollimator,
};
use simind_engine::{
    run_simulation, ExtraScoringConfig, PhantomModel, RunOptions, SimulationContext, SourceModel,
};
use simind_io::{
    read_nifti_f32, write_mhd_f32, write_nifti_f32, write_spectrum_csv, write_summary_json,
    PhysicsDatabase, SimSpec,
};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, JaszczakSource, MyocardSource,
    SpectOrbit, TransmissionSource, VoxelPhantom, VoxelSource,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "simind-rs",
    version,
    about = "Modern parallel Monte Carlo SPECT simulator in pure Rust"
)]
struct Cli {
    /// Input simulation specification (`sim.toml`).
    input: PathBuf,

    /// Output directory (writes `summary.json`, `spectrum.csv`, `projections.nii.gz`).
    #[arg(short, long, default_value = "output")]
    output: PathBuf,

    /// Optional external `physics.pack` file (defaults to the built-in embedded physics database).
    #[arg(long)]
    physics_pack: Option<PathBuf>,

    /// Number of worker threads (`0` = all logical CPU cores).
    #[arg(short = 'j', long, default_value_t = 0)]
    threads: usize,

    /// Master PRNG seed (overrides `[simulation].seed` in `sim.toml`).
    #[arg(long)]
    seed: Option<u64>,

    /// Override total photon histories per projection.
    #[arg(short = 'n', long)]
    histories: Option<u64>,

    /// Also export ITK `MetaImage` (`projections.mhd` + `projections.raw`).
    #[arg(long)]
    mhd: bool,

    /// Execute the Monte Carlo simulation on the GPU via `wgpu` (Vulkan / Metal / DX12).
    #[arg(long)]
    gpu: bool,
}

fn main() -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .try_init();

    let cli = Cli::parse();

    if cli.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global()
            .context("failed to configure rayon thread pool")?;
    }

    run_cli(&cli)
}

fn run_cli(cli: &Cli) -> Result<()> {

    let db = match &cli.physics_pack {
        Some(path) => PhysicsDatabase::from_file(path)
            .with_context(|| format!("failed to load physics pack '{}'", path.display()))?,
        None => PhysicsDatabase::embedded().context("failed to load embedded physics pack")?,
    };

    let spec = SimSpec::from_file(&cli.input)
        .with_context(|| format!("failed to load '{}'", cli.input.display()))?;
    let (cfg, ini, energy_res_model, energy_windows) = spec
        .to_engine_configs(&db)
        .context("failed to build simulation configuration")?;

    let phantom_table = db
        .material(&spec.phantom.material)
        .with_context(|| format!("unknown phantom material '{}'", spec.phantom.material))?;
    let phantom_secondary_table = match &spec.phantom.secondary_material {
        Some(name) => Some(db.material(name)?),
        None => None,
    };
    let crystal_table = db
        .material(&spec.detector.crystal)
        .with_context(|| format!("unknown crystal material '{}'", spec.detector.crystal))?;
    let collimator_table = db.material(&spec.collimator.material)?;
    let cover_table = match &spec.detector.cover_material {
        Some(name) if spec.detector.cover_thickness_cm > 0.0 => Some(db.material(name)?),
        _ => None,
    };
    let backscatter_table = match &spec.detector.backscatter_material {
        Some(name) if spec.detector.simulate_backscatter => Some(db.material(name)?),
        _ => None,
    };

    let isotope = match &spec.source.isotope {
        Some(name) => IsotopeSampler::from_table(&db.isotope(name)?),
        None => IsotopeSampler::Monoenergetic(spec.source.energy_kev.abs()),
    };

    let base_dir = cli.input.parent().unwrap_or(Path::new("."));
    let phantom = if spec.phantom.kind.eq_ignore_ascii_case("voxel") {
        let rel = spec
            .phantom
            .file
            .as_deref()
            .context("voxel phantom requires `phantom.file` (.nii / .nii.gz)")?;
        let (vol, spacing) = read_nifti_f32(base_dir.join(rel))?;
        let density_threshold = f64::from(ini.bone_density_threshold_mg_cm3) / 1000.0;
        let step_cm = spacing[0].min(spacing[1]).min(spacing[2]).max(0.05) * 0.5;
        PhantomModel::Voxel(VoxelPhantom::new(
            vol,
            DVec3::from(spacing),
            density_threshold,
            step_cm,
        ))
    } else {
        PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg))
    };

    let source = match spec.source.kind.to_ascii_lowercase().as_str() {
        "voxel" => {
            let rel = spec
                .source
                .file
                .as_deref()
                .context("voxel source requires `source.file` (.nii / .nii.gz)")?;
            let (vol, spacing) = read_nifti_f32(base_dir.join(rel))?;
            SourceModel::Voxel(VoxelSource::from_volume(
                &vol,
                DVec3::from(spacing),
                DVec3::from(spec.source.position_cm),
            ))
        }
        "jaszczak" => {
            let spheres: Vec<JaszczakSphere> = spec
                .source
                .spheres
                .iter()
                .map(|s| JaszczakSphere {
                    center_cm: s.center_cm,
                    radii_cm: s.radii_cm,
                    activity_rel: s.activity_rel,
                    wall_or_param: 0.0,
                })
                .collect();
            SourceModel::Jaszczak(JaszczakSource::new(
                spheres,
                DVec3::from(spec.source.position_cm),
            ))
        }
        "myocardium" | "myocard" => {
            let mut m = MyocardSource::new(
                DVec3::from(spec.source.half_dims_cm),
                spec.source.myocard_wall_thickness_cm,
                DVec3::from(spec.source.position_cm),
            );
            if let Some([p0, p1]) = spec.source.myocard_defect_deg {
                m.defect_phi_range = Some((p0.to_radians(), p1.to_radians()));
            }
            SourceModel::Myocard(m)
        }
        "transmission" => SourceModel::Transmission(TransmissionSource {
            energy_kev: spec.source.energy_kev.abs(),
            half_length_x_cm: spec.source.half_dims_cm[0].max(0.5),
            half_width_y_cm: spec.source.half_dims_cm[1].max(0.5),
            shift_cm: DVec3::from(spec.source.position_cm),
            polar_angle_rad: 0.0,
            azimuth_angle_rad: 0.0,
        }),
        _ => SourceModel::Analytical(AnalyticalSource::from_config(&cfg)),
    };

    let mut orbit = SpectOrbit::from_config(&cfg);
    if let Some(radii) = &spec.orbit.radii_cm {
        orbit = orbit.with_radii_cm(radii.clone());
    }
    let max_collim_mu = collimator_table
        .lookup(spec.source.energy_kev.abs().max(20.0), 0)
        .total;
    let mut detector = ScintillationDetector::from_config(&cfg, &ini, energy_res_model);
    let collimator = match spec.collimator.mode.to_ascii_lowercase().as_str() {
        "pinhole" => {
            let z_ap = cfg.params.distance_to_detector_cm();
            let f = spec.collimator.focal_length_cm.max(1.0);
            let z_det = z_ap + f;
            detector.z_front_cm = z_det;
            Collimator::Pinhole(PinholeCollimator {
                z_aperture_cm: z_ap,
                z_detector_cm: z_det,
                aperture_radius_cm: spec.collimator.aperture_radius_cm.max(0.01),
                half_cone_rad: spec.collimator.half_cone_deg.to_radians(),
                offset_xy_cm: [0.0, 0.0],
            })
        }
        "fan_beam" | "fanbeam" => {
            let z_det = detector.z_front_cm;
            let l = cfg.params.collimator_thickness_cm().max(0.5);
            let r = 0.5 * cfg.params.collimator_hole_x_cm().max(0.05);
            let pitch = cfg.params.collimator_hole_x_cm() + cfg.params.collimator_septa_x_cm();
            Collimator::FanBeam(FanBeamCollimator {
                z_detector_cm: z_det,
                length_cm: l,
                focal_length_cm: spec.collimator.focal_length_cm,
                equiv_hole_radius_cm: r,
                unit_cell_area_cm2: (pitch * pitch).max(1.0e-4),
            })
        }
        "slit_slat" | "slitslat" => {
            let z_slit = cfg.params.distance_to_detector_cm();
            let f = spec.collimator.focal_length_cm.max(1.0);
            let z_det = z_slit + f;
            detector.z_front_cm = z_det;
            let gap = spec.collimator.slat_gap_cm.max(0.01);
            let septa = spec.collimator.slat_septa_cm.max(0.0);
            Collimator::SlitSlat(SlitSlatCollimator {
                z_slit_cm: z_slit,
                z_detector_cm: z_det,
                slit_half_width_y_cm: 0.5 * spec.collimator.slit_width_cm.max(0.01),
                slat_length_cm: spec.collimator.slat_height_cm.max(0.1),
                slat_gap_x_cm: gap,
                slat_pitch_x_cm: gap + septa,
            })
        }
        _ => Collimator::from_config(&cfg, &ini, max_collim_mu),
    };
    let czt_detector = if spec.detector.model.eq_ignore_ascii_case("czt") {
        Some(CztDetector {
            z_front_cm: detector.z_front_cm,
            thickness_z_cm: detector.thickness_z_cm,
            half_length_x_cm: detector.half_length_x_cm,
            half_width_y_cm: detector.half_width_y_cm.unwrap_or(detector.half_length_x_cm),
            pixel_pitch_cm: spec.detector.czt_pixel_pitch_cm.max(0.01),
            electron_mpath_cm: spec.detector.czt_electron_mpath_cm,
            hole_mpath_cm: spec.detector.czt_hole_mpath_cm,
            cie_grid: None,
            fwhm_electronic_kev: spec.detector.czt_fwhm_electronic_kev,
            simulate_xrays: detector.simulate_xrays,
            cutoff_kev: detector.cutoff_kev,
            exclude_mask: detector.crystal_exclude_mask,
        })
    } else {
        None
    };

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table,
        phantom_secondary_table,
        crystal_table,
        collimator_table: Some(collimator_table),
        cover_table,
        backscatter_table,
        source,
        phantom,
        isotope,
        orbit,
        collimator,
        detector,
        czt_detector,
        energy_windows,
        extra_scoring: ExtraScoringConfig {
            listmode: spec.scoring.listmode,
            std_error: spec.scoring.std_error,
            penetrate: spec.scoring.penetrate,
            pileup_dead_time_us: spec.scoring.pileup_dead_time_us,
        },
    });

    let opts = RunOptions {
        seed: cli.seed.unwrap_or(spec.simulation.seed),
        histories_override: cli.histories.or(Some(spec.simulation.histories)),
        input_name: cli.input.display().to_string(),
        output_name: cli.output.display().to_string(),
        command_line: std::env::args().collect::<Vec<_>>().join(" "),
    };

    let out = if cli.gpu {
        let gpu = simind_gpu::GpuEngine::new().context("failed to initialize wgpu GPU engine")?;
        println!("Using GPU: {} ({})", gpu.adapter_name, gpu.backend_name);
        dispatch_gpu_or_fallback(gpu.run_simulation(&ctx, &opts), &ctx, &opts)?
    } else {
        run_simulation(&ctx, &opts)
    };

    fs::create_dir_all(&cli.output)
        .with_context(|| format!("failed to create output dir '{}'", cli.output.display()))?;

    let pix = ctx.config.params.pixel_size_cm();
    let spacing = [pix, pix, pix];
    write_summary_json(cli.output.join("summary.json"), &out.summary)?;
    write_spectrum_csv(
        cli.output.join("spectrum.csv"),
        &out.spectrum,
        ctx.config.params.kev_per_channel(),
    )?;
    write_nifti_f32(cli.output.join("projections.nii.gz"), &out.projections, spacing)?;
    if cli.mhd {
        write_mhd_f32(cli.output.join("projections.mhd"), &out.projections, spacing)?;
    }
    if let Some(sw) = &out.scattwin {
        sw.write_window_nifti(&cli.output)?;
    }
    if let Some(lm) = &out.listmode {
        lm.write_csv(cli.output.join("listmode.csv"))?;
    }
    if let Some(se) = &out.std_error {
        write_nifti_f32(cli.output.join("std_error.nii.gz"), se, spacing)?;
    }
    if let (Some(pg), Some(pp), Some(ps)) = (
        &out.penetrate_geom,
        &out.penetrate_pen,
        &out.penetrate_scat,
    ) {
        write_nifti_f32(cli.output.join("penetrate_geom.nii.gz"), pg, spacing)?;
        write_nifti_f32(cli.output.join("penetrate_pen.nii.gz"), pp, spacing)?;
        write_nifti_f32(cli.output.join("penetrate_scat.nii.gz"), ps, spacing)?;
    }
    if let Some(surv) = out.pileup_survival_fraction {
        println!("  Pileup survival fraction (paralyzable): {surv:.5}");
    }

    let s = &out.summary;
    let hits_per_sec = compute_hits_per_sec(s.detector_hits, s.elapsed_secs);
    println!(
        "simind-rs finished {} histories/proj ({} proj) in {:.3} s ({} hits, {} hits/s)",
        s.total_histories,
        ctx.orbit.angles_rad.len(),
        s.elapsed_secs,
        s.detector_hits,
        hits_per_sec,
    );
    println!(
        "  Sensitivity: {:.4} cps/MBq | Eff(E-win): {:.4} | Eff(Spec): {:.4} | Scatter/Primary: {:.5}",
        s.sensitivity_cps_mbq, s.efficiency_ewindow, s.efficiency_spectrum, s.scatter_to_primary,
    );
    for (i, pct) in s.scatter_order_pct.iter().enumerate() {
        println!("  Scatter order {}: {:.2} %", i + 1, pct);
    }

    Ok(())
}

fn dispatch_gpu_or_fallback(
    gpu_result: simind_gpu::Result<simind_engine::SimulationOutput>,
    ctx: &Arc<SimulationContext>,
    opts: &RunOptions,
) -> Result<simind_engine::SimulationOutput> {
    match gpu_result {
        Ok(o) => Ok(o),
        Err(simind_gpu::GpuError::Unsupported(reason)) => {
            eprintln!("GPU note: {reason}; falling back to multi-core CPU.");
            Ok(run_simulation(ctx, opts))
        }
        Err(e) => Err(e).context("GPU simulation failed"),
    }
}

fn compute_hits_per_sec(detector_hits: u64, elapsed_secs: f64) -> u64 {
    if elapsed_secs > 0.0 && elapsed_secs.is_finite() {
        (detector_hits as f64 / elapsed_secs).round() as u64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;
    use simind_io::output::SimulationSummary;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "simind_cli_test_{}_{}_{}",
                std::process::id(),
                tag,
                seq
            ));
            let _ = fs::remove_dir_all(&dir);
            assert!(fs::create_dir_all(&dir).is_ok());
            Self(dir)
        }
    }

    impl Drop for TempDir {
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
    fn hits_per_sec_and_gpu_error_propagation_invariants() {
        assert_eq!(compute_hits_per_sec(1_000, 0.5), 2_000);
        assert_eq!(compute_hits_per_sec(1_000, 0.0), 0);
        assert_eq!(compute_hits_per_sec(1_000, -2.0), 0);
        assert_eq!(compute_hits_per_sec(1_000, f64::NAN), 0);
        assert_eq!(compute_hits_per_sec(1_000, f64::INFINITY), 0);

        let db_res = PhysicsDatabase::embedded();
        assert!(db_res.is_ok());
        let Ok(db) = db_res else { unreachable!() };
        let spec_res = SimSpec::from_toml_str(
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
        );
        assert!(spec_res.is_ok());
        let Ok(spec) = spec_res else { unreachable!() };
        let cfg_res = spec.to_engine_configs(&db);
        assert!(cfg_res.is_ok());
        let Ok((cfg, ini, erf, _)) = cfg_res else { unreachable!() };
        let h2o_res = db.material("h2o");
        let nai_res = db.material("nai");
        assert!(h2o_res.is_ok() && nai_res.is_ok());
        let (Ok(h2o), Ok(nai)) = (h2o_res, nai_res) else { unreachable!() };
        let ctx = Arc::new(SimulationContext::new(cfg, ini, h2o, nai, None, None, erf));
        let opts = RunOptions {
            seed: 1,
            histories_override: Some(500),
            input_name: "in".to_owned(),
            output_name: "out".to_owned(),
            command_line: "test".to_owned(),
        };

        // Hardware/device failure must propagate as Err (never silently hide a broken GPU)
        let fatal = dispatch_gpu_or_fallback(Err(simind_gpu::GpuError::NoAdapter), &ctx, &opts);
        assert!(fatal.is_err());

        // Unsupported feature must fall back cleanly to CPU
        let fallback = dispatch_gpu_or_fallback(
            Err(simind_gpu::GpuError::Unsupported("test-mode".to_owned())),
            &ctx,
            &opts,
        );
        assert!(fallback.is_ok());
    }

    #[test]
    fn cli_error_contexts_reject_invalid_inputs_cleanly() {
        let tmp = TempDir::new("errors");

        // 1. Missing physics pack
        let valid_toml = tmp.0.join("valid.toml");
        assert!(fs::write(
            &valid_toml,
            "[source]\nenergy_kev = 140.5\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n"
        ).is_ok());
        let mut c_pack = base_cli(valid_toml.clone(), tmp.0.join("out1"));
        c_pack.physics_pack = Some(tmp.0.join("missing.pack"));
        assert!(run_cli(&c_pack).is_err());

        // 2. Missing input TOML
        let c_in = base_cli(tmp.0.join("missing.toml"), tmp.0.join("out2"));
        assert!(run_cli(&c_in).is_err());

        // 3. Unknown phantom material
        let bad_phant = tmp.0.join("bad_phant.toml");
        assert!(fs::write(
            &bad_phant,
            "[source]\nenergy_kev = 140.5\n[phantom]\nmaterial = \"unobtanium\"\n[detector]\ncrystal = \"nai\"\n"
        ).is_ok());
        assert!(run_cli(&base_cli(bad_phant, tmp.0.join("out3"))).is_err());

        // 4. Unknown crystal material
        let bad_cryst = tmp.0.join("bad_cryst.toml");
        assert!(fs::write(
            &bad_cryst,
            "[source]\nenergy_kev = 140.5\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"kryptonite\"\n"
        ).is_ok());
        assert!(run_cli(&base_cli(bad_cryst, tmp.0.join("out4"))).is_err());

        // 5. Voxel phantom missing file & voxel source missing file
        let bad_vp = tmp.0.join("bad_vp.toml");
        assert!(fs::write(
            &bad_vp,
            "[source]\nenergy_kev = 140.5\n[phantom]\nkind = \"voxel\"\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n"
        ).is_ok());
        assert!(run_cli(&base_cli(bad_vp, tmp.0.join("out5"))).is_err());

        let bad_vs = tmp.0.join("bad_vs.toml");
        assert!(fs::write(
            &bad_vs,
            "[source]\nkind = \"voxel\"\nenergy_kev = 140.5\n[phantom]\nmaterial = \"h2o\"\n[detector]\ncrystal = \"nai\"\n"
        ).is_ok());
        assert!(run_cli(&base_cli(bad_vs, tmp.0.join("out6"))).is_err());

        // 6. Uncreatable output directory (blocked by regular file as parent)
        let blocker = tmp.0.join("blocker_file");
        assert!(fs::write(&blocker, "x").is_ok());
        assert!(run_cli(&base_cli(valid_toml, blocker.join("child"))).is_err());
    }

    #[test]
    fn cli_voxel_spect_scorers_external_pack_and_conservation_invariants() {
        let tmp = TempDir::new("voxel_full");

        let pack_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/physics.pack");
        assert!(pack_path.exists());

        let mut dens = Array3::<f32>::zeros((8, 8, 8));
        let mut act = Array3::<f32>::zeros((8, 8, 8));
        dens.fill(1.0);
        act[[4, 4, 4]] = 1.0;
        assert!(write_nifti_f32(tmp.0.join("dens.nii.gz"), &dens, [1.0, 1.0, 1.0]).is_ok());
        assert!(write_nifti_f32(tmp.0.join("act.nii.gz"), &act, [1.0, 1.0, 1.0]).is_ok());

        let spec_toml = tmp.0.join("voxel_mc.toml");
        assert!(fs::write(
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
        )
        .is_ok());

        let out_dir = tmp.0.join("out_voxel");
        let mut cli = base_cli(spec_toml, out_dir.clone());
        cli.physics_pack = Some(pack_path);
        cli.histories = None;
        cli.seed = Some(1234);
        cli.mhd = true;
        assert!(run_cli(&cli).is_ok());

        let summary_txt = fs::read_to_string(out_dir.join("summary.json"));
        assert!(summary_txt.is_ok());
        let Ok(summary_txt) = summary_txt else { unreachable!() };
        let parsed_summary = serde_json::from_str::<SimulationSummary>(&summary_txt);
        assert!(parsed_summary.is_ok());
        let Ok(summary) = parsed_summary else { unreachable!() };
        assert!(summary.is_all_finite());
        assert_eq!(summary.total_histories, 4_000);

        assert!(out_dir.join("projections.mhd").exists());
        assert!(out_dir.join("projections.raw").exists());
        assert!(out_dir.join("listmode.csv").exists());
        assert!(out_dir.join("std_error.nii.gz").exists());

        let p_tot = read_nifti_f32(out_dir.join("projections.nii.gz"));
        let p_g = read_nifti_f32(out_dir.join("penetrate_geom.nii.gz"));
        let p_p = read_nifti_f32(out_dir.join("penetrate_pen.nii.gz"));
        let p_s = read_nifti_f32(out_dir.join("penetrate_scat.nii.gz"));
        let w_tot = read_nifti_f32(out_dir.join("window_1_total.nii.gz"));
        let w_sca = read_nifti_f32(out_dir.join("window_1_scatter.nii.gz"));
        assert!(p_tot.is_ok() && p_g.is_ok() && p_p.is_ok() && p_s.is_ok() && w_tot.is_ok() && w_sca.is_ok());
        let Ok((proj, _)) = p_tot else { unreachable!() };
        let Ok((g, _)) = p_g else { unreachable!() };
        let Ok((p, _)) = p_p else { unreachable!() };
        let Ok((s, _)) = p_s else { unreachable!() };
        let Ok((wt, _)) = w_tot else { unreachable!() };
        let Ok((ws, _)) = w_sca else { unreachable!() };

        // Conservation invariant: geometric + penetration + collimator-scatter == photopeak projection total
        // Note: projections.nii.gz is normalized by nr_proj (2.0), whereas 2D penetrate maps accumulate across projections (let's check ratio / normalization!)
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

        // Dominance invariant: total window counts >= scatter window counts pixel-by-pixel
        for (&tv, &sv) in wt.iter().zip(ws.iter()) {
            assert!(tv + 1.0e-5 >= sv && sv >= 0.0);
        }
    }

    #[test]
    fn cli_specialized_sources_collimators_czt_and_gpu_modes() {
        let tmp = TempDir::new("special_modes");

        // 1. Jaszczak + Pinhole + CZT + --gpu graceful fallback to CPU
        let jasz_toml = tmp.0.join("jasz_pinhole_czt.toml");
        assert!(fs::write(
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
        )
        .is_ok());
        let mut c_jasz = base_cli(jasz_toml, tmp.0.join("out_jasz"));
        c_jasz.gpu = simind_gpu::GpuEngine::new().is_ok();
        assert!(run_cli(&c_jasz).is_ok());

        // 2. Myocardium (with defect) + FanBeam
        let myo_toml = tmp.0.join("myo_fan.toml");
        assert!(fs::write(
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
        )
        .is_ok());
        assert!(run_cli(&base_cli(myo_toml, tmp.0.join("out_myo"))).is_ok());

        // 3. Myocard (without defect) + Transmission + SlitSlat
        let myo2_toml = tmp.0.join("myo_plain.toml");
        assert!(fs::write(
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
        )
        .is_ok());
        assert!(run_cli(&base_cli(myo2_toml, tmp.0.join("out_myo2"))).is_ok());

        let trans_toml = tmp.0.join("trans.toml");
        assert!(fs::write(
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
        )
        .is_ok());
        assert!(run_cli(&base_cli(trans_toml, tmp.0.join("out_trans"))).is_ok());

        // 4. Native --gpu execution on analytical config + seed determinism check on CPU
        let anal_toml = tmp.0.join("anal.toml");
        assert!(fs::write(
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
[detector]
crystal = "nai"
"#,
        )
        .is_ok());
        let out_cpu_a = tmp.0.join("out_cpu_a");
        let out_cpu_b = tmp.0.join("out_cpu_b");
        assert!(run_cli(&base_cli(anal_toml.clone(), out_cpu_a.clone())).is_ok());
        assert!(run_cli(&base_cli(anal_toml.clone(), out_cpu_b.clone())).is_ok());
        let pa = read_nifti_f32(out_cpu_a.join("projections.nii.gz"));
        let pb = read_nifti_f32(out_cpu_b.join("projections.nii.gz"));
        assert!(pa.is_ok() && pb.is_ok());
        let (Ok((va, _)), Ok((vb, _))) = (pa, pb) else { unreachable!() };
        assert_eq!(va, vb, "identical seeds must produce bit-identical projections");

        let mut c_gpu = base_cli(anal_toml, tmp.0.join("out_gpu"));
        c_gpu.gpu = simind_gpu::GpuEngine::new().is_ok();
        assert!(run_cli(&c_gpu).is_ok());
    }
}
