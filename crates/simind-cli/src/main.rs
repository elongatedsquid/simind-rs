//! Modern CLI entrypoint for `simind-rs` (`sim.toml` + embedded `physics.pack` + NIfTI/MHD/JSON/CSV).

use anyhow::{Context, Result};
use clap::Parser;
use glam::DVec3;
use simind_detector::{Collimator, ScintillationDetector};
use simind_engine::{run_simulation, PhantomModel, RunOptions, SimulationContext, SourceModel};
use simind_io::{
    read_nifti_f32, write_mhd_f32, write_nifti_f32, write_spectrum_csv, write_summary_json,
    PhysicsDatabase, SimSpec,
};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, SpectOrbit, VoxelPhantom, VoxelSource,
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
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();

    if cli.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global()
            .context("failed to configure rayon thread pool")?;
    }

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
    let collimator_table = Some(db.material(&spec.collimator.material)?);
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

    let base_dir = cli.input.parent().unwrap_or_else(|| Path::new("."));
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

    let source = if spec.source.kind.eq_ignore_ascii_case("voxel") {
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
    } else {
        SourceModel::Analytical(AnalyticalSource::from_config(&cfg))
    };

    let mut orbit = SpectOrbit::from_config(&cfg);
    if let Some(radii) = &spec.orbit.radii_cm {
        orbit = orbit.with_radii_cm(radii.clone());
    }
    let max_collim_mu = collimator_table
        .as_ref()
        .map_or(50.0, |t| t.lookup(spec.source.energy_kev.abs().max(20.0), 0).total);
    let collimator = Collimator::from_config(&cfg, &ini, max_collim_mu);
    let detector = ScintillationDetector::from_config(&cfg, &ini, energy_res_model);

    let ctx = Arc::new(SimulationContext {
        config: cfg,
        ini,
        phantom_table,
        phantom_secondary_table,
        crystal_table,
        collimator_table,
        cover_table,
        backscatter_table,
        source,
        phantom,
        isotope,
        orbit,
        collimator,
        detector,
        energy_windows,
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
        gpu.run_simulation(&ctx, &opts)
            .context("GPU simulation failed")?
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

    let s = &out.summary;
    let hits_per_sec = if s.elapsed_secs > 0.0 {
        (s.detector_hits as f64 / s.elapsed_secs).round() as u64
    } else {
        0
    };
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
