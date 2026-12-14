//! CLI entrypoint for `simind-rs` supporting modern flags and legacy SIMIND `/SW:val` switches.

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use glam::DVec3;
use simind_core::{EnergyResModel, IniConfig, RngKind};
use simind_detector::{Collimator, ScintillationDetector};
use simind_engine::{
    PhantomModel, RunOptions, SimulationContext, SourceModel, run_simulation,
};
use simind_io::{aux, collim, cr4, ini, isd, output, smc, voxel};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, SpectOrbit, VoxelPhantom, VoxelSource,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRng {
    Xoshiro,
    Ranmar,
}

impl From<CliRng> for RngKind {
    fn from(value: CliRng) -> Self {
        match value {
            CliRng::Xoshiro => Self::Xoshiro,
            CliRng::Ranmar => Self::Ranmar,
        }
    }
}

/// Modernized, parallel Rust rewrite of SIMIND (V8.0).
#[derive(Debug, Parser)]
#[command(name = "simind-rs", version, about)]
struct Cli {
    /// Input `.smc` configuration file (e.g., `simind.smc`).
    #[arg(default_value = "simind.smc")]
    input: PathBuf,

    /// Output base name (defaults to input file stem).
    output: Option<String>,

    /// Path to `smc_dir/` containing `.cr4`, `.isd`, `collim.col`, and `simind.ini`.
    #[arg(long, env = "SMC_DIR", default_value = "smc_dir")]
    smc_dir: PathBuf,

    /// Optional `.win` multi-energy-window file (`scattwin_fsc_`).
    #[arg(long)]
    win: Option<PathBuf>,

    /// Optional `.zub` organ density/activity file for Zubal voxel phantoms.
    #[arg(long)]
    zub: Option<PathBuf>,

    /// Number of worker threads (default: all logical CPU cores).
    #[arg(long, short = 'j')]
    threads: Option<usize>,

    /// RNG backend (`xoshiro` default for parallel speed; `ranmar` for legacy oracle mode).
    #[arg(long, value_enum, default_value_t = CliRng::Xoshiro)]
    rng: CliRng,

    /// Master RNG seed.
    #[arg(long, default_value_t = 1_802_937_3)]
    seed: u64,

    /// Override total photon histories per projection (ignores `.smc` Index 26).
    #[arg(long, short = 'n')]
    histories: Option<u64>,
}

/// Pre-extract legacy SIMIND `/SW:value` switches (from `comlin_$ALLOWED`) before `clap` parses.
fn split_legacy_switches() -> (Vec<String>, HashMap<String, String>) {
    let mut clap_args = Vec::new();
    let mut switches = HashMap::new();
    for (idx, arg) in std::env::args().enumerate() {
        if idx > 0
            && let Some(rest) = arg.strip_prefix('/')
            && let Some((k, v)) = rest.split_once(':')
            && k.len() == 2
            && k.chars().all(|c| c.is_ascii_alphanumeric())
        {
            switches.insert(k.to_ascii_uppercase(), v.to_owned());
            continue;
        }
        clap_args.push(arg);
    }
    (clap_args, switches)
}

fn resolve_data_path(name: &str, ext: &str, input_dir: &Path, smc_dir: &Path) -> Option<PathBuf> {
    if name.is_empty() || name.eq_ignore_ascii_case("none") {
        return None;
    }
    let with_ext = if Path::new(name).extension().is_some() {
        name.to_owned()
    } else {
        format!("{name}.{ext}")
    };
    let candidates = [
        PathBuf::from(&with_ext),
        input_dir.join(&with_ext),
        smc_dir.join(&with_ext),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let (clap_args, legacy_sw) = split_legacy_switches();
    let cli = Cli::parse_from(clap_args);

    if let Some(threads) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build_global()
            .context("configure rayon thread pool")?;
    }

    let mut cfg = smc::read_smc_file(&cli.input)
        .with_context(|| format!("read .smc config '{}'", cli.input.display()))?;

    // Apply legacy /CC, /FI, /FD, /FS, /PR switches if supplied
    if let Some(cc) = legacy_sw.get("CC") {
        cfg.text_vars[0].clone_from(cc);
    }
    if let Some(fi) = legacy_sw.get("FI") {
        cfg.text_vars[3].clone_from(fi);
    }
    if let Some(fd) = legacy_sw.get("FD") {
        cfg.data_files[4].clone_from(fd);
    }
    if let Some(fs) = legacy_sw.get("FS") {
        cfg.data_files[5].clone_from(fs);
    }
    if let Some(pr) = legacy_sw.get("PR")
        && let Ok(v) = pr.parse::<f64>()
    {
        let _ = cfg.params.set(29, v);
    }
    if let Some(nn) = legacy_sw.get("NN")
        && let Ok(v) = nn.parse::<f64>()
    {
        let _ = cfg.params.set(26, v);
    }
    let seed = legacy_sw
        .get("RR")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(cli.seed);

    let input_dir = cli.input.parent().unwrap_or_else(|| Path::new("."));
    let ini_path = legacy_sw
        .get("IN")
        .map_or_else(|| cli.smc_dir.join("simind.ini"), PathBuf::from);
    let ini_cfg = if ini_path.exists() {
        ini::read_ini_file(&ini_path)
            .with_context(|| format!("read '{}'", ini_path.display()))?
    } else {
        IniConfig::default()
    };

    let load_cr4 = |name: &str| -> Result<simind_core::CrossSectionTable> {
        let p = cli.smc_dir.join(format!("{name}.cr4"));
        cr4::read_cr4_file(&p).with_context(|| format!("read cross-section '{}'", p.display()))
    };

    let phantom_table = load_cr4(cfg.phantom_material_primary())?;
    let phantom_secondary_table = if cfg.phantom_material_secondary() != "none"
        && cfg.phantom_material_secondary() != cfg.phantom_material_primary()
    {
        load_cr4(cfg.phantom_material_secondary()).ok()
    } else {
        None
    };
    let crystal_table = load_cr4(cfg.crystal_material())?;
    let cover_table = if cfg.flags.simulate_cover() && cfg.cover_material() != "none" {
        Some(load_cr4(cfg.cover_material())?)
    } else {
        None
    };
    let backscatter_table =
        if cfg.flags.simulate_backscatter() && cfg.backscatter_material() != "none" {
            Some(load_cr4(cfg.backscatter_material())?)
        } else {
            None
        };
    let collimator_table = load_cr4(&ini_cfg.default_collimator_material).ok();

    // Look up dual-collimator cutoff from collim.col if present
    let col_db_path = cli.smc_dir.join("collim.col");
    let dual_cutoff_kev = if col_db_path.exists() {
        collim::read_collim_db(&col_db_path)
            .ok()
            .and_then(|db| collim::find_collimator(&db, cfg.collimator_code()).map(|r| r.cutoff_kev))
            .unwrap_or(100.0)
    } else {
        100.0
    };

    // Isotope sampler
    let isotope = if cfg.params.is_isotope_mode()
        && let Some(iso_path) = resolve_data_path(cfg.text_vars[3].trim(), "isd", input_dir, &cli.smc_dir)
    {
        let tbl = isd::read_isd_file(&iso_path)?;
        IsotopeSampler::from_table(&tbl)
    } else {
        IsotopeSampler::Monoenergetic(cfg.params.photon_energy_kev().abs())
    };

    // Phantom & Source (analytical vs voxel/Zubal)
    let zub_path = cli
        .zub
        .clone()
        .or_else(|| legacy_sw.get("FZ").map(PathBuf::from))
        .or_else(|| resolve_data_path("phantom", "zub", input_dir, &cli.smc_dir));
    let zub_organs = zub_path
        .as_ref()
        .and_then(|p| aux::read_zub_file(p).ok())
        .unwrap_or_default();

    let (phantom, zubal_activity) = if cfg.params.phantom_type_raw() == -2
        && let Some(dat_path) =
            resolve_data_path(cfg.density_map_name(), "dat", input_dir, &cli.smc_dir)
    {
        let codes = voxel::read_voxel_u8(
            &dat_path,
            cfg.params.density_matrix_i(),
            cfg.params.density_matrix_j(),
            cfg.params.ct_start_slice(),
            cfg.params.ct_num_slices(),
        )?;
        let (dens, act) = voxel::decode_zubal_volume(&codes, &zub_organs);
        let n_slices = cfg.params.ct_num_slices() as f64;
        let dx = (2.0 * cfg.params.phantom_half_dims_cm()[0]) / n_slices.max(1.0);
        let pix = cfg.params.ct_pixel_size_cm().max(0.01);
        let vp = VoxelPhantom::new(
            dens,
            DVec3::new(dx, pix, pix),
            f64::from(ini_cfg.bone_density_threshold_mg_cm3) * 1.0e-3,
            cfg.params.ct_step_size_cm(),
        );
        (PhantomModel::Voxel(vp), Some(act))
    } else {
        (
            PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg)),
            None,
        )
    };

    let source = if cfg.params.source_type_raw() == -2
        && let Some(act) = zubal_activity
    {
        let n_slices = cfg.params.ct_num_slices() as f64;
        let dx = (2.0 * cfg.params.source_half_dims_cm()[0]) / n_slices.max(1.0);
        let pix = cfg.params.ct_pixel_size_cm().max(0.01);
        let sh = cfg.params.source_shift_cm();
        SourceModel::Voxel(VoxelSource::from_volume(
            &act,
            DVec3::new(dx, pix, pix),
            DVec3::new(sh[0], sh[1], sh[2]),
        ))
    } else if cfg.params.source_type_raw() == -1
        && let Some(smi_path) =
            resolve_data_path(cfg.source_map_name(), "smi", input_dir, &cli.smc_dir)
    {
        let vol = voxel::read_voxel_i16(
            &smi_path,
            cfg.params.source_matrix_i(),
            cfg.params.source_matrix_j(),
            cfg.params.ct_start_slice(),
            cfg.params.ct_num_slices(),
        )?;
        let n_slices = cfg.params.ct_num_slices() as f64;
        let dx = (2.0 * cfg.params.source_half_dims_cm()[0].max(0.1)) / n_slices.max(1.0);
        let pix = cfg.params.ct_pixel_size_cm().max(0.01);
        let sh = cfg.params.source_shift_cm();
        SourceModel::Voxel(VoxelSource::from_volume(
            &vol,
            DVec3::new(dx, pix, pix),
            DVec3::new(sh[0], sh[1], sh[2]),
        ))
    } else {
        SourceModel::Analytical(AnalyticalSource::from_config(&cfg))
    };

    let energy_windows = cli
        .win
        .clone()
        .or_else(|| legacy_sw.get("FW").map(PathBuf::from))
        .and_then(|p| aux::read_win_file(p).ok())
        .unwrap_or_default();

    let input_stem = cli
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("simind")
        .to_owned();
    let output_base = cli.output.clone().unwrap_or_else(|| input_stem.clone());

    let orbit = SpectOrbit::from_config(&cfg);
    let collimator = Collimator::from_config(&cfg, &ini_cfg, dual_cutoff_kev);
    let detector = ScintillationDetector::from_config(&cfg, &ini_cfg, EnergyResModel::default());

    let ctx = Arc::new(SimulationContext {
        config: cfg.clone(),
        ini: ini_cfg.clone(),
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
        rng_kind: cli.rng.into(),
        seed,
        histories_override: cli.histories,
        input_name: input_stem,
        output_name: output_base.clone(),
        command_line: std::env::args().skip(1).collect::<Vec<_>>().join(" "),
    };

    let result = run_simulation(&ctx, &opts);

    if cfg.flags.write_spectrum() {
        let ext = if ini_cfg.spe_delimiter == 'N' || ini_cfg.spe_delimiter == 'n' {
            "bis"
        } else {
            "spe"
        };
        let spe_path = Path::new(&format!("{output_base}.{ext}")).to_path_buf();
        output::write_spectrum(
            &spe_path,
            &result.spectrum,
            cfg.params.kev_per_channel(),
            ini_cfg.spe_delimiter,
        )
        .with_context(|| format!("write spectrum '{}'", spe_path.display()))?;
    }

    if cfg.flags.write_image() {
        let (img_ext, hdr_ext) = if cfg.flags.interfile_output() {
            ("a00", "h00")
        } else {
            ("bim", "him")
        };
        let img_name = format!("{output_base}.{img_ext}");
        output::write_projection_f32(&img_name, &result.projections)?;
        if cfg.flags.interfile_output() || !ini_cfg.write_mhd_header {
            output::write_interfile_header(
                format!("{output_base}.{hdr_ext}"),
                &img_name,
                &cfg,
                &result.summary,
            )?;
        } else {
            let shape = result.projections.shape();
            let pix_mm = cfg.params.pixel_size_cm() * 10.0;
            voxel::write_mhd_header(
                format!("{output_base}.mhd"),
                &img_name,
                [shape[2], shape[1], shape[0]],
                [pix_mm, pix_mm, pix_mm],
                "MET_FLOAT",
            )?;
        }
    }

    if let Some(sw) = &result.scattwin {
        sw.write_window_files(&output_base, &cfg, &result.summary)?;
    }

    if ini_cfg.write_res_file {
        let res_path = format!("{output_base}.res");
        output::write_res_file(&res_path, &cfg, &ini_cfg, &result.summary)?;
    }

    let s = &result.summary;
    println!(
        "simind-rs finished {} histories/proj ({} proj) in {:.3} s ({} hits, {:.0} hits/s)",
        s.total_histories,
        result.projections.shape()[0],
        s.elapsed_secs,
        s.detector_hits,
        (s.detector_hits as f64) / s.elapsed_secs.max(1e-6)
    );
    println!(
        "  Sensitivity: {:.4} cps/MBq | Eff(E-win): {:.4} | Eff(Spec): {:.4} | Scatter/Primary: {:.5}",
        s.sensitivity_cps_mbq, s.efficiency_ewindow, s.efficiency_spectrum, s.scatter_to_primary
    );
    for (i, pct) in s.scatter_order_pct.iter().enumerate() {
        println!("  Scatter order {}: {:.2} %", i + 1, pct);
    }

    Ok(())
}
