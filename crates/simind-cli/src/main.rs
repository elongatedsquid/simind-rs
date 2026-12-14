//! CLI entrypoint for `simind-rs` supporting modern flags and legacy SIMIND `.smc` workflows.

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use simind_core::{EnergyResModel, IniConfig, RngKind};
use simind_engine::{run_simulation, RunOptions, SimulationContext};
use simind_io::{cr4, ini, output, smc};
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

    /// Number of worker threads (default: all logical CPU cores).
    #[arg(long, short = 'j')]
    threads: Option<usize>,

    /// RNG backend (`xoshiro` default for parallel speed; `ranmar` for legacy oracle mode).
    #[arg(long, value_enum, default_value_t = CliRng::Xoshiro)]
    rng: CliRng,

    /// Master RNG seed.
    #[arg(long, default_value_t = 1_802_937_3)]
    seed: u64,

    /// Override total photon histories (ignores `.smc` Index 26).
    #[arg(long, short = 'n')]
    histories: Option<u64>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let cli = Cli::parse();

    if let Some(threads) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build_global()
            .context("configure rayon thread pool")?;
    }

    let cfg = smc::read_smc_file(&cli.input)
        .with_context(|| format!("read .smc config '{}'", cli.input.display()))?;

    let ini_path = cli.smc_dir.join("simind.ini");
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

    let input_stem = cli
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("simind")
        .to_owned();
    let output_base = cli.output.clone().unwrap_or_else(|| input_stem.clone());

    let ctx = Arc::new(SimulationContext::new(
        cfg.clone(),
        ini_cfg.clone(),
        phantom_table,
        crystal_table,
        cover_table,
        backscatter_table,
        EnergyResModel::default(),
    ));

    let opts = RunOptions {
        rng_kind: cli.rng.into(),
        seed: cli.seed,
        histories_override: cli.histories,
        input_name: input_stem,
        output_name: output_base.clone(),
        command_line: std::env::args().skip(1).collect::<Vec<_>>().join(" "),
    };

    let result = run_simulation(&ctx, &opts);

    // Write outputs matching SIMIND V8.0 flags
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
        output::write_interfile_header(
            format!("{output_base}.{hdr_ext}"),
            &img_name,
            &cfg,
            &result.summary,
        )?;
    }

    if ini_cfg.write_res_file {
        let res_path = format!("{output_base}.res");
        output::write_res_file(&res_path, &cfg, &ini_cfg, &result.summary)?;
    }

    let s = &result.summary;
    println!(
        "simind-rs finished {} histories in {:.3} s ({} hits, {:.0} hits/s)",
        s.total_histories,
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
