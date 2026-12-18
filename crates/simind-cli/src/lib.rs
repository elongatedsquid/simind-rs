//! Library implementation of the `simind-rs` CLI (`sim.toml` + `physics.pack` + NIfTI/MHD/JSON/CSV).

use anyhow::{Context, Result};
use clap::Parser;
use glam::DVec3;
use simind_core::JaszczakSphere;
use simind_detector::{
    compute_dual_cutoff_kev, AnalyticalCollimator, Collimator, CztDetector, FanBeamCollimator,
    PinholeCollimator, ScintillationDetector, SlitSlatCollimator,
};
use simind_engine::{
    run_simulation, run_simulation_streaming, ExtraScoringConfig, PhantomModel, RunOptions,
    SimulationContext, SourceModel,
};
use simind_io::{
    read_nifti_f32, write_mhd_f32, write_nifti_f32, write_spectrum_csv, write_summary_json,
    PhysicsDatabase, SimSpec,
};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, JaszczakSource, MyocardSource,
    SpectOrbit, TransmissionSource, VoxelPhantom, VoxelSource,
};
use simind_scoring::ListmodeCsvWriter;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Command-line options for `simind-rs`.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "simind-rs",
    version,
    about = "Modern parallel Monte Carlo SPECT simulator in pure Rust"
)]
pub struct Cli {
    /// Input simulation specification (`sim.toml`).
    pub input: PathBuf,

    /// Output directory (writes `summary.json`, `spectrum.csv`, `projections.nii.gz`).
    #[arg(short, long, default_value = "output")]
    pub output: PathBuf,

    /// Optional external `physics.pack` file (defaults to the built-in embedded physics database).
    #[arg(long)]
    pub physics_pack: Option<PathBuf>,

    /// Number of worker threads (`0` = all logical CPU cores).
    #[arg(short = 'j', long, default_value_t = 0)]
    pub threads: usize,

    /// Master PRNG seed (overrides `[simulation].seed` in `sim.toml`).
    #[arg(long)]
    pub seed: Option<u64>,

    /// Override total photon histories per projection.
    #[arg(short = 'n', long)]
    pub histories: Option<u64>,

    /// Also export ITK `MetaImage` (`projections.mhd` + `projections.raw`).
    #[arg(long)]
    pub mhd: bool,

    /// Execute the Monte Carlo simulation on the GPU via `wgpu` (Vulkan / Metal / DX12).
    #[arg(long)]
    pub gpu: bool,
}

/// Run a full `simind-rs` simulation and export all configured output artifacts.
pub fn run_cli(cli: &Cli) -> Result<()> {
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

    let (phantom_cutoff_kev, _) =
        cfg.resolved_phantom_cutoff_and_max_scatter(&ini, &energy_windows);
    let isotope = match &spec.source.isotope {
        Some(name) => IsotopeSampler::from_table_with_cutoff(&db.isotope(name)?, phantom_cutoff_kev),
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
        PhantomModel::Voxel(VoxelPhantom::from_nifti(
            vol,
            spacing,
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
            SourceModel::Voxel(VoxelSource::from_nifti(
                &vol,
                spacing,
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
            half_length_x_cm: spec.source.half_dims_cm[0].max(1.0e-4),
            half_width_y_cm: spec.source.half_dims_cm[1].max(1.0e-4),
            shift_cm: DVec3::from(spec.source.position_cm),
            polar_angle_rad: 0.0,
            azimuth_angle_rad: 0.0,
        }),
        _ => SourceModel::Analytical(AnalyticalSource::from_config(&cfg)),
    };

    let mut orbit = SpectOrbit::from_config(&cfg);
    if let Some(radii) = &spec.orbit.radii_cm {
        orbit = orbit
            .try_with_radii_cm(radii.clone())
            .map_err(anyhow::Error::msg)?;
    }
    let dual_cutoff_kev = compute_dual_cutoff_kev(&cfg, &ini, Some(&collimator_table));
    let mut detector = ScintillationDetector::from_config(&cfg, &ini, energy_res_model);
    let collimator = match spec.collimator.mode.to_ascii_lowercase().as_str() {
        "pinhole" => {
            let z_ap = cfg.params.distance_to_detector_cm();
            let f = spec.collimator.focal_length_cm.max(1.0);
            let z_det = z_ap + f;
            Collimator::Pinhole(PinholeCollimator {
                z_aperture_cm: z_ap,
                z_detector_cm: z_det,
                aperture_radius_cm: spec.collimator.aperture_radius_cm.max(0.01),
                half_cone_rad: spec.collimator.half_cone_deg.clamp(0.1, 89.0).to_radians(),
                offset_xy_cm: [
                    cfg.params.collimator_shift_x_cm(),
                    cfg.params.collimator_shift_y_cm(),
                ],
                knife_edge_penetration: spec.collimator.pinhole_penetration,
            })
        }
        "fan_beam" | "fanbeam" => {
            let ana = AnalyticalCollimator::from_config_with_ini(&cfg, &ini);
            Collimator::FanBeam(FanBeamCollimator {
                z_detector_cm: ana.z_detector_cm,
                length_cm: ana.length_cm,
                focal_length_cm: spec.collimator.focal_length_cm,
                equiv_hole_radius_cm: ana.equiv_hole_radius_cm,
                unit_cell_area_cm2: ana.unit_cell_area_cm2,
            })
        }
        "slit_slat" | "slitslat" => {
            let z_slit = cfg.params.distance_to_detector_cm();
            let f = spec.collimator.focal_length_cm.max(1.0);
            let z_det = z_slit + f;
            let gap = spec.collimator.slat_gap_cm.max(0.01);
            let septa = spec.collimator.slat_septa_cm.max(0.0);
            Collimator::SlitSlat(SlitSlatCollimator {
                z_slit_cm: z_slit,
                z_detector_cm: z_det,
                slit_half_width_y_cm: 0.5 * spec.collimator.slit_width_cm.max(0.01),
                slat_length_cm: spec.collimator.slat_height_cm.max(0.1),
                slat_gap_x_cm: gap,
                slat_pitch_x_cm: gap + septa,
                knife_edge_penetration: spec.collimator.pinhole_penetration,
            })
        }
        _ => Collimator::from_config(&cfg, &ini, dual_cutoff_kev),
    };
    let cover_off = if cfg.flags.simulate_cover() && cover_table.is_some() {
        cfg.params.cover_thickness_cm().max(0.0)
    } else {
        0.0
    };
    detector.z_front_cm = collimator.exit_z_cm() + cover_off;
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
            cloud_sigma_cm: spec.detector.czt_cloud_sigma_cm,
            multi_pixel_readout: spec.detector.czt_multi_pixel,
            simulate_resolution: detector.simulate_resolution,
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
            listmode_full_spectrum: spec.scoring.listmode_full_spectrum,
            std_error: spec.scoring.std_error,
            penetrate: spec.scoring.penetrate,
            pileup_dead_time_us: spec.scoring.pileup_dead_time_us,
            pileup_pulse_summing: spec.scoring.pileup_pulse_summing,
            collim_forced_sigma_pix: spec.scoring.collim_forced_sigma_pix,
            pix_spectra: spec.scoring.pix_spectra,
            luke_num_bins: spec.scoring.luke_num_bins,
        },
    });

    let opts = RunOptions {
        seed: cli.seed.unwrap_or(spec.simulation.seed),
        histories_override: cli.histories.or(Some(spec.simulation.histories)),
        input_name: cli.input.display().to_string(),
        output_name: cli.output.display().to_string(),
        command_line: std::env::args().collect::<Vec<_>>().join(" "),
    };

    fs::create_dir_all(&cli.output)
        .with_context(|| format!("failed to create output dir '{}'", cli.output.display()))?;

    let exec_sim = || -> Result<simind_engine::SimulationOutput> {
        if cli.gpu {
            let gpu =
                simind_gpu::GpuEngine::new().context("failed to initialize wgpu GPU engine")?;
            println!("Using GPU: {} ({})", gpu.adapter_name, gpu.backend_name);
            match gpu.run_simulation(&ctx, &opts) {
                Ok(o) => Ok(o),
                Err(simind_gpu::GpuError::Unsupported(reason)) => {
                    eprintln!("GPU note: {reason}; falling back to multi-core CPU.");
                    if ctx.extra_scoring.listmode {
                        let mut lm_writer =
                            ListmodeCsvWriter::create(cli.output.join("listmode.csv"))?;
                        let o =
                            run_simulation_streaming(&ctx, &opts, Some(&mut lm_writer))?;
                        let _ = lm_writer.finish()?;
                        Ok(o)
                    } else {
                        Ok(run_simulation(&ctx, &opts))
                    }
                }
                Err(e) => Err(e).context("GPU simulation failed"),
            }
        } else if ctx.extra_scoring.listmode {
            let mut lm_writer = ListmodeCsvWriter::create(cli.output.join("listmode.csv"))?;
            let o = run_simulation_streaming(&ctx, &opts, Some(&mut lm_writer))?;
            let _ = lm_writer.finish()?;
            Ok(o)
        } else {
            Ok(run_simulation(&ctx, &opts))
        }
    };
    let out = if cli.threads > 0 && rayon::current_num_threads() != cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build()
            .context("failed to build scoped rayon thread pool")?
            .install(exec_sim)?
    } else {
        exec_sim()?
    };

    let pix = ctx.config.params.pixel_size_cm();
    let spacing = [pix, pix, pix];
    write_summary_json(cli.output.join("summary.json"), &out.summary)?;
    write_spectrum_csv(
        cli.output.join("spectrum.csv"),
        &out.spectrum,
        ctx.config.params.kev_per_channel(),
    )?;
    write_nifti_f32(
        cli.output.join("projections.nii.gz"),
        &out.projections,
        spacing,
    )?;
    if cli.mhd {
        write_mhd_f32(cli.output.join("projections.mhd"), &out.projections, spacing)?;
    }
    if let Some(sw) = &out.scattwin {
        sw.write_window_nifti(&cli.output)?;
    }
    if let Some(lm) = &out.listmode
        && lm.streamed_events == 0
    {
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
    if let Some(pp) = &out.pileup_projections {
        write_nifti_f32(cli.output.join("pileup_projections.nii.gz"), pp, spacing)?;
    }
    if let Some(ps_spec) = &out.pileup_spectrum {
        write_spectrum_csv(
            cli.output.join("pileup_spectrum.csv"),
            ps_spec,
            ctx.config.params.kev_per_channel(),
        )?;
    }
    if let Some(cf) = &out.collim_forced {
        write_nifti_f32(cli.output.join("collim_forced.nii.gz"), cf, spacing)?;
    }
    if let Some(ps) = &out.pix_spectra {
        ps.write_nifti(cli.output.join("pix_spectra.nii.gz"), spacing)?;
    }
    if let Some(lk) = &out.luke {
        use std::fmt::Write as _;
        let mut csv = String::from("bin,r_mid_cm,counts\n");
        for (idx, &val) in lk.radial_bins.iter().enumerate() {
            let r_mid = (idx as f64 + 0.5) * lk.dr_cm;
            let _ = writeln!(csv, "{idx},{r_mid:.5},{val:.6e}");
        }
        fs::write(cli.output.join("luke_radial.csv"), csv)?;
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

#[doc(hidden)]
pub fn dispatch_gpu_or_fallback(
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

#[doc(hidden)]
pub fn compute_hits_per_sec(detector_hits: u64, elapsed_secs: f64) -> u64 {
    if elapsed_secs > 0.0 && elapsed_secs.is_finite() {
        (detector_hits as f64 / elapsed_secs).round() as u64
    } else {
        0
    }
}
