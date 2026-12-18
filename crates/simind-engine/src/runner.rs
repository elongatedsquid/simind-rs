//! Parallel Monte Carlo simulation runner replacing `MAIN__` (analytical & voxel phantoms,
//! analytical/MC/Dual collimators, `.isd` isotopes, multi-projection SPECT, and `scattwin`).

use crate::tally::{Tally, TallyF64};
use glam::{DVec3, Vec3};
use ndarray::Array3;
use rayon::prelude::*;
use simind_core::{
    eval_gtf_f32x8, fast_exp, fast_exp_f32, fast_exp_f32x8, fast_ln, fast_ln_f32,
    horiz_cylinder_exit_f32x8, CrossSectionTable, EnergyResModel, EnergyWindow, IniConfig,
    PhantomType, Photon, SimConfig, SimRng, SourceType, XoshiroRng,
};
use wide::f32x8;
use simind_detector::{
    compute_dual_cutoff_kev, layer::transport_cover_layer_bounded, AnalyticalCollimator,
    Collimator, CztDetector, DetectionOutcome, ScintillationDetector,
};
use simind_io::output::SimulationSummary;
use simind_physics::{
    compton_scatter_trig, compton_scatter_trig_f32, compton_scatter_trig_lut,
    forced_compton_weight, forced_compton_weight_f32, forced_compton_weight_lut,
    forced_rayleigh_weight, forced_rayleigh_weight_physical, kn_inv_4pi_lut, kn_inv_cdf_lut,
    path_to_horiz_cylinder_f32, rayleigh_scatter, rotate_direction_trig, rotate_direction_trig_f32,
    sample_cone_direction, sample_isotropic, sample_isotropic_f32, AnalyticalPhantom,
    AnalyticalSource, IsotopeSampler, JaszczakSource, MyocardSource, SpectOrbit,
    TransmissionSource, VoxelPhantom, VoxelSource,
};
use simind_scoring::{
    CollimForcedScorer, ListmodeCsvWriter, ListmodeScorer, LukeScorer, PenetrateScorer,
    PileupScorer, PixSpectraScorer, ScattWinScorer, StdErrorScorer,
};
use std::sync::Arc;
use std::time::Instant;

/// Unified phantom representation (analytical homogeneous or 3D voxel density volume).
#[derive(Debug, Clone)]
#[expect(clippy::large_enum_variant, reason = "stored once inside Arc<SimulationContext>")]
pub enum PhantomModel {
    Analytical(AnalyticalPhantom),
    Voxel(VoxelPhantom),
}

impl PhantomModel {
    #[inline]
    pub fn contains(&self, pos: DVec3) -> bool {
        match self {
            Self::Analytical(p) => p.contains(pos),
            Self::Voxel(v) => v.pos_to_voxel(pos).is_some(),
        }
    }

    /// Compute integrated optical depth $\int \mu(s)\,ds$ from `pos` along `dir` to phantom exit.
    #[expect(clippy::too_many_arguments, reason = "delegates to voxel/analytical ray kernel")]
    #[inline]
    pub fn optical_depth_to_exit(
        &self,
        pos: DVec3,
        dir: DVec3,
        energy_kev: f64,
        primary_table: &CrossSectionTable,
        secondary_table: Option<&CrossSectionTable>,
        excl1: u8,
        excl2: u8,
    ) -> f64 {
        match self {
            Self::Analytical(p) => {
                let d = if p.contains(pos) {
                    p.path_to_exit_interior(pos, dir)
                } else {
                    p.ray_entry_and_chord(pos, dir).map_or(0.0, |(_, chord)| chord)
                };
                if d <= 0.0 {
                    0.0
                } else {
                    primary_table.lookup(energy_kev, excl1).total * d
                }
            }
            Self::Voxel(v) => {
                v.optical_depth_to_exit(pos, dir, energy_kev, primary_table, secondary_table, excl1, excl2)
            }
        }
    }
}

/// Unified source distribution (analytical, voxel CDF, Jaszczak, myocardium, or transmission).
#[derive(Debug, Clone)]
pub enum SourceModel {
    Analytical(AnalyticalSource),
    Voxel(VoxelSource),
    Jaszczak(JaszczakSource),
    Myocard(MyocardSource),
    Transmission(TransmissionSource),
}

impl SourceModel {
    #[inline]
    pub fn sample_position<R: SimRng>(&self, rng: &mut R) -> DVec3 {
        match self {
            Self::Analytical(s) => s.sample_position(rng),
            Self::Voxel(v) => v.sample_position(rng),
            Self::Jaszczak(j) => j.sample_position(rng),
            Self::Myocard(m) => m.sample_position(rng),
            Self::Transmission(t) => t.sample_position(rng),
        }
    }
}

/// Optional SIMIND V8.0 extra scoring backends toggled via `[scoring]` in `sim.toml`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtraScoringConfig {
    pub listmode: bool,
    pub listmode_full_spectrum: bool,
    pub std_error: bool,
    pub penetrate: bool,
    pub pileup_dead_time_us: f64,
    pub pileup_pulse_summing: bool,
    pub collim_forced_sigma_pix: f64,
    pub pix_spectra: bool,
    pub luke_num_bins: usize,
}

impl ExtraScoringConfig {
    #[inline]
    pub fn needs_per_event_hooks(&self) -> bool {
        self.listmode
            || self.std_error
            || self.penetrate
            || (self.pileup_dead_time_us > 0.0 && self.pileup_pulse_summing)
            || self.collim_forced_sigma_pix > 0.0
            || self.pix_spectra
            || self.luke_num_bins > 0
    }
}

/// Immutable simulation context shared read-only across all `rayon` worker threads.
#[derive(Debug)]
pub struct SimulationContext {
    pub config: SimConfig,
    pub ini: IniConfig,
    pub phantom_table: CrossSectionTable,
    pub phantom_secondary_table: Option<CrossSectionTable>,
    pub crystal_table: CrossSectionTable,
    pub collimator_table: Option<CrossSectionTable>,
    pub cover_table: Option<CrossSectionTable>,
    pub backscatter_table: Option<CrossSectionTable>,
    pub source: SourceModel,
    pub phantom: PhantomModel,
    pub isotope: IsotopeSampler,
    pub orbit: SpectOrbit,
    pub collimator: Collimator,
    pub detector: ScintillationDetector,
    pub czt_detector: Option<CztDetector>,
    pub energy_windows: Vec<EnergyWindow>,
    pub extra_scoring: ExtraScoringConfig,
}

impl SimulationContext {
    /// Construct an analytical-geometry context (convenience constructor for Milestone 2 tests).
    pub fn new(
        config: SimConfig,
        ini: IniConfig,
        phantom_table: CrossSectionTable,
        crystal_table: CrossSectionTable,
        cover_table: Option<CrossSectionTable>,
        backscatter_table: Option<CrossSectionTable>,
        energy_res_model: EnergyResModel,
    ) -> Self {
        let source = SourceModel::Analytical(AnalyticalSource::from_config(&config));
        let phantom = PhantomModel::Analytical(AnalyticalPhantom::from_config(&config));
        let isotope = IsotopeSampler::Monoenergetic(config.params.photon_energy_kev().abs());
        let orbit = SpectOrbit::from_config(&config);
        let dual_cutoff = compute_dual_cutoff_kev(&config, &ini, None);
        let collimator = Collimator::from_config(&config, &ini, dual_cutoff);
        let mut detector = ScintillationDetector::from_config(&config, &ini, energy_res_model);
        let cover_off = if config.flags.simulate_cover() && cover_table.is_some() {
            config.params.cover_thickness_cm().max(0.0)
        } else {
            0.0
        };
        detector.z_front_cm = collimator.exit_z_cm() + cover_off;
        Self {
            config,
            ini,
            phantom_table,
            phantom_secondary_table: None,
            crystal_table,
            collimator_table: None,
            cover_table,
            backscatter_table,
            source,
            phantom,
            isotope,
            orbit,
            collimator,
            detector,
            czt_detector: None,
            energy_windows: Vec::new(),
            extra_scoring: ExtraScoringConfig::default(),
        }
    }
}

/// Execution options (CLI overrides).
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub seed: u64,
    pub histories_override: Option<u64>,
    pub input_name: String,
    pub output_name: String,
    pub command_line: String,
}

/// Complete output of a simulation run.
#[derive(Debug)]
pub struct SimulationOutput {
    pub summary: SimulationSummary,
    pub spectrum: Vec<f64>,
    pub projections: Array3<f32>,
    pub scattwin: Option<ScattWinScorer>,
    pub listmode: Option<ListmodeScorer>,
    pub std_error: Option<Array3<f32>>,
    pub penetrate_geom: Option<Array3<f32>>,
    pub penetrate_pen: Option<Array3<f32>>,
    pub penetrate_scat: Option<Array3<f32>>,
    pub pileup_survival_fraction: Option<f64>,
    pub pileup_projections: Option<Array3<f32>>,
    pub pileup_spectrum: Option<Vec<f64>>,
    pub collim_forced: Option<Array3<f32>>,
    pub pix_spectra: Option<PixSpectraScorer>,
    pub luke: Option<LukeScorer>,
}

/// Per-chunk optional extra scorers (only allocated when enabled).
struct ChunkExtras {
    scattwin: Option<ScattWinScorer>,
    listmode: Option<ListmodeScorer>,
    std_error: Option<StdErrorScorer>,
    penetrate: Option<PenetrateScorer>,
    pileup: Option<PileupScorer>,
    collim_forced: Option<CollimForcedScorer>,
    pix_spectra: Option<PixSpectraScorer>,
    luke: Option<LukeScorer>,
    czt_scratch: Vec<DetectionOutcome>,
}

impl ChunkExtras {
    fn new(ctx: &SimulationContext, nj: usize, ni: usize) -> Self {
        let p = &ctx.config.params;
        let pulse_summing =
            ctx.extra_scoring.pileup_dead_time_us > 0.0 && ctx.extra_scoring.pileup_pulse_summing;
        Self {
            scattwin: (!ctx.energy_windows.is_empty())
                .then(|| ScattWinScorer::with_projections(ctx.energy_windows.clone(), &ctx.config, 1)),
            listmode: ctx.extra_scoring.listmode.then(ListmodeScorer::new),
            std_error: ctx
                .extra_scoring
                .std_error
                .then(|| StdErrorScorer::new(nj, ni)),
            penetrate: ctx
                .extra_scoring
                .penetrate
                .then(|| PenetrateScorer::new(nj, ni)),
            pileup: pulse_summing.then(|| {
                PileupScorer::new(ctx.extra_scoring.pileup_dead_time_us * 1.0e-6, 0.0)
            }),
            collim_forced: (ctx.extra_scoring.collim_forced_sigma_pix > 0.0)
                .then(|| CollimForcedScorer::new(nj, ni)),
            pix_spectra: ctx.extra_scoring.pix_spectra.then(|| {
                PixSpectraScorer::new(nj, ni, p.num_energy_channels(), p.kev_per_channel())
            }),
            luke: (ctx.extra_scoring.luke_num_bins > 0)
                .then(|| LukeScorer::new(ctx.extra_scoring.luke_num_bins, p.pixel_size_cm())),
            czt_scratch: Vec::new(),
        }
    }

    fn merge(&mut self, other: Self) {
        if let (Some(a), Some(b)) = (self.scattwin.as_mut(), other.scattwin.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.listmode.as_mut(), other.listmode) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.std_error.as_mut(), other.std_error.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.penetrate.as_mut(), other.penetrate.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.pileup.as_mut(), other.pileup.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.collim_forced.as_mut(), other.collim_forced.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.pix_spectra.as_mut(), other.pix_spectra.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (self.luke.as_mut(), other.luke.as_ref()) {
            a.merge(b);
        }
    }
}

/// Execute the Monte Carlo simulation across all SPECT projections and `rayon` worker threads.
pub fn run_simulation(ctx: &Arc<SimulationContext>, opts: &RunOptions) -> SimulationOutput {
    match run_simulation_streaming(ctx, opts, None) {
        Ok(out) => out,
        Err(never) => unreachable!("in-memory simulation never fails on file I/O: {never}"),
    }
}

/// Execute the Monte Carlo simulation while optionally streaming listmode events deterministically
/// wave-by-wave to `listmode_writer` so peak memory stays bounded across `10^8+`-history runs.
pub fn run_simulation_streaming(
    ctx: &Arc<SimulationContext>,
    opts: &RunOptions,
    mut listmode_writer: Option<&mut ListmodeCsvWriter>,
) -> simind_io::Result<SimulationOutput> {
    let start = Instant::now();
    let cfg = &ctx.config;
    let ini = &ctx.ini;

    let total_histories_per_proj = opts.histories_override.unwrap_or_else(|| {
        let f = cfg.params.histories_factor();
        if f > 0.0 {
            (f * 1.0e6).round() as u64
        } else {
            1_000_000
        }
    });

    let gamma = ctx
        .isotope
        .photons_per_decay()
        .unwrap_or_else(|| cfg.params.photons_per_decay());
    let initial_weight = if total_histories_per_proj > 0 {
        (1.0e6 * cfg.params.activity_mbq() * gamma) / (total_histories_per_proj as f64)
    } else {
        0.0
    };

    let (_, max_scatter) =
        cfg.resolved_phantom_cutoff_and_max_scatter(ini, &ctx.energy_windows);

    let (ewin_low, ewin_high) = cfg.params.resolved_energy_window_kev();
    let inv_kev_per_ch = if cfg.params.kev_per_channel() > 0.0 {
        cfg.params.kev_per_channel().recip()
    } else {
        0.0
    };
    let inv_pixsiz = cfg.params.pixel_size_cm().max(1.0e-12).recip();

    let nr_proj = ctx.orbit.angles_rad.len();
    let ni = cfg.params.matrix_size_i();
    let nj = cfg.params.matrix_size_j();
    let mut projections = Array3::<f32>::zeros((nr_proj, nj, ni));
    let mut total_tally = TallyF64::new(cfg, max_scatter);
    let mut total_scattwin = if ctx.energy_windows.is_empty() {
        None
    } else {
        Some(ScattWinScorer::with_projections(
            ctx.energy_windows.clone(),
            cfg,
            nr_proj.max(1),
        ))
    };
    let mut total_listmode = ctx.extra_scoring.listmode.then(ListmodeScorer::new);
    let mut total_std_err = ctx
        .extra_scoring
        .std_error
        .then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
    let mut total_pen_geom = ctx
        .extra_scoring
        .penetrate
        .then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
    let mut total_pen_pen = ctx
        .extra_scoring
        .penetrate
        .then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
    let mut total_pen_scat = ctx
        .extra_scoring
        .penetrate
        .then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
    let mut total_collim_forced = (ctx.extra_scoring.collim_forced_sigma_pix > 0.0)
        .then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
    let mut total_pix_spectra = ctx.extra_scoring.pix_spectra.then(|| {
        PixSpectraScorer::new(
            nj,
            ni,
            cfg.params.num_energy_channels(),
            cfg.params.kev_per_channel(),
        )
    });
    let mut total_luke = (ctx.extra_scoring.luke_num_bins > 0)
        .then(|| LukeScorer::new(ctx.extra_scoring.luke_num_bins, cfg.params.pixel_size_cm()));
    let use_pulse_summing =
        ctx.extra_scoring.pileup_dead_time_us > 0.0 && ctx.extra_scoring.pileup_pulse_summing;
    let mut pulse_sum_projections =
        use_pulse_summing.then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
    let mut pulse_sum_spectrum =
        use_pulse_summing.then(|| vec![0.0_f64; cfg.params.num_energy_channels()]);

    let num_threads = rayon::current_num_threads().max(1);
    // Thread-count-independent deterministic chunk partition (`-j 1` == `-j N` bit-for-bit):
    // keep ~64+ histories per chunk on small runs (preserving f32x8 SIMD batches) and cap at
    // 64 chunks per projection for multi-core work stealing across worker threads.
    let num_chunks = if total_histories_per_proj == 0 {
        0
    } else {
        total_histories_per_proj.div_ceil(64).clamp(1, 64) as usize
    };
    let (base_chunk, rem) = if num_chunks > 0 {
        (
            total_histories_per_proj / (num_chunks as u64),
            total_histories_per_proj % (num_chunks as u64),
        )
    } else {
        (0, 0)
    };
    let wave_size = if listmode_writer.is_some() {
        (num_threads * 2).max(1)
    } else {
        num_chunks.max(1)
    };

    let base_distance_cm = cfg.params.distance_to_detector_cm();
    for (proj_idx, &angle_rad) in ctx.orbit.angles_rad.iter().enumerate() {
        let radius_delta_cm = ctx.orbit.radius_delta_cm(proj_idx, base_distance_cm);
        let proj_seed = opts.seed.wrapping_add((proj_idx as u64).wrapping_mul(0x517c_c1b7));
        let master_rng = XoshiroRng::from_seed_u64(proj_seed);

        let mut proj_tally = TallyF64::new(cfg, max_scatter);
        let mut proj_extras = ChunkExtras::new(ctx, nj, ni);

        let mut wave_start = 0usize;
        while wave_start < num_chunks {
            let wave_end = (wave_start + wave_size).min(num_chunks);
            let chunk_results: Vec<(TallyF64, ChunkExtras)> = (wave_start..wave_end)
                .into_par_iter()
                .map(|chunk_idx| {
                    let n_hist = base_chunk + u64::from((chunk_idx as u64) < rem);
                    let mut tally = Tally::new(cfg, max_scatter);
                    let mut extras = ChunkExtras::new(ctx, nj, ni);

                    let mut rng = master_rng.split_for_chunk(chunk_idx as u64);
                    simulate_chunk(
                        ctx,
                        proj_idx,
                        angle_rad,
                        radius_delta_cm,
                        n_hist,
                        initial_weight,
                        max_scatter,
                        ewin_low,
                        ewin_high,
                        inv_kev_per_ch,
                        inv_pixsiz,
                        &mut rng,
                        &mut tally,
                        &mut extras,
                    );
                    let mut t64 = TallyF64::new(cfg, max_scatter);
                    t64.merge_tally(&tally);
                    (t64, extras)
                })
                .collect();

            for (part_t, mut part_e) in chunk_results {
                proj_tally.merge(&part_t);
                if let (Some(writer), Some(lm)) =
                    (listmode_writer.as_deref_mut(), part_e.listmode.as_mut())
                {
                    writer.drain_scorer(lm)?;
                }
                proj_extras.merge(part_e);
            }
            wave_start = wave_end;
        }

        for j in 0..nj {
            for i in 0..ni {
                projections[[proj_idx, j, i]] = proj_tally.projection[[j, i]] as f32;
            }
        }
        total_tally.merge(&proj_tally);
        if let (Some(a), Some(b)) = (total_scattwin.as_mut(), proj_extras.scattwin.as_ref()) {
            a.merge_projection(proj_idx, b);
        }
        if let (Some(a), Some(b)) = (total_listmode.as_mut(), proj_extras.listmode) {
            a.merge(b);
        }
        if let (Some(dst), Some(se)) = (total_std_err.as_mut(), proj_extras.std_error.as_ref()) {
            let map = se.std_error_map();
            for j in 0..nj {
                for i in 0..ni {
                    dst[[proj_idx, j, i]] = map[[j, i]] as f32;
                }
            }
        }
        if let (Some(dg), Some(dp), Some(ds), Some(pen)) = (
            total_pen_geom.as_mut(),
            total_pen_pen.as_mut(),
            total_pen_scat.as_mut(),
            proj_extras.penetrate.as_ref(),
        ) {
            for j in 0..nj {
                for i in 0..ni {
                    dg[[proj_idx, j, i]] = pen.geometric[[j, i]] as f32;
                    dp[[proj_idx, j, i]] = pen.penetrated[[j, i]] as f32;
                    ds[[proj_idx, j, i]] = pen.scattered[[j, i]] as f32;
                }
            }
        }
        if let (Some(dst), Some(cf)) =
            (total_collim_forced.as_mut(), proj_extras.collim_forced.as_ref())
        {
            let conv = cf.convolve_gaussian_2d(ctx.extra_scoring.collim_forced_sigma_pix);
            for j in 0..nj {
                for i in 0..ni {
                    dst[[proj_idx, j, i]] = conv[[j, i]] as f32;
                }
            }
        }
        if let (Some(a), Some(b)) = (total_pix_spectra.as_mut(), proj_extras.pix_spectra.as_ref()) {
            a.merge(b);
        }
        if let (Some(a), Some(b)) = (total_luke.as_mut(), proj_extras.luke.as_ref()) {
            a.merge(b);
        }
        if let (Some(dst_p), Some(dst_s), Some(mut pu)) = (
            pulse_sum_projections.as_mut(),
            pulse_sum_spectrum.as_mut(),
            proj_extras.pileup,
        ) {
            pu.dead_time_s = ctx.extra_scoring.pileup_dead_time_us * 1.0e-6;
            pu.true_rate_cps = proj_tally.total_spectrum_weight;
            let (p_slice, s_slice) = pu.simulate_pulse_summing_projection(
                &proj_tally.projection,
                &proj_tally.spectrum,
                ewin_low,
                ewin_high,
                inv_pixsiz,
                inv_kev_per_ch,
                proj_seed,
            );
            for j in 0..nj {
                for i in 0..ni {
                    dst_p[[proj_idx, j, i]] = p_slice[[j, i]];
                }
            }
            for (acc_s, &v) in dst_s.iter_mut().zip(&s_slice) {
                *acc_s += v;
            }
        }
    }

    let elapsed_secs = start.elapsed().as_secs_f64();
    let proj_norm = (nr_proj.max(1)) as f64;

    let ewin_total = (total_tally.primary_ewin_weight + total_tally.scatter_ewin_weight) / proj_norm;
    let total_spec_rate = total_tally.total_spectrum_weight / proj_norm;
    let entering_rate = total_tally.entering_crystal_weight / proj_norm;

    let scatter_to_primary = if total_tally.primary_ewin_weight > 0.0 {
        total_tally.scatter_ewin_weight / total_tally.primary_ewin_weight
    } else {
        0.0
    };
    let scatter_to_total = if (total_tally.primary_ewin_weight + total_tally.scatter_ewin_weight) > 0.0 {
        total_tally.scatter_ewin_weight
            / (total_tally.primary_ewin_weight + total_tally.scatter_ewin_weight)
    } else {
        0.0
    };
    let scatter_order_pct: Vec<f64> = total_tally
        .scatter_order_ewin
        .iter()
        .map(|&w| {
            if total_tally.scatter_ewin_weight > 0.0 {
                100.0 * w / total_tally.scatter_ewin_weight
            } else {
                0.0
            }
        })
        .collect();

    let efficiency_ewindow = if entering_rate > 0.0 {
        ewin_total / entering_rate
    } else {
        0.0
    };
    let efficiency_spectrum = if entering_rate > 0.0 {
        total_spec_rate / entering_rate
    } else {
        0.0
    };

    let activity = cfg.params.activity_mbq().max(1.0e-12);
    let sensitivity_cps_mbq = ewin_total / activity;
    let sensitivity_cpm_uci = sensitivity_cps_mbq * 2.22;

    let spectrum: Vec<f64> = total_tally
        .spectrum
        .iter()
        .map(|&v| v / proj_norm)
        .collect();
    let max_value_spectrum = spectrum.iter().copied().fold(0.0_f64, f64::max);
    let max_value_projection = projections
        .iter()
        .copied()
        .map(f64::from)
        .fold(0.0_f64, f64::max);

    let summary = SimulationSummary {
        input_name: opts.input_name.clone(),
        output_name: opts.output_name.clone(),
        total_histories: total_histories_per_proj,
        detector_hits: total_tally.detector_hits,
        elapsed_secs,
        acceptance_angle_deg: ctx.collimator.acceptance_angle_deg(),
        initial_weight,
        max_value_spectrum,
        max_value_projection,
        count_rate_spectrum: total_spec_rate,
        count_rate_ewindow: ewin_total,
        scatter_to_primary,
        scatter_to_total,
        scatter_order_pct,
        efficiency_ewindow,
        efficiency_spectrum,
        sensitivity_cps_mbq,
        sensitivity_cpm_uci,
        rng_name: "xoshiro256++".to_owned(),
        command_line: opts.command_line.clone(),
    };

    let (pileup_survival_fraction, pileup_projections, pileup_spectrum) =
        if ctx.extra_scoring.pileup_dead_time_us > 0.0 {
            let p = PileupScorer::new(
                ctx.extra_scoring.pileup_dead_time_us * 1.0e-6,
                total_spec_rate,
            );
            if let (Some(pp), Some(ps)) = (pulse_sum_projections, pulse_sum_spectrum) {
                let norm_ps: Vec<f64> = ps.into_iter().map(|v| v / proj_norm).collect();
                (Some(p.survival_fraction()), Some(pp), Some(norm_ps))
            } else {
                (
                    Some(p.survival_fraction()),
                    Some(p.apply_paralyzable_projection(&projections)),
                    None,
                )
            }
        } else {
            (None, None, None)
        };

    Ok(SimulationOutput {
        summary,
        spectrum,
        projections,
        scattwin: total_scattwin,
        listmode: total_listmode,
        std_error: total_std_err,
        penetrate_geom: total_pen_geom,
        penetrate_pen: total_pen_pen,
        penetrate_scat: total_pen_scat,
        pileup_survival_fraction,
        pileup_projections,
        pileup_spectrum,
        collim_forced: total_collim_forced,
        pix_spectra: total_pix_spectra,
        luke: total_luke,
    })
}

#[expect(clippy::too_many_arguments, reason = "hot Monte Carlo inner loop")]
#[inline(never)]
fn simulate_chunk<R: SimRng>(
    ctx: &SimulationContext,
    proj_idx: usize,
    angle_rad: f64,
    radius_delta_cm: f64,
    n_histories: u64,
    initial_weight: f64,
    max_scatter: u32,
    ewin_low: f64,
    ewin_high: f64,
    inv_kev_per_ch: f64,
    inv_pixsiz: f64,
    rng: &mut R,
    tally: &mut Tally,
    extras: &mut ChunkExtras,
) {
    let cfg = &ctx.config;
    let ini = &ctx.ini;
    let (cutoff_kev, _) =
        cfg.resolved_phantom_cutoff_and_max_scatter(ini, &ctx.energy_windows);
    let use_cover = cfg.flags.simulate_cover();
    let cover_thick = cfg.params.cover_thickness_cm();
    let theta_max = ctx.collimator.sampling_theta_rad();
    let linear_theta = ini.linear_theta_sampling;
    let phantom_excl1 = ini.exclude_interactions[0];
    let phantom_excl2 = ini.exclude_interactions[1];
    let cover_excl = ini.exclude_interactions[2];
    let cover_xrays = cfg.flags.simulate_xrays() && ini.xrays_layer;

    // Fast specialized analytical path (zero enum dispatch, zero Photon struct alloc,
    // hoisted cross-section/source/orbit constants, zero-sqrt collimator GTF).
    if let (PhantomModel::Analytical(phantom), Collimator::Analytical(col)) =
        (&ctx.phantom, &ctx.collimator)
        && (!use_cover || cover_thick <= 0.0 || ctx.cover_table.is_none())
        && extras.scattwin.is_none()
        && !ctx.extra_scoring.needs_per_event_hooks()
        && phantom_excl1 == 0
        && ctx.detector.crystal_exclude_mask == 0
        && ctx.czt_detector.is_none()
        && radius_delta_cm == 0.0
        && !matches!(ctx.source, SourceModel::Transmission(_))
    {
        simulate_chunk_analytical(
            ctx,
            phantom,
            col,
            angle_rad,
            n_histories,
            initial_weight,
            max_scatter,
            cutoff_kev,
            theta_max,
            linear_theta,
            ewin_low,
            ewin_high,
            inv_kev_per_ch,
            inv_pixsiz,
            rng,
            tally,
        );
        return;
    }

    let is_zero_angle = angle_rad == 0.0;
    let (sin_a, cos_a) = angle_rad.sin_cos();

    let analytical_cos_min = match &ctx.collimator {
        Collimator::Analytical(a) => {
            let max_tan = a.slope_to_t.recip();
            (1.0 + max_tan * max_tan).sqrt().recip()
        }
        _ => -1.0,
    };

    for _ in 0..n_histories {
        let (origin_phant, primary_pos_cam, hv0) = match &ctx.source {
            SourceModel::Transmission(ts) => {
                // External transmission source co-rotates with the camera gantry opposite the head.
                let pos_cam = ts.sample_position(rng);
                let shifted = DVec3::new(pos_cam.x, pos_cam.y, pos_cam.z + radius_delta_cm);
                let orig_p = if is_zero_angle {
                    shifted
                } else {
                    SpectOrbit::rotate_around_x_trig(shifted, -sin_a, cos_a)
                };
                let e = if matches!(ctx.isotope, IsotopeSampler::Monoenergetic(_))
                    && ts.energy_kev > 0.0
                {
                    ts.energy_kev
                } else {
                    ctx.isotope.sample_energy_kev(rng)
                };
                (orig_p, Some(pos_cam), e)
            }
            _ => (
                ctx.source.sample_position(rng),
                None,
                ctx.isotope.sample_energy_kev(rng),
            ),
        };

        // 1. Primary (unscattered) forced-detection branch
        {
            let (dir_cam, w_cone) = sample_cone_direction(rng, theta_max, linear_theta);
            if dir_cam.z > analytical_cos_min {
                let dir_phant = if is_zero_angle {
                    dir_cam
                } else {
                    SpectOrbit::rotate_around_x_trig(dir_cam, -sin_a, cos_a)
                };
                let tau = ctx.phantom.optical_depth_to_exit(
                    origin_phant,
                    dir_phant,
                    hv0,
                    &ctx.phantom_table,
                    ctx.phantom_secondary_table.as_ref(),
                    phantom_excl1,
                    phantom_excl2,
                );
                let pos_cam = primary_pos_cam.unwrap_or_else(|| {
                    let mut p = if is_zero_angle {
                        origin_phant
                    } else {
                        SpectOrbit::rotate_around_x_trig(origin_phant, sin_a, cos_a)
                    };
                    p.z -= radius_delta_cm;
                    p
                });
                let mut primary = Photon::new(
                    pos_cam,
                    dir_cam,
                    hv0,
                    initial_weight * w_cone * fast_exp(-tau),
                );
                trace_to_detector(
                    ctx,
                    proj_idx,
                    &mut primary,
                    use_cover,
                    cover_thick,
                    cover_excl,
                    cover_xrays,
                    inv_kev_per_ch,
                    ewin_low,
                    ewin_high,
                    inv_pixsiz,
                    rng,
                    tally,
                    extras,
                );
            }
        }

        // 2. Phantom scatter loop (orders 1..=max_scatter; supports exterior rays intersecting phantom)
        if max_scatter == 0 {
            if let Some(se) = extras.std_error.as_mut() {
                se.end_history();
            }
            continue;
        }

        let mut analog = Photon::new(origin_phant, sample_isotropic(rng), hv0, initial_weight);
        for order in 1..=max_scatter {
            if analog.energy_kev <= 0.0
                || (!ini.fortran_v8_compat && analog.energy_kev <= cutoff_kev)
                || analog.weight <= 0.0
            {
                break;
            }
            let tau_exit = ctx.phantom.optical_depth_to_exit(
                analog.pos,
                analog.dir,
                analog.energy_kev,
                &ctx.phantom_table,
                ctx.phantom_secondary_table.as_ref(),
                phantom_excl1,
                phantom_excl2,
            );
            if tau_exit <= 1.0e-12 {
                break;
            }
            let p_interact = 1.0 - fast_exp(-tau_exit);
            let target_tau = (-fast_ln((1.0 - rng.uniform() * p_interact).max(1.0e-30)))
                .clamp(1.0e-15, tau_exit * 0.999_999);

            let (new_pos, is_secondary) = match &ctx.phantom {
                PhantomModel::Analytical(a) => {
                    let (start_pos, d_chord) = if a.contains(analog.pos) {
                        (analog.pos, a.path_to_exit_interior(analog.pos, analog.dir))
                    } else if let Some((t_enter, chord)) =
                        a.ray_entry_and_chord(analog.pos, analog.dir)
                    {
                        (analog.pos + analog.dir * (t_enter + 1.0e-7), chord)
                    } else {
                        break;
                    };
                    let cs = ctx.phantom_table.lookup(analog.energy_kev, phantom_excl1);
                    let step = (target_tau * cs.inv_total).min(d_chord * 0.999_999);
                    (start_pos + analog.dir * step, false)
                }
                PhantomModel::Voxel(v) => {
                    let Some(hit) = v.step_by_optical_depth(
                        analog.pos,
                        analog.dir,
                        target_tau,
                        analog.energy_kev,
                        &ctx.phantom_table,
                        ctx.phantom_secondary_table.as_ref(),
                        phantom_excl1,
                        phantom_excl2,
                    ) else {
                        break;
                    };
                    hit
                }
            };
            analog.pos = new_pos;

            let (active_tbl, active_excl) = if is_secondary {
                (
                    ctx.phantom_secondary_table
                        .as_ref()
                        .unwrap_or(&ctx.phantom_table),
                    phantom_excl2,
                )
            } else {
                (&ctx.phantom_table, phantom_excl1)
            };

            let cs = active_tbl.lookup(analog.energy_kev, active_excl);
            let mu_scatter = cs.compton + cs.coherent;
            if cs.total <= 0.0 || mu_scatter <= 0.0 {
                break;
            }
            analog.weight *= p_interact * (mu_scatter * cs.inv_total);

            let is_compton = rng.uniform() * mu_scatter < cs.compton;

            // 2a. Branch a forced-detection photon toward collimator/detector
            {
                let (dir_cam, w_cone) = sample_cone_direction(rng, theta_max, linear_theta);
                if dir_cam.z > analytical_cos_min {
                    let dir_phant = if is_zero_angle {
                        dir_cam
                    } else {
                        SpectOrbit::rotate_around_x_trig(dir_cam, -sin_a, cos_a)
                    };
                    let cos_t = analog.dir.dot(dir_phant);

                    let (forced_e, pdf_4pi) = if is_compton {
                        forced_compton_weight(analog.energy_kev, cos_t)
                    } else {
                        (
                            analog.energy_kev,
                            eval_forced_rayleigh(
                                analog.energy_kev,
                                cos_t,
                                active_tbl,
                                ini.fortran_v8_compat,
                            ),
                        )
                    };

                    let forced_w = analog.weight * w_cone * pdf_4pi;
                    if forced_e > 0.0 && forced_w > 0.0 {
                        let tau_out = ctx.phantom.optical_depth_to_exit(
                            analog.pos,
                            dir_phant,
                            forced_e,
                            &ctx.phantom_table,
                            ctx.phantom_secondary_table.as_ref(),
                            phantom_excl1,
                            phantom_excl2,
                        );
                        let mut pos_cam = if is_zero_angle {
                            analog.pos
                        } else {
                            SpectOrbit::rotate_around_x_trig(analog.pos, sin_a, cos_a)
                        };
                        pos_cam.z -= radius_delta_cm;
                        let mut forced =
                            Photon::new(pos_cam, dir_cam, forced_e, forced_w * fast_exp(-tau_out));
                        forced.initial_energy_kev = hv0;
                        forced.scatter_order = order;
                        trace_to_detector(
                            ctx,
                            proj_idx,
                            &mut forced,
                            use_cover,
                            cover_thick,
                            cover_excl,
                            cover_xrays,
                            inv_kev_per_ch,
                            ewin_low,
                            ewin_high,
                            inv_pixsiz,
                            rng,
                            tally,
                            extras,
                        );
                    }
                }
            }

            // 2b. Continue analog photon to next scatter order
            if ini.fortran_v8_compat && analog.energy_kev <= cutoff_kev {
                break;
            }
            if order < max_scatter {
                let analog_scat_tbl = if ini.fortran_v8_compat {
                    &ctx.crystal_table
                } else {
                    active_tbl
                };
                if is_compton {
                    let (cos_t, new_e, c_phi, s_phi) =
                        compton_scatter_trig(analog.energy_kev, analog_scat_tbl, rng);
                    analog.energy_kev = new_e;
                    analog.dir = rotate_direction_trig(analog.dir, cos_t, c_phi, s_phi);
                } else {
                    let cos_t = rayleigh_scatter(analog.energy_kev, analog_scat_tbl, rng);
                    let (c_phi, s_phi) = rng.unit_circle();
                    analog.dir = rotate_direction_trig(analog.dir, cos_t, c_phi, s_phi);
                }
                analog.scatter_order = order;
            }
        }
        if let Some(se) = extras.std_error.as_mut() {
            se.end_history();
        }
    }
}

/// Sample a forced-detection cone direction and evaluate Frey's analytical collimator GTF without `sqrt`.
#[inline(always)]
fn sample_cone_and_gtf<R: SimRng>(
    rng: &mut R,
    theta_max: f64,
    cos_max: f64,
    linear_theta: bool,
    col: &AnalyticalCollimator,
) -> Option<(DVec3, f64, f64)> {
    let (u, cos_phi, sin_phi) = rng.uniform_and_unit_circle();
    let (sin_t, cos_t, inv_w, w_cone) = if linear_theta {
        let theta = theta_max * u;
        let (s, c, inv_c) = if theta <= 0.25 {
            let t2 = theta * theta;
            let s = theta * (1.0 - t2 * (1.0 / 6.0 - t2 * (1.0 / 120.0)));
            let c = 1.0 - t2 * (0.5 - t2 * (1.0 / 24.0 - t2 * (1.0 / 720.0)));
            let inv_c = 1.0 + t2 * (0.5 + t2 * (5.0 / 24.0));
            (s, c, inv_c)
        } else {
            let (s, c) = theta.sin_cos();
            (s, c, c.recip())
        };
        (s, c, inv_c, 0.5 * theta_max * s)
    } else {
        let c = 1.0 - u * (1.0 - cos_max);
        let s = (1.0 - c * c).max(0.0).sqrt();
        (s, c, c.recip(), 0.5 * (1.0 - cos_max))
    };

    let t = col.slope_to_t * sin_t * inv_w;
    if t >= 1.0 {
        return None;
    }
    let gtf = col.eval_gtf_from_t(t);
    let dir_cam = DVec3::new(sin_t * cos_phi, sin_t * sin_phi, cos_t);
    Some((dir_cam, inv_w, w_cone * gtf))
}

/// Specialized fast-path Monte Carlo loop for homogeneous analytical phantoms + analytical collimators.
#[expect(clippy::too_many_arguments, reason = "specialized hot Monte Carlo inner loop")]
#[inline(never)]
fn simulate_chunk_analytical<R: SimRng>(
    ctx: &SimulationContext,
    phantom: &AnalyticalPhantom,
    col: &AnalyticalCollimator,
    angle_rad: f64,
    n_histories: u64,
    initial_weight: f64,
    max_scatter: u32,
    cutoff_kev: f64,
    theta_max: f64,
    linear_theta: bool,
    ewin_low: f64,
    ewin_high: f64,
    inv_kev_per_ch: f64,
    inv_pixsiz: f64,
    rng: &mut R,
    tally: &mut Tally,
) {
    let phantom_table = &ctx.phantom_table;
    let crystal_table = &ctx.crystal_table;
    let analog_scat_table = if ctx.ini.fortran_v8_compat {
        crystal_table
    } else {
        phantom_table
    };
    let bs_table = ctx.backscatter_table.as_ref();
    let detector = &ctx.detector;
    let kn_4pi = kn_inv_4pi_lut();
    let kn_cdf = kn_inv_cdf_lut();

    let is_zero_angle = angle_rad == 0.0;
    let (sin_a, cos_a) = angle_rad.sin_cos();
    let cos_max = theta_max.cos();

    // Hoist loop-invariant point source & monoenergetic cross-section lookup
    let fixed_origin = match &ctx.source {
        SourceModel::Analytical(s) if s.kind == SourceType::Point => {
            Some((s.shift_cm, phantom.contains(s.shift_cm)))
        }
        _ => None,
    };
    let fixed_energy = match &ctx.isotope {
        IsotopeSampler::Monoenergetic(e) => Some((*e, phantom_table.lookup_unmasked(*e))),
        IsotopeSampler::Table { .. } => None,
    };

    // 8-wide lockstep f32x8 SIMD primary-branch fast path for static point-source + horizontal cylinder
    let mut remaining = n_histories;
    if let (Some((origin_phant, true)), Some((hv0, cs_hv0))) = (fixed_origin, fixed_energy)
        && phantom.kind == PhantomType::HorizontalCylinder
        && is_zero_angle
        && linear_theta
        && theta_max <= 0.25
        && origin_phant.z <= col.z_collimator_front_cm + 1.0e-9
        && origin_phant.z <= col.z_detector_cm
    {
        let theta_max_v = f32x8::splat(theta_max as f32);
        let half_theta_v = f32x8::splat((0.5 * theta_max) as f32);
        let slope_to_t_v = f32x8::splat(col.slope_to_t as f32);
        let gtf_scale_v = f32x8::splat(col.gtf_scale as f32);
        let px_v = f32x8::splat(origin_phant.x as f32);
        let py_v = f32x8::splat(origin_phant.y as f32);
        let pz_v = f32x8::splat(origin_phant.z as f32);
        let half_x_v = f32x8::splat(phantom.half_dims_cm.x as f32);
        let inv_y_v = f32x8::splat(phantom.inv_half_dims_cm.y as f32);
        let inv_z_v = f32x8::splat(phantom.inv_half_dims_cm.z as f32);
        let dz_v = f32x8::splat((col.z_detector_cm - origin_phant.z) as f32);
        let neg_mu0_v = f32x8::splat((-cs_hv0.total) as f32);
        let init_w_v = f32x8::splat(initial_weight as f32);

        let origin_f32 = origin_phant.as_vec3();
        let hv0_f32 = hv0 as f32;
        let init_w_f32 = initial_weight as f32;
        let cutoff_f32 = cutoff_kev as f32;
        let half_x_f32 = phantom.half_dims_cm.x as f32;
        let inv_y_f32 = phantom.inv_half_dims_cm.y as f32;
        let inv_z_f32 = phantom.inv_half_dims_cm.z as f32;
        let z_det_f32 = col.z_detector_cm as f32;
        let z_col_front_f32 = (col.z_collimator_front_cm as f32) + 1.0e-5_f32;
        let v8_compat = ctx.ini.fortran_v8_compat;
        let theta_max_f32 = theta_max as f32;
        let half_theta_f32 = (0.5 * theta_max) as f32;
        let slope_to_t_f32 = col.slope_to_t as f32;
        let cs_hv0_f32 = phantom_table.lookup_unmasked_f32(hv0_f32);

        while remaining >= 8 {
            remaining -= 8;

            // 1. Lockstep 8-wide primary branch (cone + GTF + cylinder exit + exp(-tau) in AVX2)
            let mut u_arr = [0.0_f32; 8];
            let mut cp_arr = [0.0_f32; 8];
            let mut sp_arr = [0.0_f32; 8];
            for lane in 0..8 {
                let (u, cp, sp) = rng.uniform_and_unit_circle_f32();
                u_arr[lane] = u;
                cp_arr[lane] = cp;
                sp_arr[lane] = sp;
            }
            let u_v = f32x8::new(u_arr);
            let cp_v = f32x8::new(cp_arr);
            let sp_v = f32x8::new(sp_arr);

            let theta_v = theta_max_v * u_v;
            let t2_v = theta_v * theta_v;
            let sin_v = theta_v
                * (f32x8::ONE - t2_v * (f32x8::splat(1.0 / 6.0) - t2_v * f32x8::splat(1.0 / 120.0)));
            let cos_v = f32x8::ONE
                - t2_v * (f32x8::splat(0.5) - t2_v * f32x8::splat(1.0 / 24.0));
            let inv_w_v = f32x8::ONE
                + t2_v * (f32x8::splat(0.5) + t2_v * f32x8::splat(5.0 / 24.0));

            let t_v = slope_to_t_v * sin_v * inv_w_v;
            let gtf_v = eval_gtf_f32x8(t_v, gtf_scale_v);
            let dx_v = sin_v * cp_v;
            let dy_v = sin_v * sp_v;
            let det_x_v = px_v + dx_v * inv_w_v * dz_v;
            let det_y_v = py_v + dy_v * inv_w_v * dz_v;
            let d_exit_v = horiz_cylinder_exit_f32x8(
                px_v, py_v, pz_v, dx_v, dy_v, cos_v, half_x_v, inv_y_v, inv_z_v,
            );
            let w_enter_v =
                init_w_v * half_theta_v * sin_v * gtf_v * fast_exp_f32x8(neg_mu0_v * d_exit_v);

            let t_arr = t_v.to_array();
            let dx_arr = dx_v.to_array();
            let dy_arr = dy_v.to_array();
            let dz_arr = cos_v.to_array();
            let inv_w_arr = inv_w_v.to_array();
            let det_x_arr = det_x_v.to_array();
            let det_y_arr = det_y_v.to_array();
            let w_arr = w_enter_v.to_array();

            for lane in 0..8 {
                if t_arr[lane] < 1.0 {
                    let w_enter = f64::from(w_arr[lane]);
                    if w_enter > 0.0 && detector.inside_aperture_f32(det_x_arr[lane], det_y_arr[lane]) {
                        let det_x = f64::from(det_x_arr[lane]);
                        let det_y = f64::from(det_y_arr[lane]);
                        tally.entering_crystal_weight += w_enter;
                        if let Some(outcome) = detector.transport_fast(
                            DVec3::new(det_x, det_y, col.z_detector_cm),
                            DVec3::new(
                                f64::from(dx_arr[lane]),
                                f64::from(dy_arr[lane]),
                                f64::from(dz_arr[lane]),
                            ),
                            f64::from(inv_w_arr[lane]),
                            hv0,
                            w_enter,
                            0,
                            crystal_table,
                            bs_table,
                            kn_cdf,
                            ewin_low,
                            ewin_high,
                            rng,
                        ) {
                            tally.record_detection(
                                &outcome,
                                inv_kev_per_ch,
                                ewin_low,
                                ewin_high,
                                inv_pixsiz,
                            );
                        }
                    }
                }
            }

            // 2. Scatter orders 1..=max_scatter for the 8 histories (pure f32 inner loop)
            if max_scatter > 0 {
                for _ in 0..8 {
                    let mut analog_pos = origin_f32;
                    let mut analog_dir = sample_isotropic_f32(rng);
                    let mut analog_e = hv0_f32;
                    let mut analog_w = init_w_f32;
                    let mut cs = cs_hv0_f32;

                    for order in 1..=max_scatter {
                        if analog_e <= 0.0_f32
                            || (!v8_compat && analog_e <= cutoff_f32)
                            || analog_w <= 0.0_f32
                        {
                            break;
                        }
                        if order > 1 {
                            cs = phantom_table.lookup_unmasked_f32(analog_e);
                        }
                        if cs.total <= 0.0_f32 {
                            break;
                        }
                        let d_exit = path_to_horiz_cylinder_f32(
                            analog_pos,
                            analog_dir,
                            half_x_f32,
                            inv_y_f32,
                            inv_z_f32,
                        );
                        let tau_exit = cs.total * d_exit;
                        if tau_exit <= 1.0e-6_f32 {
                            break;
                        }
                        let p_interact = 1.0_f32 - fast_exp_f32(-tau_exit);
                        let step = (-fast_ln_f32(
                            (1.0_f32 - rng.uniform_f32() * p_interact).max(1.0e-30_f32),
                        ) * cs.inv_total)
                            .min(d_exit * 0.999_9_f32);
                        analog_pos += analog_dir * step;

                        let mu_scatter = cs.compton + cs.coherent;
                        if mu_scatter <= 0.0_f32 {
                            break;
                        }
                        analog_w *= p_interact * (mu_scatter * cs.inv_total);
                        let is_compton = rng.uniform_f32() * mu_scatter < cs.compton;

                        let (u_c, cp_c, sp_c) = rng.uniform_and_unit_circle_f32();
                        let theta = theta_max_f32 * u_c;
                        let t2 = theta * theta;
                        let sin_t = theta * (1.0_f32 - t2 * (1.0_f32 / 6.0_f32 - t2 * (1.0_f32 / 120.0_f32)));
                        let cos_t_c = 1.0_f32 - t2 * (0.5_f32 - t2 * (1.0_f32 / 24.0_f32));
                        let inv_w = 1.0_f32 + t2 * (0.5_f32 + t2 * (5.0_f32 / 24.0_f32));
                        let t_col = slope_to_t_f32 * sin_t * inv_w;
                        let dz = z_det_f32 - analog_pos.z;
                        if t_col < 1.0_f32 && analog_pos.z <= z_col_front_f32 && dz >= 0.0_f32 {
                            let dir_cam = Vec3::new(sin_t * cp_c, sin_t * sp_c, cos_t_c);
                            let det_x = analog_pos.x + dir_cam.x * inv_w * dz;
                            let det_y = analog_pos.y + dir_cam.y * inv_w * dz;
                            if detector.inside_aperture_f32(det_x, det_y) {
                                let w_geom =
                                    half_theta_f32 * sin_t * (col.eval_gtf_from_t(f64::from(t_col)) as f32);
                                let cos_t = analog_dir.dot(dir_cam);
                                let (forced_e, pdf_4pi) = if is_compton {
                                    forced_compton_weight_f32(analog_e, cos_t, kn_4pi)
                                } else {
                                    (
                                        analog_e,
                                        eval_forced_rayleigh(
                                            f64::from(analog_e),
                                            f64::from(cos_t),
                                            phantom_table,
                                            v8_compat,
                                        ) as f32,
                                    )
                                };
                                let forced_w = analog_w * w_geom * pdf_4pi;
                                if forced_e > 0.0_f32 && forced_w > 0.0_f32 {
                                    let d_out = path_to_horiz_cylinder_f32(
                                        analog_pos,
                                        dir_cam,
                                        half_x_f32,
                                        inv_y_f32,
                                        inv_z_f32,
                                    );
                                    let tau_out =
                                        phantom_table.lookup_unmasked_f32(forced_e).total * d_out;
                                    let w_enter = f64::from(forced_w * fast_exp_f32(-tau_out));
                                    if w_enter > 0.0 {
                                        tally.entering_crystal_weight += w_enter;
                                        if let Some(outcome) = detector.transport_fast(
                                            DVec3::new(
                                                f64::from(det_x),
                                                f64::from(det_y),
                                                col.z_detector_cm,
                                            ),
                                            dir_cam.as_dvec3(),
                                            f64::from(inv_w),
                                            f64::from(forced_e),
                                            w_enter,
                                            order,
                                            crystal_table,
                                            bs_table,
                                            kn_cdf,
                                            ewin_low,
                                            ewin_high,
                                            rng,
                                        ) {
                                            tally.record_detection(
                                                &outcome,
                                                inv_kev_per_ch,
                                                ewin_low,
                                                ewin_high,
                                                inv_pixsiz,
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        if v8_compat && analog_e <= cutoff_f32 {
                            break;
                        }
                        if order < max_scatter {
                            if is_compton {
                                let (cos_t, new_e, c_phi, s_phi) =
                                    compton_scatter_trig_f32(analog_e, analog_scat_table, kn_cdf, rng);
                                analog_e = new_e;
                                analog_dir = rotate_direction_trig_f32(analog_dir, cos_t, c_phi, s_phi);
                            } else {
                                let cos_t =
                                    rayleigh_scatter(f64::from(analog_e), analog_scat_table, rng) as f32;
                                let (_, c_phi, s_phi) = rng.uniform_and_unit_circle_f32();
                                analog_dir = rotate_direction_trig_f32(analog_dir, cos_t, c_phi, s_phi);
                            }
                        }
                    }
                }
            }
        }
    }

    for _ in 0..remaining {
        let (origin_phant, origin_in_phantom) = if let Some(fixed) = fixed_origin {
            fixed
        } else {
            let p = ctx.source.sample_position(rng);
            (p, phantom.contains(p))
        };
        let (hv0, cs_hv0) = if let Some(fixed) = fixed_energy {
            fixed
        } else {
            let e = ctx.isotope.sample_energy_kev(rng);
            (e, phantom_table.lookup_unmasked(e))
        };

        // 1. Primary (unscattered) forced-detection branch
        if let Some((dir_cam, inv_w, w_geom)) =
            sample_cone_and_gtf(rng, theta_max, cos_max, linear_theta, col)
        {
            let pos_cam = if is_zero_angle {
                origin_phant
            } else {
                SpectOrbit::rotate_around_x_trig(origin_phant, sin_a, cos_a)
            };
            let dz = col.z_detector_cm - pos_cam.z;
            let det_x = pos_cam.x + dir_cam.x * inv_w * dz;
            let det_y = pos_cam.y + dir_cam.y * inv_w * dz;
            if pos_cam.z <= col.z_collimator_front_cm + 1.0e-9
                && dz >= 0.0
                && detector.inside_aperture(det_x, det_y)
            {
                let dir_phant = if is_zero_angle {
                    dir_cam
                } else {
                    SpectOrbit::rotate_around_x_trig(dir_cam, -sin_a, cos_a)
                };
                let d_chord = if origin_in_phantom {
                    phantom.path_to_exit_interior(origin_phant, dir_phant)
                } else {
                    phantom
                        .ray_entry_and_chord(origin_phant, dir_phant)
                        .map_or(0.0, |(_, chord)| chord)
                };
                let tau = cs_hv0.total * d_chord;
                let w_enter = initial_weight * w_geom * fast_exp(-tau);
                if w_enter > 0.0 {
                    tally.entering_crystal_weight += w_enter;
                    if let Some(outcome) = detector.transport_fast(
                        DVec3::new(det_x, det_y, col.z_detector_cm),
                        dir_cam,
                        inv_w,
                        hv0,
                        w_enter,
                        0,
                        crystal_table,
                        bs_table,
                        kn_cdf,
                        ewin_low,
                        ewin_high,
                        rng,
                    ) {
                        tally.record_detection(&outcome, inv_kev_per_ch, ewin_low, ewin_high, inv_pixsiz);
                    }
                }
            }
        }

        // 2. Phantom scatter loop (orders 1..=max_scatter; supports exterior rays intersecting phantom)
        if max_scatter == 0 {
            continue;
        }

        let mut analog_dir = sample_isotropic(rng);
        let mut analog_pos = if origin_in_phantom {
            origin_phant
        } else if let Some((t_enter, _)) = phantom.ray_entry_and_chord(origin_phant, analog_dir) {
            origin_phant + analog_dir * (t_enter + 1.0e-7)
        } else {
            continue;
        };
        let mut analog_e = hv0;
        let mut analog_w = initial_weight;
        let mut cs = cs_hv0;

        for order in 1..=max_scatter {
            if analog_e <= 0.0
                || (!ctx.ini.fortran_v8_compat && analog_e <= cutoff_kev)
                || analog_w <= 0.0
            {
                break;
            }
            if order > 1 {
                cs = phantom_table.lookup_unmasked(analog_e);
            }
            if cs.total <= 0.0 {
                break;
            }
            let d_exit = phantom.path_to_exit_interior(analog_pos, analog_dir);
            let tau_exit = cs.total * d_exit;
            if tau_exit <= 1.0e-12 {
                break;
            }
            let p_interact = 1.0 - fast_exp(-tau_exit);
            let step = (-fast_ln((1.0 - rng.uniform() * p_interact).max(1.0e-30)) * cs.inv_total)
                .min(d_exit * 0.999_999);
            analog_pos += analog_dir * step;

            let mu_scatter = cs.compton + cs.coherent;
            if mu_scatter <= 0.0 {
                break;
            }
            analog_w *= p_interact * (mu_scatter * cs.inv_total);
            let is_compton = rng.uniform() * mu_scatter < cs.compton;

            // 2a. Forced-detection photon toward collimator/detector
            if let Some((dir_cam, inv_w, w_geom)) =
                sample_cone_and_gtf(rng, theta_max, cos_max, linear_theta, col)
            {
                let pos_cam = if is_zero_angle {
                    analog_pos
                } else {
                    SpectOrbit::rotate_around_x_trig(analog_pos, sin_a, cos_a)
                };
                let dz = col.z_detector_cm - pos_cam.z;
                let det_x = pos_cam.x + dir_cam.x * inv_w * dz;
                let det_y = pos_cam.y + dir_cam.y * inv_w * dz;
                if pos_cam.z <= col.z_collimator_front_cm + 1.0e-9
                    && dz >= 0.0
                    && detector.inside_aperture(det_x, det_y)
                {
                    let dir_phant = if is_zero_angle {
                        dir_cam
                    } else {
                        SpectOrbit::rotate_around_x_trig(dir_cam, -sin_a, cos_a)
                    };
                    let cos_t = analog_dir.dot(dir_phant);
                    let (forced_e, pdf_4pi) = if is_compton {
                        forced_compton_weight_lut(analog_e, cos_t, kn_4pi)
                    } else {
                        (
                            analog_e,
                            eval_forced_rayleigh(
                                analog_e,
                                cos_t,
                                phantom_table,
                                ctx.ini.fortran_v8_compat,
                            ),
                        )
                    };
                    let forced_w = analog_w * w_geom * pdf_4pi;
                    if forced_e > 0.0 && forced_w > 0.0 {
                        let d_out = phantom.path_to_exit_interior(analog_pos, dir_phant);
                        let tau_out = phantom_table.lookup_unmasked(forced_e).total * d_out;
                        let w_enter = forced_w * fast_exp(-tau_out);
                        if w_enter > 0.0 {
                            tally.entering_crystal_weight += w_enter;
                            if let Some(outcome) = detector.transport_fast(
                                DVec3::new(det_x, det_y, col.z_detector_cm),
                                dir_cam,
                                inv_w,
                                forced_e,
                                w_enter,
                                order,
                                crystal_table,
                                bs_table,
                                kn_cdf,
                                ewin_low,
                                ewin_high,
                                rng,
                            ) {
                                tally.record_detection(
                                    &outcome,
                                    inv_kev_per_ch,
                                    ewin_low,
                                    ewin_high,
                                    inv_pixsiz,
                                );
                            }
                        }
                    }
                }
            }

            // 2b. Continue analog photon to next scatter order
            if ctx.ini.fortran_v8_compat && analog_e <= cutoff_kev {
                break;
            }
            if order < max_scatter {
                if is_compton {
                    let (cos_t, new_e, c_phi, s_phi) =
                        compton_scatter_trig_lut(analog_e, analog_scat_table, kn_cdf, rng);
                    analog_e = new_e;
                    analog_dir = rotate_direction_trig(analog_dir, cos_t, c_phi, s_phi);
                } else {
                    let cos_t = rayleigh_scatter(analog_e, analog_scat_table, rng);
                    let (c_phi, s_phi) = rng.unit_circle();
                    analog_dir = rotate_direction_trig(analog_dir, cos_t, c_phi, s_phi);
                }
            }
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "hot detector transport helper")]
#[inline]
fn trace_to_detector<R: SimRng>(
    ctx: &SimulationContext,
    proj_idx: usize,
    photon: &mut Photon,
    use_cover: bool,
    cover_thick: f64,
    cover_excl: u8,
    cover_xrays: bool,
    inv_kev_per_ch: f64,
    ewin_low: f64,
    ewin_high: f64,
    inv_pixsiz: f64,
    rng: &mut R,
    tally: &mut Tally,
    extras: &mut ChunkExtras,
) {
    if photon.weight <= 0.0 {
        return;
    }

    if !ctx
        .collimator
        .transmit(photon, ctx.collimator_table.as_ref(), rng)
    {
        return;
    }

    let inside_ap = |x: f64, y: f64| -> bool {
        if let Some(czt) = &ctx.czt_detector {
            x.abs() <= czt.half_length_x_cm && y.abs() <= czt.half_width_y_cm
        } else {
            ctx.detector.inside_aperture(x, y)
        }
    };

    if !inside_ap(photon.pos.x, photon.pos.y) {
        return;
    }

    if use_cover
        && cover_thick > 0.0
        && let Some(cov_table) = &ctx.cover_table
        && !transport_cover_layer_bounded(
            photon,
            cover_thick,
            cov_table,
            cover_excl,
            cover_xrays,
            ctx.detector.cutoff_kev,
            inside_ap,
            rng,
        )
    {
        return;
    }

    tally.entering_crystal_weight += photon.weight;

    let always_blur_xy = extras.scattwin.is_some() || ctx.extra_scoring.needs_per_event_hooks();
    let col_flag = photon.collimator_flag;
    let is_xray = photon.is_xray;
    if let Some(czt) = &ctx.czt_detector {
        czt.transport_pixels(photon, &ctx.crystal_table, &mut extras.czt_scratch, rng);
        for idx in 0..extras.czt_scratch.len() {
            let outcome = extras.czt_scratch[idx];
            score_detection_outcome(
                ctx,
                proj_idx,
                &outcome,
                col_flag,
                is_xray,
                inv_kev_per_ch,
                ewin_low,
                ewin_high,
                inv_pixsiz,
                tally,
                extras,
            );
        }
    } else if let Some(outcome) = ctx.detector.transport(
        photon,
        &ctx.crystal_table,
        ctx.backscatter_table.as_ref(),
        ewin_low,
        ewin_high,
        always_blur_xy,
        rng,
    ) {
        score_detection_outcome(
            ctx,
            proj_idx,
            &outcome,
            col_flag,
            is_xray,
            inv_kev_per_ch,
            ewin_low,
            ewin_high,
            inv_pixsiz,
            tally,
            extras,
        );
    }
}

#[expect(clippy::too_many_arguments, reason = "hot per-detection scoring helper")]
#[inline]
fn score_detection_outcome(
    ctx: &SimulationContext,
    proj_idx: usize,
    outcome: &DetectionOutcome,
    col_flag: i32,
    is_xray: bool,
    inv_kev_per_ch: f64,
    ewin_low: f64,
    ewin_high: f64,
    inv_pixsiz: f64,
    tally: &mut Tally,
    extras: &mut ChunkExtras,
) {
    tally.record_detection(outcome, inv_kev_per_ch, ewin_low, ewin_high, inv_pixsiz);
    if let Some(pu) = extras.pileup.as_mut() {
        pu.record_sample(
            outcome.detected_energy_kev,
            outcome.detected_xy_cm[0],
            outcome.detected_xy_cm[1],
            outcome.weight,
        );
    }
    if let Some(sw) = extras.scattwin.as_mut() {
        sw.record_hit(
            outcome.detected_energy_kev,
            outcome.detected_xy_cm,
            outcome.weight,
            outcome.scatter_order,
        );
    }
    if ctx.extra_scoring.listmode_full_spectrum
        && let Some(lm) = extras.listmode.as_mut()
    {
        lm.record(
            outcome.detected_xy_cm[0],
            outcome.detected_xy_cm[1],
            outcome.detected_energy_kev,
            outcome.weight,
            proj_idx,
            outcome.scatter_order,
            col_flag,
            is_xray,
        );
    }
    let (nj, ni) = tally.projection.dim();
    let fx = outcome.detected_xy_cm[0] * inv_pixsiz + (ni as f64) * 0.5;
    let fy = outcome.detected_xy_cm[1] * inv_pixsiz + (nj as f64) * 0.5;
    let pix_ij = if fx >= 0.0 && fy >= 0.0 {
        let i = fx as usize;
        let j = fy as usize;
        (i < ni && j < nj).then_some((j, i))
    } else {
        None
    };
    if let (Some(ps), Some((j, i))) = (extras.pix_spectra.as_mut(), pix_ij) {
        ps.record(j, i, outcome.detected_energy_kev, outcome.weight);
    }
    if outcome.detected_energy_kev >= ewin_low && outcome.detected_energy_kev <= ewin_high {
        if !ctx.extra_scoring.listmode_full_spectrum
            && let Some(lm) = extras.listmode.as_mut()
        {
            lm.record(
                outcome.detected_xy_cm[0],
                outcome.detected_xy_cm[1],
                outcome.detected_energy_kev,
                outcome.weight,
                proj_idx,
                outcome.scatter_order,
                col_flag,
                is_xray,
            );
        }
        if let Some(lk) = extras.luke.as_mut() {
            lk.record(
                outcome.detected_xy_cm[0],
                outcome.detected_xy_cm[1],
                outcome.weight,
            );
        }
        if let Some((j, i)) = pix_ij {
            if let Some(se) = extras.std_error.as_mut() {
                se.record_in_history(j, i, outcome.weight);
            }
            if let Some(pen) = extras.penetrate.as_mut() {
                pen.record(j, i, outcome.weight, col_flag);
            }
            if let Some(cf) = extras.collim_forced.as_mut() {
                cf.record(j, i, outcome.weight);
            }
        }
    }
}

#[inline]
fn eval_forced_rayleigh(
    energy_kev: f64,
    cos_t: f64,
    table: &CrossSectionTable,
    fortran_v8_compat: bool,
) -> f64 {
    if fortran_v8_compat {
        forced_rayleigh_weight(energy_kev, cos_t, table)
    } else {
        forced_rayleigh_weight_physical(energy_kev, cos_t, table)
    }
}
