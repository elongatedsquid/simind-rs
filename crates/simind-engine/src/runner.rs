//! Parallel Monte Carlo simulation runner replacing `MAIN__` (analytical & voxel phantoms,
//! analytical/MC/Dual collimators, `.isd` isotopes, multi-projection SPECT, and `scattwin`).

use crate::tally::Tally;
use glam::DVec3;
use ndarray::Array3;
use rayon::prelude::*;
use simind_core::{
    fast_exp, fast_ln, CrossSectionTable, EnergyResModel, EnergyWindow, IniConfig, Photon,
    RanmarRng, RngKind, SimConfig, SimRng, XoshiroRng,
};
use simind_detector::{layer::transport_cover_layer, Collimator, ScintillationDetector};
use simind_io::output::SimulationSummary;
use simind_physics::{
    compton_scatter, forced_compton_weight, forced_rayleigh_weight, rayleigh_scatter,
    rotate_direction_trig, sample_cone_direction, sample_isotropic, AnalyticalPhantom,
    AnalyticalSource, IsotopeSampler, JaszczakSource, MyocardSource, SpectOrbit,
    TransmissionSource, VoxelPhantom, VoxelSource,
};
use simind_scoring::ScattWinScorer;
use std::sync::Arc;
use std::time::Instant;

/// Unified phantom representation (analytical homogeneous or 3D voxel density volume).
#[derive(Debug, Clone)]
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
                let d = p.path_to_exit(pos, dir);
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
    pub energy_windows: Vec<EnergyWindow>,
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
        let collimator = Collimator::from_config(&config, &ini, 100.0);
        let detector = ScintillationDetector::from_config(&config, &ini, energy_res_model);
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
            energy_windows: Vec::new(),
        }
    }
}

/// Execution options (CLI overrides).
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub rng_kind: RngKind,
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
}

/// Execute the Monte Carlo simulation across all SPECT projections and `rayon` worker threads.
pub fn run_simulation(ctx: &Arc<SimulationContext>, opts: &RunOptions) -> SimulationOutput {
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
    let initial_weight =
        (1.0e6 * cfg.params.activity_mbq() * gamma) / (total_histories_per_proj as f64);

    let max_scatter = if cfg.flags.simulate_phantom_scatter() {
        ini.max_scatter_phantom
    } else {
        0
    };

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
    let mut total_tally = Tally::new(cfg, max_scatter);
    let mut total_scattwin = if ctx.energy_windows.is_empty() {
        None
    } else {
        Some(ScattWinScorer::new(ctx.energy_windows.clone(), cfg))
    };

    let num_threads = rayon::current_num_threads().max(1);
    let num_chunks = if opts.rng_kind == RngKind::Ranmar && num_threads == 1 {
        1
    } else {
        (num_threads * 8).min(total_histories_per_proj.max(1) as usize)
    };
    let base_chunk = total_histories_per_proj / (num_chunks as u64);
    let rem = total_histories_per_proj % (num_chunks as u64);

    for (proj_idx, &angle_rad) in ctx.orbit.angles_rad.iter().enumerate() {
        let proj_seed = opts.seed.wrapping_add((proj_idx as u64).wrapping_mul(0x517c_c1b7));
        let master_rng = XoshiroRng::from_seed_u64(proj_seed);

        let (proj_tally, proj_sw): (Tally, Option<ScattWinScorer>) = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let n_hist = base_chunk + u64::from((chunk_idx as u64) < rem);
                let mut tally = Tally::new(cfg, max_scatter);
                let mut sw = if ctx.energy_windows.is_empty() {
                    None
                } else {
                    Some(ScattWinScorer::new(ctx.energy_windows.clone(), cfg))
                };

                match opts.rng_kind {
                    RngKind::Xoshiro => {
                        let mut rng = master_rng.split_for_chunk(chunk_idx as u64);
                        simulate_chunk(
                            ctx,
                            angle_rad,
                            n_hist,
                            initial_weight,
                            max_scatter,
                            ewin_low,
                            ewin_high,
                            inv_kev_per_ch,
                            inv_pixsiz,
                            &mut rng,
                            &mut tally,
                            sw.as_mut(),
                        );
                    }
                    RngKind::Ranmar => {
                        let ij = ((proj_seed + chunk_idx as u64 * 17) % 31_328) as i32;
                        let kl = ((proj_seed.wrapping_mul(31) + 9373 + chunk_idx as u64 * 29)
                            % 30_081) as i32;
                        let mut rng = RanmarRng::from_seeds(ij, kl).unwrap_or_else(|_| {
                            RanmarRng::from_seeds(1802, 9373).unwrap_or_else(|_| unreachable!())
                        });
                        simulate_chunk(
                            ctx,
                            angle_rad,
                            n_hist,
                            initial_weight,
                            max_scatter,
                            ewin_low,
                            ewin_high,
                            inv_kev_per_ch,
                            inv_pixsiz,
                            &mut rng,
                            &mut tally,
                            sw.as_mut(),
                        );
                    }
                }
                (tally, sw)
            })
            .reduce(
                || {
                    (
                        Tally::new(cfg, max_scatter),
                        if ctx.energy_windows.is_empty() {
                            None
                        } else {
                            Some(ScattWinScorer::new(ctx.energy_windows.clone(), cfg))
                        },
                    )
                },
                |(mut acc_t, mut acc_sw), (part_t, part_sw)| {
                    acc_t.merge(&part_t);
                    if let (Some(a), Some(b)) = (acc_sw.as_mut(), part_sw.as_ref()) {
                        a.merge(b);
                    }
                    (acc_t, acc_sw)
                },
            );

        for j in 0..nj {
            for i in 0..ni {
                projections[[proj_idx, j, i]] = proj_tally.projection[[j, i]] as f32;
            }
        }
        total_tally.merge(&proj_tally);
        if let (Some(a), Some(b)) = (total_scattwin.as_mut(), proj_sw.as_ref()) {
            a.merge(b);
        }
    }

    let elapsed_secs = start.elapsed().as_secs_f64();
    let proj_norm = nr_proj as f64;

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
        rng_name: match opts.rng_kind {
            RngKind::Xoshiro => "xoshiro256++".to_owned(),
            RngKind::Ranmar => "ranmar".to_owned(),
        },
        command_line: opts.command_line.clone(),
    };

    SimulationOutput {
        summary,
        spectrum,
        projections,
        scattwin: total_scattwin,
    }
}

#[expect(clippy::too_many_arguments, reason = "hot Monte Carlo inner loop")]
fn simulate_chunk<R: SimRng>(
    ctx: &SimulationContext,
    angle_rad: f64,
    n_histories: u64,
    initial_weight: f64,
    max_scatter: u32,
    ewin_low: f64,
    ewin_high: f64,
    kev_per_ch: f64,
    pixsiz: f64,
    rng: &mut R,
    tally: &mut Tally,
    mut scattwin: Option<&mut ScattWinScorer>,
) {
    let cfg = &ctx.config;
    let ini = &ctx.ini;
    let cutoff_kev = cfg.params.cutoff_energy_kev();
    let use_cover = cfg.flags.simulate_cover();
    let cover_thick = cfg.params.cover_thickness_cm();
    let theta_max = ctx.collimator.sampling_theta_rad();
    let linear_theta = ini.linear_theta_sampling;
    let phantom_excl1 = ini.exclude_interactions[0];
    let phantom_excl2 = ini.exclude_interactions[1];
    let cover_excl = ini.exclude_interactions[2];
    let cover_xrays = cfg.flags.simulate_xrays() && ini.xrays_layer;

    let analytical_cos_min = match &ctx.collimator {
        Collimator::Analytical(a) => {
            let max_tan = a.slope_to_t.recip();
            (1.0 + max_tan * max_tan).sqrt().recip()
        }
        _ => -1.0,
    };

    for _ in 0..n_histories {
        let origin_phant = ctx.source.sample_position(rng);
        let hv0 = ctx.isotope.sample_energy_kev(rng);

        // 1. Primary (unscattered) forced-detection branch
        {
            let (dir_cam, w_cone) = sample_cone_direction(rng, theta_max, linear_theta);
            if dir_cam.z > analytical_cos_min {
                let dir_phant = SpectOrbit::rotate_around_x(dir_cam, -angle_rad);
                let tau = ctx.phantom.optical_depth_to_exit(
                    origin_phant,
                    dir_phant,
                    hv0,
                    &ctx.phantom_table,
                    ctx.phantom_secondary_table.as_ref(),
                    phantom_excl1,
                    phantom_excl2,
                );
                let pos_cam = SpectOrbit::rotate_around_x(origin_phant, angle_rad);
                let mut primary = Photon::new(
                    pos_cam,
                    dir_cam,
                    hv0,
                    initial_weight * w_cone * fast_exp(-tau),
                );
                trace_to_detector(
                    ctx,
                    &mut primary,
                    use_cover,
                    cover_thick,
                    cover_excl,
                    cover_xrays,
                    cutoff_kev,
                    kev_per_ch,
                    ewin_low,
                    ewin_high,
                    pixsiz,
                    rng,
                    tally,
                    scattwin.as_deref_mut(),
                );
            }
        }

        // 2. Phantom scatter loop (orders 1..=max_scatter)
        if max_scatter == 0 || !ctx.phantom.contains(origin_phant) {
            continue;
        }

        let mut analog = Photon::new(origin_phant, sample_isotropic(rng), hv0, initial_weight);
        for order in 1..=max_scatter {
            if analog.energy_kev <= cutoff_kev || analog.weight <= 0.0 {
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
            if p_interact <= 0.0 {
                break;
            }
            let target_tau = -fast_ln((1.0 - rng.uniform() * p_interact).max(1.0e-30));

            let (new_pos, is_secondary) = match &ctx.phantom {
                PhantomModel::Analytical(_) => {
                    let cs = ctx.phantom_table.lookup(analog.energy_kev, phantom_excl1);
                    if cs.total <= 0.0 {
                        break;
                    }
                    (analog.pos + analog.dir * (target_tau * cs.inv_total), false)
                }
                PhantomModel::Voxel(v) => {
                    let Some((pos_hit, is_bone)) = v.step_by_optical_depth(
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
                    (pos_hit, is_bone)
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
                    let dir_phant = SpectOrbit::rotate_around_x(dir_cam, -angle_rad);
                    let cos_t = analog.dir.dot(dir_phant);

                    let (forced_e, pdf_4pi) = if is_compton {
                        forced_compton_weight(analog.energy_kev, cos_t)
                    } else {
                        (
                            analog.energy_kev,
                            forced_rayleigh_weight(analog.energy_kev, cos_t, active_tbl),
                        )
                    };

                    let forced_w = analog.weight * w_cone * pdf_4pi;
                    if forced_e > cutoff_kev && forced_w > 0.0 {
                        let tau_out = ctx.phantom.optical_depth_to_exit(
                            analog.pos,
                            dir_phant,
                            forced_e,
                            &ctx.phantom_table,
                            ctx.phantom_secondary_table.as_ref(),
                            phantom_excl1,
                            phantom_excl2,
                        );
                        let pos_cam = SpectOrbit::rotate_around_x(analog.pos, angle_rad);
                        let mut forced =
                            Photon::new(pos_cam, dir_cam, forced_e, forced_w * fast_exp(-tau_out));
                        forced.initial_energy_kev = hv0;
                        forced.scatter_order = order;
                        trace_to_detector(
                            ctx,
                            &mut forced,
                            use_cover,
                            cover_thick,
                            cover_excl,
                            cover_xrays,
                            cutoff_kev,
                            kev_per_ch,
                            ewin_low,
                            ewin_high,
                            pixsiz,
                            rng,
                            tally,
                            scattwin.as_deref_mut(),
                        );
                    }
                }
            }

            // 2b. Continue analog photon to next scatter order
            if order < max_scatter {
                let (c_phi, s_phi) = rng.unit_circle();
                if is_compton {
                    let (cos_t, new_e) = compton_scatter(analog.energy_kev, active_tbl, rng);
                    analog.energy_kev = new_e;
                    analog.dir = rotate_direction_trig(analog.dir, cos_t, c_phi, s_phi);
                } else {
                    let cos_t = rayleigh_scatter(analog.energy_kev, active_tbl, rng);
                    analog.dir = rotate_direction_trig(analog.dir, cos_t, c_phi, s_phi);
                }
                analog.scatter_order = order;
            }
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "hot detector transport helper")]
#[inline]
fn trace_to_detector<R: SimRng>(
    ctx: &SimulationContext,
    photon: &mut Photon,
    use_cover: bool,
    cover_thick: f64,
    cover_excl: u8,
    cover_xrays: bool,
    cutoff_kev: f64,
    kev_per_ch: f64,
    ewin_low: f64,
    ewin_high: f64,
    pixsiz: f64,
    rng: &mut R,
    tally: &mut Tally,
    scattwin: Option<&mut ScattWinScorer>,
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

    if !ctx.detector.inside_aperture(photon.pos.x, photon.pos.y) {
        return;
    }

    if use_cover
        && cover_thick > 0.0
        && let Some(cov_table) = &ctx.cover_table
        && !transport_cover_layer(
            photon,
            cover_thick,
            cov_table,
            cover_excl,
            cover_xrays,
            cutoff_kev,
            rng,
        )
    {
        return;
    }

    tally.entering_crystal_weight += photon.weight;

    let always_blur_xy = scattwin.is_some();
    if let Some(outcome) = ctx.detector.transport(
        photon,
        &ctx.crystal_table,
        ctx.backscatter_table.as_ref(),
        ewin_low,
        ewin_high,
        always_blur_xy,
        rng,
    ) {
        tally.record_detection(&outcome, kev_per_ch, ewin_low, ewin_high, pixsiz);
        if let Some(sw) = scattwin {
            sw.record_hit(
                outcome.detected_energy_kev,
                outcome.detected_xy_cm,
                outcome.weight,
                outcome.scatter_order,
            );
        }
    }
}
