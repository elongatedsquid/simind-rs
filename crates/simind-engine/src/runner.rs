//! Parallel Monte Carlo simulation runner replacing `MAIN__`.

use crate::tally::Tally;
use ndarray::Array3;
use rayon::prelude::*;
use simind_core::{
    CrossSectionTable, EnergyResModel, IniConfig, Photon, RanmarRng, RngKind, SimConfig, SimRng,
    XoshiroRng,
};
use simind_detector::{layer::transport_cover_layer, AnalyticalCollimator, ScintillationDetector};
use simind_io::output::SimulationSummary;
use simind_physics::{
    compton_scatter, forced_compton_weight, forced_rayleigh_weight, rayleigh_scatter,
    rotate_direction, sample_cone_direction, sample_isotropic, AnalyticalPhantom, AnalyticalSource,
};
use std::f64::consts::TAU;
use std::sync::Arc;
use std::time::Instant;

/// Immutable simulation context shared read-only across all `rayon` worker threads.
#[derive(Debug)]
pub struct SimulationContext {
    pub config: SimConfig,
    pub ini: IniConfig,
    pub phantom_table: CrossSectionTable,
    pub crystal_table: CrossSectionTable,
    pub cover_table: Option<CrossSectionTable>,
    pub backscatter_table: Option<CrossSectionTable>,
    pub source: AnalyticalSource,
    pub phantom: AnalyticalPhantom,
    pub collimator: AnalyticalCollimator,
    pub detector: ScintillationDetector,
}

impl SimulationContext {
    pub fn new(
        config: SimConfig,
        ini: IniConfig,
        phantom_table: CrossSectionTable,
        crystal_table: CrossSectionTable,
        cover_table: Option<CrossSectionTable>,
        backscatter_table: Option<CrossSectionTable>,
        energy_res_model: EnergyResModel,
    ) -> Self {
        let source = AnalyticalSource::from_config(&config);
        let phantom = AnalyticalPhantom::from_config(&config);
        let collimator = AnalyticalCollimator::from_config(&config);
        let detector = ScintillationDetector::from_config(&config, &ini, energy_res_model);
        Self {
            config,
            ini,
            phantom_table,
            crystal_table,
            cover_table,
            backscatter_table,
            source,
            phantom,
            collimator,
            detector,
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
}

/// Execute the Monte Carlo simulation across `rayon` threads (or single-threaded if configured).
pub fn run_simulation(ctx: &Arc<SimulationContext>, opts: &RunOptions) -> SimulationOutput {
    let start = Instant::now();
    let cfg = &ctx.config;
    let ini = &ctx.ini;

    let total_histories = opts.histories_override.unwrap_or_else(|| {
        let f = cfg.params.histories_factor();
        if f > 0.0 {
            (f * 1.0e6).round() as u64
        } else {
            1_000_000
        }
    });

    // Initial photon weight = 10^6 * Activity(MBq) * gamma(photons/Bq) / N_histories
    let initial_weight =
        (1.0e6 * cfg.params.activity_mbq() * cfg.params.photons_per_decay()) / (total_histories as f64);

    let max_scatter = if cfg.flags.simulate_phantom_scatter() {
        ini.max_scatter_phantom
    } else {
        0
    };

    let (ewin_low, ewin_high) = cfg.params.resolved_energy_window_kev();
    let kev_per_ch = cfg.params.kev_per_channel();
    let pixsiz = cfg.params.pixel_size_cm();

    // Split histories into chunks for parallel execution
    let num_threads = rayon::current_num_threads().max(1);
    let num_chunks = if opts.rng_kind == RngKind::Ranmar && num_threads == 1 {
        1
    } else {
        (num_threads * 8).min(total_histories.max(1) as usize)
    };
    let base_chunk = total_histories / (num_chunks as u64);
    let rem = total_histories % (num_chunks as u64);

    let master_rng = XoshiroRng::from_seed_u64(opts.seed);

    let merged: Tally = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let n_hist = base_chunk + u64::from((chunk_idx as u64) < rem);
            let mut tally = Tally::new(cfg, max_scatter);

            match opts.rng_kind {
                RngKind::Xoshiro => {
                    let mut rng = master_rng.split_for_chunk(chunk_idx as u64);
                    simulate_chunk(
                        ctx,
                        n_hist,
                        initial_weight,
                        max_scatter,
                        ewin_low,
                        ewin_high,
                        kev_per_ch,
                        pixsiz,
                        &mut rng,
                        &mut tally,
                    );
                }
                RngKind::Ranmar => {
                    let ij = ((opts.seed + chunk_idx as u64 * 17) % 31_328) as i32;
                    let kl = ((opts.seed.wrapping_mul(31) + 9373 + chunk_idx as u64 * 29) % 30_081)
                        as i32;
                    let mut rng = RanmarRng::from_seeds(ij, kl).unwrap_or_else(|_| {
                        RanmarRng::from_seeds(1802, 9373).unwrap_or_else(|_| unreachable!())
                    });
                    simulate_chunk(
                        ctx,
                        n_hist,
                        initial_weight,
                        max_scatter,
                        ewin_low,
                        ewin_high,
                        kev_per_ch,
                        pixsiz,
                        &mut rng,
                        &mut tally,
                    );
                }
            }

            tally
        })
        .reduce(
            || Tally::new(cfg, max_scatter),
            |mut acc, part| {
                acc.merge(&part);
                acc
            },
        );

    let elapsed_secs = start.elapsed().as_secs_f64();

    // Compute SIMIND summary metrics matching `smcresult_` / `smcoutput_`
    let ewin_total = merged.primary_ewin_weight + merged.scatter_ewin_weight;
    let scatter_to_primary = if merged.primary_ewin_weight > 0.0 {
        merged.scatter_ewin_weight / merged.primary_ewin_weight
    } else {
        0.0
    };
    let scatter_to_total = if ewin_total > 0.0 {
        merged.scatter_ewin_weight / ewin_total
    } else {
        0.0
    };
    let scatter_order_pct: Vec<f64> = merged
        .scatter_order_ewin
        .iter()
        .map(|&w| {
            if merged.scatter_ewin_weight > 0.0 {
                100.0 * w / merged.scatter_ewin_weight
            } else {
                0.0
            }
        })
        .collect();

    let efficiency_ewindow = if merged.entering_crystal_weight > 0.0 {
        ewin_total / merged.entering_crystal_weight
    } else {
        0.0
    };
    let efficiency_spectrum = if merged.entering_crystal_weight > 0.0 {
        merged.total_spectrum_weight / merged.entering_crystal_weight
    } else {
        0.0
    };

    let activity = cfg.params.activity_mbq().max(1.0e-12);
    let sensitivity_cps_mbq = ewin_total / activity;
    // 1 uCi = 0.037 MBq; 1 min = 60 s => cpm/uCi = cps/MBq * 60 * 0.037 = cps/MBq * 2.22
    let sensitivity_cpm_uci = sensitivity_cps_mbq * 2.22;

    let max_value_spectrum = merged
        .spectrum
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let max_value_projection = merged
        .projection
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    let (nj, ni) = merged.projection.dim();
    let mut projections = Array3::<f32>::zeros((1, nj, ni));
    for j in 0..nj {
        for i in 0..ni {
            projections[[0, j, i]] = merged.projection[[j, i]] as f32;
        }
    }

    let summary = SimulationSummary {
        input_name: opts.input_name.clone(),
        output_name: opts.output_name.clone(),
        total_histories,
        detector_hits: merged.detector_hits,
        elapsed_secs,
        acceptance_angle_deg: ctx.collimator.acceptance_angle_deg(),
        initial_weight,
        max_value_spectrum,
        max_value_projection,
        count_rate_spectrum: merged.total_spectrum_weight,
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
        spectrum: merged.spectrum,
        projections,
    }
}

#[allow(clippy::too_many_arguments)]
fn simulate_chunk<R: SimRng>(
    ctx: &SimulationContext,
    n_histories: u64,
    initial_weight: f64,
    max_scatter: u32,
    ewin_low: f64,
    ewin_high: f64,
    kev_per_ch: f64,
    pixsiz: f64,
    rng: &mut R,
    tally: &mut Tally,
) {
    let cfg = &ctx.config;
    let ini = &ctx.ini;
    let hv0 = cfg.params.photon_energy_kev().abs();
    let cutoff_kev = cfg.params.cutoff_energy_kev();
    let use_collimator = cfg.flags.use_collimator();
    let use_cover = cfg.flags.simulate_cover();
    let cover_thick = cfg.params.cover_thickness_cm();
    let theta_max = ctx.collimator.theta_max_rad;
    let linear_theta = ini.linear_theta_sampling;
    let phantom_excl = ini.exclude_interactions[0];
    let cover_excl = ini.exclude_interactions[2];
    let cover_xrays = cfg.flags.simulate_xrays() && ini.xrays_layer;

    for _ in 0..n_histories {
        let origin = ctx.source.sample_position(rng);

        // 1. Primary (unscattered) forced-detection branch
        {
            let (dir, w_cone) = sample_cone_direction(rng, theta_max, linear_theta);
            let mut primary = Photon::new(origin, dir, hv0, initial_weight * w_cone);
            let d_exit = ctx.phantom.path_to_exit(primary.pos, primary.dir);
            if d_exit > 0.0 {
                let cs = ctx.phantom_table.lookup(primary.energy_kev, phantom_excl);
                primary.weight *= (-cs.total * d_exit).exp();
            }
            trace_to_detector(
                ctx,
                &mut primary,
                use_collimator,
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
            );
        }

        // 2. Phantom scatter loop (orders 1..=max_scatter)
        if max_scatter == 0 || !ctx.phantom.contains(origin) {
            continue;
        }

        let mut analog = Photon::new(origin, sample_isotropic(rng), hv0, initial_weight);
        for order in 1..=max_scatter {
            if analog.energy_kev <= cutoff_kev || analog.weight <= 0.0 {
                break;
            }
            let d_exit = ctx.phantom.path_to_exit(analog.pos, analog.dir);
            if d_exit <= 1.0e-12 {
                break;
            }
            let cs = ctx.phantom_table.lookup(analog.energy_kev, phantom_excl);
            let mu_scatter = cs.compton + cs.coherent;
            if cs.total <= 0.0 || mu_scatter <= 0.0 {
                break;
            }

            // Forced interaction inside phantom + forced scattering (survival biasing)
            let p_interact = 1.0 - (-cs.total * d_exit).exp();
            if p_interact <= 0.0 {
                break;
            }
            analog.weight *= p_interact * (mu_scatter / cs.total);
            let step = -(1.0 - rng.uniform() * p_interact).max(1.0e-30).ln() / cs.total;
            analog.advance(step);

            let is_compton = rng.uniform() * mu_scatter < cs.compton;

            // 2a. Branch a forced-detection photon toward the collimator/detector
            {
                let mut forced = analog;
                forced.scatter_order = order;
                let (dir_det, w_cone) = sample_cone_direction(rng, theta_max, linear_theta);
                let cos_t = analog.dir.dot(dir_det);
                forced.dir = dir_det;

                let pdf_4pi = if is_compton {
                    let (new_e, w_kn) = forced_compton_weight(analog.energy_kev, cos_t);
                    forced.energy_kev = new_e;
                    w_kn
                } else {
                    forced_rayleigh_weight(analog.energy_kev, cos_t, &ctx.phantom_table)
                };

                forced.weight *= w_cone * pdf_4pi;
                if forced.energy_kev > cutoff_kev && forced.weight > 0.0 {
                    let d_out = ctx.phantom.path_to_exit(forced.pos, forced.dir);
                    if d_out > 0.0 {
                        let cs_out = ctx.phantom_table.lookup(forced.energy_kev, phantom_excl);
                        forced.weight *= (-cs_out.total * d_out).exp();
                    }
                    trace_to_detector(
                        ctx,
                        &mut forced,
                        use_collimator,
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
                    );
                }
            }

            // 2b. Continue analog photon to next scatter order
            if order < max_scatter {
                if is_compton {
                    let (cos_t, new_e) =
                        compton_scatter(analog.energy_kev, &ctx.phantom_table, rng);
                    analog.energy_kev = new_e;
                    analog.dir = rotate_direction(analog.dir, cos_t, TAU * rng.uniform());
                } else {
                    let cos_t = rayleigh_scatter(analog.energy_kev, &ctx.phantom_table, rng);
                    analog.dir = rotate_direction(analog.dir, cos_t, TAU * rng.uniform());
                }
                analog.scatter_order = order;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn trace_to_detector<R: SimRng>(
    ctx: &SimulationContext,
    photon: &mut Photon,
    use_collimator: bool,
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
) {
    if photon.weight <= 0.0 {
        return;
    }

    if use_collimator {
        if !ctx.collimator.transmit(photon) {
            return;
        }
    } else if photon.dir.z > 1.0e-12 {
        let dz = ctx.detector.z_front_cm - photon.pos.z;
        photon.advance(dz / photon.dir.z);
    } else {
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

    if let Some(outcome) = ctx.detector.transport(
        photon,
        &ctx.crystal_table,
        ctx.backscatter_table.as_ref(),
        rng,
    ) {
        tally.record_detection(&outcome, kev_per_ch, ewin_low, ewin_high, pixsiz);
    }
}
