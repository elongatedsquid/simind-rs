//! Scintillation crystal transport, energy resolution, and spatial blurring (`crystal_`).

use crate::backscatter::transport_backscatter;
use glam::DVec3;
use simind_core::{
    fast_exp, fast_ln, CrossSectionTable, EnergyResModel, IniConfig, InteractionKind, Photon,
    SimConfig, SimRng,
};
use simind_physics::{
    compton_scatter, pair_production_photon, rayleigh_scatter, rotate_direction_trig,
    sample_interaction, sample_isotropic, sample_k_xray, ELECTRON_REST_MASS_KEV,
};

/// Conversion factor from FWHM to Gaussian standard deviation: $1 / (2 \sqrt{2 \ln 2})$.
const FWHM_TO_SIGMA: f64 = 1.0 / 2.354_820_045_030_949_3;

/// Result of transporting a photon through the scintillation crystal.
#[derive(Debug, Clone, Copy)]
pub struct DetectionOutcome {
    /// Blurred deposited energy in keV (if resolution enabled) or exact deposited energy.
    pub detected_energy_kev: f64,
    /// Blurred 2D `(x, y)` detection coordinate on the crystal face (cm).
    pub detected_xy_cm: [f64; 2],
    /// Final statistical weight of the detected event.
    pub weight: f64,
    /// Phantom scatter order (`0` = primary, `1..N` = scattered).
    pub scatter_order: u32,
}

/// Scintillation camera crystal model (`NaI(Tl)`, `BGO`, `LaBr3`, etc.).
#[derive(Debug, Clone)]
pub struct ScintillationDetector {
    pub z_front_cm: f64,
    pub thickness_z_cm: f64,
    pub half_length_x_cm: f64,
    /// If `None`, detector is circular with radius `half_length_x_cm`.
    pub half_width_y_cm: Option<f64>,
    pub backscatter_thickness_cm: f64,
    pub simulate_backscatter: bool,
    pub simulate_xrays: bool,
    pub simulate_resolution: bool,
    pub forced_interaction: bool,
    pub fwhm_energy_pct: f64,
    pub ref_energy_kev: f64,
    pub fwhm_spatial_cm: f64,
    pub cutoff_kev: f64,
    pub energy_res_model: EnergyResModel,
    pub crystal_exclude_mask: u8,
    pub backscatter_exclude_mask: u8,
    pub max_scatter_backscatter: u32,
}

impl ScintillationDetector {
    pub fn from_config(cfg: &SimConfig, ini: &IniConfig, energy_res_model: EnergyResModel) -> Self {
        let p = &cfg.params;
        let dety = p.detector_width_y_cm();
        Self {
            z_front_cm: p.distance_to_detector_cm(),
            thickness_z_cm: p.detector_thickness_z_cm(),
            half_length_x_cm: p.detector_length_x_cm(),
            half_width_y_cm: if dety > 0.0 { Some(dety) } else { None },
            backscatter_thickness_cm: p.backscatter_thickness_cm(),
            simulate_backscatter: cfg.flags.simulate_backscatter(),
            simulate_xrays: cfg.flags.simulate_xrays() && ini.xrays_crystal,
            simulate_resolution: cfg.flags.simulate_resolution(),
            forced_interaction: cfg.flags.forced_crystal_interaction(),
            fwhm_energy_pct: p.energy_resolution_fwhm_pct(),
            ref_energy_kev: p.photon_energy_kev().abs(),
            fwhm_spatial_cm: p.intrinsic_spatial_fwhm_cm(),
            cutoff_kev: p.cutoff_energy_kev(),
            energy_res_model,
            crystal_exclude_mask: ini.exclude_interactions[3],
            backscatter_exclude_mask: ini.exclude_interactions[4],
            max_scatter_backscatter: ini.max_scatter_backscatter,
        }
    }

    /// Check if `(x, y)` lies inside the active crystal aperture.
    #[inline]
    pub fn inside_aperture(&self, x: f64, y: f64) -> bool {
        if let Some(hy) = self.half_width_y_cm {
            x.abs() <= self.half_length_x_cm && y.abs() <= hy
        } else {
            x * x + y * y <= self.half_length_x_cm * self.half_length_x_cm
        }
    }

    /// Transport a photon entering the crystal at `z = z_front_cm` (`MAIN__` lines 822–920 + `crystal_`).
    ///
    /// Spatial resolution blurring (`fwhm_spatial_cm`) is only applied when the blurred energy
    /// falls inside `[ewin_low_kev, ewin_high_kev]` (or when `always_blur_xy` is true, e.g. for
    /// multi-window `scattwin`), matching `crystal_` and avoiding wasted normal draws on out-of-window hits.
    #[expect(clippy::too_many_arguments, reason = "hot crystal transport kernel")]
    pub fn transport<R: SimRng>(
        &self,
        photon: &mut Photon,
        crystal_table: &CrossSectionTable,
        backscatter_table: Option<&CrossSectionTable>,
        ewin_low_kev: f64,
        ewin_high_kev: f64,
        always_blur_xy: bool,
        rng: &mut R,
    ) -> Option<DetectionOutcome> {
        if !self.inside_aperture(photon.pos.x, photon.pos.y) || photon.dir.z <= 0.0 {
            return None;
        }

        let z_front = self.z_front_cm;
        let z_back = z_front + self.thickness_z_cm;
        let mut first_step = true;

        for _ in 0..64 {
            if photon.energy_kev <= self.cutoff_kev || photon.weight <= 0.0 {
                break;
            }
            let cs = crystal_table.lookup(photon.energy_kev, self.crystal_exclude_mask);
            if cs.total <= 0.0 {
                break;
            }

            let step = if first_step && self.forced_interaction {
                // Forced first interaction in crystal (Flag 13):
                // Path to back face along current ray
                let max_path = (z_back - photon.pos.z) / photon.dir.z;
                let p_interact = 1.0 - fast_exp(-cs.total * max_path);
                if p_interact <= 0.0 {
                    break;
                }
                photon.weight *= p_interact;
                let u = rng.uniform();
                -fast_ln((1.0 - u * p_interact).max(1.0e-30)) * cs.inv_total
            } else {
                -fast_ln(rng.uniform().max(1.0e-30)) * cs.inv_total
            };
            first_step = false;

            let next_pos = photon.pos + photon.dir * step;

            // Escaped out front of crystal
            if next_pos.z < z_front {
                break;
            }
            // Escaped out back of crystal -> optional backscatter compartment
            if next_pos.z > z_back {
                if self.simulate_backscatter
                    && let Some(bs_table) = backscatter_table
                    && photon.dir.z > 0.0
                {
                    let dz = z_back - photon.pos.z;
                    photon.advance(dz / photon.dir.z);
                    if self.inside_aperture(photon.pos.x, photon.pos.y)
                        && transport_backscatter(
                            photon,
                            z_back,
                            self.backscatter_thickness_cm,
                            bs_table,
                            self.backscatter_exclude_mask,
                            self.max_scatter_backscatter,
                            self.cutoff_kev,
                            rng,
                        )
                        && self.inside_aperture(photon.pos.x, photon.pos.y)
                    {
                        continue;
                    }
                }
                break;
            }
            // Escaped laterally
            if !self.inside_aperture(next_pos.x, next_pos.y) {
                break;
            }

            photon.pos = next_pos;

            match sample_interaction(cs, rng) {
                InteractionKind::Photoelectric => {
                    if self.simulate_xrays
                        && let Some(e_xray) = sample_k_xray(photon.energy_kev, crystal_table, rng)
                    {
                        photon.deposit_energy(photon.energy_kev - e_xray);
                        photon.energy_kev = e_xray;
                        photon.dir = sample_isotropic(rng);
                        photon.is_xray = true;
                        continue;
                    }
                    photon.deposit_energy(photon.energy_kev);
                    photon.energy_kev = 0.0;
                    break;
                }
                InteractionKind::Compton => {
                    let (cos_t, new_e) = compton_scatter(photon.energy_kev, crystal_table, rng);
                    let (c_phi, s_phi) = rng.unit_circle();
                    photon.deposit_energy(photon.energy_kev - new_e);
                    photon.energy_kev = new_e;
                    photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                }
                InteractionKind::Rayleigh => {
                    let cos_t = rayleigh_scatter(photon.energy_kev, crystal_table, rng);
                    let (c_phi, s_phi) = rng.unit_circle();
                    photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                }
                InteractionKind::PairProduction => {
                    let (dep, dir) = pair_production_photon(photon.energy_kev, rng);
                    photon.deposit_energy(dep);
                    // Track one 511 keV annihilation photon (classic SIMIND parbil_ approximation)
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    photon.dir = dir;
                }
            }
        }

        if photon.deposited_energy_kev <= 0.0 {
            return None;
        }

        let centroid: DVec3 = photon.interaction_centroid();
        let (det_e, det_x, det_y) = if self.simulate_resolution {
            let fwhm_e = self.energy_res_model.fwhm_kev(
                photon.deposited_energy_kev,
                self.fwhm_energy_pct,
                self.ref_energy_kev,
            );
            let e_blur =
                (photon.deposited_energy_kev + rng.normal() * fwhm_e * FWHM_TO_SIGMA).max(0.0);
            if always_blur_xy || (e_blur >= ewin_low_kev && e_blur <= ewin_high_kev) {
                let sigma_xy = self.fwhm_spatial_cm * FWHM_TO_SIGMA;
                let x_blur = centroid.x + rng.normal() * sigma_xy;
                let y_blur = centroid.y + rng.normal() * sigma_xy;
                (e_blur, x_blur, y_blur)
            } else {
                (e_blur, centroid.x, centroid.y)
            }
        } else {
            (photon.deposited_energy_kev, centroid.x, centroid.y)
        };

        Some(DetectionOutcome {
            detected_energy_kev: det_e,
            detected_xy_cm: [det_x, det_y],
            weight: photon.weight,
            scatter_order: photon.scatter_order,
        })
    }
}
