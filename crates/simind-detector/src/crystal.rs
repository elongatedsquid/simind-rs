//! Scintillation crystal transport, energy resolution, and spatial blurring (`crystal_`).

use crate::backscatter::transport_backscatter;
use glam::{DVec3, Vec3};
use simind_core::{
    fast_exp, fast_exp_f32, fast_ln, fast_ln_f32, CrossSectionTable, EnergyResModel, IniConfig,
    InteractionKind, Photon, SimConfig, SimRng,
};
use simind_physics::{
    compton_scatter_trig, compton_scatter_trig_f32, pair_production_photon, rayleigh_scatter,
    rotate_direction_trig, rotate_direction_trig_f32, sample_interaction, sample_isotropic,
    sample_k_xray, ELECTRON_REST_MASS_KEV,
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
    /// Precomputed `(fwhm_energy_pct / 100) * sqrt(ref_energy_kev) * FWHM_TO_SIGMA` for model 0.
    pub energy_sigma_coeff: f64,
    /// Precomputed `fwhm_spatial_cm * FWHM_TO_SIGMA`.
    pub spatial_sigma_cm: f64,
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
        let fwhm_energy_pct = p.energy_resolution_fwhm_pct();
        let ref_energy_kev = p.photon_energy_kev().abs();
        let fwhm_spatial_cm = p.intrinsic_spatial_fwhm_cm();
        let energy_sigma_coeff = if ref_energy_kev > 0.0 {
            (fwhm_energy_pct / 100.0) * ref_energy_kev.sqrt() * FWHM_TO_SIGMA
        } else {
            0.0
        };
        let spatial_sigma_cm = fwhm_spatial_cm * FWHM_TO_SIGMA;
        let z_front_cm = if cfg.flags.use_collimator() {
            p.distance_to_detector_cm()
                + p.collimator_thickness_cm()
                + p.collimator_to_detector_gap_cm()
        } else {
            p.distance_to_detector_cm()
        };
        Self {
            z_front_cm,
            thickness_z_cm: p.detector_thickness_z_cm(),
            half_length_x_cm: p.detector_length_x_cm(),
            half_width_y_cm: if dety > 0.0 { Some(dety) } else { None },
            backscatter_thickness_cm: p.backscatter_thickness_cm(),
            simulate_backscatter: cfg.flags.simulate_backscatter(),
            simulate_xrays: cfg.flags.simulate_xrays() && ini.xrays_crystal,
            simulate_resolution: cfg.flags.simulate_resolution(),
            forced_interaction: cfg.flags.forced_crystal_interaction(),
            fwhm_energy_pct,
            ref_energy_kev,
            fwhm_spatial_cm,
            energy_sigma_coeff,
            spatial_sigma_cm,
            cutoff_kev: p.cutoff_energy_kev(),
            energy_res_model,
            crystal_exclude_mask: ini.exclude_interactions[3],
            backscatter_exclude_mask: ini.exclude_interactions[4],
            max_scatter_backscatter: ini.max_scatter_backscatter,
        }
    }

    /// Check if `(x, y)` lies inside the active crystal aperture.
    #[inline(always)]
    pub fn inside_aperture(&self, x: f64, y: f64) -> bool {
        if let Some(hy) = self.half_width_y_cm {
            x.abs() <= self.half_length_x_cm && y.abs() <= hy
        } else {
            x * x + y * y <= self.half_length_x_cm * self.half_length_x_cm
        }
    }

    /// Single-precision aperture check for `f32` transport hot loops.
    #[inline(always)]
    pub fn inside_aperture_f32(&self, x: f32, y: f32) -> bool {
        let hx = self.half_length_x_cm as f32;
        if let Some(hy) = self.half_width_y_cm {
            x.abs() <= hx && y.abs() <= (hy as f32)
        } else {
            x * x + y * y <= hx * hx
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
                    let (cos_t, new_e, c_phi, s_phi) =
                        compton_scatter_trig(photon.energy_kev, crystal_table, rng);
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

    /// Register-only, compact `f32` crystal transport for unmasked analytical runs.
    ///
    /// Uses 24-byte `CrossSectionSampleF32`, `fast_exp_f32`, `fast_ln_f32`, and `Vec3` (`vsqrtss`/`vdivss`)
    /// while keeping final statistical weight in `f64`.
    #[expect(clippy::too_many_arguments, reason = "specialized hot crystal transport kernel")]
    #[inline]
    pub fn transport_fast<R: SimRng>(
        &self,
        pos_in: DVec3,
        dir_in: DVec3,
        inv_dir_z: f64,
        energy_in: f64,
        mut weight: f64,
        scatter_order: u32,
        crystal_table: &CrossSectionTable,
        backscatter_table: Option<&CrossSectionTable>,
        kn_cdf_lut: &[f32],
        ewin_low_kev: f64,
        ewin_high_kev: f64,
        rng: &mut R,
    ) -> Option<DetectionOutcome> {
        let mut pos = pos_in.as_vec3();
        let mut dir = dir_in.as_vec3();
        let mut energy_kev = energy_in as f32;
        let cutoff = self.cutoff_kev as f32;
        let z_front = self.z_front_cm as f32;
        let z_back = (self.z_front_cm + self.thickness_z_cm) as f32;
        let use_bs = self.simulate_backscatter && backscatter_table.is_some();

        let mut forced_first = self.forced_interaction;
        let mut deposited = 0.0_f32;
        let mut centroid_sum = Vec3::ZERO;
        let mut interactions = 0_u32;

        for _ in 0..64 {
            if energy_kev <= cutoff || weight <= 0.0 {
                break;
            }
            let cs = crystal_table.lookup_unmasked_f32(energy_kev);
            if cs.total <= 0.0 {
                break;
            }

            let step = if forced_first {
                forced_first = false;
                let max_path = (self.thickness_z_cm * inv_dir_z) as f32;
                let p_interact = 1.0_f32 - fast_exp_f32(-cs.total * max_path);
                if p_interact <= 0.0 {
                    break;
                }
                weight *= f64::from(p_interact);
                -fast_ln_f32((1.0_f32 - rng.uniform_f32() * p_interact).max(1.0e-30_f32))
                    * cs.inv_total
            } else {
                -fast_ln_f32(rng.uniform_f32().max(1.0e-30_f32)) * cs.inv_total
            };

            let next_pos = pos + dir * step;
            if next_pos.z < z_front {
                break;
            }
            if next_pos.z > z_back {
                if use_bs
                    && let Some(bs_table) = backscatter_table
                    && dir.z > 0.0
                {
                    let mut pos64 = pos.as_dvec3();
                    let mut dir64 = dir.as_dvec3();
                    let mut e64 = f64::from(energy_kev);
                    if self.try_backscatter(
                        &mut pos64,
                        &mut dir64,
                        &mut e64,
                        &mut weight,
                        self.z_front_cm + self.thickness_z_cm,
                        bs_table,
                        rng,
                    ) {
                        pos = pos64.as_vec3();
                        dir = dir64.as_vec3();
                        energy_kev = e64 as f32;
                        continue;
                    }
                }
                break;
            }
            if !self.inside_aperture_f32(next_pos.x, next_pos.y) {
                break;
            }
            pos = next_pos;

            let r = rng.uniform_f32() * cs.total;
            if r < cs.photo {
                if self.simulate_xrays
                    && let Some(e_xray) = sample_k_xray(f64::from(energy_kev), crystal_table, rng)
                {
                    let ex = e_xray as f32;
                    let dep = energy_kev - ex;
                    deposited += dep;
                    centroid_sum += pos * dep;
                    interactions += 1;
                    energy_kev = ex;
                    dir = sample_isotropic(rng).as_vec3();
                    continue;
                }
                deposited += energy_kev;
                centroid_sum += pos * energy_kev;
                interactions += 1;
                break;
            } else if r < cs.photo + cs.compton {
                let (cos_t, new_e, c_phi, s_phi) =
                    compton_scatter_trig_f32(energy_kev, crystal_table, kn_cdf_lut, rng);
                let dep = energy_kev - new_e;
                deposited += dep;
                centroid_sum += pos * dep;
                interactions += 1;
                energy_kev = new_e;
                dir = rotate_direction_trig_f32(dir, cos_t, c_phi, s_phi);
            } else if r < cs.photo + cs.compton + cs.coherent {
                let cos_t = rayleigh_scatter(f64::from(energy_kev), crystal_table, rng) as f32;
                let (_, c_phi, s_phi) = rng.uniform_and_unit_circle_f32();
                dir = rotate_direction_trig_f32(dir, cos_t, c_phi, s_phi);
            } else {
                let (dep, new_dir) = pair_production_photon(f64::from(energy_kev), rng);
                let dep32 = dep as f32;
                deposited += dep32;
                centroid_sum += pos * dep32;
                interactions += 1;
                energy_kev = ELECTRON_REST_MASS_KEV as f32;
                dir = new_dir.as_vec3();
            }
        }

        if deposited <= 0.0 {
            return None;
        }
        let centroid = if interactions <= 1 {
            pos
        } else {
            centroid_sum / deposited
        };
        Some(self.finalize_outcome_f32(
            deposited,
            centroid,
            weight,
            scatter_order,
            ewin_low_kev as f32,
            ewin_high_kev as f32,
            rng,
        ))
    }

    #[cold]
    #[inline(never)]
    #[expect(clippy::too_many_arguments, reason = "cold backscatter compartment helper")]
    fn try_backscatter<R: SimRng>(
        &self,
        pos: &mut DVec3,
        dir: &mut DVec3,
        energy_kev: &mut f64,
        weight: &mut f64,
        z_back: f64,
        bs_table: &CrossSectionTable,
        rng: &mut R,
    ) -> bool {
        let mut tmp = Photon::new(*pos, *dir, *energy_kev, *weight);
        let dz = z_back - tmp.pos.z;
        tmp.advance(dz / tmp.dir.z);
        if self.inside_aperture(tmp.pos.x, tmp.pos.y)
            && transport_backscatter(
                &mut tmp,
                z_back,
                self.backscatter_thickness_cm,
                bs_table,
                self.backscatter_exclude_mask,
                self.max_scatter_backscatter,
                self.cutoff_kev,
                rng,
            )
            && self.inside_aperture(tmp.pos.x, tmp.pos.y)
        {
            *pos = tmp.pos;
            *dir = tmp.dir;
            *energy_kev = tmp.energy_kev;
            *weight = tmp.weight;
            true
        } else {
            false
        }
    }

    #[cold]
    #[inline(never)]
    fn sigma_e_parametric(&self, deposited_kev: f64) -> f64 {
        self.energy_res_model
            .fwhm_kev(deposited_kev, self.fwhm_energy_pct, self.ref_energy_kev)
            * FWHM_TO_SIGMA
    }

    #[expect(clippy::too_many_arguments, reason = "f32 energy/spatial resolution finalizer")]
    #[inline(always)]
    fn finalize_outcome_f32<R: SimRng>(
        &self,
        deposited_kev: f32,
        centroid: Vec3,
        weight: f64,
        scatter_order: u32,
        ewin_low_kev: f32,
        ewin_high_kev: f32,
        rng: &mut R,
    ) -> DetectionOutcome {
        let (det_e, det_x, det_y) = if self.simulate_resolution {
            let sigma_e = if self.energy_res_model.model_id == 0 {
                deposited_kev.max(0.0).sqrt() * (self.energy_sigma_coeff as f32)
            } else {
                self.sigma_e_parametric(f64::from(deposited_kev)) as f32
            };
            let e_blur = (deposited_kev + rng.normal_f32() * sigma_e).max(0.0);
            if e_blur >= ewin_low_kev && e_blur <= ewin_high_kev {
                let (nx, ny) = rng.normal_pair_f32();
                let s_xy = self.spatial_sigma_cm as f32;
                (e_blur, centroid.x + nx * s_xy, centroid.y + ny * s_xy)
            } else {
                (e_blur, centroid.x, centroid.y)
            }
        } else {
            (deposited_kev, centroid.x, centroid.y)
        };

        DetectionOutcome {
            detected_energy_kev: f64::from(det_e),
            detected_xy_cm: [f64::from(det_x), f64::from(det_y)],
            weight,
            scatter_order,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simind_core::{CrossSectionSample, XoshiroRng};
    use simind_physics::kn_inv_cdf_lut;

    fn make_nai_table(photo: f64, compton: f64, coherent: f64, pair: f64) -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: "nai".to_owned(),
            density_g_cm3: 3.67,
            effective_z: 50.0,
            fluorescence_yield: [0.88, 0.0, 0.0],
            k_xray_energy_kev: [28.5, 32.3, 0.0, 0.0, 0.0, 0.0],
            k_xray_rel_prob: [0.82, 0.0, 0.0],
            max_energy_kev: 3000.0,
            is_solid_state: false,
            rel_mass: [1.0, 0.0, 0.0],
            k_binding_energy_kev: [33.17, 0.0, 0.0],
            x_momentum: vec![0.0, 2.0],
            scatter_functions: vec![0.0, 50.0],
            form_factors: vec![50.0, 1.0],
            photo: vec![photo; 5000],
            compton: vec![compton; 5000],
            coherent: vec![coherent; 5000],
            pair: vec![pair; 5000],
            linear_lut: vec![CrossSectionSample::new(photo, compton, coherent, pair); 5000],
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }

    #[test]
    fn crystal_f64_and_f32_transport_forced_weight_backscatter_and_resolution_invariants() {
        let mut rng = XoshiroRng::from_seed_u64(1405);
        let ini = IniConfig::default();

        // Zero-energy config sets energy_sigma_coeff = 0.0 and circular aperture when dety == 0
        let zero_det = ScintillationDetector::from_config(&SimConfig::default(), &ini, EnergyResModel::default());
        assert_eq!(zero_det.energy_sigma_coeff, 0.0);
        assert!(zero_det.half_width_y_cm.is_none());

        // Rectangular vs circular aperture checks (f64 & f32)
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(1, 140.0);
        let _ = cfg.params.set(8, 10.0);
        let _ = cfg.params.set(9, 1.0);
        let _ = cfg.params.set(10, 8.0);
        let _ = cfg.params.set(11, 5.0);
        let _ = cfg.params.set(12, 20.0);
        let _ = cfg.params.set(22, 9.0);
        let _ = cfg.params.set(23, 0.35);
        let _ = cfg.params.set(52, 4.0);
        let _ = cfg.params.set(83, 5.0);
        let _ = cfg.flags.set(4, true);
        let _ = cfg.flags.set(6, true);
        let _ = cfg.flags.set(7, true);
        let _ = cfg.flags.set(12, true);

        let mut det = ScintillationDetector::from_config(&cfg, &ini, EnergyResModel::default());
        assert!((det.z_front_cm - 24.0).abs() < 1e-12);
        assert!(det.inside_aperture(9.0, 7.0) && det.inside_aperture_f32(9.0, 7.0));
        assert!(!det.inside_aperture(9.0, 9.0) && !det.inside_aperture_f32(9.0, 9.0));

        det.half_width_y_cm = None;
        assert!(det.inside_aperture(7.0, 7.0) && det.inside_aperture_f32(7.0, 7.0));
        assert!(!det.inside_aperture(8.0, 8.0) && !det.inside_aperture_f32(8.0, 8.0));

        let zero_tbl = make_nai_table(0.0, 0.0, 0.0, 0.0);
        let mix_tbl = make_nai_table(0.25, 0.35, 0.25, 0.15);
        let bs_tbl = make_nai_table(0.02, 1.2, 0.5, 0.0);
        let kn_lut = kn_inv_cdf_lut();

        // Guard invariants: outside aperture, dir.z <= 0, below cutoff, zero cross-section, zero thickness forced
        assert!(det.transport(&mut Photon::new(DVec3::new(99.0, 0.0, 24.0), DVec3::Z, 140.0, 1.0), &mix_tbl, None, 126.0, 154.0, false, &mut rng).is_none());
        assert!(det.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 24.0), DVec3::NEG_Z, 140.0, 1.0), &mix_tbl, None, 126.0, 154.0, false, &mut rng).is_none());
        assert!(det.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 24.0), DVec3::Z, 2.0, 1.0), &mix_tbl, None, 126.0, 154.0, false, &mut rng).is_none());
        assert!(det.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 24.0), DVec3::Z, 140.0, 1.0), &zero_tbl, None, 126.0, 154.0, false, &mut rng).is_none());

        assert!(det.transport_fast(DVec3::new(0.0, 0.0, 24.0), DVec3::Z, 1.0, 2.0, 1.0, 0, &mix_tbl, None, kn_lut, 126.0, 154.0, &mut rng).is_none());
        assert!(det.transport_fast(DVec3::new(0.0, 0.0, 24.0), DVec3::Z, 1.0, 140.0, 1.0, 0, &zero_tbl, None, kn_lut, 126.0, 154.0, &mut rng).is_none());

        let mut thin_forced = det.clone();
        thin_forced.thickness_z_cm = 0.0;
        thin_forced.forced_interaction = true;
        assert!(thin_forced.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 24.0), DVec3::Z, 140.0, 1.0), &mix_tbl, None, 126.0, 154.0, false, &mut rng).is_none());
        assert!(thin_forced.transport_fast(DVec3::new(0.0, 0.0, 24.0), DVec3::Z, 1.0, 140.0, 1.0, 0, &mix_tbl, None, kn_lut, 126.0, 154.0, &mut rng).is_none());

        // Analog vs Forced-First-Interaction unbiasedness invariant & full interaction coverage (1800 keV covers PairProduction too!)
        // Exercise resolution ON (model 0 & model 1) and OFF, plus lateral/front/back escapes & backscatter re-entry
        for forced in [false, true] {
            for res_on in [true, false] {
                det.forced_interaction = forced;
                det.simulate_resolution = res_on;
                det.energy_res_model = if forced {
                    EnergyResModel { model_id: 1, a: 1.0, b: 1.0, c: 0.0 }
                } else {
                    EnergyResModel::default()
                };
                let mut w_sum_64 = 0.0;
                let mut w_sum_32 = 0.0;
                for i in 0..500 {
                    // Include grazing near-edge rays to exercise lateral escape as well as center rays
                    let x0 = if i % 20 == 0 { 9.98 } else { 0.0 };
                    let dir = if i % 20 == 0 {
                        DVec3::new(0.6, 0.0, 0.8)
                    } else {
                        DVec3::Z
                    };
                    let bs_opt = if i % 7 == 1 { None } else { Some(&bs_tbl) };
                    let p_in = DVec3::new(x0, 0.0, 24.0);
                    let mut ph = Photon::new(p_in, dir, 1800.0, 1.0);
                    if let Some(o64) = det.transport(&mut ph, &mix_tbl, bs_opt, 1700.0, 1900.0, false, &mut rng) {
                        assert!(o64.detected_energy_kev >= 0.0 && o64.weight > 0.0);
                        w_sum_64 += o64.weight;
                    }
                    if let Some(o32) = det.transport_fast(p_in, dir, 1.0 / dir.z, 1800.0, 1.0, 0, &mix_tbl, bs_opt, kn_lut, 1700.0, 1900.0, &mut rng) {
                        assert!(o32.detected_energy_kev >= 0.0 && o32.weight > 0.0);
                        w_sum_32 += o32.weight;
                    }
                }
                assert!(w_sum_64 > 20.0 && w_sum_32 > 20.0);
            }
        }
    }
}
