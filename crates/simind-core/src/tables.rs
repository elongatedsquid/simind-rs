//! Static physics tables loaded from `smc_dir/`.

use crate::error::{CoreError, Result};

/// Energy grid step in `.cr4` cross-section tables (0.5 keV).
pub const CR4_ENERGY_STEP_KEV: f64 = 0.5;

/// Linear attenuation coefficients (cm^-1) for a material at a given photon energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossSectionSample {
    pub photo: f64,
    pub compton: f64,
    pub coherent: f64,
    pub pair: f64,
    pub total: f64,
}

impl CrossSectionSample {
    #[inline]
    pub fn new(photo: f64, compton: f64, coherent: f64, pair: f64) -> Self {
        Self {
            photo,
            compton,
            coherent,
            pair,
            total: photo + compton + coherent + pair,
        }
    }
}

/// Material cross-section and form-factor table loaded from `smc_dir/*.cr4`.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossSectionTable {
    pub material: String,
    pub density_g_cm3: f64,
    pub effective_z: f64,
    pub fluorescence_yield: [f64; 3],
    pub k_xray_energy_kev: [f64; 6],
    pub k_xray_rel_prob: [f64; 3],
    pub max_energy_kev: f64,
    pub is_solid_state: bool,
    pub rel_mass: [f64; 3],
    pub k_binding_energy_kev: [f64; 3],
    /// Momentum transfer grid `x` (Angstrom^-1) for form & scatter factors.
    pub x_momentum: Vec<f64>,
    /// Incoherent scattering function `S(x, Z)`.
    pub scatter_functions: Vec<f64>,
    /// Atomic form factor `F(x, Z)`.
    pub form_factors: Vec<f64>,
    /// Linear attenuation coefficients (cm^-1) on the 0.5 keV grid (0..=3023.5 keV).
    pub photo: Vec<f64>,
    pub compton: Vec<f64>,
    pub coherent: Vec<f64>,
    pub pair: Vec<f64>,
}

impl CrossSectionTable {
    /// Validate internal table lengths.
    pub fn validate(&self) -> Result<()> {
        let n_e = self.photo.len();
        if n_e == 0 || self.compton.len() != n_e || self.coherent.len() != n_e || self.pair.len() != n_e {
            return Err(CoreError::InvalidCrossSectionTable(format!(
                "inconsistent energy table lengths for material '{}'",
                self.material
            )));
        }
        let n_ff = self.x_momentum.len();
        if self.scatter_functions.len() != n_ff || self.form_factors.len() != n_ff {
            return Err(CoreError::InvalidCrossSectionTable(format!(
                "inconsistent form-factor table lengths for material '{}'",
                self.material
            )));
        }
        Ok(())
    }

    /// Interpolate cross-sections at `energy_kev` (matching `tsnitt_`), applying optional
    /// interaction exclusion mask (`0=none, 1=Coherent, 2=Compton, 3=Pair, 4=All`).
    #[inline]
    pub fn lookup(&self, energy_kev: f64, exclude_mask: u8) -> CrossSectionSample {
        let max_idx = self.photo.len().saturating_sub(1);
        let pos = (energy_kev / CR4_ENERGY_STEP_KEV).clamp(0.0, max_idx as f64);
        let i0 = (pos.floor() as usize).min(max_idx);
        let i1 = (i0 + 1).min(max_idx);
        let frac = pos - (i0 as f64);

        let rho = self.density_g_cm3;
        let lerp = |a: f64, b: f64| (a + frac * (b - a)) * rho;
        let photo = lerp(self.photo[i0], self.photo[i1]);
        let mut compton = lerp(self.compton[i0], self.compton[i1]);
        let mut coherent = lerp(self.coherent[i0], self.coherent[i1]);
        let mut pair = lerp(self.pair[i0], self.pair[i1]);

        match exclude_mask {
            1 => coherent = 0.0,
            2 => compton = 0.0,
            3 => pair = 0.0,
            4 => {
                coherent = 0.0;
                compton = 0.0;
                pair = 0.0;
            }
            _ => {}
        }

        CrossSectionSample::new(photo, compton, coherent, pair)
    }

    /// Interpolate incoherent scatter function `S(x, Z)` at momentum transfer `x`.
    #[inline]
    pub fn scatter_function(&self, x: f64) -> f64 {
        interp_monotonic(&self.x_momentum, &self.scatter_functions, x)
    }

    /// Interpolate coherent form factor `F(x, Z)` at momentum transfer `x`.
    #[inline]
    pub fn form_factor(&self, x: f64) -> f64 {
        interp_monotonic(&self.x_momentum, &self.form_factors, x)
    }
}

#[inline]
fn interp_monotonic(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let idx = xs.partition_point(|&v| v < x);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(last);
    let dx = xs[i1] - xs[i0];
    if dx <= 0.0 {
        ys[i0]
    } else {
        ys[i0] + ((x - xs[i0]) / dx) * (ys[i1] - ys[i0])
    }
}

/// Single gamma/X-ray emission line in an `.isd` isotope file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsotopeLine {
    pub energy_kev: f64,
    pub abundance: f64,
    pub level_from: i32,
    pub level_to: i32,
    pub is_primary_peak: bool,
}

/// Isotope decay table loaded from `smc_dir/*.isd`.
#[derive(Debug, Clone, PartialEq)]
pub struct IsotopeTable {
    pub name: String,
    pub halflife_hours: f64,
    pub energy_levels: usize,
    pub lines: Vec<IsotopeLine>,
}

/// Collimator database entry from `smc_dir/collim.col`.
#[derive(Debug, Clone, PartialEq)]
pub struct CollimatorRecord {
    pub code: String,
    pub hole_diam_cm: f64,
    pub septa_cm: f64,
    pub length_cm: f64,
    pub hole_shape_code: i32,
    pub col_type_code: i32,
    pub focal_length_cm: f64,
    pub cvar: [f64; 4],
    pub offset_x_cm: f64,
    pub offset_y_cm: f64,
    pub cutoff_kev: f64,
    pub comment: String,
}

/// CT scanner effective energy entry from `smc_dir/ctunits.ini`.
#[derive(Debug, Clone, PartialEq)]
pub struct CtUnit {
    pub id: i32,
    pub kvp: i32,
    pub effective_energy_kev: f64,
    pub manufacturer: String,
}

/// Detector energy resolution model from `.erf` or `simind.ini`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyResModel {
    /// 0 = 1/sqrt(E), 1..=5 = parametric keV models from `simind.erf`.
    pub model_id: i32,
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

impl Default for EnergyResModel {
    fn default() -> Self {
        Self {
            model_id: 0,
            a: 0.0,
            b: 0.0,
            c: 0.0,
        }
    }
}

impl EnergyResModel {
    /// Compute energy resolution FWHM in keV at deposited `energy_kev`, given reference
    /// `fwhm_pct_at_ref` (%) at `ref_energy_kev` (used for model 0).
    #[inline]
    pub fn fwhm_kev(&self, energy_kev: f64, fwhm_pct_at_ref: f64, ref_energy_kev: f64) -> f64 {
        let e = energy_kev.max(0.0);
        match self.model_id {
            1 => self.a + self.b * (e + self.c).max(0.0).sqrt(),
            2 => self.a + self.b * (e + self.c * e * e).max(0.0).sqrt(),
            3 => self.a + self.b * (self.c * e).exp(),
            4 => self.a + self.b * e,
            5 => self.a + self.b * e + self.c * e * e,
            _ => {
                if ref_energy_kev <= 0.0 || e <= 0.0 {
                    0.0
                } else {
                    (fwhm_pct_at_ref / 100.0) * (e * ref_energy_kev).sqrt()
                }
            }
        }
    }
}

/// Single energy window entry from a `.win` file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyWindow {
    pub lower_kev: f64,
    pub upper_kev: f64,
    pub scatter_flag: i32,
}

/// Jaszczak sphere/insert definition from a `.inp` file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JaszczakSphere {
    pub radii_cm: [f64; 3],
    pub center_cm: [f64; 3],
    pub wall_or_param: f64,
    pub activity_rel: f64,
}

/// Organ density/activity mapping from a `.zub` file.
#[derive(Debug, Clone, PartialEq)]
pub struct ZubalOrgan {
    pub name: String,
    pub code: i32,
    pub density_mg_cm3: i32,
    pub activity_rel: f64,
}
