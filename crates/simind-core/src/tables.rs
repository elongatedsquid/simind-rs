//! Static physics tables loaded from `smc_dir/`.

use crate::error::{CoreError, Result};
use serde::{Deserialize, Serialize};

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
    /// Precomputed `1.0 / total` (or `0.0` if `total == 0.0`) to avoid divisions in hot loops.
    pub inv_total: f64,
}

impl CrossSectionSample {
    #[inline]
    pub fn new(photo: f64, compton: f64, coherent: f64, pair: f64) -> Self {
        let total = photo + compton + coherent + pair;
        Self {
            photo,
            compton,
            coherent,
            pair,
            total,
            inv_total: if total > 0.0 { total.recip() } else { 0.0 },
        }
    }
}

/// Compact 24-byte `f32` linear attenuation sample (cm^-1) for L1d-friendly hot-loop lookups.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossSectionSampleF32 {
    pub photo: f32,
    pub compton: f32,
    pub coherent: f32,
    pub pair: f32,
    pub total: f32,
    pub inv_total: f32,
}

impl CrossSectionSampleF32 {
    #[inline]
    pub fn from_f64(s: CrossSectionSample) -> Self {
        Self {
            photo: s.photo as f32,
            compton: s.compton as f32,
            coherent: s.coherent as f32,
            pair: s.pair as f32,
            total: s.total as f32,
            inv_total: s.inv_total as f32,
        }
    }
}

/// Material cross-section and form-factor table loaded from `physics.pack`.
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
    /// Mass attenuation coefficients (cm^2/g) on the 0.5 keV grid (0..=3023.5 keV).
    pub photo: Vec<f64>,
    pub compton: Vec<f64>,
    pub coherent: Vec<f64>,
    pub pair: Vec<f64>,
    /// Pre-multiplied, interleaved linear attenuation LUT (cm^-1) for single-cache-line lookup.
    pub linear_lut: Vec<CrossSectionSample>,
    /// Compact 24-byte `f32` linear attenuation LUT (half the L1d footprint of `linear_lut`).
    pub linear_lut_f32: Vec<CrossSectionSampleF32>,
    /// Precomputed uniform-grid incoherent scatter ratio `S(x, Z) / Z` for `x in [0, 2.0]` (401 bins, dx=0.005).
    pub scatter_ratio_fast: Vec<f64>,
    /// Precomputed cumulative integral `A(q) = integral_0^q [F(sqrt(t), Z)/F(0)]^2 dt` on `x_momentum^2`
    /// for O(1)-iteration exact Rayleigh scattering angle sampling (accepts ~97% on first try).
    pub rayleigh_q_grid: Vec<f64>,
    pub rayleigh_cdf: Vec<f64>,
}

impl CrossSectionTable {
    /// Rebuild the interleaved `linear_lut` (already multiplied by `density_g_cm3`)
    /// and the $O(1)$ `scatter_ratio_fast` table.
    pub fn rebuild_lut(&mut self) {
        let rho = self.density_g_cm3;
        self.linear_lut.clear();
        self.linear_lut.reserve(self.photo.len());
        self.linear_lut_f32.clear();
        self.linear_lut_f32.reserve(self.photo.len());
        for i in 0..self.photo.len() {
            let sample = CrossSectionSample::new(
                self.photo[i] * rho,
                self.compton[i] * rho,
                self.coherent[i] * rho,
                self.pair[i] * rho,
            );
            self.linear_lut.push(sample);
            self.linear_lut_f32.push(CrossSectionSampleF32::from_f64(sample));
        }
        let z_eff = self.effective_z.max(1.0);
        let s_norm = self
            .scatter_functions
            .last()
            .copied()
            .filter(|&v| v > 0.0)
            .unwrap_or(z_eff);
        self.scatter_ratio_fast = (0..=400)
            .map(|i| {
                let x = f64::from(i) * 0.005;
                (interp_monotonic(&self.x_momentum, &self.scatter_functions, x) / s_norm)
                    .clamp(0.0, 1.0)
            })
            .collect();

        // Precompute cumulative integral A(q) = int_0^q [F(sqrt(t), Z) / F(0)]^2 dt where q = x^2.
        let f0 = self.form_factors.first().copied().unwrap_or(z_eff).max(1.0);
        let n_ff = self.x_momentum.len().min(self.form_factors.len());
        self.rayleigh_q_grid.clear();
        self.rayleigh_cdf.clear();
        if n_ff >= 2 {
            let x0_sq = self.x_momentum[0] * self.x_momentum[0];
            let mut prev_f2 = (self.form_factors[0] / f0).clamp(0.0, 1.0).powi(2);
            let mut acc = 0.0;
            if x0_sq > 0.0 {
                self.rayleigh_q_grid.reserve(n_ff + 1);
                self.rayleigh_cdf.reserve(n_ff + 1);
                self.rayleigh_q_grid.push(0.0);
                self.rayleigh_cdf.push(0.0);
                acc += prev_f2 * x0_sq;
            } else {
                self.rayleigh_q_grid.reserve(n_ff);
                self.rayleigh_cdf.reserve(n_ff);
            }
            let mut prev_q = x0_sq;
            self.rayleigh_q_grid.push(prev_q);
            self.rayleigh_cdf.push(acc);
            for i in 1..n_ff {
                let q = self.x_momentum[i] * self.x_momentum[i];
                let f2 = (self.form_factors[i] / f0).clamp(0.0, 1.0).powi(2);
                let dq = (q - prev_q).max(0.0);
                acc += f64::midpoint(prev_f2, f2) * dq;
                self.rayleigh_q_grid.push(q);
                self.rayleigh_cdf.push(acc);
                prev_q = q;
                prev_f2 = f2;
            }
        }
    }

    /// Unpack `.cr4` cumulative `rel_mass` CDF (or legacy all-zero / synthetic differential weights)
    /// into differential per-element mass fractions `[m0, m1, m2]` (`m0 + m1 + m2 <= 1.0`) across
    /// all constituent elements, including non-fluorescent elements and elements above `E_photon`.
    pub fn element_mass_fractions(&self) -> [f64; 3] {
        let rm = self.rel_mass;
        if rm[0] <= 0.0 && rm[1] <= 0.0 && rm[2] <= 0.0 {
            let mut raw = [0.0_f64; 3];
            let mut sum = 0.0_f64;
            for (i, slot) in raw.iter_mut().enumerate() {
                if self.fluorescence_yield[i] > 0.0 || self.k_binding_energy_kev[i] > 0.0 {
                    *slot = 1.0;
                    sum += 1.0;
                }
            }
            return if sum > 0.0 {
                [raw[0] / sum, raw[1] / sum, raw[2] / sum]
            } else {
                [1.0, 0.0, 0.0]
            };
        }
        let is_cumulative_cdf = rm[0] > 0.0
            && rm[0] <= 1.0001
            && (rm[1] == 0.0 || (rm[1] >= rm[0] && rm[1] <= 1.0001))
            && (rm[2] == 0.0 || (rm[1] > 0.0 && rm[2] >= rm[1] && rm[2] <= 1.0001));
        if is_cumulative_cdf {
            let m0 = rm[0].clamp(0.0, 1.0);
            let m1 = if rm[1] > 0.0 {
                (rm[1] - rm[0]).max(0.0)
            } else {
                0.0
            };
            let m2 = if rm[2] > 0.0 {
                (rm[2] - rm[1]).max(0.0)
            } else {
                0.0
            };
            let tot = (m0 + m1 + m2).max(1.0);
            return [m0 / tot, m1 / tot, m2 / tot];
        }
        let mut raw = [0.0_f64; 3];
        let mut sum = 0.0_f64;
        for (i, slot) in raw.iter_mut().enumerate() {
            let w = if rm[i] > 0.0 {
                rm[i]
            } else if self.fluorescence_yield[i] > 0.0 {
                1.0
            } else {
                0.0
            };
            *slot = w;
            sum += w;
        }
        if sum > 0.0 {
            [raw[0] / sum, raw[1] / sum, raw[2] / sum]
        } else {
            [0.0, 0.0, 0.0]
        }
    }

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

    /// Compact 24-byte `f32` nearest-0.5-keV-bin lookup without interaction masking.
    #[inline(always)]
    pub fn lookup_unmasked_f32(&self, energy_kev: f32) -> CrossSectionSampleF32 {
        let lut = &self.linear_lut_f32;
        if lut.is_empty() {
            return CrossSectionSampleF32::from_f64(CrossSectionSample::new(0.0, 0.0, 0.0, 0.0));
        }
        let max_idx = lut.len() - 1;
        let idx = ((energy_kev.max(0.0) * 2.0 + 0.5) as usize).min(max_idx);
        lut[idx]
    }

    /// Fast nearest-0.5-keV-bin lookup of linear attenuation cross-sections without interaction masking.
    #[inline(always)]
    pub fn lookup_unmasked(&self, energy_kev: f64) -> CrossSectionSample {
        let lut = &self.linear_lut;
        if lut.is_empty() {
            return CrossSectionSample::new(0.0, 0.0, 0.0, 0.0);
        }
        let max_idx = lut.len() - 1;
        let idx = ((energy_kev.max(0.0) * (1.0 / CR4_ENERGY_STEP_KEV) + 0.5) as usize).min(max_idx);
        lut[idx]
    }

    /// Fast nearest-0.5-keV-bin lookup of linear attenuation cross-sections (cm^-1, matching `tsnitt_`).
    #[inline]
    pub fn lookup(&self, energy_kev: f64, exclude_mask: u8) -> CrossSectionSample {
        let mut s = self.lookup_unmasked(energy_kev);

        if exclude_mask != 0 {
            match exclude_mask {
                1 => s.coherent = 0.0,
                2 => s.compton = 0.0,
                3 => s.pair = 0.0,
                4 => {
                    s.coherent = 0.0;
                    s.compton = 0.0;
                    s.pair = 0.0;
                }
                _ => {}
            }
            s.total = s.photo + s.compton + s.coherent + s.pair;
            s.inv_total = if s.total > 0.0 { s.total.recip() } else { 0.0 };
        }
        s
    }

    /// Fast lookup of incoherent scatter ratio `S(x, Z) / S_max` in `[0, 1]`
    /// across the full `.cr4` momentum transfer range (matching Fortran `scatter_function_`).
    #[inline(always)]
    pub fn scatter_ratio(&self, x: f64) -> f64 {
        let lut = &self.scatter_ratio_fast;
        if lut.is_empty() || !x.is_finite() {
            return 1.0;
        }
        if x <= 0.0 {
            return lut[0];
        }
        let last = lut.len() - 1;
        if x <= 2.0 {
            let pos = x * 200.0;
            let i0 = (pos as usize).min(last);
            let i1 = (i0 + 1).min(last);
            let frac = (pos - (i0 as f64)).clamp(0.0, 1.0);
            return lut[i0] + frac * (lut[i1] - lut[i0]);
        }
        let s_norm = self
            .scatter_functions
            .last()
            .copied()
            .filter(|&v| v > 0.0)
            .unwrap_or_else(|| self.effective_z.max(1.0));
        (self.scatter_function(x) / s_norm).clamp(0.0, 1.0)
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
    let n = xs.len().min(ys.len());
    if n == 0 {
        return 0.0;
    }
    let xs = &xs[..n];
    if x <= xs[0] {
        return ys[0];
    }
    let last = n - 1;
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

/// Single gamma/X-ray emission line in an isotope decay table.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotopeLine {
    pub energy_kev: f64,
    pub abundance: f64,
    pub level_from: i32,
    pub level_to: i32,
    pub is_primary_peak: bool,
}

/// Isotope decay table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsotopeTable {
    pub name: String,
    pub halflife_hours: f64,
    pub energy_levels: usize,
    pub lines: Vec<IsotopeLine>,
}

/// Collimator preset record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

/// CT scanner effective energy entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtUnit {
    pub id: i32,
    pub kvp: i32,
    pub effective_energy_kev: f64,
    pub manufacturer: String,
}

/// Detector energy resolution model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnergyResModel {
    /// 0 = 1/sqrt(E), 1..=5 = parametric keV models.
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
        let raw = match self.model_id {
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
        };
        raw.max(0.0)
    }
}

/// Single energy window entry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnergyWindow {
    pub lower_kev: f64,
    pub upper_kev: f64,
    pub scatter_flag: i32,
}

/// Jaszczak sphere/insert definition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JaszczakSphere {
    pub radii_cm: [f64; 3],
    pub center_cm: [f64; 3],
    pub wall_or_param: f64,
    pub activity_rel: f64,
}

/// Compact `f32`-backed material cross-section record for binary `physics.pack` serialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialRecord {
    pub material: String,
    pub density_g_cm3: f32,
    pub effective_z: f32,
    pub fluorescence_yield: [f32; 3],
    pub k_xray_energy_kev: [f32; 6],
    pub k_xray_rel_prob: [f32; 3],
    pub max_energy_kev: f32,
    pub is_solid_state: bool,
    pub rel_mass: [f32; 3],
    pub k_binding_energy_kev: [f32; 3],
    pub x_momentum: Vec<f32>,
    pub scatter_functions: Vec<f32>,
    pub form_factors: Vec<f32>,
    pub photo: Vec<f32>,
    pub compton: Vec<f32>,
    pub coherent: Vec<f32>,
    pub pair: Vec<f32>,
}

impl MaterialRecord {
    /// Convert a runtime `CrossSectionTable` into a compact `f32` `MaterialRecord`.
    pub fn from_table(t: &CrossSectionTable) -> Self {
        Self {
            material: t.material.clone(),
            density_g_cm3: t.density_g_cm3 as f32,
            effective_z: t.effective_z as f32,
            fluorescence_yield: t.fluorescence_yield.map(|v| v as f32),
            k_xray_energy_kev: t.k_xray_energy_kev.map(|v| v as f32),
            k_xray_rel_prob: t.k_xray_rel_prob.map(|v| v as f32),
            max_energy_kev: t.max_energy_kev as f32,
            is_solid_state: t.is_solid_state,
            rel_mass: t.rel_mass.map(|v| v as f32),
            k_binding_energy_kev: t.k_binding_energy_kev.map(|v| v as f32),
            x_momentum: t.x_momentum.iter().map(|&v| v as f32).collect(),
            scatter_functions: t.scatter_functions.iter().map(|&v| v as f32).collect(),
            form_factors: t.form_factors.iter().map(|&v| v as f32).collect(),
            photo: t.photo.iter().map(|&v| v as f32).collect(),
            compton: t.compton.iter().map(|&v| v as f32).collect(),
            coherent: t.coherent.iter().map(|&v| v as f32).collect(),
            pair: t.pair.iter().map(|&v| v as f32).collect(),
        }
    }

    /// Hydrate into a runtime `CrossSectionTable` with all fast LUTs precomputed.
    pub fn to_table(&self) -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: self.material.clone(),
            density_g_cm3: f64::from(self.density_g_cm3),
            effective_z: f64::from(self.effective_z),
            fluorescence_yield: self.fluorescence_yield.map(f64::from),
            k_xray_energy_kev: self.k_xray_energy_kev.map(f64::from),
            k_xray_rel_prob: self.k_xray_rel_prob.map(f64::from),
            max_energy_kev: f64::from(self.max_energy_kev),
            is_solid_state: self.is_solid_state,
            rel_mass: self.rel_mass.map(f64::from),
            k_binding_energy_kev: self.k_binding_energy_kev.map(f64::from),
            x_momentum: self.x_momentum.iter().copied().map(f64::from).collect(),
            scatter_functions: self.scatter_functions.iter().copied().map(f64::from).collect(),
            form_factors: self.form_factors.iter().copied().map(f64::from).collect(),
            photo: self.photo.iter().copied().map(f64::from).collect(),
            compton: self.compton.iter().copied().map(f64::from).collect(),
            coherent: self.coherent.iter().copied().map(f64::from).collect(),
            pair: self.pair.iter().copied().map(f64::from).collect(),
            linear_lut: Vec::new(),
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }
}

/// Index entry in a `physics.pack` v2 table of contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackEntry {
    pub name: String,
    pub offset: u32,
    pub len: u32,
}

/// Compact table of contents for lazy-loaded `physics.pack` v2 bundles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsPackToc {
    pub format_version: u32,
    pub materials: Vec<PackEntry>,
    pub isotopes: Vec<PackEntry>,
    pub collimators: Vec<CollimatorRecord>,
    pub ct_units: Vec<CtUnit>,
}

/// Unified, versioned physics reference bundle replacing loose legacy tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsPack {
    pub format_version: u32,
    pub materials: Vec<MaterialRecord>,
    pub isotopes: Vec<IsotopeTable>,
    pub collimators: Vec<CollimatorRecord>,
    pub ct_units: Vec<CtUnit>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_material_record() -> MaterialRecord {
        MaterialRecord {
            material: "test_mat".to_owned(),
            density_g_cm3: 2.0,
            effective_z: 10.0,
            fluorescence_yield: [0.1, 0.0, 0.0],
            k_xray_energy_kev: [10.0, 11.0, 0.0, 0.0, 0.0, 0.0],
            k_xray_rel_prob: [0.8, 0.2, 0.0],
            max_energy_kev: 2.0,
            is_solid_state: false,
            rel_mass: [1.0, 0.0, 0.0],
            k_binding_energy_kev: [12.0, 0.0, 0.0],
            x_momentum: vec![0.0, 0.5, 0.5, 2.5],
            scatter_functions: vec![0.0, 5.0, 5.0, 10.0],
            form_factors: vec![10.0, 6.0, 6.0, 1.0],
            photo: vec![0.0, 1.0, 0.5, 0.2, 0.1],
            compton: vec![0.0, 0.4, 0.3, 0.2, 0.1],
            coherent: vec![0.0, 0.2, 0.1, 0.05, 0.02],
            pair: vec![0.0, 0.0, 0.0, 0.01, 0.05],
        }
    }

    #[test]
    fn cross_section_table_invariants_validation_masks_and_roundtrip() {
        let rec = sample_material_record();
        let table = rec.to_table();
        assert!(table.validate().is_ok());

        // Zero cross-section bin has inv_total == 0.0 (no Inf/NaN)
        let z0 = table.lookup(0.0, 0);
        assert_eq!(z0.total, 0.0);
        assert_eq!(z0.inv_total, 0.0);
        assert_eq!(table.lookup(0.0, 4).inv_total, 0.0);

        // Positive bin satisfies total == sum of components and inv_total == 1/total across all masks
        for mask in [0_u8, 1, 2, 3, 4, 9] {
            let s = table.lookup(1.5, mask);
            let expected_total = s.photo + s.compton + s.coherent + s.pair;
            assert!((s.total - expected_total).abs() < 1e-12);
            assert!((s.total * s.inv_total - 1.0).abs() < 1e-12);
        }
        assert_eq!(table.lookup(1.5, 1).coherent, 0.0);
        assert_eq!(table.lookup(1.5, 2).compton, 0.0);
        assert_eq!(table.lookup(1.5, 3).pair, 0.0);
        let m4 = table.lookup(1.5, 4);
        assert_eq!(m4.coherent + m4.compton + m4.pair, 0.0);

        let f32_s = table.lookup_unmasked_f32(1.5);
        assert!((f64::from(f32_s.total) - table.lookup_unmasked(1.5).total).abs() < 1e-6);

        // Form factor, scatter function, duplicate-x plateau, out-of-bounds clamping & Rayleigh CDF monotonicity
        assert_eq!(table.scatter_function(-1.0), 0.0);
        assert!((table.scatter_function(0.25) - 2.5).abs() < 1e-6);
        assert!((table.scatter_function(0.5) - 5.0).abs() < 1e-6);
        assert!((table.scatter_function(10.0) - 10.0).abs() < 1e-6);
        assert!((table.form_factor(0.0) - 10.0).abs() < 1e-6);
        assert!((table.scatter_ratio(0.5) - 0.5).abs() < 1e-2);
        assert_eq!(table.scatter_ratio(2.5), 1.0);
        assert!(table.rayleigh_cdf.windows(2).all(|w| w[1] >= w[0]));

        // Round-trip MaterialRecord::from_table -> to_table preserves LUT values
        let round = MaterialRecord::from_table(&table).to_table();
        assert_eq!(round.material, table.material);
        assert!((round.lookup_unmasked(1.0).total - table.lookup_unmasked(1.0).total).abs() < 1e-6);

        // Degenerate <2 form-factor entries & empty x_momentum interpolation safety
        let mut short_ff = table.clone();
        short_ff.x_momentum.clear();
        short_ff.scatter_functions.clear();
        short_ff.form_factors.clear();
        short_ff.rebuild_lut();
        assert_eq!(short_ff.rayleigh_cdf.len(), 0);
        assert_eq!(short_ff.scatter_function(0.5), 0.0);

        // NaN query guard in interp_monotonic never divides 0/0 or leaks NaN
        assert_eq!(table.scatter_function(f64::NAN), 0.0);

        // Validation catches inconsistent table lengths
        let mut bad_e = table.clone();
        bad_e.compton.pop();
        assert!(bad_e.validate().is_err());

        let mut bad_ff = table;
        bad_ff.form_factors.pop();
        assert!(bad_ff.validate().is_err());
        bad_ff.form_factors.clear();
        assert_eq!(bad_ff.form_factor(0.5), 0.0);
    }

    #[test]
    fn energy_res_models_cover_all_formulas_and_non_negativity() {
        let m0 = EnergyResModel::default();
        assert_eq!(m0.fwhm_kev(0.0, 10.0, 140.0), 0.0);
        assert_eq!(m0.fwhm_kev(140.0, 10.0, 0.0), 0.0);
        assert!((m0.fwhm_kev(140.0, 10.0, 140.0) - 14.0).abs() < 1e-12);

        let m1 = EnergyResModel { model_id: 1, a: 1.0, b: 2.0, c: 5.0 };
        assert!((m1.fwhm_kev(20.0, 0.0, 0.0) - 11.0).abs() < 1e-12);

        let m2 = EnergyResModel { model_id: 2, a: 1.0, b: 2.0, c: 0.5 };
        assert!((m2.fwhm_kev(2.0, 0.0, 0.0) - (1.0 + 2.0 * 4.0_f64.sqrt())).abs() < 1e-12);

        let m3 = EnergyResModel { model_id: 3, a: 1.0, b: 2.0, c: 0.0 };
        assert!((m3.fwhm_kev(50.0, 0.0, 0.0) - 3.0).abs() < 1e-12);

        let m4 = EnergyResModel { model_id: 4, a: 1.5, b: 0.1, c: 99.0 };
        assert!((m4.fwhm_kev(20.0, 0.0, 0.0) - 3.5).abs() < 1e-12);

        let m5 = EnergyResModel { model_id: 5, a: 1.0, b: 0.5, c: 0.25 };
        assert!((m5.fwhm_kev(4.0, 0.0, 0.0) - 7.0).abs() < 1e-12);

        // Negative intercept at low energy must clamp to >= 0.0 across all parametric models
        for model_id in 1..=5 {
            let neg = EnergyResModel { model_id, a: -50.0, b: 0.1, c: 0.0 };
            assert_eq!(neg.fwhm_kev(1.0, 10.0, 140.0), 0.0);
        }
    }

    #[test]
    fn scatter_ratio_above_two_angstrom_and_empty_lut_guards() {
        // High-Z material where S(x, Z)/Z is still < 1.0 well past x = 2.0 A^-1
        let mut rec = sample_material_record();
        rec.effective_z = 82.0;
        rec.x_momentum = vec![0.0, 1.0, 2.0, 5.0, 15.0, 50.0];
        rec.scatter_functions = vec![0.0, 35.0, 58.0, 74.0, 80.5, 82.0];
        rec.form_factors = vec![82.0, 50.0, 30.0, 12.0, 3.0, 0.5];
        let table = rec.to_table();

        let r2 = table.scatter_ratio(2.0);
        let r5 = table.scatter_ratio(5.0);
        let r60 = table.scatter_ratio(60.0);
        assert!((r2 - 58.0 / 82.0).abs() < 1e-3, "r2={r2}");
        assert!((r5 - 74.0 / 82.0).abs() < 1e-3, "r5={r5}");
        assert!((r60 - 1.0).abs() < 1e-6, "r60={r60}");

        // Unbuilt / empty CrossSectionTable must not panic on lookup or scatter_ratio
        let empty = CrossSectionTable {
            material: "empty".to_owned(),
            density_g_cm3: 1.0,
            effective_z: 1.0,
            fluorescence_yield: [0.0; 3],
            k_xray_energy_kev: [0.0; 6],
            k_xray_rel_prob: [0.0; 3],
            max_energy_kev: 0.0,
            is_solid_state: false,
            rel_mass: [0.0; 3],
            k_binding_energy_kev: [0.0; 3],
            x_momentum: Vec::new(),
            scatter_functions: Vec::new(),
            form_factors: Vec::new(),
            photo: Vec::new(),
            compton: Vec::new(),
            coherent: Vec::new(),
            pair: Vec::new(),
            linear_lut: Vec::new(),
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        assert_eq!(empty.lookup_unmasked(140.0).total, 0.0);
        assert_eq!(empty.lookup_unmasked_f32(140.0).total, 0.0);
        assert_eq!(empty.scatter_ratio(1.0), 1.0);

        // Positive x_momentum[0] > 0 must prepend (0.0, 0.0) to rayleigh_q_grid / rayleigh_cdf
        let mut pos_x0 = sample_material_record();
        pos_x0.x_momentum = vec![0.1, 0.5, 2.0];
        pos_x0.scatter_functions = vec![0.0, 3.0, 8.0];
        pos_x0.form_factors = vec![10.0, 6.0, 1.0];
        let pos_tbl = pos_x0.to_table();
        assert_eq!(pos_tbl.rayleigh_q_grid[0], 0.0);
        assert_eq!(pos_tbl.rayleigh_cdf[0], 0.0);
        assert!((pos_tbl.rayleigh_q_grid[1] - 0.01).abs() < 1e-7);
        assert!((pos_tbl.rayleigh_cdf[1] - 0.01).abs() < 1e-7);

        // Element mass fraction unpacking across cumulative CDF, compound w/ inert tail, and legacy all-zero
        let mut nai_like = pos_tbl.clone();
        nai_like.rel_mass = [0.846_627, 1.0, 0.0];
        nai_like.fluorescence_yield = [0.883, 0.0, 0.0];
        let m_nai = nai_like.element_mass_fractions();
        assert!((m_nai[0] - 0.846_627).abs() < 1e-9 && (m_nai[1] - 0.153_373).abs() < 1e-9 && m_nai[2] == 0.0);

        let mut legacy_au = pos_tbl;
        legacy_au.rel_mass = [0.0, 0.0, 0.0];
        legacy_au.fluorescence_yield = [0.955, 0.0, 0.0];
        legacy_au.k_binding_energy_kev = [80.5, 0.0, 0.0];
        assert_eq!(legacy_au.element_mass_fractions(), [1.0, 0.0, 0.0]);
    }
}
