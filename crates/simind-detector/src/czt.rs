//! Solid-state CZT detector with Hecht charge-trapping, Gaussian charge-cloud sharing,
//! and 3D Charge Induction Efficiency (`cie_interpolate3d_` / `cie_interpolate3d_dr_`).

use crate::crystal::DetectionOutcome;
use ndarray::Array3;
use simind_core::{CrossSectionTable, InteractionKind, Photon, SimRng};
use simind_physics::{
    compton_scatter, pair_production_photon, rayleigh_scatter, rotate_direction,
    sample_interaction, sample_isotropic, sample_k_xray, ELECTRON_REST_MASS_KEV,
};
use std::f64::consts::TAU;

/// 3D Charge Induction Efficiency (CIE) lookup table (`cie_variables`).
#[derive(Debug, Clone)]
pub struct CieGrid {
    pub x_coords: Vec<f64>,
    pub y_coords: Vec<f64>,
    pub z_coords: Vec<f64>,
    /// CIE values indexed `[k, j, i]` corresponding to `(z, y, x)`.
    pub values: Array3<f64>,
}

impl CieGrid {
    /// Trilinear interpolation of CIE at `(x, y, z)` (`cie_interpolate3d_`).
    pub fn interpolate_3d(&self, x: f64, y: f64, z: f64) -> f64 {
        let (nz, ny, nx) = self.values.dim();
        if self.x_coords.is_empty()
            || self.y_coords.is_empty()
            || self.z_coords.is_empty()
            || nx == 0
            || ny == 0
            || nz == 0
        {
            return 0.0;
        }
        let (ix0, ix1, fx) = bracket(&self.x_coords, x);
        let (iy0, iy1, fy) = bracket(&self.y_coords, y);
        let (iz0, iz1, fz) = bracket(&self.z_coords, z);
        let (ix0, ix1) = (ix0.min(nx - 1), ix1.min(nx - 1));
        let (iy0, iy1) = (iy0.min(ny - 1), iy1.min(ny - 1));
        let (iz0, iz1) = (iz0.min(nz - 1), iz1.min(nz - 1));

        let c000 = self.values[[iz0, iy0, ix0]];
        let c100 = self.values[[iz0, iy0, ix1]];
        let c010 = self.values[[iz0, iy1, ix0]];
        let c110 = self.values[[iz0, iy1, ix1]];
        let c001 = self.values[[iz1, iy0, ix0]];
        let c101 = self.values[[iz1, iy0, ix1]];
        let c011 = self.values[[iz1, iy1, ix0]];
        let c111 = self.values[[iz1, iy1, ix1]];

        let c00 = c000 + fx * (c100 - c000);
        let c10 = c010 + fx * (c110 - c010);
        let c01 = c001 + fx * (c101 - c001);
        let c11 = c011 + fx * (c111 - c011);

        let c0 = c00 + fy * (c10 - c00);
        let c1 = c01 + fy * (c11 - c01);
        c0 + fz * (c1 - c0)
    }
}

fn bracket(grid: &[f64], val: f64) -> (usize, usize, f64) {
    if grid.len() <= 1 || val <= grid[0] {
        return (0, 0, 0.0);
    }
    let last = grid.len() - 1;
    if val >= grid[last] {
        return (last, last, 0.0);
    }
    let i1 = grid.partition_point(|&g| g < val).min(last);
    let i0 = i1.saturating_sub(1);
    let dx = grid[i1] - grid[i0];
    let f = if dx > 0.0 { (val - grid[i0]) / dx } else { 0.0 };
    (i0, i1, f.clamp(0.0, 1.0))
}

/// Solid-state CZT detector model (`czt_*` parameters in `/c_smc_/` and `/c_user_/`).
#[derive(Debug, Clone)]
pub struct CztDetector {
    pub z_front_cm: f64,
    pub thickness_z_cm: f64,
    pub half_length_x_cm: f64,
    pub half_width_y_cm: f64,
    pub pixel_pitch_cm: f64,
    /// Mean electron drift path (`lambda_e = mu_e * tau_e * E`, cm).
    pub electron_mpath_cm: f64,
    /// Mean hole drift path (`lambda_h = mu_h * tau_h * E`, cm).
    pub hole_mpath_cm: f64,
    /// Optional 3D CIE lookup grid (falls back to analytical Hecht equation if `None`).
    pub cie_grid: Option<CieGrid>,
    pub fwhm_electronic_kev: f64,
    /// Lateral 2D Gaussian electron-cloud radius $\sigma$ (cm) for CIE averaging & inter-pixel charge sharing.
    pub cloud_sigma_cm: f64,
    /// When `true`, accumulates induced charge per individual anode pad (`czt_energymap`) instead of
    /// snapping the multi-hit centroid to a single pixel.
    pub multi_pixel_readout: bool,
    pub simulate_resolution: bool,
    pub simulate_xrays: bool,
    pub cutoff_kev: f64,
    pub exclude_mask: u8,
}

impl Default for CztDetector {
    fn default() -> Self {
        Self {
            z_front_cm: 20.0,
            thickness_z_cm: 0.5,
            half_length_x_cm: 20.0,
            half_width_y_cm: 20.0,
            pixel_pitch_cm: 0.246,
            electron_mpath_cm: 5.0,
            hole_mpath_cm: 0.5,
            cie_grid: None,
            fwhm_electronic_kev: 3.0,
            cloud_sigma_cm: 0.0,
            multi_pixel_readout: false,
            simulate_resolution: true,
            simulate_xrays: false,
            cutoff_kev: 0.0,
            exclude_mask: 0,
        }
    }
}

/// Fast Abramowitz & Stegun 7.1.26 approximation of `erf(z)` (`max |err| < 1.5e-7`).
#[inline]
fn erf_approx(z: f64) -> f64 {
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let x = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-x * x).exp())
}

impl CztDetector {
    /// Analytical Hecht charge collection efficiency at depth `z_depth` in `[0, D]`.
    #[inline]
    pub fn hecht_cce(&self, z_depth_cm: f64) -> f64 {
        let d = self.thickness_z_cm.max(1.0e-6);
        let z = z_depth_cm.clamp(0.0, d);
        let le = self.electron_mpath_cm.max(1.0e-6);
        let lh = self.hole_mpath_cm.max(1.0e-6);
        let term_e = (le / d) * (1.0 - (-(d - z) / le).exp());
        let term_h = (lh / d) * (1.0 - (-z / lh).exp());
        (term_e + term_h).clamp(0.0, 1.0)
    }

    /// Evaluate Charge Collection Efficiency at `(x_cm, y_cm, depth_cm)` with optional 2D Gaussian
    /// electron-cloud sharing (`cloud_sigma_cm > 0.0`, matching Fortran `cie_interpolate3d_dr_`).
    #[inline]
    pub fn cce_with_cloud(
        &self,
        x_cm: f64,
        y_cm: f64,
        depth_cm: f64,
        cloud_sigma_cm: f64,
    ) -> f64 {
        let Some(grid) = &self.cie_grid else {
            return self.hecht_cce(depth_cm);
        };
        let pitch = self.pixel_pitch_cm;
        if pitch <= 0.0 {
            return self.hecht_cce(depth_cm);
        }
        if cloud_sigma_cm <= 0.0 {
            let lx = x_cm.rem_euclid(pitch);
            let ly = y_cm.rem_euclid(pitch);
            return grid.interpolate_3d(lx, ly, depth_cm).clamp(0.0, 1.0);
        }
        // 3x3 2D Gauss-Hermite quadrature for N(0, sigma^2): nodes {-sqrt(3)*sigma, 0, +sqrt(3)*sigma},
        // weights {1/6, 2/3, 1/6}
        let s3 = 1.732_050_807_568_877_2;
        let nodes = [-s3 * cloud_sigma_cm, 0.0, s3 * cloud_sigma_cm];
        let weights = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
        let mut acc = 0.0_f64;
        for (wy, dy) in weights.into_iter().zip(nodes) {
            let ly = (y_cm + dy).rem_euclid(pitch);
            for (wx, dx) in weights.into_iter().zip(nodes) {
                let lx = (x_cm + dx).rem_euclid(pitch);
                acc += wx * wy * grid.interpolate_3d(lx, ly, depth_cm).clamp(0.0, 1.0);
            }
        }
        acc.clamp(0.0, 1.0)
    }

    /// Transport `photon` inside the CZT crystal and compute induced signal via Hecht or 3D CIE.
    pub fn transport<R: SimRng>(
        &self,
        photon: &mut Photon,
        crystal_table: &CrossSectionTable,
        rng: &mut R,
    ) -> Option<DetectionOutcome> {
        self.transport_with_cloud(photon, crystal_table, self.cloud_sigma_cm, rng)
    }

    /// Transport `photon` inside the CZT crystal, appending either a single centroid detection
    /// (`multi_pixel_readout == false`) or one independent readout per triggered anode pad
    /// (`multi_pixel_readout == true`, including Gaussian inter-pixel charge sharing when
    /// `cloud_sigma_cm > 0.0`) into `out`.
    pub fn transport_pixels<R: SimRng>(
        &self,
        photon: &mut Photon,
        crystal_table: &CrossSectionTable,
        out: &mut Vec<DetectionOutcome>,
        rng: &mut R,
    ) {
        out.clear();
        if !self.multi_pixel_readout || self.pixel_pitch_cm <= 0.0 {
            if let Some(hit) =
                self.transport_with_cloud(photon, crystal_table, self.cloud_sigma_cm, rng)
            {
                out.push(hit);
            }
            return;
        }
        if photon.pos.x.abs() > self.half_length_x_cm
            || photon.pos.y.abs() > self.half_width_y_cm
            || photon.dir.z <= 0.0
            || photon.energy_kev <= self.cutoff_kev
            || photon.weight <= 0.0
            || self.thickness_z_cm <= 0.0
        {
            return;
        }

        let z_front = self.z_front_cm;
        let z_back = z_front + self.thickness_z_cm;
        let pitch = self.pixel_pitch_cm;
        let sigma = self.cloud_sigma_cm.max(0.0);
        let mut pad_hits: Vec<(i32, i32, f64)> = Vec::with_capacity(8);
        let mut pending_annihilation: Option<(glam::DVec3, glam::DVec3)> = None;

        let mut add_deposition = |x: f64, y: f64, dep_induced_kev: f64| {
            if dep_induced_kev <= 0.0 {
                return;
            }
            let ix0 = (x / pitch).floor() as i32;
            let iy0 = (y / pitch).floor() as i32;
            if sigma <= 1.0e-7 {
                let cx = (f64::from(ix0) + 0.5) * pitch;
                let cy = (f64::from(iy0) + 0.5) * pitch;
                if cx.abs() <= self.half_length_x_cm && cy.abs() <= self.half_width_y_cm {
                    if let Some(slot) = pad_hits.iter_mut().find(|p| p.0 == ix0 && p.1 == iy0) {
                        slot.2 += dep_induced_kev;
                    } else {
                        pad_hits.push((ix0, iy0, dep_induced_kev));
                    }
                }
                return;
            }
            // Exact separable 2D Gaussian pad integral across surrounding 3x3 anode pads
            let inv_s2 = (std::f64::consts::SQRT_2 * sigma).recip();
            let mut wx = [0.0_f64; 3];
            let mut wy = [0.0_f64; 3];
            let mut sum_wx = 0.0_f64;
            let mut sum_wy = 0.0_f64;
            for (idx, d) in (-1_i32..=1).enumerate() {
                let kx = f64::from(ix0 + d);
                let ky = f64::from(iy0 + d);
                wx[idx] = 0.5
                    * (erf_approx(((kx + 1.0) * pitch - x) * inv_s2)
                        - erf_approx((kx * pitch - x) * inv_s2))
                        .max(0.0);
                wy[idx] = 0.5
                    * (erf_approx(((ky + 1.0) * pitch - y) * inv_s2)
                        - erf_approx((ky * pitch - y) * inv_s2))
                        .max(0.0);
                sum_wx += wx[idx];
                sum_wy += wy[idx];
            }
            let norm = (sum_wx * sum_wy).max(1.0e-30);
            for (ay, dy) in (-1_i32..=1).enumerate() {
                let iy = iy0 + dy;
                let cy = (f64::from(iy) + 0.5) * pitch;
                if cy.abs() > self.half_width_y_cm || wy[ay] <= 1.0e-9 {
                    continue;
                }
                for (ax, dx) in (-1_i32..=1).enumerate() {
                    let ix = ix0 + dx;
                    let cx = (f64::from(ix) + 0.5) * pitch;
                    if cx.abs() > self.half_length_x_cm || wx[ax] <= 1.0e-9 {
                        continue;
                    }
                    let q = dep_induced_kev * (wx[ax] * wy[ay]) / norm;
                    if q > 1.0e-9 {
                        if let Some(slot) = pad_hits.iter_mut().find(|p| p.0 == ix && p.1 == iy) {
                            slot.2 += q;
                        } else {
                            pad_hits.push((ix, iy, q));
                        }
                    }
                }
            }
        };

        for _ in 0..64 {
            if photon.energy_kev <= self.cutoff_kev {
                if photon.energy_kev > 0.0 {
                    let depth = (photon.pos.z - z_front).clamp(0.0, self.thickness_z_cm);
                    let cce = self.cce_with_cloud(photon.pos.x, photon.pos.y, depth, sigma);
                    let dep = photon.energy_kev * cce;
                    photon.deposit_energy(dep);
                    add_deposition(photon.pos.x, photon.pos.y, dep);
                    photon.energy_kev = 0.0;
                }
                if let Some((p2, d2)) = pending_annihilation.take() {
                    photon.pos = p2;
                    photon.dir = d2;
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    continue;
                }
                break;
            }
            let cs = crystal_table.lookup(photon.energy_kev, self.exclude_mask);
            if cs.total <= 0.0 {
                if let Some((p2, d2)) = pending_annihilation.take() {
                    photon.pos = p2;
                    photon.dir = d2;
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    continue;
                }
                break;
            }
            let step = -rng.uniform().max(1.0e-30).ln() / cs.total;
            let next = photon.pos + photon.dir * step;
            if next.z < z_front
                || next.z > z_back
                || next.x.abs() > self.half_length_x_cm
                || next.y.abs() > self.half_width_y_cm
            {
                if let Some((p2, d2)) = pending_annihilation.take() {
                    photon.pos = p2;
                    photon.dir = d2;
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    continue;
                }
                break;
            }
            photon.pos = next;
            let depth = photon.pos.z - z_front;
            let cce = self.cce_with_cloud(photon.pos.x, photon.pos.y, depth, sigma);

            match sample_interaction(cs, rng) {
                InteractionKind::Photoelectric => {
                    if self.simulate_xrays
                        && let Some(e_xray) = sample_k_xray(photon.energy_kev, crystal_table, rng)
                    {
                        let dep = (photon.energy_kev - e_xray) * cce;
                        photon.deposit_energy(dep);
                        add_deposition(photon.pos.x, photon.pos.y, dep);
                        photon.energy_kev = e_xray;
                        photon.dir = sample_isotropic(rng);
                        photon.is_xray = true;
                        continue;
                    }
                    let dep = photon.energy_kev * cce;
                    photon.deposit_energy(dep);
                    add_deposition(photon.pos.x, photon.pos.y, dep);
                    photon.energy_kev = 0.0;
                    if let Some((p2, d2)) = pending_annihilation.take() {
                        photon.pos = p2;
                        photon.dir = d2;
                        photon.energy_kev = ELECTRON_REST_MASS_KEV;
                        continue;
                    }
                    break;
                }
                InteractionKind::Compton => {
                    let (cos_t, new_e) = compton_scatter(photon.energy_kev, crystal_table, rng);
                    let dep = (photon.energy_kev - new_e) * cce;
                    photon.deposit_energy(dep);
                    add_deposition(photon.pos.x, photon.pos.y, dep);
                    photon.energy_kev = new_e;
                    photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                }
                InteractionKind::Rayleigh => {
                    let cos_t = rayleigh_scatter(photon.energy_kev, crystal_table, rng);
                    photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                }
                InteractionKind::PairProduction => {
                    if photon.energy_kev >= 2.0 * ELECTRON_REST_MASS_KEV {
                        let (dep_kin, dir1) = pair_production_photon(photon.energy_kev, rng);
                        let dep = dep_kin * cce;
                        photon.deposit_energy(dep);
                        add_deposition(photon.pos.x, photon.pos.y, dep);
                        pending_annihilation = Some((photon.pos, -dir1));
                        photon.energy_kev = ELECTRON_REST_MASS_KEV;
                        photon.dir = dir1;
                    } else {
                        let dep = photon.energy_kev * cce;
                        photon.deposit_energy(dep);
                        add_deposition(photon.pos.x, photon.pos.y, dep);
                        photon.energy_kev = 0.0;
                        if let Some((p2, d2)) = pending_annihilation.take() {
                            photon.pos = p2;
                            photon.dir = d2;
                            photon.energy_kev = ELECTRON_REST_MASS_KEV;
                            continue;
                        }
                        break;
                    }
                }
            }
        }

        // Pixel ASIC discriminator threshold: reject sub-noise-floor Gaussian charge-cloud tails
        // (`< 50 eV`, or below the electronic noise FWHM when resolution blurring is active)
        // so unhit neighbor pads do not false-trigger pure Gaussian electronic noise spikes.
        let noise_floor = if self.simulate_resolution {
            self.fwhm_electronic_kev
        } else {
            0.0
        };
        let thresh = self.cutoff_kev.max(noise_floor).max(0.05);
        let sigma_elec = self.fwhm_electronic_kev.max(0.0) / 2.354_820_045_030_949_3;
        for (ix, iy, q_kev) in pad_hits {
            if q_kev <= thresh {
                continue;
            }
            let det_e = if self.simulate_resolution {
                let var_fano = 0.14 * 0.004_64 * q_kev;
                let sigma_e = (sigma_elec * sigma_elec + var_fano).sqrt();
                (q_kev + rng.normal() * sigma_e).max(0.0)
            } else {
                q_kev
            };
            if det_e > 0.0 {
                out.push(DetectionOutcome {
                    detected_energy_kev: det_e,
                    detected_xy_cm: [(f64::from(ix) + 0.5) * pitch, (f64::from(iy) + 0.5) * pitch],
                    weight: photon.weight,
                    scatter_order: photon.scatter_order,
                });
            }
        }
    }

    /// Transport `photon` inside the CZT crystal with optional lateral Gaussian charge-cloud
    /// radius `cloud_sigma_cm` (`0.0` disables charge-cloud sharing).
    pub fn transport_with_cloud<R: SimRng>(
        &self,
        photon: &mut Photon,
        crystal_table: &CrossSectionTable,
        cloud_sigma_cm: f64,
        rng: &mut R,
    ) -> Option<DetectionOutcome> {
        if photon.pos.x.abs() > self.half_length_x_cm
            || photon.pos.y.abs() > self.half_width_y_cm
            || photon.dir.z <= 0.0
            || photon.energy_kev <= self.cutoff_kev
            || photon.weight <= 0.0
            || self.thickness_z_cm <= 0.0
        {
            return None;
        }
        let z_front = self.z_front_cm;
        let z_back = z_front + self.thickness_z_cm;
        let mut induced_energy_kev = 0.0_f64;
        let mut x_sum = 0.0_f64;
        let mut y_sum = 0.0_f64;
        let mut pending_annihilation: Option<(glam::DVec3, glam::DVec3)> = None;

        for _ in 0..64 {
            if photon.energy_kev <= self.cutoff_kev {
                if photon.energy_kev > 0.0 {
                    let depth = (photon.pos.z - z_front).clamp(0.0, self.thickness_z_cm);
                    let cce = self.cce_with_cloud(photon.pos.x, photon.pos.y, depth, cloud_sigma_cm);
                    let dep = photon.energy_kev * cce;
                    photon.deposit_energy(dep);
                    induced_energy_kev += dep;
                    x_sum += photon.pos.x * dep;
                    y_sum += photon.pos.y * dep;
                    photon.energy_kev = 0.0;
                }
                if let Some((p2, d2)) = pending_annihilation.take() {
                    photon.pos = p2;
                    photon.dir = d2;
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    continue;
                }
                break;
            }
            let cs = crystal_table.lookup(photon.energy_kev, self.exclude_mask);
            if cs.total <= 0.0 {
                if let Some((p2, d2)) = pending_annihilation.take() {
                    photon.pos = p2;
                    photon.dir = d2;
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    continue;
                }
                break;
            }
            let step = -rng.uniform().max(1.0e-30).ln() / cs.total;
            let next = photon.pos + photon.dir * step;
            if next.z < z_front
                || next.z > z_back
                || next.x.abs() > self.half_length_x_cm
                || next.y.abs() > self.half_width_y_cm
            {
                if let Some((p2, d2)) = pending_annihilation.take() {
                    photon.pos = p2;
                    photon.dir = d2;
                    photon.energy_kev = ELECTRON_REST_MASS_KEV;
                    continue;
                }
                break;
            }
            photon.pos = next;
            let depth = photon.pos.z - z_front;
            let cce = self.cce_with_cloud(photon.pos.x, photon.pos.y, depth, cloud_sigma_cm);

            match sample_interaction(cs, rng) {
                InteractionKind::Photoelectric => {
                    if self.simulate_xrays
                        && let Some(e_xray) = sample_k_xray(photon.energy_kev, crystal_table, rng)
                    {
                        let dep = (photon.energy_kev - e_xray) * cce;
                        photon.deposit_energy(dep);
                        induced_energy_kev += dep;
                        x_sum += photon.pos.x * dep;
                        y_sum += photon.pos.y * dep;
                        photon.energy_kev = e_xray;
                        photon.dir = sample_isotropic(rng);
                        photon.is_xray = true;
                        continue;
                    }
                    let dep = photon.energy_kev * cce;
                    photon.deposit_energy(dep);
                    induced_energy_kev += dep;
                    x_sum += photon.pos.x * dep;
                    y_sum += photon.pos.y * dep;
                    photon.energy_kev = 0.0;
                    if let Some((p2, d2)) = pending_annihilation.take() {
                        photon.pos = p2;
                        photon.dir = d2;
                        photon.energy_kev = ELECTRON_REST_MASS_KEV;
                        continue;
                    }
                    break;
                }
                InteractionKind::Compton => {
                    let (cos_t, new_e) = compton_scatter(photon.energy_kev, crystal_table, rng);
                    let dep = (photon.energy_kev - new_e) * cce;
                    photon.deposit_energy(dep);
                    induced_energy_kev += dep;
                    x_sum += photon.pos.x * dep;
                    y_sum += photon.pos.y * dep;
                    photon.energy_kev = new_e;
                    photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                }
                InteractionKind::Rayleigh => {
                    let cos_t = rayleigh_scatter(photon.energy_kev, crystal_table, rng);
                    photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                }
                InteractionKind::PairProduction => {
                    if photon.energy_kev >= 2.0 * ELECTRON_REST_MASS_KEV {
                        let (dep_kin, dir1) = pair_production_photon(photon.energy_kev, rng);
                        let dep = dep_kin * cce;
                        photon.deposit_energy(dep);
                        induced_energy_kev += dep;
                        x_sum += photon.pos.x * dep;
                        y_sum += photon.pos.y * dep;
                        pending_annihilation = Some((photon.pos, -dir1));
                        photon.energy_kev = ELECTRON_REST_MASS_KEV;
                        photon.dir = dir1;
                    } else {
                        let dep = photon.energy_kev * cce;
                        photon.deposit_energy(dep);
                        induced_energy_kev += dep;
                        x_sum += photon.pos.x * dep;
                        y_sum += photon.pos.y * dep;
                        photon.energy_kev = 0.0;
                        if let Some((p2, d2)) = pending_annihilation.take() {
                            photon.pos = p2;
                            photon.dir = d2;
                            photon.energy_kev = ELECTRON_REST_MASS_KEV;
                            continue;
                        }
                        break;
                    }
                }
            }
        }

        if induced_energy_kev <= 0.0 {
            return None;
        }
        let cx = x_sum / induced_energy_kev;
        let cy = y_sum / induced_energy_kev;
        // Snap to CZT anode pixel center when pixel_pitch_cm > 0
        let (px, py) = if self.pixel_pitch_cm > 0.0 {
            (
                ((cx / self.pixel_pitch_cm).floor() + 0.5) * self.pixel_pitch_cm,
                ((cy / self.pixel_pitch_cm).floor() + 0.5) * self.pixel_pitch_cm,
            )
        } else {
            (cx, cy)
        };
        // Electronic + CZT Fano noise (Fortran stdev_energy_ F = 0.14, w_pair = 4.64 eV),
        // gated on `simulate_resolution` (Flag 12); Fano carrier variance applies even when
        // electronic noise FWHM is 0.0.
        let det_e = if self.simulate_resolution {
            let sigma_elec = self.fwhm_electronic_kev.max(0.0) / 2.354_820_045_030_949_3;
            let var_fano = 0.14 * 0.004_64 * induced_energy_kev;
            let sigma_e = (sigma_elec * sigma_elec + var_fano).sqrt();
            (induced_energy_kev + rng.normal() * sigma_e).max(0.0)
        } else {
            induced_energy_kev
        };

        Some(DetectionOutcome {
            detected_energy_kev: det_e,
            detected_xy_cm: [px, py],
            weight: photon.weight,
            scatter_order: photon.scatter_order,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hecht_approaches_unity_for_large_drift_length() {
        let det = CztDetector {
            z_front_cm: 20.0,
            thickness_z_cm: 0.5,
            half_length_x_cm: 10.0,
            half_width_y_cm: 10.0,
            pixel_pitch_cm: 0.246,
            electron_mpath_cm: 100.0,
            hole_mpath_cm: 100.0,
            cie_grid: None,
            fwhm_electronic_kev: 4.0,
            cloud_sigma_cm: 0.0,
            multi_pixel_readout: false,
            simulate_resolution: true,
            simulate_xrays: false,
            cutoff_kev: 0.0,
            exclude_mask: 0,
        };
        assert!(det.hecht_cce(0.25) > 0.99);
    }

    #[test]
    fn cie_trilinear_interpolates_linear_field_exactly() {
        let xs = vec![0.0, 1.0];
        let ys = vec![0.0, 1.0];
        let zs = vec![0.0, 1.0];
        let mut vals = Array3::<f64>::zeros((2, 2, 2));
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..2 {
                    vals[[k, j, i]] = (i as f64) * 0.2 + (j as f64) * 0.3 + (k as f64) * 0.5;
                }
            }
        }
        let grid = CieGrid {
            x_coords: xs,
            y_coords: ys,
            z_coords: zs,
            values: vals,
        };
        let v = grid.interpolate_3d(0.5, 0.25, 0.8);
        let expected = 0.5 * 0.2 + 0.25 * 0.3 + 0.8 * 0.5;
        assert!((v - expected).abs() < 1e-12);
    }

    fn make_czt_table(photo: f64, compton: f64, coherent: f64, pair: f64) -> CrossSectionTable {
        use simind_core::CrossSectionSample;
        let mut t = CrossSectionTable {
            material: "czt".to_owned(),
            density_g_cm3: 5.78,
            effective_z: 49.1,
            fluorescence_yield: [0.85, 0.0, 0.0],
            k_xray_energy_kev: [23.0, 26.0, 0.0, 0.0, 0.0, 0.0],
            k_xray_rel_prob: [0.8, 0.0, 0.0],
            max_energy_kev: 2000.0,
            is_solid_state: true,
            rel_mass: [1.0, 0.0, 0.0],
            k_binding_energy_kev: [27.0, 0.0, 0.0],
            x_momentum: vec![0.0, 2.0],
            scatter_functions: vec![0.0, 49.1],
            form_factors: vec![49.1, 1.0],
            photo: vec![photo; 4000],
            compton: vec![compton; 4000],
            coherent: vec![coherent; 4000],
            pair: vec![pair; 4000],
            linear_lut: vec![CrossSectionSample::new(photo, compton, coherent, pair); 4000],
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }

    #[test]
    fn czt_hecht_depth_cie_clamping_and_anode_pixel_snapping_invariants() {
        use glam::DVec3;
        use simind_core::XoshiroRng;
        let mut rng = XoshiroRng::from_seed_u64(2026);

        // CIE grid boundary clamping and NaN bracket safety
        let mut vals = Array3::<f64>::from_elem((2, 2, 2), 0.9);
        vals[[0, 0, 0]] = 0.7;
        let grid = CieGrid {
            x_coords: vec![0.0, 0.246],
            y_coords: vec![0.0, 0.246],
            z_coords: vec![0.0, 0.5],
            values: vals,
        };
        assert!((grid.interpolate_3d(-1.0, -1.0, -1.0) - 0.7).abs() < 1e-12);
        assert!((grid.interpolate_3d(9.0, 9.0, 9.0) - 0.9).abs() < 1e-12);
        assert!(grid.interpolate_3d(f64::NAN, 0.1, 0.1).is_finite());

        let mut det = CztDetector {
            z_front_cm: 20.0,
            thickness_z_cm: 0.5,
            half_length_x_cm: 10.0,
            half_width_y_cm: 10.0,
            pixel_pitch_cm: 0.25,
            electron_mpath_cm: 5.0,
            hole_mpath_cm: 0.08,
            cie_grid: None,
            fwhm_electronic_kev: 0.0,
            cloud_sigma_cm: 0.0,
            multi_pixel_readout: false,
            simulate_resolution: false,
            simulate_xrays: true,
            cutoff_kev: 5.0,
            exclude_mask: 0,
        };
        // Cathode interaction (z=0) collects more charge than anode interaction (z=D) when lambda_e >> lambda_h
        assert!(det.hecht_cce(0.02) > det.hecht_cce(0.48));

        let zero_tbl = make_czt_table(0.0, 0.0, 0.0, 0.0);
        let mix_tbl = make_czt_table(2.0, 1.5, 1.0, 0.5);

        // Aperture, direction, cutoff, and zero-cross-section guards
        assert!(det.transport(&mut Photon::new(DVec3::new(50.0, 0.0, 20.0), DVec3::Z, 140.0, 1.0), &mix_tbl, &mut rng).is_none());
        assert!(det.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::NEG_Z, 140.0, 1.0), &mix_tbl, &mut rng).is_none());
        assert!(det.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 2.0, 1.0), &mix_tbl, &mut rng).is_none());
        assert!(det.transport(&mut Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 140.0, 1.0), &zero_tbl, &mut rng).is_none());

        // Both Hecht (cie_grid = None) and 3D CIE (cie_grid = Some) snap detected XY to exact pixel centers
        for use_cie in [false, true] {
            det.cie_grid = if use_cie { Some(grid.clone()) } else { None };
            let mut hits = 0usize;
            for _ in 0..400 {
                let mut ph = Photon::new(DVec3::new(0.12, -0.37, 20.0), DVec3::Z, 140.0, 1.0);
                if let Some(out) = det.transport(&mut ph, &mix_tbl, &mut rng) {
                    hits += 1;
                    assert!(out.detected_energy_kev > 0.0 && out.detected_energy_kev <= 140.0 + 1e-9);
                    for coord in out.detected_xy_cm {
                        let grid_pos = coord / det.pixel_pitch_cm - 0.5;
                        assert!((grid_pos - grid_pos.round()).abs() < 1e-12);
                    }
                }
            }
            assert!(hits > 50);
        }

        // Empty CIE grid and zero pixel_pitch_cm must never panic or produce NaN
        let empty_grid = CieGrid {
            x_coords: Vec::new(),
            y_coords: Vec::new(),
            z_coords: Vec::new(),
            values: Array3::<f64>::zeros((0, 0, 0)),
        };
        assert_eq!(empty_grid.interpolate_3d(0.1, 0.1, 0.1), 0.0);

        let mut zero_pitch_det = det.clone();
        zero_pitch_det.pixel_pitch_cm = 0.0;
        zero_pitch_det.cie_grid = None;
        let mut ph_zp = Photon::new(DVec3::new(0.1, -0.2, 20.0), DVec3::Z, 140.0, 1.0);
        if let Some(out) = zero_pitch_det.transport(&mut ph_zp, &mix_tbl, &mut rng) {
            assert!(out.detected_xy_cm[0].is_finite() && out.detected_xy_cm[1].is_finite());
        }

        // PairProduction in CZT must deposit kinetic + annihilation energy rather than returning None
        let pure_pair_czt = make_czt_table(0.0, 0.0, 0.0, 5.0);
        let mut ph_pair = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 1800.0, 1.0);
        assert!(
            det.transport(&mut ph_pair, &pure_pair_czt, &mut rng).is_some(),
            "CZT PairProduction deposited zero energy"
        );

        // Gaussian charge-cloud sharing (`cie_interpolate3d_dr_`) smooths sharp inter-pixel CIE drop-offs
        let mut edge_vals = Array3::<f64>::from_elem((2, 3, 3), 0.95);
        for k in 0..2 {
            for j in 0..3 {
                edge_vals[[k, j, 0]] = 0.40; // inter-pixel gap deficit at x=0
                edge_vals[[k, j, 2]] = 0.40; // inter-pixel gap deficit at x=pitch
            }
        }
        let edge_grid = CieGrid {
            x_coords: vec![0.0, 0.125, 0.25],
            y_coords: vec![0.0, 0.125, 0.25],
            z_coords: vec![0.0, 0.5],
            values: edge_vals,
        };
        det.cie_grid = Some(edge_grid);
        let cce_pt = det.cce_with_cloud(0.125, 0.125, 0.25, 0.0);
        let cce_cloud = det.cce_with_cloud(0.125, 0.125, 0.25, 0.04);
        assert!((cce_pt - 0.95).abs() < 1e-12);
        assert!(cce_cloud < cce_pt && cce_cloud > 0.40);
        let mut ph_cloud = Photon::new(DVec3::new(0.125, 0.125, 20.0), DVec3::Z, 140.0, 1.0);
        assert!(
            det.transport_with_cloud(&mut ph_cloud, &mix_tbl, 0.03, &mut rng)
                .is_some()
        );

        // Multi-anode per-pixel readout (`multi_pixel_readout = true`) + inter-pixel Gaussian charge sharing:
        // a hit right on a pixel corner `(0.25, 0.25)` with `cloud_sigma_cm = 0.04` splits induced energy
        // equally across the 4 sharing anode pads and conserves total induced energy!
        let mut mp_det = CztDetector {
            z_front_cm: 20.0,
            thickness_z_cm: 2.0,
            half_length_x_cm: 10.0,
            half_width_y_cm: 10.0,
            pixel_pitch_cm: 0.25,
            electron_mpath_cm: 500.0,
            hole_mpath_cm: 500.0,
            cie_grid: None,
            fwhm_electronic_kev: 0.0,
            cloud_sigma_cm: 0.04,
            multi_pixel_readout: true,
            simulate_resolution: false,
            simulate_xrays: false,
            cutoff_kev: 1.0,
            exclude_mask: 0,
        };
        let pure_pe_czt = make_czt_table(50.0, 0.0, 0.0, 0.0);
        let mut pad_out = Vec::new();
        let mut corner_ph = Photon::new(DVec3::new(0.25, 0.25, 20.0), DVec3::Z, 140.0, 1.0);
        mp_det.transport_pixels(&mut corner_ph, &pure_pe_czt, &mut pad_out, &mut rng);
        assert_eq!(pad_out.len(), 4, "corner charge cloud must split across 4 anode pads");
        let sum_pad_e: f64 = pad_out.iter().map(|h| h.detected_energy_kev).sum();
        assert!((sum_pad_e - corner_ph.deposited_energy_kev).abs() < 1e-6);

        // Multi-site Compton + K-X-ray events with `cloud_sigma_cm = 0.0` produce >= 2 distinct anode hits
        mp_det.cloud_sigma_cm = 0.0;
        mp_det.simulate_xrays = true;
        let compton_pe_czt = make_czt_table(1.5, 2.5, 0.0, 0.0);
        let mut multi_hit_events = 0usize;
        for _ in 0..300 {
            let mut ph = Photon::new(DVec3::new(0.125, 0.125, 20.0), DVec3::Z, 364.0, 1.0);
            mp_det.transport_pixels(&mut ph, &compton_pe_czt, &mut pad_out, &mut rng);
            if pad_out.len() >= 2 {
                multi_hit_events += 1;
            }
        }
        assert!(multi_hit_events > 10, "expected multi-pixel Compton/K-X-ray CZT events");
    }
}
