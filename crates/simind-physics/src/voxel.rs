//! Voxelized 3D phantoms & sources (`phpath_` voxel branch, `read_smap_`, `prepare_hu2d_`).

use glam::DVec3;
use ndarray::Array3;
use simind_core::{CrossSectionTable, SimRng};

/// 3D voxelized density phantom (density in g/cm^3, shape `[nk, nj, ni]`).
#[derive(Debug, Clone)]
pub struct VoxelPhantom {
    /// Density map in g/cm^3, indexed `[k, j, i]` (X=k/slice or Z=k depending on orientation).
    /// SIMIND convention: slice index `k` is along X (axial patient axis), `i` along Y, `j` along Z.
    pub density: Array3<f32>,
    /// Voxel spacing `(dx_slice, dy_pix, dz_pix)` in cm.
    pub voxel_size_cm: DVec3,
    /// Bounding box half-extents in cm (`0.5 * dims * voxel_size`).
    pub half_dims_cm: DVec3,
    /// Density threshold (g/cm^3) above which secondary (e.g. bone) cross-sections are used.
    pub bone_threshold_g_cm3: f64,
    /// Ray-tracing step size (cm, `.smc` Index 38).
    pub step_size_cm: f64,
}

impl VoxelPhantom {
    pub fn new(
        density: Array3<f32>,
        voxel_size_cm: DVec3,
        bone_threshold_g_cm3: f64,
        step_size_cm: f64,
    ) -> Self {
        let (nk, nj, ni) = density.dim();
        let half_dims_cm = DVec3::new(
            0.5 * (nk as f64) * voxel_size_cm.x,
            0.5 * (ni as f64) * voxel_size_cm.y,
            0.5 * (nj as f64) * voxel_size_cm.z,
        );
        Self {
            density,
            voxel_size_cm,
            half_dims_cm,
            bone_threshold_g_cm3,
            step_size_cm: step_size_cm.max(0.05),
        }
    }

    /// Map a 3D point `pos` (cm) to voxel indices `(k, j, i)` if inside the volume.
    #[inline]
    pub fn pos_to_voxel(&self, pos: DVec3) -> Option<(usize, usize, usize)> {
        let (nk, nj, ni) = self.density.dim();
        let fx = (pos.x + self.half_dims_cm.x) / self.voxel_size_cm.x;
        let fy = (pos.y + self.half_dims_cm.y) / self.voxel_size_cm.y;
        let fz = (pos.z + self.half_dims_cm.z) / self.voxel_size_cm.z;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return None;
        }
        let k = fx.floor() as usize;
        let i = fy.floor() as usize;
        let j = fz.floor() as usize;
        if k < nk && j < nj && i < ni {
            Some((k, j, i))
        } else {
            None
        }
    }

    /// Density (g/cm^3) at `pos`, or `0.0` outside the volume.
    #[inline]
    pub fn density_at(&self, pos: DVec3) -> f64 {
        self.pos_to_voxel(pos)
            .map_or(0.0, |(k, j, i)| f64::from(self.density[[k, j, i]]))
    }

    /// Compute integrated optical depth $\int \mu(s)\,ds$ from `pos` along unit ray `dir`
    /// until exiting the bounding box (`phpath_` voxel ray-tracing).
    #[expect(clippy::too_many_arguments, reason = "hot voxel ray-tracing kernel")]
    pub fn optical_depth_to_exit(
        &self,
        pos: DVec3,
        dir: DVec3,
        energy_kev: f64,
        primary_table: &CrossSectionTable,
        secondary_table: Option<&CrossSectionTable>,
        excl_primary: u8,
        excl_secondary: u8,
    ) -> f64 {
        let max_dist = crate::geometry::path_to_box(pos, dir, self.half_dims_cm);
        if max_dist <= 0.0 {
            return 0.0;
        }

        // Mass attenuation coefficients (cm^2/g) = linear_mu / nominal_density
        let cs1 = primary_table.lookup(energy_kev, excl_primary);
        let mu_mass_1 = if primary_table.density_g_cm3 > 0.0 {
            cs1.total / primary_table.density_g_cm3
        } else {
            cs1.total
        };
        let mu_mass_2 = secondary_table.map_or(mu_mass_1, |t2| {
            let cs2 = t2.lookup(energy_kev, excl_secondary);
            if t2.density_g_cm3 > 0.0 {
                cs2.total / t2.density_g_cm3
            } else {
                cs2.total
            }
        });

        let ds = self.step_size_cm;
        let mut s = 0.5 * ds;
        let mut tau = 0.0;
        while s < max_dist {
            let step = ds.min(max_dist - (s - 0.5 * ds));
            let p = pos + dir * s;
            let rho = self.density_at(p);
            if rho > 0.0 {
                let mu_mass = if rho > self.bone_threshold_g_cm3 {
                    mu_mass_2
                } else {
                    mu_mass_1
                };
                tau += rho * mu_mass * step;
            }
            s += ds;
        }
        tau
    }

    /// Advance along ray `dir` by a target optical depth `target_tau`, returning the new
    /// position and whether the interaction point lies inside the voxel volume.
    #[expect(clippy::too_many_arguments, reason = "hot voxel ray-stepping kernel")]
    pub fn step_by_optical_depth(
        &self,
        pos: DVec3,
        dir: DVec3,
        target_tau: f64,
        energy_kev: f64,
        primary_table: &CrossSectionTable,
        secondary_table: Option<&CrossSectionTable>,
        excl_primary: u8,
        excl_secondary: u8,
    ) -> Option<(DVec3, bool)> {
        let max_dist = crate::geometry::path_to_box(pos, dir, self.half_dims_cm);
        if max_dist <= 0.0 || target_tau <= 0.0 {
            return None;
        }

        let cs1 = primary_table.lookup(energy_kev, excl_primary);
        let mu_mass_1 = if primary_table.density_g_cm3 > 0.0 {
            cs1.total / primary_table.density_g_cm3
        } else {
            cs1.total
        };
        let mu_mass_2 = secondary_table.map_or(mu_mass_1, |t2| {
            let cs2 = t2.lookup(energy_kev, excl_secondary);
            if t2.density_g_cm3 > 0.0 {
                cs2.total / t2.density_g_cm3
            } else {
                cs2.total
            }
        });

        let ds = self.step_size_cm;
        let mut s = 0.0;
        let mut acc_tau = 0.0;
        while s < max_dist {
            let step = ds.min(max_dist - s);
            let mid = pos + dir * (s + 0.5 * step);
            let rho = self.density_at(mid);
            if rho > 0.0 {
                let is_bone = rho > self.bone_threshold_g_cm3;
                let mu_lin = rho * if is_bone { mu_mass_2 } else { mu_mass_1 };
                let dtau = mu_lin * step;
                if acc_tau + dtau >= target_tau {
                    let frac = (target_tau - acc_tau) / dtau.max(1.0e-30);
                    return Some((pos + dir * (s + frac * step), is_bone));
                }
                acc_tau += dtau;
            }
            s += step;
        }
        None
    }
}

/// 3D voxelized radioactive source with $O(\log N)$ CDF sampling (`smap_source_init_`).
#[derive(Debug, Clone)]
pub struct VoxelSource {
    /// Cumulative activity weights normalized to `[0, 1]`.
    cdf: Vec<f64>,
    /// Voxel coordinates `(k, j, i)` matching each `cdf` entry.
    coords: Vec<[usize; 3]>,
    pub voxel_size_cm: DVec3,
    pub half_dims_cm: DVec3,
    pub shift_cm: DVec3,
}

impl VoxelSource {
    /// Build a CDF sampler over all positive-activity voxels in `activity` (`[nk, nj, ni]`).
    pub fn from_volume(activity: &Array3<f32>, voxel_size_cm: DVec3, shift_cm: DVec3) -> Self {
        let (nk, nj, ni) = activity.dim();
        let half_dims_cm = DVec3::new(
            0.5 * (nk as f64) * voxel_size_cm.x,
            0.5 * (ni as f64) * voxel_size_cm.y,
            0.5 * (nj as f64) * voxel_size_cm.z,
        );
        let mut cdf = Vec::new();
        let mut coords = Vec::new();
        let mut sum = 0.0_f64;
        for ((k, j, i), &val) in activity.indexed_iter() {
            if val > 0.0 {
                sum += f64::from(val);
                cdf.push(sum);
                coords.push([k, j, i]);
            }
        }
        if sum > 0.0 {
            for v in &mut cdf {
                *v /= sum;
            }
        }
        Self {
            cdf,
            coords,
            voxel_size_cm,
            half_dims_cm,
            shift_cm,
        }
    }

    /// Sample an emission position uniformly inside a CDF-selected active voxel.
    #[inline]
    pub fn sample_position<R: SimRng>(&self, rng: &mut R) -> DVec3 {
        if self.cdf.is_empty() {
            return self.shift_cm;
        }
        let r = rng.uniform();
        let idx = self
            .cdf
            .partition_point(|&c| c < r)
            .min(self.coords.len() - 1);
        let [k, j, i] = self.coords[idx];
        let x = ((k as f64) + rng.uniform()) * self.voxel_size_cm.x - self.half_dims_cm.x;
        let y = ((i as f64) + rng.uniform()) * self.voxel_size_cm.y - self.half_dims_cm.y;
        let z = ((j as f64) + rng.uniform()) * self.voxel_size_cm.z - self.half_dims_cm.z;
        DVec3::new(x, y, z) + self.shift_cm
    }
}

/// Multi-segment CT Hounsfield Unit (HU) to mass density (g/cm^3) conversion (`multisegmentdensity_`).
#[inline]
pub fn hu_to_density_g_cm3(hu: f64) -> f64 {
    if hu <= -1000.0 {
        0.0
    } else if hu < 0.0 {
        // Air (-1000 -> 0.0012) to water (0 -> 1.0)
        0.001_2 + (hu + 1000.0) * (1.0 - 0.001_2) / 1000.0
    } else {
        // Soft tissue / bone bilinear slope
        1.0 + hu * 0.000_565
    }
}
