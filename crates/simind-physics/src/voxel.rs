//! Voxelized 3D phantoms & sources with exact 3D DDA (Amanatides-Woo) + 8×8×8 macro-voxel
//! empty-space skipping and local-majorant Woodcock delta-tracking.

use glam::DVec3;
use ndarray::Array3;
use simind_core::{fast_ln, CrossSectionTable, SimRng};

const MACRO_SHIFT: usize = 3; // 8×8×8 macro-voxels
const MACRO_SIZE: usize = 1 << MACRO_SHIFT;

/// Map NIfTI-1 `spacing_cm = [dx_cm, dy_cm, dz_cm]` (`[pixdim[1], pixdim[2], pixdim[3]]` for an
/// `Array3<f32>` of shape `(nz, ny, nx) = (nk, nj, ni)`) to SIMIND's `(dx_slice, dy_pix, dz_pix)`
/// along `(X=k/nz, Y=i/nx, Z=j/ny)`.
#[inline]
pub const fn nifti_spacing_to_simind_cm(nifti_spacing_cm: [f64; 3]) -> DVec3 {
    DVec3::new(nifti_spacing_cm[2], nifti_spacing_cm[0], nifti_spacing_cm[1])
}

/// 3D voxelized density phantom (density in g/cm^3, shape `[nk, nj, ni]`).
#[derive(Debug, Clone)]
pub struct VoxelPhantom {
    /// Density map in g/cm^3, indexed `[k, j, i]` (X=k/slice, Y=i, Z=j).
    pub density: Array3<f32>,
    /// Contiguous row-major flat copy of `density` for zero-stride-check inner loops.
    density_flat: Vec<f32>,
    dims: [usize; 3], // [nk, nj, ni]
    /// Coarse `8×8×8` macro-voxel max-density majorant grid (512× smaller than `density`).
    macro_max_density: Vec<f32>,
    macro_dims: [usize; 3], // [mk, mj, mi]
    /// Voxel spacing `(dx_slice, dy_pix, dz_pix)` in cm.
    pub voxel_size_cm: DVec3,
    /// Precomputed `1.0 / voxel_size_cm`.
    inv_voxel_size_cm: DVec3,
    /// Bounding box half-extents in cm (`0.5 * dims * voxel_size`).
    pub half_dims_cm: DVec3,
    /// Density threshold (g/cm^3) above which secondary (e.g. bone) cross-sections are used.
    pub bone_threshold_g_cm3: f64,
    /// Legacy step size parameter (retained for API compatibility; 3D DDA is exact).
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
        let vx = if voxel_size_cm.x.is_finite() && voxel_size_cm.x > 0.0 {
            voxel_size_cm.x
        } else {
            1.0e-12
        };
        let vy = if voxel_size_cm.y.is_finite() && voxel_size_cm.y > 0.0 {
            voxel_size_cm.y
        } else {
            1.0e-12
        };
        let vz = if voxel_size_cm.z.is_finite() && voxel_size_cm.z > 0.0 {
            voxel_size_cm.z
        } else {
            1.0e-12
        };
        let voxel_size_cm = DVec3::new(vx, vy, vz);
        let half_dims_cm = DVec3::new(
            0.5 * (nk as f64) * voxel_size_cm.x,
            0.5 * (ni as f64) * voxel_size_cm.y,
            0.5 * (nj as f64) * voxel_size_cm.z,
        );
        let inv_voxel_size_cm = DVec3::new(vx.recip(), vy.recip(), vz.recip());

        let mut density = density;
        let mut density_flat = Vec::with_capacity(nk * nj * ni);
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let raw = density[[k, j, i]];
                    let clean = if raw.is_finite() && raw > 0.0 { raw } else { 0.0 };
                    density[[k, j, i]] = clean;
                    density_flat.push(clean);
                }
            }
        }

        let mk = nk.div_ceil(MACRO_SIZE);
        let mj = nj.div_ceil(MACRO_SIZE);
        let mi = ni.div_ceil(MACRO_SIZE);
        let mut macro_max_density = vec![0.0_f32; mk * mj * mi];
        for k in 0..nk {
            let b_k = k >> MACRO_SHIFT;
            for j in 0..nj {
                let b_j = j >> MACRO_SHIFT;
                let row_off = (k * nj + j) * ni;
                let m_row = (b_k * mj + b_j) * mi;
                for i in 0..ni {
                    let v = density_flat[row_off + i];
                    let slot = &mut macro_max_density[m_row + (i >> MACRO_SHIFT)];
                    if v > *slot {
                        *slot = v;
                    }
                }
            }
        }

        Self {
            density,
            density_flat,
            dims: [nk, nj, ni],
            macro_max_density,
            macro_dims: [mk, mj, mi],
            voxel_size_cm,
            inv_voxel_size_cm,
            half_dims_cm,
            bone_threshold_g_cm3,
            step_size_cm: step_size_cm.max(0.05),
        }
    }

    /// Construct a `VoxelPhantom` directly from a `(nz, ny, nx)` `NIfTI` volume and its
    /// `[dx_cm, dy_cm, dz_cm]` (`pixdim[1..=3]`) spacing returned by `simind_io::read_nifti_f32`.
    pub fn from_nifti(
        density: Array3<f32>,
        nifti_spacing_cm: [f64; 3],
        bone_threshold_g_cm3: f64,
        step_size_cm: f64,
    ) -> Self {
        Self::new(
            density,
            nifti_spacing_to_simind_cm(nifti_spacing_cm),
            bone_threshold_g_cm3,
            step_size_cm,
        )
    }

    /// Map a 3D point `pos` (cm) to voxel indices `(k, j, i)` if inside the volume.
    #[inline]
    pub fn pos_to_voxel(&self, pos: DVec3) -> Option<(usize, usize, usize)> {
        let [nk, nj, ni] = self.dims;
        let fx = (pos.x + self.half_dims_cm.x) * self.inv_voxel_size_cm.x;
        let fy = (pos.y + self.half_dims_cm.y) * self.inv_voxel_size_cm.y;
        let fz = (pos.z + self.half_dims_cm.z) * self.inv_voxel_size_cm.z;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return None;
        }
        let k = fx as usize;
        let i = fy as usize;
        let j = fz as usize;
        if k < nk && j < nj && i < ni {
            Some((k, j, i))
        } else {
            None
        }
    }

    /// Flat row-major density buffer (`[k, j, i]`) for GPU upload.
    #[inline]
    pub fn density_flat(&self) -> &[f32] {
        &self.density_flat
    }

    /// Grid dimensions `[nk, nj, ni]`.
    #[inline]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Coarse `8×8×8` macro-voxel max-density buffer (`[mk, mj, mi]`) for GPU upload.
    #[inline]
    pub fn macro_max_density(&self) -> &[f32] {
        &self.macro_max_density
    }

    /// Coarse macro-voxel grid dimensions `[mk, mj, mi]`.
    #[inline]
    pub fn macro_dims(&self) -> [usize; 3] {
        self.macro_dims
    }

    /// Density (g/cm^3) at `pos`, or `0.0` outside the volume.
    #[inline]
    pub fn density_at(&self, pos: DVec3) -> f64 {
        let [_, nj, ni] = self.dims;
        self.pos_to_voxel(pos)
            .map_or(0.0, |(k, j, i)| f64::from(self.density_flat[(k * nj + j) * ni + i]))
    }

    #[inline]
    fn mass_atten_pair(
        energy_kev: f64,
        primary_table: &CrossSectionTable,
        secondary_table: Option<&CrossSectionTable>,
        excl_primary: u8,
        excl_secondary: u8,
    ) -> (f64, f64) {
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
        (mu_mass_1, mu_mass_2)
    }

    /// Distance from `(pos + dir * t_cur)` to exit the current `8×8×8` macro-voxel `(bk, bj, bi)`.
    #[inline]
    fn dist_to_macro_exit(&self, p: DVec3, dir: DVec3, bk: usize, bj: usize, bi: usize) -> f64 {
        let macro_vx = (MACRO_SIZE as f64) * self.voxel_size_cm.x;
        let macro_vy = (MACRO_SIZE as f64) * self.voxel_size_cm.y;
        let macro_vz = (MACRO_SIZE as f64) * self.voxel_size_cm.z;

        let tx = if dir.x > 1.0e-15 {
            let x_hi = ((bk + 1) as f64) * macro_vx - self.half_dims_cm.x;
            (x_hi - p.x) / dir.x
        } else if dir.x < -1.0e-15 {
            let x_lo = (bk as f64) * macro_vx - self.half_dims_cm.x;
            (x_lo - p.x) / dir.x
        } else {
            f64::INFINITY
        };

        let ty = if dir.y > 1.0e-15 {
            let y_hi = ((bi + 1) as f64) * macro_vy - self.half_dims_cm.y;
            (y_hi - p.y) / dir.y
        } else if dir.y < -1.0e-15 {
            let y_lo = (bi as f64) * macro_vy - self.half_dims_cm.y;
            (y_lo - p.y) / dir.y
        } else {
            f64::INFINITY
        };

        let tz = if dir.z > 1.0e-15 {
            let z_hi = ((bj + 1) as f64) * macro_vz - self.half_dims_cm.z;
            (z_hi - p.z) / dir.z
        } else if dir.z < -1.0e-15 {
            let z_lo = (bj as f64) * macro_vz - self.half_dims_cm.z;
            (z_lo - p.z) / dir.z
        } else {
            f64::INFINITY
        };

        tx.min(ty).min(tz).max(0.0)
    }

    /// Initialize Amanatides-Woo 3D DDA state from a point `p` inside the voxel bounding box.
    #[inline]
    fn init_dda(&self, p: DVec3, dir: DVec3, t_cur: f64) -> ([isize; 3], [f64; 3], [f64; 3], [isize; 3]) {
        let [nk, nj, ni] = self.dims;
        let gx = (p.x + self.half_dims_cm.x) * self.inv_voxel_size_cm.x;
        let gy = (p.y + self.half_dims_cm.y) * self.inv_voxel_size_cm.y;
        let gz = (p.z + self.half_dims_cm.z) * self.inv_voxel_size_cm.z;

        let k = (gx.floor() as isize).clamp(0, (nk as isize) - 1);
        let i = (gy.floor() as isize).clamp(0, (ni as isize) - 1);
        let j = (gz.floor() as isize).clamp(0, (nj as isize) - 1);

        let axis_setup = |g: f64, idx: isize, d: f64, vox: f64| -> (isize, f64, f64) {
            if d > 1.0e-15 {
                let inv_d = d.recip();
                (1, t_cur + (((idx + 1) as f64) - g) * vox * inv_d, vox * inv_d)
            } else if d < -1.0e-15 {
                let inv_d = (-d).recip();
                (-1, t_cur + (g - (idx as f64)) * vox * inv_d, vox * inv_d)
            } else {
                (0, f64::INFINITY, f64::INFINITY)
            }
        };

        let (sx, tmx, tdx) = axis_setup(gx, k, dir.x, self.voxel_size_cm.x);
        let (sy, tmy, tdy) = axis_setup(gy, i, dir.y, self.voxel_size_cm.y);
        let (sz, tmz, tdz) = axis_setup(gz, j, dir.z, self.voxel_size_cm.z);
        ([k, j, i], [tmx, tmy, tmz], [tdx, tdy, tdz], [sx, sz, sy])
    }

    /// Compute exact integrated optical depth $\int \mu(s)\,ds$ from `pos` along unit ray `dir`
    /// to phantom exit using **Amanatides-Woo 3D DDA + 8×8×8 empty-macro-voxel skipping**.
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
        let Some((t_enter, t_exit)) = crate::geometry::ray_box_interval(pos, dir, self.half_dims_cm)
        else {
            return 0.0;
        };
        let max_dist = t_exit - t_enter;
        if max_dist <= 0.0 || self.density_flat.is_empty() {
            return 0.0;
        }
        let pos = if t_enter > 0.0 {
            pos + dir * t_enter
        } else {
            pos
        };

        let (mu_mass_1, mu_mass_2) = Self::mass_atten_pair(
            energy_kev,
            primary_table,
            secondary_table,
            excl_primary,
            excl_secondary,
        );

        let [nk, nj, ni] = self.dims;
        let [_, mj, mi] = self.macro_dims;
        let mut t_cur = 0.0;
        let (mut idx, mut t_max, t_delta, step) = self.init_dda(pos, dir, 0.0);
        let mut tau = 0.0;

        while t_cur < max_dist {
            let ku = idx[0] as usize;
            let ju = idx[1] as usize;
            let iu = idx[2] as usize;
            if ku >= nk || ju >= nj || iu >= ni {
                break;
            }

            // Skip completely empty 8×8×8 macro-voxels in one jump
            let bk = ku >> MACRO_SHIFT;
            let bj = ju >> MACRO_SHIFT;
            let bi = iu >> MACRO_SHIFT;
            if self.macro_max_density[(bk * mj + bj) * mi + bi] <= 0.0 {
                let p_cur = pos + dir * t_cur;
                let dt_skip = self.dist_to_macro_exit(p_cur, dir, bk, bj, bi);
                let t_jump = (t_cur + dt_skip + 1.0e-7).min(max_dist);
                if t_jump >= max_dist {
                    break;
                }
                t_cur = t_jump;
                let (n_idx, n_tmax, _, _) = self.init_dda(pos + dir * t_cur, dir, t_cur);
                idx = n_idx;
                t_max = n_tmax;
                continue;
            }

            let t_next = t_max[0].min(t_max[1]).min(t_max[2]).min(max_dist);
            let chord = (t_next - t_cur).max(0.0);
            let rho = f64::from(self.density_flat[(ku * nj + ju) * ni + iu]);
            if rho > 0.0 {
                let mu_mass = if rho > self.bone_threshold_g_cm3 {
                    mu_mass_2
                } else {
                    mu_mass_1
                };
                tau += rho * mu_mass * chord;
            }

            t_cur = t_next;
            if t_cur >= max_dist {
                break;
            }

            if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                idx[0] += step[0];
                t_max[0] += t_delta[0];
            } else if t_max[1] <= t_max[2] {
                idx[2] += step[2];
                t_max[1] += t_delta[1];
            } else {
                idx[1] += step[1];
                t_max[2] += t_delta[2];
            }
        }
        tau
    }

    /// Advance along ray `dir` by an exact target optical depth `target_tau` using 3D DDA +
    /// empty-macro-voxel skipping, returning `(hit_position, is_bone)`.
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
        let (t_enter, t_exit) = crate::geometry::ray_box_interval(pos, dir, self.half_dims_cm)?;
        let max_dist = t_exit - t_enter;
        if max_dist <= 0.0 || target_tau <= 0.0 || self.density_flat.is_empty() {
            return None;
        }
        let pos = if t_enter > 0.0 {
            pos + dir * t_enter
        } else {
            pos
        };

        let (mu_mass_1, mu_mass_2) = Self::mass_atten_pair(
            energy_kev,
            primary_table,
            secondary_table,
            excl_primary,
            excl_secondary,
        );

        let [nk, nj, ni] = self.dims;
        let [_, mj, mi] = self.macro_dims;
        let mut t_cur = 0.0;
        let (mut idx, mut t_max, t_delta, step) = self.init_dda(pos, dir, 0.0);
        let mut acc_tau = 0.0;

        while t_cur < max_dist {
            let ku = idx[0] as usize;
            let ju = idx[1] as usize;
            let iu = idx[2] as usize;
            if ku >= nk || ju >= nj || iu >= ni {
                break;
            }

            let bk = ku >> MACRO_SHIFT;
            let bj = ju >> MACRO_SHIFT;
            let bi = iu >> MACRO_SHIFT;
            if self.macro_max_density[(bk * mj + bj) * mi + bi] <= 0.0 {
                let p_cur = pos + dir * t_cur;
                let dt_skip = self.dist_to_macro_exit(p_cur, dir, bk, bj, bi);
                let t_jump = (t_cur + dt_skip + 1.0e-7).min(max_dist);
                if t_jump >= max_dist {
                    return None;
                }
                t_cur = t_jump;
                let (n_idx, n_tmax, _, _) = self.init_dda(pos + dir * t_cur, dir, t_cur);
                idx = n_idx;
                t_max = n_tmax;
                continue;
            }

            let t_next = t_max[0].min(t_max[1]).min(t_max[2]).min(max_dist);
            let chord = (t_next - t_cur).max(0.0);
            let rho = f64::from(self.density_flat[(ku * nj + ju) * ni + iu]);
            if rho > 0.0 {
                let is_bone = rho > self.bone_threshold_g_cm3;
                let mu_lin = rho * if is_bone { mu_mass_2 } else { mu_mass_1 };
                let dtau = mu_lin * chord;
                if acc_tau + dtau >= target_tau {
                    let dt = (target_tau - acc_tau) / mu_lin.max(1.0e-30);
                    return Some((pos + dir * (t_cur + dt), is_bone));
                }
                acc_tau += dtau;
            }

            t_cur = t_next;
            if t_cur >= max_dist {
                break;
            }

            if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                idx[0] += step[0];
                t_max[0] += t_delta[0];
            } else if t_max[1] <= t_max[2] {
                idx[2] += step[2];
                t_max[1] += t_delta[1];
            } else {
                idx[1] += step[1];
                t_max[2] += t_delta[2];
            }
        }
        None
    }

    /// Sample an exact analog free-flight interaction site `(hit_pos, is_bone)` inside the voxel
    /// volume via **local-majorant 8×8×8 macro-voxel Woodcock delta-tracking**.
    ///
    /// Returns `None` if the photon escapes the bounding box without interacting.
    #[expect(clippy::too_many_arguments, reason = "hot Woodcock delta-tracking kernel")]
    pub fn sample_interaction_woodcock<R: SimRng>(
        &self,
        mut pos: DVec3,
        dir: DVec3,
        energy_kev: f64,
        primary_table: &CrossSectionTable,
        secondary_table: Option<&CrossSectionTable>,
        excl_primary: u8,
        excl_secondary: u8,
        rng: &mut R,
    ) -> Option<(DVec3, bool)> {
        if self.density_flat.is_empty() {
            return None;
        }
        let (t_enter, t_exit) = crate::geometry::ray_box_interval(pos, dir, self.half_dims_cm)?;
        if t_exit <= t_enter {
            return None;
        }
        if t_enter > 0.0 {
            let nudge = 1.0e-9_f64.min(0.5 * (t_exit - t_enter));
            pos += dir * (t_enter + nudge);
        }

        let (mu_mass_1, mu_mass_2) = Self::mass_atten_pair(
            energy_kev,
            primary_table,
            secondary_table,
            excl_primary,
            excl_secondary,
        );
        let mu_mass_max = mu_mass_1.max(mu_mass_2);
        if mu_mass_max <= 0.0 {
            return None;
        }

        let [nk, nj, ni] = self.dims;
        let [_, mj, mi] = self.macro_dims;
        let max_steps = (nk + nj + ni).saturating_mul(64).max(16_384);

        for _ in 0..max_steps {
            let (ku, ju, iu) = self.pos_to_voxel(pos)?;
            let bk = ku >> MACRO_SHIFT;
            let bj = ju >> MACRO_SHIFT;
            let bi = iu >> MACRO_SHIFT;
            let rho_max = f64::from(self.macro_max_density[(bk * mj + bj) * mi + bi]);
            let dt_exit = self.dist_to_macro_exit(pos, dir, bk, bj, bi);

            if rho_max <= 0.0 {
                pos += dir * (dt_exit + 1.0e-7);
                continue;
            }

            let mu_maj = rho_max * mu_mass_max;
            let step = -fast_ln(rng.uniform().max(1.0e-30)) / mu_maj;
            if step >= dt_exit {
                pos += dir * (dt_exit + 1.0e-7);
                continue;
            }

            pos += dir * step;
            let (hk, hj, hi) = self.pos_to_voxel(pos)?;
            let rho = f64::from(self.density_flat[(hk * nj + hj) * ni + hi]);
            if rho > 0.0 {
                let is_bone = rho > self.bone_threshold_g_cm3;
                let mu_real = rho * if is_bone { mu_mass_2 } else { mu_mass_1 };
                if rng.uniform() * mu_maj <= mu_real {
                    return Some((pos, is_bone));
                }
            }
        }

        // Exact deterministic 3D DDA fallback if extreme density contrast exhausted Woodcock steps
        let tau_rem = self.optical_depth_to_exit(
            pos,
            dir,
            energy_kev,
            primary_table,
            secondary_table,
            excl_primary,
            excl_secondary,
        );
        if tau_rem <= 0.0 {
            return None;
        }
        let target_tau = -fast_ln(rng.uniform().max(1.0e-30));
        if target_tau >= tau_rem {
            return None;
        }
        self.step_by_optical_depth(
            pos,
            dir,
            target_tau,
            energy_kev,
            primary_table,
            secondary_table,
            excl_primary,
            excl_secondary,
        )
    }
}

/// 3D voxelized radioactive source with $O(\log N)$ CDF sampling.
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
    /// Build a CDF sampler over all finite positive-activity voxels in `activity` (`[nk, nj, ni]`).
    pub fn from_volume(activity: &Array3<f32>, voxel_size_cm: DVec3, shift_cm: DVec3) -> Self {
        let (nk, nj, ni) = activity.dim();
        let vx = if voxel_size_cm.x.is_finite() && voxel_size_cm.x > 0.0 {
            voxel_size_cm.x
        } else {
            1.0e-12
        };
        let vy = if voxel_size_cm.y.is_finite() && voxel_size_cm.y > 0.0 {
            voxel_size_cm.y
        } else {
            1.0e-12
        };
        let vz = if voxel_size_cm.z.is_finite() && voxel_size_cm.z > 0.0 {
            voxel_size_cm.z
        } else {
            1.0e-12
        };
        let voxel_size_cm = DVec3::new(vx, vy, vz);
        let half_dims_cm = DVec3::new(
            0.5 * (nk as f64) * voxel_size_cm.x,
            0.5 * (ni as f64) * voxel_size_cm.y,
            0.5 * (nj as f64) * voxel_size_cm.z,
        );
        let mut cdf = Vec::new();
        let mut coords = Vec::new();
        let mut sum = 0.0_f64;
        for ((k, j, i), &val) in activity.indexed_iter() {
            if val.is_finite() && val > 0.0 {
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

    /// Construct a `VoxelSource` directly from a `(nz, ny, nx)` `NIfTI` volume and its
    /// `[dx_cm, dy_cm, dz_cm]` (`pixdim[1..=3]`) spacing returned by `simind_io::read_nifti_f32`.
    pub fn from_nifti(
        activity: &Array3<f32>,
        nifti_spacing_cm: [f64; 3],
        shift_cm: DVec3,
    ) -> Self {
        Self::from_volume(activity, nifti_spacing_to_simind_cm(nifti_spacing_cm), shift_cm)
    }

    /// Normalized cumulative activity weights `[0, 1]` for GPU upload.
    #[inline]
    pub fn cdf(&self) -> &[f64] {
        &self.cdf
    }

    /// Voxel coordinates `[k, j, i]` matching `cdf()`.
    #[inline]
    pub fn coords(&self) -> &[[usize; 3]] {
        &self.coords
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

/// Multi-segment CT Hounsfield Unit (HU) to mass density (g/cm^3) conversion.
#[inline]
pub fn hu_to_density_g_cm3(hu: f64) -> f64 {
    if hu <= -1000.0 {
        0.0
    } else if hu < 0.0 {
        0.001_2 + (hu + 1000.0) * (1.0 - 0.001_2) / 1000.0
    } else {
        1.0 + hu * 0.000_565
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simind_core::{CrossSectionSample, XoshiroRng};

    fn make_unit_table(mu_total: f64) -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: "test".to_owned(),
            density_g_cm3: 1.0,
            effective_z: 7.42,
            fluorescence_yield: [0.0; 3],
            k_xray_energy_kev: [0.0; 6],
            k_xray_rel_prob: [0.0; 3],
            max_energy_kev: 500.0,
            is_solid_state: false,
            rel_mass: [0.0; 3],
            k_binding_energy_kev: [0.0; 3],
            x_momentum: vec![0.0, 1.0],
            scatter_functions: vec![0.0, 7.42],
            form_factors: vec![7.42, 0.0],
            photo: vec![mu_total; 400],
            compton: vec![0.0; 400],
            coherent: vec![0.0; 400],
            pair: vec![0.0; 400],
            linear_lut: vec![CrossSectionSample::new(mu_total, 0.0, 0.0, 0.0); 400],
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: vec![1.0; 401],
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }

    #[test]
    fn dda_optical_depth_matches_analytical_box() {
        // 24x24x24 volume (0.5 cm voxels => 12 cm cube), air shell + inner 8x8x8 water box (4 cm)
        let mut dens = Array3::<f32>::zeros((24, 24, 24));
        for k in 8..16 {
            for j in 8..16 {
                for i in 8..16 {
                    dens[[k, j, i]] = 1.0;
                }
            }
        }
        let vp = VoxelPhantom::new(dens, DVec3::splat(0.5), 1.17, 0.2);
        let tbl = make_unit_table(0.15);

        // Oblique ray from center (0,0,0) through the 4 cm inner cube + 4 cm air shell
        let dir = DVec3::new(0.3, -0.4, 0.866_025_4).normalize();
        let expected_d = crate::geometry::path_to_box(DVec3::ZERO, dir, DVec3::splat(2.0));
        let expected_tau = expected_d * 0.15;
        let got_tau = vp.optical_depth_to_exit(DVec3::ZERO, dir, 140.0, &tbl, None, 0, 0);
        assert!(
            (got_tau - expected_tau).abs() < 1e-6,
            "got={got_tau}, expected={expected_tau}"
        );
    }

    #[test]
    fn macro_voxel_woodcock_matches_mean_free_path() {
        // 32x32x32 uniform slab (1 cm voxels => 32 cm cube) with mu = 0.2 cm^-1
        // Expected survival probability over 16 cm along +Z is exp(-3.2) = 0.040762
        let dens = Array3::<f32>::from_elem((32, 32, 32), 1.0);
        let vp = VoxelPhantom::new(dens, DVec3::splat(1.0), 1.17, 0.2);
        let tbl = make_unit_table(0.2);
        let mut rng = XoshiroRng::from_seed_u64(12345);

        let n = 50_000;
        let mut escaped = 0usize;
        for _ in 0..n {
            if vp
                .sample_interaction_woodcock(DVec3::ZERO, DVec3::Z, 140.0, &tbl, None, 0, 0, &mut rng)
                .is_none()
            {
                escaped += 1;
            }
        }
        let got_p = (escaped as f64) / f64::from(n);
        let exp_p = (-3.2_f64).exp();
        assert!(
            (got_p - exp_p).abs() < 0.005,
            "woodcock escape prob got={got_p:.4}, expected={exp_p:.4}"
        );
    }

    enum VoxelTestRng {
        Xoshiro(XoshiroRng),
        ConstHigh,
        ConstMid,
    }
    impl SimRng for VoxelTestRng {
        fn uniform(&mut self) -> f64 {
            match self {
                Self::Xoshiro(r) => r.uniform(),
                Self::ConstHigh => 0.999_999,
                Self::ConstMid => 0.5,
            }
        }
    }

    #[test]
    fn voxel_dda_step_inverse_bone_woodcock_source_and_hu_invariants() {
        let mut rng = VoxelTestRng::Xoshiro(XoshiroRng::from_seed_u64(54321));

        // Empty 0x0x0 volume & zero-cross-section guards
        let empty_vp = VoxelPhantom::new(Array3::<f32>::zeros((0, 0, 0)), DVec3::ONE, 1.17, 0.2);
        let zero_tbl = make_unit_table(0.0);
        let mut zero_rho_tbl = make_unit_table(0.2);
        zero_rho_tbl.density_g_cm3 = 0.0;
        assert_eq!(empty_vp.optical_depth_to_exit(DVec3::ZERO, DVec3::Z, 140.0, &zero_rho_tbl, None, 0, 0), 0.0);
        assert_eq!(empty_vp.step_by_optical_depth(DVec3::ZERO, DVec3::Z, 1.0, 140.0, &zero_rho_tbl, None, 0, 0), None);
        assert_eq!(
            empty_vp.sample_interaction_woodcock(DVec3::ZERO, DVec3::Z, 140.0, &zero_rho_tbl, None, 0, 0, &mut rng),
            None
        );

        // Heterogeneous 24x24x24 volume (3x3x3 macro-voxels):
        // - outer 8-voxel macro shell is empty air (exercises 8x8x8 empty-macro-voxel skipping in all 6 directions!)
        // - inner block has soft tissue (rho=1.0) and cortical bone (rho=1.8 > 1.17)
        let mut dens = Array3::<f32>::zeros((24, 24, 24));
        for k in 8..16 {
            for j in 8..16 {
                for i in 8..16 {
                    dens[[k, j, i]] = if k >= 12 { 1.8 } else { 1.0 };
                }
            }
        }
        // Include an air pocket inside the active macro-voxel to exercise mixed zero/non-zero voxels
        dens[[10, 12, 12]] = 0.0;
        let vp = VoxelPhantom::new(dens, DVec3::splat(0.5), 1.17, 0.2);
        assert_eq!(vp.dims(), [24, 24, 24]);
        assert_eq!(vp.macro_dims(), [3, 3, 3]);
        assert_eq!(vp.density_flat().len(), 24 * 24 * 24);
        assert_eq!(vp.macro_max_density().len(), 27);
        assert_eq!(vp.density_at(DVec3::new(-100.0, 0.0, 0.0)), 0.0);
        assert_eq!(vp.density_at(DVec3::new(100.0, 0.0, 0.0)), 0.0);
        assert!((vp.density_at(DVec3::new(1.0, 0.0, 0.0)) - 1.8).abs() < 1e-6);

        let h2o_tbl = make_unit_table(0.15);
        let mut bone_tbl = make_unit_table(0.30);
        bone_tbl.density_g_cm3 = 0.0; // exercises zero-density mass-atten branch directly
        assert_eq!(
            vp.sample_interaction_woodcock(DVec3::ZERO, DVec3::Z, 140.0, &zero_tbl, None, 0, 0, &mut rng),
            None
        );

        // Fundamental inverse invariant across all 6 axis directions AND oblique rays:
        // optical_depth_to_exit(p0, dir) - optical_depth_to_exit(step(p0, dir, tau), dir) == tau!
        for (p0, dir) in [
            (DVec3::new(-5.5, 0.2, 0.2), DVec3::X),
            (DVec3::new(5.5, 0.2, 0.2), DVec3::NEG_X),
            (DVec3::new(0.2, -5.5, 0.2), DVec3::Y),
            (DVec3::new(0.2, 5.5, 0.2), DVec3::NEG_Y),
            (DVec3::new(0.2, 0.2, -5.5), DVec3::Z),
            (DVec3::new(0.2, 0.2, 5.5), DVec3::NEG_Z),
            (DVec3::new(-5.0, -5.0, -5.0), DVec3::new(1.0, 1.0, 1.0).normalize()),
            (DVec3::new(5.0, 5.0, 5.0), DVec3::new(-1.0, -1.0, -1.0).normalize()),
        ] {
            let total_tau =
                vp.optical_depth_to_exit(p0, dir, 140.0, &zero_rho_tbl, Some(&bone_tbl), 0, 0);
            assert!(total_tau > 0.2);

            for frac in [0.25, 0.75] {
                let target_tau = total_tau * frac;
                let hit = vp.step_by_optical_depth(
                    p0,
                    dir,
                    target_tau,
                    140.0,
                    &zero_rho_tbl,
                    Some(&bone_tbl),
                    0,
                    0,
                );
                assert!(hit.is_some());
                let (p_hit, _is_bone) = hit.unwrap_or((DVec3::ZERO, false));
                let rem_tau = vp.optical_depth_to_exit(
                    p_hit,
                    dir,
                    140.0,
                    &zero_rho_tbl,
                    Some(&bone_tbl),
                    0,
                    0,
                );
                assert!(
                    ((total_tau - rem_tau) - target_tau).abs() < 1e-6,
                    "inverse DDA violation: total={total_tau}, rem={rem_tau}, target={target_tau}"
                );
            }
            // Target exceeding total optical depth must escape (return None)
            assert_eq!(
                vp.step_by_optical_depth(p0, dir, total_tau + 5.0, 140.0, &h2o_tbl, Some(&bone_tbl), 0, 0),
                None
            );
        }

        // Ray passing solely through outer empty macro-voxels escapes with 0 tau and None step
        let air_pos = DVec3::new(-5.0, -5.0, 0.0);
        assert_eq!(vp.optical_depth_to_exit(air_pos, DVec3::Z, 140.0, &h2o_tbl, None, 0, 0), 0.0);
        assert_eq!(vp.step_by_optical_depth(air_pos, DVec3::Z, 0.1, 140.0, &h2o_tbl, None, 0, 0), None);
        assert_eq!(vp.step_by_optical_depth(DVec3::new(99.0, 0.0, 0.0), DVec3::Z, 0.1, 140.0, &h2o_tbl, None, 0, 0), None);

        // Woodcock tracking through empty macro-voxels + bone/tissue + 4096-step fictitious collision guard
        let mut saw_bone = false;
        let mut saw_tissue = false;
        for _ in 0..400 {
            if let Some((_, is_b)) = vp.sample_interaction_woodcock(
                DVec3::new(-5.5, 0.1, 0.1),
                DVec3::X,
                140.0,
                &h2o_tbl,
                Some(&bone_tbl),
                0,
                0,
                &mut rng,
            ) {
                if is_b {
                    saw_bone = true;
                } else {
                    saw_tissue = true;
                }
            }
        }
        assert!(saw_bone && saw_tissue);

        // High-contrast macro-voxel with tiny step and rejected fictitious collisions hits 4096 cap cleanly,
        // and boundary-flush volume exercises active-voxel boundary exit + positive-density secondary table
        let mut contrast = Array3::<f32>::from_elem((4, 4, 4), 1.0e-4);
        contrast[[2, 2, 2]] = 0.0;
        contrast[[3, 3, 3]] = 1.0e5;
        let vp_c = VoxelPhantom::new(contrast, DVec3::splat(1.0), 2.0, 0.2);
        assert!(vp_c.optical_depth_to_exit(DVec3::ZERO, DVec3::Z, 140.0, &h2o_tbl, Some(&h2o_tbl), 0, 0) > 0.0);
        assert_eq!(vp_c.step_by_optical_depth(DVec3::ZERO, DVec3::Z, 1.0e9, 140.0, &h2o_tbl, Some(&h2o_tbl), 0, 0), None);
        // Exterior missing ray pointing away in +Y and forward in +Z exercises out-of-grid index termination guard
        let ext_pos = DVec3::new(0.0, 5.0, 0.0);
        let ext_dir = DVec3::new(0.0, 0.5, 0.866_025_4).normalize();
        assert_eq!(vp_c.optical_depth_to_exit(ext_pos, ext_dir, 140.0, &h2o_tbl, None, 0, 0), 0.0);
        assert_eq!(vp_c.step_by_optical_depth(ext_pos, ext_dir, 1.0, 140.0, &h2o_tbl, None, 0, 0), None);
        // Exterior ray PARALLEL to the out-of-bounds face (pos=(0, 5, 0), dir=+Z) MUST also return 0.0 / None!
        assert_eq!(vp_c.optical_depth_to_exit(ext_pos, DVec3::Z, 140.0, &h2o_tbl, None, 0, 0), 0.0);
        assert_eq!(vp_c.step_by_optical_depth(ext_pos, DVec3::Z, 1.0e-6, 140.0, &h2o_tbl, None, 0, 0), None);
        // Exterior ray ENTERING the voxel phantom (transmission ray from z=-10 along +Z through 4 cm slab) integrates full chord!
        let tr_tau = vp_c.optical_depth_to_exit(DVec3::new(0.2, 0.2, -10.0), DVec3::Z, 140.0, &h2o_tbl, None, 0, 0);
        assert!(tr_tau > 0.0, "exterior ray entering voxel phantom had zero optical depth");
        let _ = vp_c.sample_interaction_woodcock(
            DVec3::new(0.5, 0.5, -1.9),
            DVec3::Z,
            140.0,
            &h2o_tbl,
            None,
            0,
            0,
            &mut rng,
        );
        // High-contrast fallback: after Woodcock step cap, exact 3D DDA fallback interacts when
        // -ln(u) < tau_rem (ConstHigh: 1e-6 < 5.25e-5 -> x = -1.5 + 1e-6 / 1.5e-5 = -1.433333)
        // and escapes cleanly when -ln(u) >= tau_rem (ConstMid: 0.693 > 5.25e-5 -> None).
        let hit_high = vp_c.sample_interaction_woodcock(
            DVec3::new(-1.5, -1.5, -1.5),
            DVec3::X,
            140.0,
            &h2o_tbl,
            None,
            0,
            0,
            &mut VoxelTestRng::ConstHigh,
        );
        assert!(hit_high.is_some());
        if let Some((hp, is_b)) = hit_high {
            assert!((hp.x - (-1.433_333_3)).abs() < 1e-4 && !is_b);
        }
        assert_eq!(
            vp_c.sample_interaction_woodcock(
                DVec3::new(-1.5, -1.5, -1.5),
                DVec3::X,
                140.0,
                &h2o_tbl,
                None,
                0,
                0,
                &mut VoxelTestRng::ConstMid,
            ),
            None
        );

        // VoxelSource: empty volume fallback + weighted CDF sampling invariant
        let shift = DVec3::new(1.0, 2.0, 3.0);
        let empty_vs = VoxelSource::from_volume(&Array3::<f32>::zeros((2, 2, 2)), DVec3::ONE, shift);
        assert_eq!(empty_vs.cdf().len(), 0);
        assert_eq!(empty_vs.coords().len(), 0);
        assert_eq!(empty_vs.sample_position(&mut rng), shift);

        let mut act = Array3::<f32>::zeros((2, 2, 2));
        act[[0, 0, 0]] = 1.0;
        act[[1, 1, 1]] = 3.0;
        let vs = VoxelSource::from_volume(&act, DVec3::ONE, DVec3::ZERO);
        assert_eq!(vs.cdf().len(), 2);
        assert_eq!(vs.coords().len(), 2);
        let mut pos_octant = 0usize;
        for _ in 0..2000 {
            let p = vs.sample_position(&mut rng);
            if p.x > 0.0 && p.y > 0.0 && p.z > 0.0 {
                pos_octant += 1;
            }
        }
        assert!(((pos_octant as f64) / 2000.0 - 0.75).abs() < 0.03);

        // HU -> mass density monotonicity and calibration landmarks (-1000 air, 0 water, +1000 bone)
        assert_eq!(hu_to_density_g_cm3(-1200.0), 0.0);
        assert_eq!(hu_to_density_g_cm3(-1000.0), 0.0);
        assert!((hu_to_density_g_cm3(-500.0) - 0.5006).abs() < 1e-4);
        assert!((hu_to_density_g_cm3(0.0) - 1.0).abs() < 1e-12);
        assert!((hu_to_density_g_cm3(1000.0) - 1.565).abs() < 1e-6);
        assert!(hu_to_density_g_cm3(-900.0) < hu_to_density_g_cm3(-100.0));
        assert!(hu_to_density_g_cm3(-100.0) < hu_to_density_g_cm3(200.0));

        // Anisotropic NIfTI spacing mapping: (nz=100, ny=512, nx=256) @ [dx=0.1, dy=0.2, dz=0.5] cm
        // -> full extent X = 100 * 0.5 = 50 cm (half = 25), Y = 256 * 0.1 = 25.6 cm (half = 12.8), Z = 512 * 0.2 = 102.4 cm (half = 51.2)
        let aniso_vol = Array3::<f32>::from_elem((10, 30, 20), 1.0);
        let vp_aniso = VoxelPhantom::from_nifti(aniso_vol.clone(), [0.1, 0.2, 0.5], 1.17, 0.05);
        assert!((vp_aniso.half_dims_cm.x - 2.5).abs() < 1e-12);
        assert!((vp_aniso.half_dims_cm.y - 1.0).abs() < 1e-12);
        assert!((vp_aniso.half_dims_cm.z - 3.0).abs() < 1e-12);
        let vs_aniso = VoxelSource::from_nifti(&aniso_vol, [0.1, 0.2, 0.5], DVec3::ZERO);
        assert_eq!(vs_aniso.half_dims_cm, vp_aniso.half_dims_cm);

        // Exterior incoming ray into sample_interaction_woodcock & NaN/+Inf voxel sanitization
        let mut noisy = Array3::<f32>::from_elem((4, 4, 4), 50.0);
        noisy[[0, 0, 0]] = f32::INFINITY;
        noisy[[0, 0, 1]] = f32::NAN;
        let vp_ext = VoxelPhantom::new(noisy.clone(), DVec3::ONE, 1.17, 0.05);
        let hit_ext = vp_ext.sample_interaction_woodcock(
            DVec3::new(0.2, 0.2, -10.0),
            DVec3::Z,
            140.0,
            &h2o_tbl,
            None,
            0,
            0,
            &mut rng,
        );
        assert!(hit_ext.is_some(), "exterior incoming ray must enter and interact in Woodcock tracker");
        let vs_clean = VoxelSource::from_volume(&noisy, DVec3::ONE, DVec3::ZERO);
        assert!(vs_clean.cdf().iter().all(|v| v.is_finite()));
    }
}
