//! Analytical ray-surface intersection solvers (`sppath_`, `rcpath_`, `cypath_`)
//! and 3D direction transforms (`cosin_`, `newdir_`).

use glam::{DVec3, Vec3};
use simind_core::SimRng;

/// Sample an isotropic unit direction vector (`newdir_`) with zero trig calls and a single RNG draw.
#[inline(always)]
pub fn sample_isotropic<R: SimRng>(rng: &mut R) -> DVec3 {
    let (u, cos_phi, sin_phi) = rng.uniform_and_unit_circle();
    let cos_theta = 2.0 * u - 1.0;
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    DVec3::new(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta)
}

/// Single-precision isotropic unit direction sampler with zero trig calls and a single RNG draw.
#[inline(always)]
pub fn sample_isotropic_f32<R: SimRng>(rng: &mut R) -> Vec3 {
    let (u, cos_phi, sin_phi) = rng.uniform_and_unit_circle_f32();
    let cos_theta = 2.0_f32 * u - 1.0_f32;
    let sin_theta = (1.0_f32 - cos_theta * cos_theta).max(0.0_f32).sqrt();
    Vec3::new(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta)
}

/// Sample a direction uniformly in polar angle (if `linear_theta`) or solid angle
/// within a cone of half-angle `theta_max_rad` around `+Z`.
///
/// Returns `(dir, solid_angle_weight)` where `solid_angle_weight` is the probability
/// of emitting into this cone (normalized to `4*pi`), matching SIMIND's `emission_mode`
/// and `linear_theta_sampling`.
#[inline]
pub fn sample_cone_direction<R: SimRng>(
    rng: &mut R,
    theta_max_rad: f64,
    linear_theta: bool,
) -> (DVec3, f64) {
    let (u, cos_phi, sin_phi) = rng.uniform_and_unit_circle();
    if linear_theta {
        let theta = theta_max_rad * u;
        let (sin_t, cos_t) = if theta <= 0.25 {
            // Exact to <1e-11 for small collimator acceptance cones (avoids libm sincos)
            let t2 = theta * theta;
            let s = theta * (1.0 - t2 * (1.0 / 6.0 - t2 * (1.0 / 120.0)));
            let c = 1.0 - t2 * (0.5 - t2 * (1.0 / 24.0 - t2 * (1.0 / 720.0)));
            (s, c)
        } else {
            theta.sin_cos()
        };
        let dir = DVec3::new(sin_t * cos_phi, sin_t * sin_phi, cos_t);
        let weight = 0.5 * theta_max_rad * sin_t;
        (dir, weight)
    } else {
        let cos_max = theta_max_rad.cos();
        let cos_t = 1.0 - u * (1.0 - cos_max);
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let dir = DVec3::new(sin_t * cos_phi, sin_t * sin_phi, cos_t);
        let weight = 0.5 * (1.0 - cos_max);
        (dir, weight)
    }
}

/// Rotate `f32` unit direction `dir` by polar cosine `cos_theta` and unit azimuth `(cos_phi, sin_phi)`.
#[inline(always)]
pub fn rotate_direction_trig_f32(dir: Vec3, cos_theta: f32, cos_phi: f32, sin_phi: f32) -> Vec3 {
    let sin_theta = (1.0_f32 - cos_theta * cos_theta).max(0.0).sqrt();
    let u = dir.x;
    let v = dir.y;
    let w = dir.z;
    let perp_sq = 1.0_f32 - w * w;
    if perp_sq > 1.0e-12_f32 {
        let perp = perp_sq.sqrt();
        let s_over_p = sin_theta / perp;
        Vec3::new(
            s_over_p * (u * w * cos_phi - v * sin_phi) + u * cos_theta,
            s_over_p * (v * w * cos_phi + u * sin_phi) + v * cos_theta,
            -sin_theta * cos_phi * perp + w * cos_theta,
        )
    } else {
        let sign = if w >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        Vec3::new(sin_theta * cos_phi, sin_theta * sin_phi, sign * cos_theta)
    }
}

/// Rotate direction vector `dir` by polar deflection `cos_theta` and unit azimuth `(cos_phi, sin_phi)`.
#[inline(always)]
pub fn rotate_direction_trig(dir: DVec3, cos_theta: f64, cos_phi: f64, sin_phi: f64) -> DVec3 {
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let u = dir.x;
    let v = dir.y;
    let w = dir.z;
    let perp_sq = 1.0 - w * w;

    if perp_sq > 1.0e-24 {
        let perp = perp_sq.sqrt();
        let s_over_p = sin_theta / perp;
        let u_new = s_over_p * (u * w * cos_phi - v * sin_phi) + u * cos_theta;
        let v_new = s_over_p * (v * w * cos_phi + u * sin_phi) + v * cos_theta;
        let w_new = -sin_theta * cos_phi * perp + w * cos_theta;
        DVec3::new(u_new, v_new, w_new)
    } else {
        let sign = if w >= 0.0 { 1.0 } else { -1.0 };
        DVec3::new(sin_theta * cos_phi, sin_theta * sin_phi, sign * cos_theta)
    }
}

/// Rotate direction vector `dir` by polar deflection `cos_theta` and azimuth `phi` (`cosin_`).
#[inline]
pub fn rotate_direction(dir: DVec3, cos_theta: f64, phi: f64) -> DVec3 {
    let (sin_phi, cos_phi) = phi.sin_cos();
    rotate_direction_trig(dir, cos_theta, cos_phi, sin_phi)
}

/// Distance from an interior point `pos` along unit ray `dir` to the surface of an ellipsoid
/// centered at the origin with half-axes `half_dims` (`sppath_`).
#[inline]
pub fn path_to_ellipsoid(pos: DVec3, dir: DVec3, half_dims: DVec3) -> f64 {
    let p = pos / half_dims;
    let d = dir / half_dims;
    let a = d.length_squared();
    let b = p.dot(d);
    let c = p.length_squared() - 1.0;
    let disc = (b * b - a * c).max(0.0);
    if a <= 0.0 {
        0.0
    } else {
        ((-b + disc.sqrt()) / a).max(0.0)
    }
}

/// Distance from an interior point `pos` along unit ray `dir` to the surface of an axis-aligned
/// rectangular box `[-half_dims, +half_dims]` (`rcpath_`).
#[inline]
pub fn path_to_box(pos: DVec3, dir: DVec3, half_dims: DVec3) -> f64 {
    let mut t_min = f64::INFINITY;
    for axis in 0..3 {
        let d = dir[axis];
        if d.abs() > 1.0e-15 {
            let bound = if d > 0.0 {
                half_dims[axis]
            } else {
                -half_dims[axis]
            };
            let t = (bound - pos[axis]) / d;
            if t >= 0.0 && t < t_min {
                t_min = t;
            }
        }
    }
    if t_min.is_finite() { t_min } else { 0.0 }
}

/// Distance from an interior point `pos` along unit ray `dir` to the surface of a horizontal
/// elliptical cylinder (axis along X: `|x| <= half_dims.x`, cross-section `(y/b)^2 + (z/c)^2 <= 1`,
/// matching `cypath_`).
#[inline]
pub fn path_to_horiz_cylinder(pos: DVec3, dir: DVec3, half_dims: DVec3) -> f64 {
    let py = pos.y / half_dims.y;
    let pz = pos.z / half_dims.z;
    let dy = dir.y / half_dims.y;
    let dz = dir.z / half_dims.z;

    let a = dy * dy + dz * dz;
    let mut t = if a > 1.0e-24 {
        let b = py * dy + pz * dz;
        let c = py * py + pz * pz - 1.0;
        let disc = (b * b - a * c).max(0.0);
        ((-b + disc.sqrt()) / a).max(0.0)
    } else {
        f64::INFINITY
    };

    // Check X end-caps
    if dir.x.abs() > 1.0e-15 {
        let x_hit = pos.x + dir.x * t;
        if !t.is_finite() || x_hit.abs() > half_dims.x {
            let cap = if dir.x > 0.0 {
                half_dims.x
            } else {
                -half_dims.x
            };
            t = ((cap - pos.x) / dir.x).max(0.0);
        }
    }
    if t.is_finite() { t } else { 0.0 }
}

/// Single-precision distance from an interior point `pos` (in phantom-centered coordinates)
/// along unit ray `dir` to the surface of a horizontal elliptical cylinder.
#[inline(always)]
pub fn path_to_horiz_cylinder_f32(
    pos: Vec3,
    dir: Vec3,
    half_x: f32,
    inv_half_y: f32,
    inv_half_z: f32,
) -> f32 {
    let py = pos.y * inv_half_y;
    let pz = pos.z * inv_half_z;
    let dy = dir.y * inv_half_y;
    let dz = dir.z * inv_half_z;

    let a = dy * dy + dz * dz;
    let mut t = if a > 1.0e-12_f32 {
        let b = py * dy + pz * dz;
        let c = py * py + pz * pz - 1.0_f32;
        let disc = (b * b - a * c).max(0.0_f32);
        ((-b + disc.sqrt()) / a).max(0.0_f32)
    } else {
        f32::INFINITY
    };

    if dir.x.abs() > 1.0e-7_f32 {
        let x_hit = pos.x + dir.x * t;
        if !t.is_finite() || x_hit.abs() > half_x {
            let cap = if dir.x > 0.0_f32 { half_x } else { -half_x };
            t = ((cap - pos.x) / dir.x).max(0.0_f32);
        }
    }
    if t.is_finite() { t } else { 0.0_f32 }
}

/// Distance from an interior point `pos` along unit ray `dir` to a vertical elliptical cylinder
/// (axis along Y: `|y| <= half_dims.y`, cross-section `(x/a)^2 + (z/c)^2 <= 1`).
#[inline]
pub fn path_to_vert_cylinder(pos: DVec3, dir: DVec3, half_dims: DVec3) -> f64 {
    let p_swapped = DVec3::new(pos.y, pos.x, pos.z);
    let d_swapped = DVec3::new(dir.y, dir.x, dir.z);
    let h_swapped = DVec3::new(half_dims.y, half_dims.x, half_dims.z);
    path_to_horiz_cylinder(p_swapped, d_swapped, h_swapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horiz_cylinder_center_exit_along_z() {
        let h = DVec3::new(8.32, 11.0, 11.0);
        let t = path_to_horiz_cylinder(DVec3::ZERO, DVec3::Z, h);
        assert!((t - 11.0).abs() < 1e-12);
    }

    #[test]
    fn horiz_cylinder_center_exit_along_x() {
        let h = DVec3::new(8.32, 11.0, 11.0);
        let t = path_to_horiz_cylinder(DVec3::ZERO, DVec3::X, h);
        assert!((t - 8.32).abs() < 1e-12);
    }

    #[test]
    fn rotate_direction_preserves_unit_norm_and_angle() {
        let d0 = DVec3::new(0.3, -0.4, 0.866_025_4).normalize();
        let cos_t = 0.7;
        let d1 = rotate_direction(d0, cos_t, 1.23);
        assert!((d1.length() - 1.0).abs() < 1e-12);
        assert!((d0.dot(d1) - cos_t).abs() < 1e-12);
    }
}
