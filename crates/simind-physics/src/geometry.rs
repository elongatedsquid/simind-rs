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
            // Degree-5/6 Taylor approximation: remainder < 1.2e-8 for theta <= 0.25 (avoids libm sincos)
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
    // Use `u^2 + v^2` rather than `1 - w^2` to avoid catastrophic f32 cancellation near |w| ~ 1
    let perp_sq = u * u + v * v;
    if perp_sq > 1.0e-20_f32 {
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
    // Use `u^2 + v^2` rather than `1 - w^2` to avoid catastrophic cancellation near |w| ~ 1
    let perp_sq = u * u + v * v;

    if perp_sq > 1.0e-30 {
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
    if half_dims.x <= 0.0 || half_dims.y <= 0.0 || half_dims.z <= 0.0 {
        return 0.0;
    }
    let p = pos / half_dims;
    let d = dir / half_dims;
    let a = d.length_squared();
    let b = p.dot(d);
    let c = p.length_squared() - 1.0;
    if c > 1.0e-12 || a <= 0.0 {
        return 0.0;
    }
    let disc = (b * b - a * c).max(0.0);
    ((-b + disc.sqrt()) / a).max(0.0)
}

/// Ray-box intersection interval `(t_enter, t_exit)` (`t_exit > t_enter >= 0.0`) for an axis-aligned
/// rectangular box `[-half_dims, +half_dims]`, handling both interior (`t_enter == 0.0`) and exterior rays.
#[inline]
pub fn ray_box_interval(pos: DVec3, dir: DVec3, half_dims: DVec3) -> Option<(f64, f64)> {
    if half_dims.x <= 0.0 || half_dims.y <= 0.0 || half_dims.z <= 0.0 {
        return None;
    }
    let mut t_enter = 0.0_f64;
    let mut t_exit = f64::INFINITY;
    for axis in 0..3 {
        let p = pos[axis];
        let d = dir[axis];
        let h = half_dims[axis];
        if d.abs() <= 1.0e-15 {
            if p.abs() > h {
                return None;
            }
        } else {
            let inv_d = d.recip();
            let t1 = (-h - p) * inv_d;
            let t2 = (h - p) * inv_d;
            let (ta, tb) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
            t_enter = t_enter.max(ta);
            t_exit = t_exit.min(tb);
            if t_exit <= t_enter {
                return None;
            }
        }
    }
    if t_exit.is_finite() && t_exit > t_enter {
        Some((t_enter, t_exit))
    } else {
        None
    }
}

/// Distance from an interior point `pos` along unit ray `dir` to the surface of an axis-aligned
/// rectangular box `[-half_dims, +half_dims]` (`rcpath_`). Returns `0.0` if `pos` is outside.
#[inline]
pub fn path_to_box(pos: DVec3, dir: DVec3, half_dims: DVec3) -> f64 {
    if half_dims.x <= 0.0
        || half_dims.y <= 0.0
        || half_dims.z <= 0.0
        || pos.x.abs() > half_dims.x
        || pos.y.abs() > half_dims.y
        || pos.z.abs() > half_dims.z
    {
        return 0.0;
    }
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
            if t <= 0.0 {
                return 0.0;
            }
            if t < t_min {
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
    if half_dims.x <= 0.0 || half_dims.y <= 0.0 || half_dims.z <= 0.0 {
        return 0.0;
    }
    let py = pos.y / half_dims.y;
    let pz = pos.z / half_dims.z;
    let c = py * py + pz * pz - 1.0;
    if pos.x.abs() > half_dims.x + 1.0e-12 || c > 1.0e-12 {
        return 0.0;
    }
    let dy = dir.y / half_dims.y;
    let dz = dir.z / half_dims.z;

    let a = dy * dy + dz * dz;
    let mut t = if a > 1.0e-24 {
        let b = py * dy + pz * dz;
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
    let c = py * py + pz * pz - 1.0_f32;
    if half_x <= 0.0_f32 || pos.x.abs() > half_x + 1.0e-5_f32 || c > 1.0e-5_f32 {
        return 0.0_f32;
    }
    let dy = dir.y * inv_half_y;
    let dz = dir.z * inv_half_z;

    let a = dy * dy + dz * dz;
    let mut t = if a > 1.0e-12_f32 {
        let b = py * dy + pz * dz;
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
/// (axis along Z: `|z| <= half_dims.z`, cross-section `(x/a)^2 + (y/b)^2 <= 1`, matching `phpath_` `iphant == 3`).
#[inline]
pub fn path_to_vert_cylinder(pos: DVec3, dir: DVec3, half_dims: DVec3) -> f64 {
    let p_swapped = DVec3::new(pos.z, pos.x, pos.y);
    let d_swapped = DVec3::new(dir.z, dir.x, dir.y);
    let h_swapped = DVec3::new(half_dims.z, half_dims.x, half_dims.y);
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

    #[test]
    fn isotropic_cone_polar_rotation_and_surface_intersection_invariants() {
        use simind_core::XoshiroRng;
        let mut rng = XoshiroRng::from_seed_u64(2025);

        // Isotropic f64 & f32 preserve unit norm and zero mean
        let mut mean64 = DVec3::ZERO;
        let mut mean32 = Vec3::ZERO;
        for _ in 0..2000 {
            let d = sample_isotropic(&mut rng);
            let df = sample_isotropic_f32(&mut rng);
            assert!((d.length() - 1.0).abs() < 1e-4);
            assert!((df.length() - 1.0).abs() < 1e-4);
            mean64 += d;
            mean32 += df;
        }
        assert!((mean64 / 2000.0).length() < 0.06);
        assert!((mean32 / 2000.0).length() < 0.06);

        // Cone importance-sampling invariant: E[weight] == 0.5 * (1 - cos(theta_max)) for both modes
        // and both small (<= 0.25 rad) and wide (> 0.25 rad) acceptance cones
        for theta_max in [0.12_f64, 0.80] {
            let exact_omega_frac = 0.5 * (1.0 - theta_max.cos());
            for linear in [true, false] {
                let mut w_sum = 0.0;
                for _ in 0..8000 {
                    let (dir, w) = sample_cone_direction(&mut rng, theta_max, linear);
                    assert!((dir.length() - 1.0).abs() < 1e-4);
                    assert!(dir.z >= theta_max.cos() - 1e-6);
                    w_sum += w;
                }
                let mean_w = w_sum / 8000.0;
                assert!((mean_w - exact_omega_frac).abs() < 0.005);
            }
        }

        // Polar singularity & near-axial (u = 2e-4, |w| ~ 1 - 2e-8) rotations in f64 & f32
        let near_z64 = DVec3::new(2.0e-4, -1.5e-4, 1.0).normalize();
        let near_z32 = Vec3::new(2.0e-4, -1.5e-4, 1.0).normalize();
        for (d64, d32) in [
            (DVec3::Z, Vec3::Z),
            (DVec3::NEG_Z, Vec3::NEG_Z),
            (near_z64, near_z32),
            (DVec3::new(0.6, 0.8, 0.0), Vec3::new(0.6, 0.8, 0.0)),
        ] {
            let r64 = rotate_direction_trig(d64, 0.5, 0.6, 0.8);
            let r32 = rotate_direction_trig_f32(d32, 0.5, 0.6, 0.8);
            assert!((r64.length() - 1.0).abs() < 1e-12);
            assert!((r64.dot(d64) - 0.5).abs() < 1e-12);
            assert!((r32.length() - 1.0).abs() < 1e-5);
            assert!((r32.dot(d32) - 0.5).abs() < 1e-5);
        }

        // Zero-direction ray safety (a <= 0 or non-finite t -> 0.0)
        let h = DVec3::new(4.0, 5.0, 6.0);
        assert_eq!(path_to_ellipsoid(DVec3::ZERO, DVec3::ZERO, h), 0.0);
        assert_eq!(path_to_box(DVec3::ZERO, DVec3::ZERO, h), 0.0);
        assert_eq!(path_to_horiz_cylinder(DVec3::ZERO, DVec3::ZERO, h), 0.0);
        assert_eq!(path_to_horiz_cylinder_f32(Vec3::ZERO, Vec3::ZERO, 4.0, 0.2, 1.0 / 6.0), 0.0);

        // Exact boundary-hit invariant for ellipsoid, box, horizontal cylinder (f64 & f32, +X/-X caps), and vertical cylinder
        for dir in [
            DVec3::X,
            DVec3::NEG_X,
            DVec3::Y,
            DVec3::NEG_Y,
            DVec3::new(0.5, -0.4, 0.768_114_57).normalize(),
            DVec3::new(-0.98, 0.1, 0.170_293_86).normalize(),
        ] {
            let p0 = DVec3::new(0.5, -0.5, 0.5);
            let te = path_to_ellipsoid(p0, dir, h);
            let pe = (p0 + dir * te) / h;
            assert!((pe.length() - 1.0).abs() < 1e-11);

            let tb = path_to_box(p0, dir, h);
            let pb = ((p0 + dir * tb) / h).abs();
            assert!((pb.max_element() - 1.0).abs() < 1e-11);

            let th = path_to_horiz_cylinder(p0, dir, h);
            let ph = p0 + dir * th;
            let on_cap = (ph.x.abs() - h.x).abs() < 1e-11;
            let on_wall = ((ph.y / h.y).powi(2) + (ph.z / h.z).powi(2) - 1.0).abs() < 1e-11;
            assert!(on_cap || on_wall);

            let tf = path_to_horiz_cylinder_f32(
                p0.as_vec3(),
                dir.as_vec3(),
                h.x as f32,
                (1.0 / h.y) as f32,
                (1.0 / h.z) as f32,
            );
            assert!((f64::from(tf) - th).abs() < 1e-4);

            let tv = path_to_vert_cylinder(p0, dir, h);
            let pv = p0 + dir * tv;
            let v_cap = (pv.z.abs() - h.z).abs() < 1e-11;
            let v_wall = ((pv.x / h.x).powi(2) + (pv.y / h.y).powi(2) - 1.0).abs() < 1e-11;
            assert!(v_cap || v_wall);
        }

        // Exterior rays & zero-dimension guards across all 4 path solvers
        assert_eq!(path_to_box(DVec3::new(0.0, 10.0, 0.0), DVec3::Z, h), 0.0);
        assert_eq!(path_to_box(DVec3::new(4.01, 0.0, 0.0), DVec3::X, h), 0.0);
        assert_eq!(path_to_ellipsoid(DVec3::new(0.0, 10.0, -20.0), DVec3::Z, h), 0.0);
        assert_eq!(path_to_horiz_cylinder(DVec3::new(0.0, 10.0, -20.0), DVec3::Z, h), 0.0);
        assert_eq!(path_to_horiz_cylinder(DVec3::new(5.0, 0.0, 0.0), DVec3::NEG_X, h), 0.0);
        assert_eq!(path_to_vert_cylinder(DVec3::new(10.0, 0.0, -20.0), DVec3::Z, h), 0.0);
        assert_eq!(path_to_vert_cylinder(DVec3::ZERO, DVec3::Z, DVec3::ZERO), 0.0);
    }
}
