//! Photon-matter interaction physics: Compton (`compton_`), Rayleigh (`rayleigh_`),
//! forced-scatter weights (`w_scattering_`), pair production (`parbil_`), and K-X-rays (`sample_xrays_`).

use crate::geometry::sample_isotropic;
use glam::DVec3;
use simind_core::{CrossSectionSample, CrossSectionTable, InteractionKind, SimRng};
use std::f64::consts::PI;
use std::sync::LazyLock;

/// Precomputed `0.5 * r_e^2 * (4 * PI / sigma_KN(E))` lookup table on a 0.5 keV grid (0..=3023.5 keV)
/// to eliminate `ln(1 + 2*alpha)` and constant multiplications inside `forced_compton_weight`.
static KN_INV_4PI_LUT: LazyLock<Vec<f64>> = LazyLock::new(|| {
    (0..6048)
        .map(|i| {
            let e = f64::from(i) * 0.5;
            let alpha = e.max(0.05) / ELECTRON_REST_MASS_KEV;
            0.5 * R_E_SQ_CM2 * (4.0 * PI / total_klein_nishina_cm2(alpha))
        })
        .collect()
});

/// Pre-dereference the `KN_INV_4PI_LUT` slice once outside hot loops to avoid `LazyLock` checks.
#[inline]
pub fn kn_inv_4pi_lut() -> &'static [f64] {
    &KN_INV_4PI_LUT
}

/// Pre-dereference the 2D `KN_INV_CDF_LUT` slice once outside hot loops to avoid `LazyLock` checks.
#[inline]
pub fn kn_inv_cdf_lut() -> &'static [f32] {
    &KN_INV_CDF_LUT
}

const KN_CDF_NE: usize = 128;
const KN_CDF_NU: usize = 256;
const KN_CDF_ROW_STRIDE: usize = KN_CDF_NU + 1;
const KN_CDF_EMAX_KEV: f64 = 3200.0;
const KN_CDF_SQRT_EMAX: f64 = 56.568_542_494_923_804; // sqrt(3200.0)
const KN_CDF_INV_SQRT_EMAX_SCALE: f64 = (KN_CDF_NE as f64) / KN_CDF_SQRT_EMAX;

/// Precomputed 2D inverse-CDF `cos_theta(sqrt(E), u)` table for branchless Klein-Nishina sampling.
/// Size: `129 * 257 * 4 B` (~132 KB); for any single photon energy only 2 rows (2 KB) stay in L1d.
static KN_INV_CDF_LUT: LazyLock<Vec<f32>> = LazyLock::new(|| {
    const FINE_N: usize = 4096;
    let mut table = vec![0.0_f32; (KN_CDF_NE + 1) * KN_CDF_ROW_STRIDE];
    let mut cdf = vec![0.0_f64; FINE_N + 1];
    let dc = 2.0 / (FINE_N as f64);

    for ie in 0..=KN_CDF_NE {
        let se = (ie as f64) * (KN_CDF_SQRT_EMAX / (KN_CDF_NE as f64));
        let e_kev = (se * se).max(1.0e-4);
        let alpha = e_kev / ELECTRON_REST_MASS_KEV;

        let kn_pdf = |c: f64| -> f64 {
            let eps = 1.0 / (1.0 + alpha * (1.0 - c));
            let sin2 = (1.0 - c * c).max(0.0);
            eps * eps * (eps + eps.recip() - sin2)
        };

        cdf[0] = 0.0;
        let mut prev_p = kn_pdf(-1.0);
        for k in 1..=FINE_N {
            let c = -1.0 + (k as f64) * dc;
            let p = kn_pdf(c);
            cdf[k] = cdf[k - 1] + f64::midpoint(prev_p, p) * dc;
            prev_p = p;
        }
        let inv_total = cdf[FINE_N].recip();
        for v in &mut cdf {
            *v *= inv_total;
        }
        cdf[FINE_N] = 1.0;

        let row = &mut table[ie * KN_CDF_ROW_STRIDE..(ie + 1) * KN_CDF_ROW_STRIDE];
        row[0] = -1.0;
        row[KN_CDF_NU] = 1.0;
        let mut k = 0usize;
        for (iu, slot) in row.iter_mut().enumerate().take(KN_CDF_NU).skip(1) {
            let target = (iu as f64) / (KN_CDF_NU as f64);
            while k + 1 < FINE_N && cdf[k + 1] < target {
                k += 1;
            }
            let denom = (cdf[k + 1] - cdf[k]).max(1.0e-30);
            let frac = ((target - cdf[k]) / denom).clamp(0.0, 1.0);
            let c = -1.0 + ((k as f64) + frac) * dc;
            *slot = c.clamp(-1.0, 1.0) as f32;
        }
    }
    table
});

/// Branchless Klein-Nishina `cos_theta` sample via bilinear interpolation of `lut`.
#[inline(always)]
fn sample_kn_cos_from_slice(lut: &[f32], energy_kev: f64, u: f64) -> f64 {
    let se = (energy_kev.max(0.0).sqrt() * KN_CDF_INV_SQRT_EMAX_SCALE).min(KN_CDF_NE as f64);
    let ie = (se as usize).min(KN_CDF_NE - 1);
    let fe = se - (ie as f64);

    let su = u.clamp(0.0, 1.0) * (KN_CDF_NU as f64);
    let iu = (su as usize).min(KN_CDF_NU - 1);
    let fu = su - (iu as f64);

    let r0 = ie * KN_CDF_ROW_STRIDE + iu;
    let r1 = r0 + KN_CDF_ROW_STRIDE;
    let c00 = f64::from(lut[r0]);
    let c01 = f64::from(lut[r0 + 1]);
    let c10 = f64::from(lut[r1]);
    let c11 = f64::from(lut[r1 + 1]);

    let c0 = c00 + fu * (c01 - c00);
    let c1 = c10 + fu * (c11 - c10);
    (c0 + fe * (c1 - c0)).clamp(-1.0, 1.0)
}

/// Branchless Klein-Nishina `cos_theta` sample via bilinear interpolation of `KN_INV_CDF_LUT`.
#[inline(always)]
fn sample_kn_cos_lut(energy_kev: f64, u: f64) -> f64 {
    sample_kn_cos_from_slice(&KN_INV_CDF_LUT, energy_kev, u)
}

/// Electron rest mass energy (`m_e * c^2`) in keV.
pub const ELECTRON_REST_MASS_KEV: f64 = 510.998_95;

/// Classical electron radius squared (`r_e^2`) in cm^2 (for Klein-Nishina).
const R_E_SQ_CM2: f64 = 7.940_787_7e-26;

/// Conversion factor from `E(keV) * sin(theta/2)` to momentum transfer `x` in Angstrom^-1:
/// $x = \frac{\sin(\theta/2)}{\lambda(\text{\AA})} = \frac{E(\text{keV}) \sin(\theta/2)}{12.39841984}$.
const HC_KEV_ANGSTROM: f64 = 12.398_419_84;

/// Sample which interaction occurs given material cross-sections (`tsnitt_` ratios).
#[inline]
pub fn sample_interaction<R: SimRng>(cs: CrossSectionSample, rng: &mut R) -> InteractionKind {
    if cs.total <= 0.0 {
        return InteractionKind::Photoelectric;
    }
    let r = rng.uniform() * cs.total;
    if r < cs.photo {
        InteractionKind::Photoelectric
    } else if r < cs.photo + cs.compton {
        InteractionKind::Compton
    } else if r < cs.photo + cs.compton + cs.coherent {
        InteractionKind::Rayleigh
    } else {
        InteractionKind::PairProduction
    }
}

/// Sample Compton scattering angle `cos_theta` and scattered photon energy `new_energy_kev`
/// using a branchless 2D inverse-CDF Klein-Nishina LUT (falling back to Kahn's rejection above 3200 keV)
/// multiplied by the incoherent scattering function $S(x, Z) / Z$ (`compton_` + `scatter_function_`).
#[inline]
pub fn compton_scatter<R: SimRng>(
    energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> (f64, f64) {
    if !energy_kev.is_finite() || energy_kev <= 0.0 {
        return (1.0, 0.0);
    }
    let alpha = energy_kev * (1.0 / ELECTRON_REST_MASS_KEV);

    if energy_kev <= KN_CDF_EMAX_KEV {
        let mut last = (1.0, energy_kev);
        for _ in 0..256 {
            let cos_t = sample_kn_cos_lut(energy_kev, rng.uniform());
            let one_minus_c = (1.0 - cos_t).max(0.0);
            let eps = 1.0 / (1.0 + alpha * one_minus_c);
            last = (cos_t, energy_kev * eps);
            let x_mom = energy_kev * (0.5 * one_minus_c).sqrt() * (1.0 / HC_KEV_ANGSTROM);
            let sf_ratio = table.scatter_ratio(x_mom);
            if sf_ratio >= 1.0 || rng.uniform() <= sf_ratio {
                return last;
            }
        }
        return last;
    }

    compton_scatter_kahn_fallback(energy_kev, alpha, table, rng)
}

/// Pure-`f32` fused Compton scatter + uniform azimuth using a pre-dereferenced `kn_cdf_lut` slice.
#[inline(always)]
pub fn compton_scatter_trig_f32<R: SimRng>(
    energy_kev: f32,
    table: &CrossSectionTable,
    kn_cdf_lut: &[f32],
    rng: &mut R,
) -> (f32, f32, f32, f32) {
    if !energy_kev.is_finite() || energy_kev <= 0.0_f32 {
        return (1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32);
    }
    let alpha = energy_kev * (1.0_f32 / (ELECTRON_REST_MASS_KEV as f32));
    if energy_kev <= (KN_CDF_EMAX_KEV as f32) {
        let (mut u, cos_phi, sin_phi) = rng.uniform_and_unit_circle_f32();
        let se = (energy_kev.max(0.0).sqrt() * (KN_CDF_INV_SQRT_EMAX_SCALE as f32))
            .min(KN_CDF_NE as f32);
        let ie = (se as usize).min(KN_CDF_NE - 1);
        let fe = se - (ie as f32);
        let mut last_cos = 1.0_f32;
        let mut last_e = energy_kev;
        for _ in 0..256 {
            let su = u.clamp(0.0, 1.0) * (KN_CDF_NU as f32);
            let iu = (su as usize).min(KN_CDF_NU - 1);
            let fu = su - (iu as f32);

            let r0 = ie * KN_CDF_ROW_STRIDE + iu;
            let r1 = r0 + KN_CDF_ROW_STRIDE;
            let c00 = kn_cdf_lut[r0];
            let c01 = kn_cdf_lut[r0 + 1];
            let c10 = kn_cdf_lut[r1];
            let c11 = kn_cdf_lut[r1 + 1];
            let c0 = c00 + fu * (c01 - c00);
            let c1 = c10 + fu * (c11 - c10);
            let cos_t = (c0 + fe * (c1 - c0)).clamp(-1.0, 1.0);

            let one_minus_c = (1.0_f32 - cos_t).max(0.0);
            let eps = 1.0_f32 / (1.0_f32 + alpha * one_minus_c);
            last_cos = cos_t;
            last_e = energy_kev * eps;
            let x_mom = f64::from(energy_kev * (0.5_f32 * one_minus_c).sqrt()) * (1.0 / HC_KEV_ANGSTROM);
            let sf_ratio = table.scatter_ratio(x_mom) as f32;
            if sf_ratio >= 1.0_f32 || rng.uniform_f32() <= sf_ratio {
                return (last_cos, last_e, cos_phi, sin_phi);
            }
            u = rng.uniform_f32();
        }
        return (last_cos, last_e, cos_phi, sin_phi);
    }
    let (cos_t, new_e, cp, sp) =
        compton_scatter_trig_lut(f64::from(energy_kev), table, kn_cdf_lut, rng);
    (cos_t as f32, new_e as f32, cp as f32, sp as f32)
}

/// Fused Compton scatter + uniform azimuth using a pre-dereferenced `kn_cdf_lut` slice (zero `LazyLock`).
#[inline(always)]
pub fn compton_scatter_trig_lut<R: SimRng>(
    energy_kev: f64,
    table: &CrossSectionTable,
    kn_cdf_lut: &[f32],
    rng: &mut R,
) -> (f64, f64, f64, f64) {
    if !energy_kev.is_finite() || energy_kev <= 0.0 {
        return (1.0, 0.0, 1.0, 0.0);
    }
    let alpha = energy_kev * (1.0 / ELECTRON_REST_MASS_KEV);
    if energy_kev <= KN_CDF_EMAX_KEV {
        let (mut u, cos_phi, sin_phi) = rng.uniform_and_unit_circle();
        let mut last_cos = 1.0;
        let mut last_e = energy_kev;
        for _ in 0..256 {
            let cos_t = sample_kn_cos_from_slice(kn_cdf_lut, energy_kev, u);
            let one_minus_c = (1.0 - cos_t).max(0.0);
            let eps = 1.0 / (1.0 + alpha * one_minus_c);
            last_cos = cos_t;
            last_e = energy_kev * eps;
            let x_mom = energy_kev * (0.5 * one_minus_c).sqrt() * (1.0 / HC_KEV_ANGSTROM);
            let sf_ratio = table.scatter_ratio(x_mom);
            if sf_ratio >= 1.0 || rng.uniform() <= sf_ratio {
                return (last_cos, last_e, cos_phi, sin_phi);
            }
            u = rng.uniform();
        }
        return (last_cos, last_e, cos_phi, sin_phi);
    }
    let (cos_t, new_e) = compton_scatter_kahn_fallback(energy_kev, alpha, table, rng);
    let (cos_phi, sin_phi) = rng.unit_circle();
    (cos_t, new_e, cos_phi, sin_phi)
}

/// Fused Compton scatter + uniform azimuth `(cos_theta, new_energy_kev, cos_phi, sin_phi)`
/// using a single 64-bit RNG draw on the fast path.
#[inline(always)]
pub fn compton_scatter_trig<R: SimRng>(
    energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> (f64, f64, f64, f64) {
    compton_scatter_trig_lut(energy_kev, table, &KN_INV_CDF_LUT, rng)
}

#[cold]
fn compton_scatter_kahn_fallback<R: SimRng>(
    energy_kev: f64,
    alpha: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> (f64, f64) {
    if !energy_kev.is_finite() || !alpha.is_finite() || energy_kev <= 0.0 || alpha <= 0.0 {
        return (1.0, 0.0);
    }
    let a1 = 1.0 + 2.0 * alpha;
    let p1 = a1 / (a1 + 8.0);
    let mut last = (1.0, energy_kev);
    for _ in 0..256 {
        let mut kahn_sample = (1.0, 1.0);
        for _ in 0..256 {
            let r1 = rng.uniform();
            let r2 = rng.uniform();
            let r3 = rng.uniform();
            if r1 <= p1 {
                let x = 1.0 + 2.0 * alpha * r2;
                let t = (x - 1.0) / alpha;
                if r3 <= 4.0 * (1.0 / x - 1.0 / (x * x)) {
                    kahn_sample = (1.0 / x, 1.0 - t);
                    break;
                }
            } else {
                let x = a1 / (1.0 + 2.0 * alpha * r2);
                let t = (x - 1.0) / alpha;
                let cos_t = 1.0 - t;
                if r3 <= f64::midpoint(cos_t * cos_t, 1.0 / x) {
                    kahn_sample = (1.0 / x, cos_t);
                    break;
                }
            }
        }
        let (eps, cos_theta) = kahn_sample;
        let cos_t = cos_theta.clamp(-1.0, 1.0);
        let one_minus_c = (1.0 - cos_t).max(0.0);
        last = (cos_t, energy_kev * eps);
        let x_mom = energy_kev * (0.5 * one_minus_c).sqrt() * (1.0 / HC_KEV_ANGSTROM);
        let sf_ratio = table.scatter_ratio(x_mom);
        if sf_ratio >= 1.0 || rng.uniform() <= sf_ratio {
            return last;
        }
    }
    last
}

/// Sample coherent (Rayleigh) scattering angle `cos_theta` using exact CDF inversion of
/// $[F(x, Z) / F(0)]^2$ in $q = x^2$ followed by Thomson $(1 + \cos^2\theta)/2$ rejection
/// (`rayleigh_`, accepts ~97% on the first iteration instead of ~2%).
#[inline]
pub fn rayleigh_scatter<R: SimRng>(
    energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> f64 {
    let q_grid = &table.rayleigh_q_grid;
    let cdf = &table.rayleigh_cdf;
    if q_grid.len() >= 2 && cdf.len() == q_grid.len() && energy_kev > 0.0 {
        let e_over_hc = energy_kev * (1.0 / HC_KEV_ANGSTROM);
        let q_max = e_over_hc * e_over_hc;
        // Find A(q_max) by interpolating the small (~60-entry) monotonic q_grid
        let last = q_grid.len() - 1;
        let a_max = if q_max >= q_grid[last] {
            cdf[last]
        } else {
            let idx = q_grid.partition_point(|&v| v < q_max);
            if idx == 0 {
                0.0
            } else {
                let i0 = idx - 1;
                let dq = (q_grid[idx] - q_grid[i0]).max(1.0e-30);
                let frac = (q_max - q_grid[i0]) / dq;
                cdf[i0] + frac * (cdf[idx] - cdf[i0])
            }
        };

        if a_max > 0.0 {
            let inv_q_max = q_max.recip();
            for _ in 0..128 {
                let target = rng.uniform() * a_max;
                let idx = cdf.partition_point(|&v| v < target).min(last);
                let q = if idx == 0 {
                    q_grid[0]
                } else {
                    let i0 = idx - 1;
                    let da = (cdf[idx] - cdf[i0]).max(1.0e-30);
                    let frac = (target - cdf[i0]) / da;
                    q_grid[i0] + frac * (q_grid[idx] - q_grid[i0])
                };
                let cos_t = (1.0 - 2.0 * q * inv_q_max).clamp(-1.0, 1.0);
                if rng.uniform() <= f64::midpoint(1.0, cos_t * cos_t) {
                    return cos_t;
                }
            }
            return 1.0;
        }
    }

    // Fallback if rayleigh_cdf was not populated
    let z_eff = table.effective_z.max(1.0);
    let f0 = table.form_factors.first().copied().unwrap_or(z_eff).max(1.0);
    for _ in 0..10_000 {
        let cos_t = 2.0 * rng.uniform() - 1.0;
        let sin_half = (0.5 * (1.0 - cos_t)).max(0.0).sqrt();
        let x_mom = energy_kev * sin_half / HC_KEV_ANGSTROM;
        let f_ratio = (table.form_factor(x_mom) / f0).clamp(0.0, 1.0);
        let prob = f64::midpoint(1.0, cos_t * cos_t) * f_ratio * f_ratio;
        if rng.uniform() <= prob {
            return cos_t;
        }
    }
    1.0
}

/// Forced Compton scattering probability per unit solid angle times $4\pi$ (`w_scattering_`)
/// using a pre-dereferenced `kn_inv_4pi` slice (zero `LazyLock`, single division).
#[inline(always)]
pub fn forced_compton_weight_lut(energy_kev: f64, cos_theta: f64, lut: &[f64]) -> (f64, f64) {
    let cos_t = cos_theta.clamp(-1.0, 1.0);
    let alpha = energy_kev * (1.0 / ELECTRON_REST_MASS_KEV);
    let inv_eps = 1.0 + alpha * (1.0 - cos_t);
    let eps = inv_eps.recip();
    let new_energy = energy_kev * eps;

    // Differential Klein-Nishina factor (0.5 * r_e^2 folded into `lut`)
    let sin2 = (1.0 - cos_t * cos_t).max(0.0);
    let dsig_factor = eps * eps * (eps + inv_eps - sin2);

    // Fast LUT lookup on 0.5 keV grid, falling back to exact total_klein_nishina_cm2 above 3023.5 keV
    let max_i = lut.len() - 1;
    let raw_pos = energy_kev * 2.0;
    let inv_4pi_scaled = if raw_pos <= max_i as f64 {
        let pos = raw_pos.max(0.0);
        let i0 = pos as usize;
        let i1 = (i0 + 1).min(max_i);
        let frac = pos - (i0 as f64);
        lut[i0] + frac * (lut[i1] - lut[i0])
    } else {
        (2.0 * PI * R_E_SQ_CM2) / total_klein_nishina_cm2(alpha)
    };

    (new_energy, dsig_factor * inv_4pi_scaled)
}

/// Single-precision forced Compton scattering weight `(new_energy_kev, angular_pdf_4pi)`
/// for `f32` scatter loops.
#[inline(always)]
pub fn forced_compton_weight_f32(energy_kev: f32, cos_theta: f32, lut: &[f64]) -> (f32, f32) {
    let cos_t = cos_theta.clamp(-1.0_f32, 1.0_f32);
    let alpha = energy_kev * (1.0_f32 / ELECTRON_REST_MASS_KEV as f32);
    let inv_eps = 1.0_f32 + alpha * (1.0_f32 - cos_t);
    let eps = inv_eps.recip();
    let new_energy = energy_kev * eps;

    let sin2 = (1.0_f32 - cos_t * cos_t).max(0.0_f32);
    let dsig_factor = eps * eps * (eps + inv_eps - sin2);

    let max_i = lut.len() - 1;
    let raw_pos = energy_kev * 2.0_f32;
    let inv_4pi_scaled = if raw_pos <= max_i as f32 {
        let pos = raw_pos.max(0.0_f32);
        let i0 = pos as usize;
        let i1 = (i0 + 1).min(max_i);
        let frac = pos - (i0 as f32);
        let l0 = lut[i0] as f32;
        let l1 = lut[i1] as f32;
        l0 + frac * (l1 - l0)
    } else {
        ((2.0 * PI * R_E_SQ_CM2) / total_klein_nishina_cm2(f64::from(alpha))) as f32
    };

    (new_energy, dsig_factor * inv_4pi_scaled)
}

/// Forced Compton scattering probability per unit solid angle times $4\pi$ (`w_scattering_`):
/// given incoming photon energy `energy_kev` and forced scattering cosine `cos_theta`,
/// returns `(new_energy_kev, angular_pdf_4pi)` matching `w_scattering_` (pure Klein-Nishina
/// $\frac{4\pi}{\sigma_{\text{KN}}} \frac{d\sigma_{\text{KN}}}{d\Omega}$).
#[inline(always)]
pub fn forced_compton_weight(energy_kev: f64, cos_theta: f64) -> (f64, f64) {
    forced_compton_weight_lut(energy_kev, cos_theta, &KN_INV_4PI_LUT)
}

/// Exact coherent angular normalization integral $I(E) = \frac{1}{2}\int_{-1}^{1} (1 + \mu^2)[F(x(\mu), Z)/F(0)]^2\,d\mu$
/// using 3-point Gauss-Legendre quadrature over the piecewise-linear `x_momentum` intervals.
#[inline]
pub fn coherent_angular_norm(energy_kev: f64, table: &CrossSectionTable) -> f64 {
    // 3-point Gauss-Legendre on [-1, 1]: exact up to degree 5 (integrand is degree <= 7 on tiny sub-intervals)
    const GL_X: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL_W: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

    let n = table.x_momentum.len().min(table.form_factors.len());
    let x_max = energy_kev * (1.0 / HC_KEV_ANGSTROM);
    if n == 0 || x_max <= 1.0e-9 {
        return 4.0 / 3.0;
    }
    let z_eff = table.effective_z.max(1.0);
    let f0 = table.form_factors[0].max(0.0);
    if f0 <= 0.0 {
        return 4.0 / 3.0;
    }
    let inv_f0 = (if f0 > 0.0 { f0 } else { z_eff }).recip();
    let inv_xmax2 = (x_max * x_max).recip();

    let integrate_seg = |xa: f64, xb: f64, fa: f64, fb: f64| -> f64 {
        let half = 0.5 * (xb - xa);
        if half <= 0.0 {
            return 0.0;
        }
        let mid = f64::midpoint(xa, xb);
        let f_mid = f64::midpoint(fa, fb);
        let f_half = 0.5 * (fb - fa);
        let mut acc = 0.0;
        for k in 0..3 {
            let x = mid + half * GL_X[k];
            let f = (f_mid + f_half * GL_X[k]).clamp(0.0, 1.0);
            let mu = 1.0 - 2.0 * x * x * inv_xmax2;
            acc += GL_W[k] * x * (1.0 + mu * mu) * f * f;
        }
        half * acc
    };

    let xs = &table.x_momentum[..n];
    let fs = &table.form_factors[..n];
    let mut sum = 0.0;

    let x0 = xs[0].max(0.0);
    let r0 = (fs[0] * inv_f0).clamp(0.0, 1.0);
    if x0 > 0.0 {
        sum += integrate_seg(0.0, x0.min(x_max), r0, r0);
    }
    for i in 1..n {
        let xa = xs[i - 1].max(0.0);
        if xa >= x_max {
            break;
        }
        let xb = xs[i].min(x_max);
        if xb > xa {
            let dx_full = xs[i] - xs[i - 1];
            let ra = (fs[i - 1] * inv_f0).clamp(0.0, 1.0);
            let r_full = (fs[i] * inv_f0).clamp(0.0, 1.0);
            let rb = if xb < xs[i] && dx_full > 0.0 {
                ra + ((xb - xs[i - 1]) / dx_full) * (r_full - ra)
            } else {
                r_full
            };
            sum += integrate_seg(xa, xb, ra, rb);
        }
    }
    let x_last = xs[n - 1].max(0.0);
    if x_max > x_last {
        let r_last = (fs[n - 1] * inv_f0).clamp(0.0, 1.0);
        sum += integrate_seg(x_last, x_max, r_last, r_last);
    }

    let norm = 2.0 * inv_xmax2 * sum;
    if norm > 1.0e-18 { norm } else { 4.0 / 3.0 }
}

/// Forced coherent (Rayleigh) scattering weight factor matching Fortran SIMIND V8.0 `w_scattering_`
/// (`0x45873c..0x458939`): 31-point (`0..=30`, `dtheta = pi / 30 = 6 deg`) `CWEIGHT` table
/// `C_i = (1 + cos^2(theta_i)) * sin(theta_i) * F(x(theta_i), Z)^2`, returning `31 * C_bin / sum(C_i)`.
#[inline]
pub fn forced_rayleigh_weight(
    energy_kev: f64,
    cos_theta: f64,
    table: &CrossSectionTable,
) -> f64 {
    const DTHETA: f64 = PI / 30.0;
    let cos_t = cos_theta.clamp(-1.0, 1.0);
    if table.form_factors.is_empty() || table.form_factors.iter().all(|&v| v <= 0.0) {
        return 0.0;
    }
    if energy_kev <= 0.0 {
        return 0.75 * (1.0 + cos_t * cos_t);
    }
    let e_over_hc = energy_kev * (1.0 / HC_KEV_ANGSTROM);
    let mut sum_cw = 0.0_f64;
    let mut bin_cw = 0.0_f64;
    for i in 0..=30_u32 {
        let theta = f64::from(i) * DTHETA;
        let (sin_th, cos_th) = theta.sin_cos();
        let x_mom = e_over_hc * (0.5 * theta).sin();
        let f = table.form_factor(x_mom);
        let cw = (1.0 + cos_th * cos_th) * sin_th * f * f;
        if cos_th > cos_t {
            bin_cw = cw;
        }
        sum_cw += cw;
    }
    if sum_cw > 0.0 {
        31.0 * bin_cw / sum_cw
    } else {
        0.0
    }
}

/// Unit-normalized continuous coherent (Rayleigh) scattering angular weight `4 * pi * p(Omega)`:
/// `(1 + cos^2(theta)) * [F(x(theta), Z) / F(0)]^2 / coherent_angular_norm(E, table)`,
/// conserving probability (`(1 / 2) \int_{-1}^1 forced_rayleigh_weight_physical(E, mu, table) dmu == 1.0`)
/// and eliminating Fortran V8.0's `[0 deg, 6 deg]` forward dead zone when `fortran_v8_compat == false`.
#[inline]
pub fn forced_rayleigh_weight_physical(
    energy_kev: f64,
    cos_theta: f64,
    table: &CrossSectionTable,
) -> f64 {
    let cos_t = cos_theta.clamp(-1.0, 1.0);
    if table.form_factors.is_empty() || table.form_factors.iter().all(|&v| v <= 0.0) {
        return 0.0;
    }
    if !energy_kev.is_finite() || energy_kev <= 0.0 || table.x_momentum.is_empty() {
        return 0.75 * (1.0 + cos_t * cos_t);
    }
    let z_eff = table.effective_z.max(1.0);
    let f0 = table.form_factors.first().copied().unwrap_or(z_eff).max(1.0);
    let norm = coherent_angular_norm(energy_kev, table);
    let x_mom = (energy_kev / HC_KEV_ANGSTROM) * (0.5 * (1.0 - cos_t)).max(0.0).sqrt();
    let f_ratio = (table.form_factor(x_mom) / f0).clamp(0.0, 1.0);
    (1.0 + cos_t * cos_t) * (f_ratio * f_ratio) / norm
}

/// Total Klein-Nishina cross-section per electron (cm^2).
#[inline]
fn total_klein_nishina_cm2(alpha: f64) -> f64 {
    if alpha < 1.0e-5 {
        return (8.0 * PI / 3.0) * R_E_SQ_CM2 * (1.0 - 2.0 * alpha);
    }
    let a2 = 2.0 * alpha;
    let ln_1_2a = (1.0 + a2).ln();
    let term1 =
        ((1.0 + alpha) / (alpha * alpha)) * (2.0 * (1.0 + alpha) / (1.0 + a2) - ln_1_2a / alpha);
    let term2 = ln_1_2a / a2;
    let term3 = (1.0 + 3.0 * alpha) / ((1.0 + a2) * (1.0 + a2));
    2.0 * PI * R_E_SQ_CM2 * (term1 + term2 - term3)
}

/// Sample a characteristic K-shell X-ray after a photoelectric absorption (`sample_xrays_`).
///
/// Returns `Some(xray_energy_kev)` if a fluorescent X-ray is emitted, or `None` if all energy
/// is absorbed locally via Auger electrons.
#[inline(always)]
pub fn sample_k_xray<R: SimRng>(
    photon_energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> Option<f64> {
    // Fast single-fluorescent-element path (e.g., Pb, W, NaI, LaBr3 where only element 0 has yield > 0):
    // incorporates element 0's compound mass fraction `m0` directly into `eff_yield0 = yield0 * m0`
    // (1 comparison when below K-edge, 1 RNG draw when above K-edge, zero loops).
    if table.fluorescence_yield[1] <= 0.0 && table.fluorescence_yield[2] <= 0.0 {
        let yield0 = table.fluorescence_yield[0];
        let k_edge0 = table.k_binding_energy_kev[0];
        if yield0 <= 0.0 || k_edge0 <= 0.0 || photon_energy_kev < k_edge0 {
            return None;
        }
        let m0 = table.element_mass_fractions()[0];
        let eff_yield0 = yield0 * m0;
        if eff_yield0 <= 0.0 {
            return None;
        }
        let r = rng.uniform();
        if r > eff_yield0 {
            return None;
        }
        let e_ka = table.k_xray_energy_kev[0];
        let e_kb = table.k_xray_energy_kev[1];
        let xray_e = if r <= eff_yield0 * table.k_xray_rel_prob[0] || e_kb <= 0.0 {
            e_ka
        } else {
            e_kb
        };
        return if xray_e > 0.0 && xray_e < photon_energy_kev {
            Some(xray_e)
        } else {
            None
        };
    }

    sample_k_xray_multi(photon_energy_kev, table, rng)
}

#[cold]
fn sample_k_xray_multi<R: SimRng>(
    photon_energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> Option<f64> {
    // Sample absorbing constituent element across ALL constituent mass fractions first
    // (never renormalizing away sub-K-edge or non-fluorescent elements!).
    let masses = table.element_mass_fractions();
    let r = rng.uniform();
    let elem = if r < masses[0] {
        0
    } else if r < masses[0] + masses[1] {
        1
    } else if r < masses[0] + masses[1] + masses[2] {
        2
    } else {
        return None;
    };

    let yld = table.fluorescence_yield[elem];
    let k_edge = table.k_binding_energy_kev[elem];
    if yld <= 0.0 || k_edge <= 0.0 || photon_energy_kev < k_edge {
        return None;
    }
    if rng.uniform() > yld {
        return None;
    }

    // Choose between K-alpha (slot 2*elem) and K-beta (slot 2*elem + 1)
    let e_ka = table.k_xray_energy_kev[2 * elem];
    let e_kb = table.k_xray_energy_kev[2 * elem + 1];
    let p_ka = table.k_xray_rel_prob[elem];
    let xray_e = if rng.uniform() <= p_ka || e_kb <= 0.0 {
        e_ka
    } else {
        e_kb
    };
    if xray_e > 0.0 && xray_e < photon_energy_kev {
        Some(xray_e)
    } else {
        None
    }
}

/// Pair production (`parbil_`): returns `(deposited_kev, annihilation_dir)` for a 511 keV photon.
pub fn pair_production_photon<R: SimRng>(energy_kev: f64, rng: &mut R) -> (f64, DVec3) {
    let deposited = (energy_kev - 2.0 * ELECTRON_REST_MASS_KEV).max(0.0);
    let dir = sample_isotropic(rng);
    (deposited, dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn klein_nishina_low_energy_matches_thomson() {
        let thomson = (8.0 * PI / 3.0) * R_E_SQ_CM2;
        let kn = total_klein_nishina_cm2(1.0e-6);
        assert!((kn - thomson).abs() / thomson < 1e-4);
    }

    #[test]
    fn klein_nishina_angular_integral_is_unity() {
        // Integrate (1/2) * pdf_4pi(cos_t) d(cos_t) from -1 to 1 with S/Z = 1 => must equal 1.0
        let n = 1000;
        let alpha = 140.0 / ELECTRON_REST_MASS_KEV;
        let sigma_kn = total_klein_nishina_cm2(alpha);
        let mut sum = 0.0;
        let dc = 2.0 / f64::from(n);
        for i in 0..n {
            let c = -1.0 + (f64::from(i) + 0.5) * dc;
            let eps = 1.0 / (1.0 + alpha * (1.0 - c));
            let sin2 = (1.0 - c * c).max(0.0);
            let dsig = 0.5 * R_E_SQ_CM2 * eps * eps * (eps + 1.0 / eps - sin2);
            sum += 2.0 * PI * dsig / sigma_kn * dc;
        }
        assert!((sum - 1.0).abs() < 1e-4, "integral = {sum}");
    }

    #[test]
    fn compton_inv_cdf_matches_exact_klein_nishina_moments() {
        for &energy in &[30.0_f64, 140.0, 511.0, 1500.0] {
            let alpha = energy / ELECTRON_REST_MASS_KEV;
            let sigma_kn = total_klein_nishina_cm2(alpha);
            // Exact mean cos_theta via numerical integration
            let n = 4000;
            let dc = 2.0 / f64::from(n);
            let mut exact_mean = 0.0;
            for i in 0..n {
                let c = -1.0 + (f64::from(i) + 0.5) * dc;
                let eps = 1.0 / (1.0 + alpha * (1.0 - c));
                let sin2 = (1.0 - c * c).max(0.0);
                let pdf = 2.0 * PI * 0.5 * R_E_SQ_CM2 * eps * eps * (eps + 1.0 / eps - sin2) / sigma_kn;
                exact_mean += c * pdf * dc;
            }
            // LUT mean via midpoint quadrature over u in [0, 1]
            let m = 2000;
            let mut lut_mean = 0.0;
            for i in 0..m {
                let u = (f64::from(i) + 0.5) / f64::from(m);
                lut_mean += sample_kn_cos_lut(energy, u);
            }
            lut_mean /= f64::from(m);
            assert!(
                (lut_mean - exact_mean).abs() < 5e-4,
                "E={energy} keV: lut_mean={lut_mean}, exact_mean={exact_mean}"
            );
        }
    }

    enum TestRng<'a> {
        Xoshiro(simind_core::XoshiroRng),
        Scripted { vals: &'a [f64], idx: usize },
    }
    impl SimRng for TestRng<'_> {
        fn uniform(&mut self) -> f64 {
            match self {
                Self::Xoshiro(r) => r.uniform(),
                Self::Scripted { vals, idx } => {
                    let v = vals[*idx % vals.len()];
                    *idx += 1;
                    v
                }
            }
        }
    }

    fn make_physics_test_table() -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: "test_pb_i".to_owned(),
            density_g_cm3: 2.0,
            effective_z: 20.0,
            fluorescence_yield: [0.8, 0.0, 0.0],
            k_xray_energy_kev: [28.0, 32.0, 74.0, 85.0, 0.0, 0.0],
            k_xray_rel_prob: [0.75, 0.80, 0.0],
            max_energy_kev: 3000.0,
            is_solid_state: false,
            rel_mass: [0.0, 2.0, 0.0],
            k_binding_energy_kev: [33.2, 88.0, 0.0],
            x_momentum: vec![0.1, 0.5, 1.5, 4.0],
            scatter_functions: vec![0.0, 6.0, 16.0, 20.0],
            form_factors: vec![20.0, 12.0, 3.0, 0.2],
            photo: vec![0.3; 1000],
            compton: vec![0.4; 1000],
            coherent: vec![0.2; 1000],
            pair: vec![0.1; 1000],
            linear_lut: Vec::new(),
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }

    #[test]
    fn interaction_branching_compton_kinematics_rayleigh_k_xray_and_pair_invariants() {
        use simind_core::XoshiroRng;
        let mut rng = TestRng::Xoshiro(XoshiroRng::from_seed_u64(1234));
        let tbl = make_physics_test_table();

        assert_eq!(kn_inv_4pi_lut().len(), 6048);
        assert_eq!(kn_inv_cdf_lut().len(), (KN_CDF_NE + 1) * KN_CDF_ROW_STRIDE);

        // sample_interaction: zero total -> Photoelectric; non-zero -> all 4 interaction types
        assert_eq!(
            sample_interaction(CrossSectionSample::new(0.0, 0.0, 0.0, 0.0), &mut rng),
            InteractionKind::Photoelectric
        );
        let cs = CrossSectionSample::new(0.25, 0.25, 0.25, 0.25);
        let mut counts = [0usize; 4];
        for _ in 0..2000 {
            match sample_interaction(cs, &mut rng) {
                InteractionKind::Photoelectric => counts[0] += 1,
                InteractionKind::Compton => counts[1] += 1,
                InteractionKind::Rayleigh => counts[2] += 1,
                InteractionKind::PairProduction => counts[3] += 1,
            }
        }
        assert!(counts.into_iter().all(|c| c > 400));

        // Compton kinematics invariant E' == E / (1 + alpha*(1 - cos_t)) across LUT (15, 140, 800 keV)
        // AND Kahn fallback (> 3200 keV, including forward small-angle S(x,Z)/Z branch)
        let cdf_lut = kn_inv_cdf_lut();
        for &e_in in &[15.0_f64, 140.0, 800.0, 3500.0] {
            let alpha = e_in / ELECTRON_REST_MASS_KEV;
            let n_iter = if e_in > 3200.0 { 12_000 } else { 400 };
            for _ in 0..n_iter {
                let (c1, e1) = compton_scatter(e_in, &tbl, &mut rng);
                let exp1 = e_in / (1.0 + alpha * (1.0 - c1));
                assert!((-1.0..=1.0).contains(&c1) && (e1 - exp1).abs() / e_in < 1e-6);

                let (c2, e2, cp, sp) = compton_scatter_trig(e_in, &tbl, &mut rng);
                let exp2 = e_in / (1.0 + alpha * (1.0 - c2));
                assert!((e2 - exp2).abs() / e_in < 1e-6 && (cp * cp + sp * sp - 1.0).abs() < 1e-4);

                let (c3, e3, cpf, spf) =
                    compton_scatter_trig_f32(e_in as f32, &tbl, cdf_lut, &mut rng);
                let exp3 = (e_in as f32) / (1.0 + (alpha as f32) * (1.0 - c3));
                assert!((e3 - exp3).abs() / (e_in as f32) < 2e-5 && (cpf * cpf + spf * spf - 1.0).abs() < 1e-4);
            }
        }
        // Explicitly exercise Kahn small-angle S(x,Z)/Z check via scripted near-forward r2
        let mut kahn_small = TestRng::Scripted {
            vals: &[0.01, 1.0e-6, 0.0, 0.99, 0.01, 1.0e-6, 0.0, 0.0],
            idx: 0,
        };
        let (ck, ek) = compton_scatter(3500.0, &tbl, &mut kahn_small);
        assert!(ck > 0.999 && ek <= 3500.0);

        // Rayleigh scatter: high energy (q_max >= q_last), mid energy, tiny energy (q_max < q_grid[0] = 0.01),
        // edge CDF endpoints (0.0 and 1.0), 128-try cap, and fallback without rayleigh_cdf
        for &e_ray in &[0.5_f64, 30.0, 200.0] {
            for _ in 0..100 {
                let cr = rayleigh_scatter(e_ray, &tbl, &mut rng);
                assert!((-1.0..=1.0).contains(&cr));
            }
        }
        let mut edge_rng = TestRng::Scripted { vals: &[0.0, 0.1, 1.0, 0.1], idx: 0 };
        assert!((-1.0..=1.0).contains(&rayleigh_scatter(100.0, &tbl, &mut edge_rng)));
        assert!((-1.0..=1.0).contains(&rayleigh_scatter(100.0, &tbl, &mut edge_rng)));

        // Force 128-iteration Thomson rejection cap by scripting u_cdf -> cos_t ~ 0 and u_acc = 0.99 > 0.5
        let mut reject_rng = TestRng::Scripted { vals: &[0.5, 0.999], idx: 0 };
        let mut flat_tbl = tbl.clone();
        flat_tbl.rayleigh_q_grid = vec![0.0, 1.0];
        flat_tbl.rayleigh_cdf = vec![0.0, 1.0];
        let e_q1 = HC_KEV_ANGSTROM; // q_max == 1.0 => target=0.5 => q=0.5 => cos_t=0 => midpoint=0.5 < 0.999
        assert_eq!(rayleigh_scatter(e_q1, &flat_tbl, &mut reject_rng), 1.0);

        // Fallback when rayleigh_cdf is empty: normal acceptance AND zero-form-factor 10,000-try cap
        let mut no_cdf_tbl = tbl.clone();
        no_cdf_tbl.rayleigh_cdf.clear();
        assert!((-1.0..=1.0).contains(&rayleigh_scatter(60.0, &no_cdf_tbl, &mut rng)));
        no_cdf_tbl.form_factors = vec![0.0; 4];
        let mut always_high = TestRng::Scripted { vals: &[0.5, 0.99], idx: 0 };
        assert_eq!(rayleigh_scatter(60.0, &no_cdf_tbl, &mut always_high), 1.0);

        // Forced Compton (f64 & f32) and Forced Rayleigh weights
        let lut4pi = kn_inv_4pi_lut();
        let (ef64, wf64) = forced_compton_weight(140.0, 1.0);
        let (ef32, wf32) = forced_compton_weight_f32(140.0, 1.0, lut4pi);
        assert!((ef64 - 140.0).abs() < 1e-12 && (f64::from(ef32) - 140.0).abs() < 1e-4);
        assert!((wf64 - f64::from(wf32)).abs() < 1e-5 && wf64 > 1.0);
        assert!((forced_rayleigh_weight(140.0, 1.0, &no_cdf_tbl)).abs() < 1e-12);
        assert!((forced_rayleigh_weight(0.0, 1.0, &tbl) - 1.5).abs() < 1e-12);

        // Single-element K-X-ray: below K-edge, Auger, K-alpha, K-beta, and xray_e >= E_photon guard
        assert_eq!(sample_k_xray(20.0, &tbl, &mut rng), None);
        let mut saw_none = false;
        let mut saw_ka = false;
        let mut saw_kb = false;
        for _ in 0..400 {
            if let Some(e) = sample_k_xray(140.0, &tbl, &mut rng) {
                if (e - 28.0).abs() < 1e-9 {
                    saw_ka = true;
                } else {
                    assert!((e - 32.0).abs() < 1e-9);
                    saw_kb = true;
                }
            } else {
                saw_none = true;
            }
        }
        assert!(saw_none && saw_ka && saw_kb);
        let mut bad_kx = tbl.clone();
        bad_kx.k_xray_energy_kev[0] = 200.0;
        bad_kx.k_xray_energy_kev[1] = 200.0;
        assert_eq!(sample_k_xray(140.0, &bad_kx, &mut TestRng::Scripted { vals: &[0.1], idx: 0 }), None);

        // Multi-element K-X-ray: below all K-edges, intermediate energy (element 0 above 60 keV skipped, element 1 active),
        // Auger, K-alpha, K-beta across elements, and xray_e >= E guard
        let mut multi_tbl = tbl;
        multi_tbl.fluorescence_yield = [0.7, 0.8, 0.0];
        multi_tbl.k_binding_energy_kev = [88.0, 33.2, 0.0];
        assert_eq!(sample_k_xray(10.0, &multi_tbl, &mut rng), None);
        assert!(sample_k_xray(90.0, &multi_tbl, &mut TestRng::Scripted { vals: &[0.99, 0.1, 0.1], idx: 0 }).is_some());
        assert!(sample_k_xray(60.0, &multi_tbl, &mut TestRng::Scripted { vals: &[0.5, 0.1, 0.1], idx: 0 }).is_none());
        let mut m_none = false;
        let mut m_e0_ka = false;
        let mut m_e1_kb = false;
        for _ in 0..800 {
            match sample_k_xray(140.0, &multi_tbl, &mut rng) {
                None => m_none = true,
                Some(e) if (e - 28.0).abs() < 1e-9 => m_e0_ka = true,
                Some(e) if (e - 85.0).abs() < 1e-9 => m_e1_kb = true,
                Some(e) => assert!(e < 140.0 && e > 0.0),
            }
        }
        assert!(m_none && m_e0_ka && m_e1_kb);
        multi_tbl.k_xray_energy_kev = [500.0; 6];
        assert_eq!(
            sample_k_xray(140.0, &multi_tbl, &mut TestRng::Scripted { vals: &[0.1, 0.1, 0.1], idx: 0 }),
            None
        );

        // Pair production energy conservation & unit annihilation direction
        let (dep, dir) = pair_production_photon(1522.0, &mut rng);
        assert!((dep - (1522.0 - 2.0 * ELECTRON_REST_MASS_KEV)).abs() < 1e-9);
        assert!((dir.length() - 1.0).abs() < 1e-6);
        assert_eq!(pair_production_photon(500.0, &mut rng).0, 0.0);
    }

    #[test]
    fn forced_rayleigh_unit_normalization_high_z_compton_and_cdf_rel_mass_invariants() {
        let tbl = make_physics_test_table();

        // 1. Forced Rayleigh weight matches Fortran w_scattering_ 31-bin CWEIGHT normalization
        //    (sum over the 31 discrete 6-deg bins == 31.0, and 10 deg >> unnormalized 0.04),
        //    while coherent_angular_norm integrates the continuous form-factor solid angle to unity.
        for &e_kev in &[30.0_f64, 140.0, 364.5] {
            let mut bin_sum = 0.0;
            for i in 0..30_u32 {
                let th = (f64::from(i) + 0.5) * (PI / 30.0);
                let mu = th.cos();
                bin_sum += forced_rayleigh_weight(e_kev, mu, &tbl);
            }
            // Since C_0 = sin(0) = 0 and C_30 = sin(pi) = 0, summing the 30 intervals [0,6)..[174,180) equals 31.0!
            assert!(
                (bin_sum - 31.0).abs() < 1e-11,
                "Fortran w_scattering_ 30-interval sum at {e_kev} keV was {bin_sum} (expected 31.0)"
            );
            assert!(
                forced_rayleigh_weight(e_kev, 10.0_f64.to_radians().cos(), &tbl) > 2.0,
                "10-deg Rayleigh weight must be form-factor normalized (> 2.0)"
            );

            let norm = coherent_angular_norm(e_kev, &tbl);
            let f0 = tbl.form_factors[0];
            let x_max = e_kev / HC_KEV_ANGSTROM;
            let n = 4000;
            let dx = x_max / f64::from(n);
            let mut cont_int = 0.0;
            for k in 0..n {
                let x = (f64::from(k) + 0.5) * dx;
                let mu = 1.0 - 2.0 * (x / x_max).powi(2);
                let dmu_half = (2.0 * x / (x_max * x_max)) * dx;
                let fr = tbl.form_factor(x) / f0;
                cont_int += ((1.0 + mu * mu) * fr * fr / norm) * dmu_half;
            }
            assert!((cont_int - 1.0).abs() < 1e-4, "cont_int={cont_int}");
        }

        // 2. Forced Compton weight above 3023.5 keV must match exact Klein-Nishina, not clamped 3023.5 keV LUT
        let e_hi = 4500.0_f64;
        let cos_t = 0.25_f64;
        let (_, w_got) = forced_compton_weight(e_hi, cos_t);
        let alpha = e_hi / ELECTRON_REST_MASS_KEV;
        let inv_eps = 1.0 + alpha * (1.0 - cos_t);
        let eps = inv_eps.recip();
        let dsig = 0.5 * R_E_SQ_CM2 * eps * eps * (eps + inv_eps - (1.0 - cos_t * cos_t));
        let w_exact = 4.0 * PI * dsig / total_klein_nishina_cm2(alpha);
        assert!(
            (w_got - w_exact).abs() / w_exact < 1e-4,
            "w_got={w_got}, w_exact={w_exact}"
        );

        // 3. Compton S(x, Z)/Z binding rejection must NOT be bypassed for x >= 2.0 A^-1
        let mut pb_like = make_physics_test_table();
        pb_like.effective_z = 82.0;
        pb_like.x_momentum = vec![0.0, 2.0, 5.0, 20.0];
        pb_like.scatter_functions = vec![0.0, 0.0, 0.0, 82.0]; // S(x)=0 for x <= 5 A^-1!
        pb_like.form_factors = vec![82.0, 40.0, 15.0, 2.0];
        pb_like.rebuild_lut();
        let mut xrng = simind_core::XoshiroRng::from_seed_u64(77);
        // At 140 keV, x = (140 / 12.3984) * sqrt((1 - cos_t)/2) <= 5.0 whenever cos_t > 1 - 2*(5/11.29)^2 = 0.608.
        // Every accepted Compton scatter MUST have x > 5.0 (so cos_t < 0.61), whereas skipping x >= 2.0 accepts cos_t in [0.61, 0.93]!
        for _ in 0..200 {
            let (c, _) = compton_scatter(140.0, &pb_like, &mut xrng);
            let x = 140.0 * (0.5 * (1.0 - c)).sqrt() / HC_KEV_ANGSTROM;
            assert!(x > 5.0, "accepted forbidden bound-electron scatter at x={x} (cos_t={c})");
        }

        // 4. Multi-element .cr4 cumulative rel_mass CDF ([0.542, 0.972, 1.000] for Te/Cd/Zn in CZT):
        // Zn (element 2, 2.8% differential mass) must be sampled ~2.8% of the time, NOT ~40%!
        let mut czt_like = make_physics_test_table();
        czt_like.rel_mass = [0.542, 0.972, 1.000];
        czt_like.fluorescence_yield = [1.0, 1.0, 1.0];
        czt_like.k_binding_energy_kev = [31.8, 26.7, 9.66];
        czt_like.k_xray_energy_kev = [27.4, 31.0, 23.1, 26.1, 8.6, 9.6];
        czt_like.k_xray_rel_prob = [1.0, 1.0, 1.0];
        let mut zn_hits = 0usize;
        let n_trials = 4000_usize;
        for _ in 0..n_trials {
            if let Some(ex) = sample_k_xray(140.0, &czt_like, &mut xrng)
                && ex < 12.0
            {
                zn_hits += 1;
            }
        }
        let zn_frac = (zn_hits as f64) / (n_trials as f64);
        assert!(
            (zn_frac - 0.028).abs() < 0.015,
            "Zn K-X-ray fraction was {zn_frac:.4}, expected ~0.028"
        );

        // 4b. Below Te/Cd K-edges (e.g. 20 keV in CZT), Zn (2.8% mass) MUST still produce ~2.8% X-rays, NOT 100%!
        let mut zn_sub_hits = 0usize;
        for _ in 0..n_trials {
            if sample_k_xray(20.0, &czt_like, &mut xrng).is_some() {
                zn_sub_hits += 1;
            }
        }
        let zn_sub_frac = (zn_sub_hits as f64) / (n_trials as f64);
        assert!(
            (zn_sub_frac - 0.028).abs() < 0.015,
            "Sub-Cd-edge Zn K-X-ray fraction was {zn_sub_frac:.4}, expected ~0.028 (not 1.0!)"
        );

        // 5. Continuous physical Rayleigh weight integrates to 1.0 over (1/2) \int_{-1}^1 dmu AND peaks >= 1.5 at 0 deg!
        assert!((forced_rayleigh_weight_physical(0.0, 1.0, &czt_like) - 1.5).abs() < 1e-12);
        for &e_kev in &[30.0_f64, 140.0, 364.5] {
            let w0 = forced_rayleigh_weight_physical(e_kev, 1.0, &czt_like);
            assert!(w0 >= 1.5 - 1e-9, "0-deg physical Rayleigh weight at {e_kev} keV was {w0}");
            let x_max = e_kev / HC_KEV_ANGSTROM;
            let n = 4000;
            let dx = x_max / f64::from(n);
            let mut quad = 0.0;
            for k in 0..n {
                let x = (f64::from(k) + 0.5) * dx;
                let mu = 1.0 - 2.0 * (x / x_max).powi(2);
                let dmu_half = (2.0 * x / (x_max * x_max)) * dx;
                quad += forced_rayleigh_weight_physical(e_kev, mu, &czt_like) * dmu_half;
            }
            assert!((quad - 1.0).abs() < 1e-3, "physical Rayleigh integral at {e_kev} keV = {quad}");
        }

        // 6. Compton scatter termination guards at E <= 0, NaN, and sub-threshold zero-S(x,Z) energy
        assert_eq!(compton_scatter(0.0, &czt_like, &mut xrng), (1.0, 0.0));
        assert_eq!(compton_scatter(-5.0, &czt_like, &mut xrng), (1.0, 0.0));
        assert_eq!(compton_scatter(f64::NAN, &czt_like, &mut xrng), (1.0, 0.0));
        assert_eq!(compton_scatter_trig_f32(0.0, &czt_like, kn_inv_cdf_lut(), &mut xrng).1, 0.0);
        let (c_low, e_low) = compton_scatter(0.5, &pb_like, &mut xrng);
        assert!(c_low.is_finite() && e_low.is_finite() && e_low > 0.0);
    }
}
