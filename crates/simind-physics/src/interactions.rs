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
    let alpha = energy_kev * (1.0 / ELECTRON_REST_MASS_KEV);

    if energy_kev <= KN_CDF_EMAX_KEV {
        loop {
            let cos_t = sample_kn_cos_lut(energy_kev, rng.uniform());
            let one_minus_c = (1.0 - cos_t).max(0.0);
            if energy_kev * energy_kev * one_minus_c >= 1230.0 {
                let eps = 1.0 / (1.0 + alpha * one_minus_c);
                return (cos_t, energy_kev * eps);
            }
            let x_mom = energy_kev * (0.5 * one_minus_c).sqrt() * (1.0 / HC_KEV_ANGSTROM);
            let sf_ratio = table.scatter_ratio(x_mom);
            if sf_ratio >= 1.0 || rng.uniform() <= sf_ratio {
                let eps = 1.0 / (1.0 + alpha * one_minus_c);
                return (cos_t, energy_kev * eps);
            }
        }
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
    let alpha = energy_kev * (1.0_f32 / (ELECTRON_REST_MASS_KEV as f32));
    if energy_kev <= (KN_CDF_EMAX_KEV as f32) {
        let (mut u, cos_phi, sin_phi) = rng.uniform_and_unit_circle_f32();
        loop {
            let se = (energy_kev.max(0.0).sqrt() * (KN_CDF_INV_SQRT_EMAX_SCALE as f32))
                .min(KN_CDF_NE as f32);
            let ie = (se as usize).min(KN_CDF_NE - 1);
            let fe = se - (ie as f32);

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
            if energy_kev * energy_kev * one_minus_c >= 1230.0_f32 {
                let eps = 1.0_f32 / (1.0_f32 + alpha * one_minus_c);
                return (cos_t, energy_kev * eps, cos_phi, sin_phi);
            }
            let x_mom = f64::from(energy_kev * (0.5_f32 * one_minus_c).sqrt()) * (1.0 / HC_KEV_ANGSTROM);
            let sf_ratio = table.scatter_ratio(x_mom) as f32;
            if sf_ratio >= 1.0_f32 || rng.uniform_f32() <= sf_ratio {
                let eps = 1.0_f32 / (1.0_f32 + alpha * one_minus_c);
                return (cos_t, energy_kev * eps, cos_phi, sin_phi);
            }
            u = rng.uniform_f32();
        }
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
    let alpha = energy_kev * (1.0 / ELECTRON_REST_MASS_KEV);
    if energy_kev <= KN_CDF_EMAX_KEV {
        let (mut u, cos_phi, sin_phi) = rng.uniform_and_unit_circle();
        loop {
            let cos_t = sample_kn_cos_from_slice(kn_cdf_lut, energy_kev, u);
            let one_minus_c = (1.0 - cos_t).max(0.0);
            if energy_kev * energy_kev * one_minus_c >= 1230.0 {
                let eps = 1.0 / (1.0 + alpha * one_minus_c);
                return (cos_t, energy_kev * eps, cos_phi, sin_phi);
            }
            let x_mom = energy_kev * (0.5 * one_minus_c).sqrt() * (1.0 / HC_KEV_ANGSTROM);
            let sf_ratio = table.scatter_ratio(x_mom);
            if sf_ratio >= 1.0 || rng.uniform() <= sf_ratio {
                let eps = 1.0 / (1.0 + alpha * one_minus_c);
                return (cos_t, energy_kev * eps, cos_phi, sin_phi);
            }
            u = rng.uniform();
        }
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
    let a1 = 1.0 + 2.0 * alpha;
    let p1 = a1 / (a1 + 8.0);
    loop {
        let (eps, cos_theta) = loop {
            let r1 = rng.uniform();
            let r2 = rng.uniform();
            let r3 = rng.uniform();
            if r1 <= p1 {
                let x = 1.0 + 2.0 * alpha * r2;
                let t = (x - 1.0) / alpha;
                if r3 <= 4.0 * (1.0 / x - 1.0 / (x * x)) {
                    break (1.0 / x, 1.0 - t);
                }
            } else {
                let x = a1 / (1.0 + 2.0 * alpha * r2);
                let t = (x - 1.0) / alpha;
                let cos_t = 1.0 - t;
                if r3 <= f64::midpoint(cos_t * cos_t, 1.0 / x) {
                    break (1.0 / x, cos_t);
                }
            }
        };

        let cos_t = cos_theta.clamp(-1.0, 1.0);
        let one_minus_c = (1.0 - cos_t).max(0.0);
        if energy_kev * energy_kev * one_minus_c >= 1230.0 {
            return (cos_t, energy_kev * eps);
        }
        let x_mom = energy_kev * (0.5 * one_minus_c).sqrt() * (1.0 / HC_KEV_ANGSTROM);
        let sf_ratio = table.scatter_ratio(x_mom);
        if sf_ratio >= 1.0 || rng.uniform() <= sf_ratio {
            return (cos_t, energy_kev * eps);
        }
    }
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
                let idx = cdf.partition_point(|&v| v < target);
                let q = if idx == 0 {
                    q_grid[0]
                } else if idx >= q_grid.len() {
                    q_grid[last]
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

    // Fast LUT lookup on 0.5 keV grid (eliminates libm ln() and second division)
    let max_i = lut.len() - 1;
    let pos = (energy_kev * 2.0).clamp(0.0, max_i as f64);
    let i0 = pos as usize;
    let i1 = (i0 + 1).min(max_i);
    let frac = pos - (i0 as f64);
    let inv_4pi_scaled = lut[i0] + frac * (lut[i1] - lut[i0]);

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
    let pos = (energy_kev * 2.0_f32).clamp(0.0_f32, max_i as f32);
    let i0 = pos as usize;
    let i1 = (i0 + 1).min(max_i);
    let frac = pos - (i0 as f32);
    let l0 = lut[i0] as f32;
    let l1 = lut[i1] as f32;
    let inv_4pi_scaled = l0 + frac * (l1 - l0);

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

/// Forced coherent (Rayleigh) scattering weight factor (`w_scattering_` coherent branch).
#[inline]
pub fn forced_rayleigh_weight(
    energy_kev: f64,
    cos_theta: f64,
    table: &CrossSectionTable,
) -> f64 {
    let cos_t = cos_theta.clamp(-1.0, 1.0);
    let z_eff = table.effective_z.max(1.0);
    let f0 = table.form_factors.first().copied().unwrap_or(z_eff).max(1.0);
    let sin_half = (0.5 * (1.0 - cos_t)).max(0.0).sqrt();
    let x_mom = energy_kev * sin_half / HC_KEV_ANGSTROM;
    let f_ratio = (table.form_factor(x_mom) / f0).clamp(0.0, 1.0);
    // Approximate normalized Thomson * F^2 factor
    0.75 * (1.0 + cos_t * cos_t) * f_ratio * f_ratio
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
    // Fast single-element path (e.g., NaI, BGO, LaBr3 where only element 0 has a K-edge):
    // 1 comparison when below K-edge, 1 RNG draw when above K-edge, zero loops.
    if table.fluorescence_yield[1] <= 0.0 && table.fluorescence_yield[2] <= 0.0 {
        let yield0 = table.fluorescence_yield[0];
        let k_edge0 = table.k_binding_energy_kev[0];
        if yield0 <= 0.0 || k_edge0 <= 0.0 || photon_energy_kev < k_edge0 {
            return None;
        }
        let r = rng.uniform();
        if r > yield0 {
            return None;
        }
        let e_ka = table.k_xray_energy_kev[0];
        let e_kb = table.k_xray_energy_kev[1];
        let xray_e = if r <= yield0 * table.k_xray_rel_prob[0] || e_kb <= 0.0 {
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
    // Pick active element (up to 3 elements in .cr4) whose K-edge <= photon_energy_kev
    let mut total_mass = 0.0;
    let mut eligible = [0.0; 3];
    for i in 0..3 {
        if table.fluorescence_yield[i] > 0.0
            && table.k_binding_energy_kev[i] > 0.0
            && photon_energy_kev >= table.k_binding_energy_kev[i]
        {
            let m = if table.rel_mass[i] > 0.0 {
                table.rel_mass[i]
            } else {
                1.0
            };
            eligible[i] = m;
            total_mass += m;
        }
    }
    if total_mass <= 0.0 {
        return None;
    }

    let mut r = rng.uniform() * total_mass;
    let mut elem = 0usize;
    for (i, &w) in eligible.iter().enumerate() {
        if w > 0.0 {
            if r <= w {
                elem = i;
                break;
            }
            r -= w;
        }
    }

    if rng.uniform() > table.fluorescence_yield[elem] {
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
        let dc = 2.0 / (n as f64);
        for i in 0..n {
            let c = -1.0 + (i as f64 + 0.5) * dc;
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
            let dc = 2.0 / (n as f64);
            let mut exact_mean = 0.0;
            for i in 0..n {
                let c = -1.0 + (i as f64 + 0.5) * dc;
                let eps = 1.0 / (1.0 + alpha * (1.0 - c));
                let sin2 = (1.0 - c * c).max(0.0);
                let pdf = 2.0 * PI * 0.5 * R_E_SQ_CM2 * eps * eps * (eps + 1.0 / eps - sin2) / sigma_kn;
                exact_mean += c * pdf * dc;
            }
            // LUT mean via midpoint quadrature over u in [0, 1]
            let m = 2000;
            let mut lut_mean = 0.0;
            for i in 0..m {
                let u = (i as f64 + 0.5) / (m as f64);
                lut_mean += sample_kn_cos_lut(energy, u);
            }
            lut_mean /= m as f64;
            assert!(
                (lut_mean - exact_mean).abs() < 5e-4,
                "E={energy} keV: lut_mean={lut_mean}, exact_mean={exact_mean}"
            );
        }
    }
}
