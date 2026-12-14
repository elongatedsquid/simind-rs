//! Photon-matter interaction physics: Compton (`compton_`), Rayleigh (`rayleigh_`),
//! forced-scatter weights (`w_scattering_`), pair production (`parbil_`), and K-X-rays (`sample_xrays_`).

use crate::geometry::sample_isotropic;
use glam::DVec3;
use simind_core::{CrossSectionSample, CrossSectionTable, InteractionKind, SimRng};
use std::f64::consts::PI;
use std::sync::LazyLock;

/// Precomputed `4 * PI / sigma_KN(E)` lookup table on a 0.5 keV grid (0..=3023.5 keV)
/// to eliminate `ln(1 + 2*alpha)` calls inside `forced_compton_weight`.
static KN_INV_4PI_LUT: LazyLock<Vec<f64>> = LazyLock::new(|| {
    (0..6048)
        .map(|i| {
            let e = f64::from(i) * 0.5;
            let alpha = e.max(0.05) / ELECTRON_REST_MASS_KEV;
            4.0 * PI / total_klein_nishina_cm2(alpha)
        })
        .collect()
});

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
/// using Kahn's/Klein-Nishina rejection method multiplied by the incoherent scattering function
/// $S(x, Z) / Z$ (`compton_` + `scatter_function_`).
pub fn compton_scatter<R: SimRng>(
    energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> (f64, f64) {
    let alpha = energy_kev / ELECTRON_REST_MASS_KEV;

    loop {
        // Kahn's rejection sampling for Klein-Nishina
        let (eps, cos_theta) = if alpha < 0.01 {
            // Low-energy Thomson fallback
            loop {
                let c = 2.0 * rng.uniform() - 1.0;
                if rng.uniform() <= f64::midpoint(1.0, c * c) {
                    let e = 1.0 / (1.0 + alpha * (1.0 - c));
                    break (e, c);
                }
            }
        } else {
            let a1 = 1.0 + 2.0 * alpha;
            let p1 = a1 / (a1 + 8.0);
            loop {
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
            }
        };

        let cos_t = cos_theta.clamp(-1.0, 1.0);
        // Fast O(1) incoherent scattering function S(x, Z) / Z rejection:
        // Only check when momentum transfer x < 2.0 (i.e., energy^2 * (1 - cos_t) < 2 * (2 * 12.398)^2)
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

/// Sample coherent (Rayleigh) scattering angle `cos_theta` using Thomson distribution weighted
/// by squared atomic form factor $[F(x, Z) / Z]^2$ (`rayleigh_`).
pub fn rayleigh_scatter<R: SimRng>(
    energy_kev: f64,
    table: &CrossSectionTable,
    rng: &mut R,
) -> f64 {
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

/// Forced Compton scattering probability per unit solid angle times $4\pi$ (`w_scattering_`):
/// given incoming photon energy `energy_kev` and forced scattering cosine `cos_theta`,
/// returns `(new_energy_kev, angular_pdf_4pi)` matching `w_scattering_` (pure Klein-Nishina
/// $\frac{4\pi}{\sigma_{\text{KN}}} \frac{d\sigma_{\text{KN}}}{d\Omega}$).
#[inline]
pub fn forced_compton_weight(energy_kev: f64, cos_theta: f64) -> (f64, f64) {
    let cos_t = cos_theta.clamp(-1.0, 1.0);
    let alpha = energy_kev / ELECTRON_REST_MASS_KEV;
    let eps = 1.0 / (1.0 + alpha * (1.0 - cos_t));
    let new_energy = energy_kev * eps;

    // Differential Klein-Nishina cross-section per electron: d(sigma)/d(Omega)
    let sin2 = (1.0 - cos_t * cos_t).max(0.0);
    let dsig_domega = 0.5 * R_E_SQ_CM2 * eps * eps * (eps + 1.0 / eps - sin2);

    // Fast LUT lookup for 4*pi / sigma_KN(alpha) on 0.5 keV grid (eliminates libm ln())
    let lut = &*KN_INV_4PI_LUT;
    let pos = (energy_kev * 2.0).clamp(0.0, (lut.len() - 1) as f64);
    let i0 = pos as usize;
    let i1 = (i0 + 1).min(lut.len() - 1);
    let frac = pos - (i0 as f64);
    let inv_4pi = lut[i0] + frac * (lut[i1] - lut[i0]);

    (new_energy, dsig_domega * inv_4pi)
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
pub fn sample_k_xray<R: SimRng>(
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
}
