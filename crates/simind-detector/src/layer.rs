//! Protective detector cover layer (`layer_`).

use simind_core::{CrossSectionTable, InteractionKind, Photon, SimRng};
use simind_physics::{
    compton_scatter, rayleigh_scatter, rotate_direction, sample_interaction, sample_k_xray,
};
use std::f64::consts::TAU;

/// Transport a photon through a thin protective cover slab of thickness `thickness_cm`
/// in front of the crystal (`layer_`).
///
/// Returns `true` if the photon exits the back of the cover toward the crystal (`dir.z > 0`),
/// or `false` if absorbed or backscattered out of the front.
pub fn transport_cover_layer<R: SimRng>(
    photon: &mut Photon,
    thickness_cm: f64,
    table: &CrossSectionTable,
    exclude_mask: u8,
    simulate_xrays: bool,
    cutoff_kev: f64,
    rng: &mut R,
) -> bool {
    if thickness_cm <= 0.0 {
        return true;
    }

    let z_front = photon.pos.z;
    let z_back = z_front + thickness_cm;

    for _ in 0..32 {
        if photon.energy_kev <= cutoff_kev || photon.weight <= 0.0 {
            return false;
        }
        let cs = table.lookup(photon.energy_kev, exclude_mask);
        if cs.total <= 0.0 {
            // Transparent
            if photon.dir.z > 0.0 {
                let dz = z_back - photon.pos.z;
                photon.advance(dz / photon.dir.z);
                return true;
            }
            return false;
        }

        let step = -rng.uniform().max(1.0e-30).ln() / cs.total;
        let next_z = photon.pos.z + photon.dir.z * step;

        if next_z >= z_back && photon.dir.z > 0.0 {
            let dz = z_back - photon.pos.z;
            photon.advance(dz / photon.dir.z);
            return true;
        }
        if next_z <= z_front && photon.dir.z < 0.0 {
            return false;
        }

        photon.advance(step);
        match sample_interaction(cs, rng) {
            InteractionKind::Photoelectric => {
                if simulate_xrays
                    && let Some(e_xray) = sample_k_xray(photon.energy_kev, table, rng)
                {
                    photon.energy_kev = e_xray;
                    photon.dir = simind_physics::sample_isotropic(rng);
                    photon.is_xray = true;
                    continue;
                }
                return false;
            }
            InteractionKind::Compton => {
                let (cos_t, new_e) = compton_scatter(photon.energy_kev, table, rng);
                photon.energy_kev = new_e;
                photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                photon.cover_scatter_order += 1;
            }
            InteractionKind::Rayleigh => {
                let cos_t = rayleigh_scatter(photon.energy_kev, table, rng);
                photon.dir = rotate_direction(photon.dir, cos_t, TAU * rng.uniform());
                photon.cover_scatter_order += 1;
            }
            InteractionKind::PairProduction => {
                return false;
            }
        }
    }
    false
}
