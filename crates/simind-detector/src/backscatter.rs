//! Backscatter compartment behind the crystal (PMT / lightguide slab, `back_scatter_`).

use simind_core::{fast_ln, CrossSectionTable, InteractionKind, Photon, SimRng};
use simind_physics::{
    compton_scatter, rayleigh_scatter, rotate_direction_trig, sample_interaction,
};

/// Transport a photon that has exited the back of the crystal (`z = z_crystal_back`)
/// through the backscatter slab of thickness `thickness_cm` (`back_scatter_`).
///
/// Returns `true` if the photon scatters back across `z = z_crystal_back` into the crystal (`dir.z < 0`),
/// or `false` if it escapes out the back or is absorbed.
#[expect(clippy::too_many_arguments, reason = "flat physics kernel parameters")]
pub fn transport_backscatter<R: SimRng>(
    photon: &mut Photon,
    z_crystal_back: f64,
    thickness_cm: f64,
    table: &CrossSectionTable,
    exclude_mask: u8,
    max_scatter: u32,
    cutoff_kev: f64,
    rng: &mut R,
) -> bool {
    if thickness_cm <= 0.0 || max_scatter == 0 {
        return false;
    }

    let z_rear = z_crystal_back + thickness_cm;

    while photon.backscatter_order < max_scatter {
        if photon.energy_kev <= cutoff_kev || photon.weight <= 0.0 {
            return false;
        }
        let cs = table.lookup(photon.energy_kev, exclude_mask);
        if cs.total <= 0.0 {
            return false;
        }

        let step = -fast_ln(rng.uniform().max(1.0e-30)) * cs.inv_total;
        let next_z = photon.pos.z + photon.dir.z * step;

        // Re-entered crystal through front face of backscatter slab
        if next_z <= z_crystal_back && photon.dir.z < 0.0 {
            let dz = z_crystal_back - photon.pos.z;
            photon.advance(dz / photon.dir.z);
            return true;
        }
        // Escaped out the rear of the backscatter slab
        if next_z >= z_rear && photon.dir.z > 0.0 {
            return false;
        }

        photon.advance(step);
        match sample_interaction(cs, rng) {
            InteractionKind::Photoelectric | InteractionKind::PairProduction => return false,
            InteractionKind::Compton => {
                let (cos_t, new_e) = compton_scatter(photon.energy_kev, table, rng);
                let (c_phi, s_phi) = rng.unit_circle();
                photon.energy_kev = new_e;
                photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                photon.backscatter_order += 1;
            }
            InteractionKind::Rayleigh => {
                let cos_t = rayleigh_scatter(photon.energy_kev, table, rng);
                let (c_phi, s_phi) = rng.unit_circle();
                photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                photon.backscatter_order += 1;
            }
        }
    }

    false
}
