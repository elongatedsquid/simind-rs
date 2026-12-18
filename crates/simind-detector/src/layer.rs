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
    transport_cover_layer_bounded(
        photon,
        thickness_cm,
        table,
        exclude_mask,
        simulate_xrays,
        cutoff_kev,
        |_, _| true,
        rng,
    )
}

/// Transport a photon through a protective cover slab while enforcing lateral detector aperture
/// bounds on entry, intermediate scatter sites, and rear exit (`z = z_back`).
#[expect(clippy::too_many_arguments, reason = "bounded cover transport kernel")]
pub fn transport_cover_layer_bounded<R, F>(
    photon: &mut Photon,
    thickness_cm: f64,
    table: &CrossSectionTable,
    exclude_mask: u8,
    simulate_xrays: bool,
    cutoff_kev: f64,
    inside_aperture: F,
    rng: &mut R,
) -> bool
where
    R: SimRng,
    F: Fn(f64, f64) -> bool,
{
    if photon.dir.z <= 0.0
        || photon.energy_kev <= cutoff_kev
        || photon.weight <= 0.0
        || !inside_aperture(photon.pos.x, photon.pos.y)
    {
        return false;
    }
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
                return inside_aperture(photon.pos.x, photon.pos.y);
            }
            return false;
        }

        let step = -rng.uniform().max(1.0e-30).ln() / cs.total;
        let next_z = photon.pos.z + photon.dir.z * step;

        if next_z >= z_back && photon.dir.z > 0.0 {
            let dz = z_back - photon.pos.z;
            photon.advance(dz / photon.dir.z);
            return inside_aperture(photon.pos.x, photon.pos.y);
        }
        if next_z <= z_front && photon.dir.z < 0.0 {
            return false;
        }

        photon.advance(step);
        if !inside_aperture(photon.pos.x, photon.pos.y) {
            return false;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use simind_core::{CrossSectionSample, XoshiroRng};

    fn make_cover_table(photo: f64, compton: f64, coherent: f64, pair: f64) -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: "al_pb".to_owned(),
            density_g_cm3: 1.0,
            effective_z: 13.0,
            fluorescence_yield: [0.9, 0.0, 0.0],
            k_xray_energy_kev: [30.0, 35.0, 0.0, 0.0, 0.0, 0.0],
            k_xray_rel_prob: [0.8, 0.0, 0.0],
            max_energy_kev: 2000.0,
            is_solid_state: false,
            rel_mass: [1.0, 0.0, 0.0],
            k_binding_energy_kev: [40.0, 0.0, 0.0],
            x_momentum: vec![0.0, 2.0],
            scatter_functions: vec![0.0, 13.0],
            form_factors: vec![13.0, 1.0],
            photo: vec![photo; 1000],
            compton: vec![compton; 1000],
            coherent: vec![coherent; 1000],
            pair: vec![pair; 1000],
            linear_lut: vec![CrossSectionSample::new(photo, compton, coherent, pair); 1000],
            linear_lut_f32: Vec::new(),
            scatter_ratio_fast: Vec::new(),
            rayleigh_q_grid: Vec::new(),
            rayleigh_cdf: Vec::new(),
        };
        t.rebuild_lut();
        t
    }

    #[test]
    fn cover_layer_transparency_xray_scatter_and_beer_lambert_invariants() {
        let mut rng = XoshiroRng::from_seed_u64(99);
        let zero_tbl = make_cover_table(0.0, 0.0, 0.0, 0.0);
        let mix_tbl = make_cover_table(0.6, 0.6, 0.6, 0.2);

        // Zero thickness and transparent slab behavior
        let mut p0 = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 140.0, 1.0);
        assert!(transport_cover_layer(&mut p0, 0.0, &mix_tbl, 0, true, 5.0, &mut rng));
        assert!(transport_cover_layer(&mut p0, 1.5, &zero_tbl, 0, true, 5.0, &mut rng));
        assert!((p0.pos.z - 21.5).abs() < 1e-12);

        let mut p_back = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::NEG_Z, 140.0, 1.0);
        assert!(!transport_cover_layer(&mut p_back, 1.5, &zero_tbl, 0, true, 5.0, &mut rng));

        let mut p_cut = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 3.0, 1.0);
        assert!(!transport_cover_layer(&mut p_cut, 1.5, &mix_tbl, 0, true, 5.0, &mut rng));

        // Mixed interaction slab: exercises Photoelectric + K-X-ray, Compton, Rayleigh, Pair, front backscatter
        let mut passed = 0usize;
        let mut saw_xray = false;
        let mut saw_cov_scat = false;
        for _ in 0..1000 {
            let mut ph = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 140.0, 1.0);
            if transport_cover_layer(&mut ph, 0.8, &mix_tbl, 0, true, 5.0, &mut rng) {
                passed += 1;
                assert!((ph.pos.z - 20.8).abs() < 1e-11 && ph.dir.z > 0.0);
                saw_xray |= ph.is_xray;
                saw_cov_scat |= ph.cover_scatter_order > 0;
            }
        }
        assert!(passed > 50 && saw_xray && saw_cov_scat);

        // Extremely thick pure-Rayleigh slab hits 32-step multiple-scattering cap cleanly
        let ray_only = make_cover_table(0.0, 0.0, 50.0, 0.0);
        let mut trapped = 0usize;
        for _ in 0..100 {
            let mut ph = Photon::new(DVec3::new(0.0, 0.0, 20.0), DVec3::Z, 140.0, 1.0);
            trapped += usize::from(!transport_cover_layer(&mut ph, 100.0, &ray_only, 0, false, 5.0, &mut rng));
        }
        assert!(trapped > 50);
    }
}
