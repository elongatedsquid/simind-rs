//! Backscatter compartment behind the crystal (PMT / lightguide slab, `back_scatter_`).

use simind_core::{fast_ln, CrossSectionTable, InteractionKind, Photon, SimRng};
use simind_physics::{
    compton_scatter_trig, rayleigh_scatter, rotate_direction_trig, sample_interaction,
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
    transport_backscatter_bounded(
        photon,
        z_crystal_back,
        thickness_cm,
        table,
        table,
        exclude_mask,
        max_scatter,
        cutoff_kev,
        |_, _| true,
        rng,
    )
}

/// Transport a photon through the backscatter slab with per-step lateral aperture checks
/// (`back_scatter_` `0x41f3ac..0x41f405`) and an explicit angular `scatter_table` (allowing
/// opt-in `fortran_v8_compat` `IMAT = 3` parity).
#[expect(clippy::too_many_arguments, reason = "flat physics kernel parameters")]
pub fn transport_backscatter_bounded<R, F>(
    photon: &mut Photon,
    z_crystal_back: f64,
    thickness_cm: f64,
    table: &CrossSectionTable,
    scatter_table: &CrossSectionTable,
    exclude_mask: u8,
    max_scatter: u32,
    cutoff_kev: f64,
    inside_aperture: F,
    rng: &mut R,
) -> bool
where
    R: SimRng,
    F: Fn(f64, f64) -> bool,
{
    if thickness_cm <= 0.0 || max_scatter == 0 {
        return false;
    }

    // Match Fortran back_scatter_ (0x41f2c7): reset backscatter counter per compartment entry.
    photon.backscatter_order = 0;
    let z_rear = z_crystal_back + thickness_cm;

    loop {
        if photon.energy_kev <= cutoff_kev || photon.weight <= 0.0 {
            return false;
        }
        let cs = table.lookup(photon.energy_kev, exclude_mask);
        if cs.total <= 0.0 {
            return false;
        }

        let step = -fast_ln(rng.uniform().max(1.0e-30)) * cs.inv_total;
        let next_z = photon.pos.z + photon.dir.z * step;

        // Re-entered crystal through front face of backscatter slab (checked BEFORE max_scatter termination
        // so a photon on its final allowed backscatter can step back into the crystal).
        if next_z <= z_crystal_back && photon.dir.z < 0.0 {
            let dz = z_crystal_back - photon.pos.z;
            photon.advance(dz / photon.dir.z);
            return inside_aperture(photon.pos.x, photon.pos.y);
        }
        // Escaped out the rear of the backscatter slab
        if next_z >= z_rear && photon.dir.z > 0.0 {
            return false;
        }

        if photon.backscatter_order >= max_scatter {
            return false;
        }

        photon.advance(step);
        if !inside_aperture(photon.pos.x, photon.pos.y) {
            return false;
        }
        match sample_interaction(cs, rng) {
            InteractionKind::Photoelectric | InteractionKind::PairProduction => return false,
            InteractionKind::Compton => {
                let (cos_t, new_e, c_phi, s_phi) =
                    compton_scatter_trig(photon.energy_kev, scatter_table, rng);
                photon.energy_kev = new_e;
                photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                photon.backscatter_order += 1;
            }
            InteractionKind::Rayleigh => {
                let cos_t = rayleigh_scatter(photon.energy_kev, scatter_table, rng);
                let (c_phi, s_phi) = rng.unit_circle();
                photon.dir = rotate_direction_trig(photon.dir, cos_t, c_phi, s_phi);
                photon.backscatter_order += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use simind_core::{CrossSectionSample, XoshiroRng};

    fn make_bs_table(photo: f64, compton: f64, coherent: f64, pair: f64) -> CrossSectionTable {
        let mut t = CrossSectionTable {
            material: "pmt".to_owned(),
            density_g_cm3: 1.0,
            effective_z: 10.0,
            fluorescence_yield: [0.0; 3],
            k_xray_energy_kev: [0.0; 6],
            k_xray_rel_prob: [0.0; 3],
            max_energy_kev: 2000.0,
            is_solid_state: false,
            rel_mass: [0.0; 3],
            k_binding_energy_kev: [0.0; 3],
            x_momentum: vec![0.0, 2.0],
            scatter_functions: vec![0.0, 10.0],
            form_factors: vec![10.0, 1.0],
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
    fn backscatter_transport_reentry_escape_and_guard_invariants() {
        let mut rng = XoshiroRng::from_seed_u64(42);
        let tbl = make_bs_table(0.05, 0.8, 0.4, 0.05);
        let zero_tbl = make_bs_table(0.0, 0.0, 0.0, 0.0);

        let mut p = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 140.0, 1.0);
        assert!(!transport_backscatter(&mut p, 26.0, 0.0, &tbl, 0, 5, 10.0, &mut rng));
        assert!(!transport_backscatter(&mut p, 26.0, 5.0, &tbl, 0, 0, 10.0, &mut rng));
        assert!(!transport_backscatter(&mut p, 26.0, 5.0, &zero_tbl, 0, 5, 10.0, &mut rng));

        let mut low_e = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 5.0, 1.0);
        assert!(!transport_backscatter(&mut low_e, 26.0, 5.0, &tbl, 0, 5, 10.0, &mut rng));

        // Simulate ensemble: every re-entering photon must land exactly on z_crystal_back with dir.z < 0
        let mut reentered = 0usize;
        let mut escaped_or_abs = 0usize;
        for _ in 0..800 {
            let mut ph = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 140.0, 1.0);
            if transport_backscatter(&mut ph, 26.0, 2.0, &tbl, 0, 2, 10.0, &mut rng) {
                reentered += 1;
                assert!((ph.pos.z - 26.0).abs() < 1e-11);
                assert!(ph.dir.z < 0.0);
                assert!(ph.energy_kev <= 140.0);
                assert!((1..=2).contains(&ph.backscatter_order));
            } else {
                escaped_or_abs += 1;
            }
        }
        assert!(reentered > 20 && escaped_or_abs > 100);

        // max_scatter == 1 MUST still allow photons to re-enter the crystal after their 1st scatter,
        // and backscatter_order resets on each entry into the backscatter compartment (matching Fortran back_scatter_).
        let mut reentered_m1 = 0usize;
        for _ in 0..800 {
            let mut ph = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 140.0, 1.0);
            ph.backscatter_order = 1; // left over from a prior round-trip
            if transport_backscatter(&mut ph, 26.0, 4.0, &tbl, 0, 1, 10.0, &mut rng) {
                reentered_m1 += 1;
                assert_eq!(ph.backscatter_order, 1);
                assert!((ph.pos.z - 26.0).abs() < 1e-11 && ph.dir.z < 0.0);
            }
        }
        assert!(reentered_m1 > 15, "max_scatter=1 reentered={reentered_m1} (expected > 15)");
    }

    #[test]
    fn backscatter_intermediate_lateral_escape_and_scatter_table_override() {
        let mut rng = XoshiroRng::from_seed_u64(99);
        let tbl = make_bs_table(0.0, 1.5, 0.5, 0.0);

        // Narrow 0.02 cm aperture on a 10 cm thick slab: multi-scatter paths that wander outside
        // |x| <= 0.02 or |y| <= 0.02 on intermediate steps must terminate immediately (Fortran 0x41f3ac..0x41f405).
        let mut unbounded_hits = 0usize;
        let mut bounded_hits = 0usize;
        for seed in 0..400_u64 {
            let mut r1 = XoshiroRng::from_seed_u64(10_000 + seed);
            let mut p1 = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 140.0, 1.0);
            if transport_backscatter(&mut p1, 26.0, 10.0, &tbl, 0, 10, 10.0, &mut r1)
                && p1.pos.x.abs() <= 0.25
                && p1.pos.y.abs() <= 0.25
            {
                unbounded_hits += 1;
            }

            let mut r2 = XoshiroRng::from_seed_u64(10_000 + seed);
            let mut p2 = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 140.0, 1.0);
            if transport_backscatter_bounded(
                &mut p2,
                26.0,
                10.0,
                &tbl,
                &tbl,
                0,
                10,
                10.0,
                |x, y| x.abs() <= 0.25 && y.abs() <= 0.25,
                &mut r2,
            ) {
                assert!(p2.pos.x.abs() <= 0.25 && p2.pos.y.abs() <= 0.25);
                bounded_hits += 1;
            }
        }
        assert!(
            bounded_hits < unbounded_hits,
            "intermediate lateral escape check had no effect: bounded={bounded_hits}, unbounded={unbounded_hits}"
        );

        // Scatter-table override (`fortran_v8_compat` IMAT=3): forbids forward Compton when S(x<=8)=0
        let mut hi_z_scat = make_bs_table(0.0, 1.5, 0.0, 0.0);
        hi_z_scat.effective_z = 53.0;
        hi_z_scat.x_momentum = vec![0.0, 8.0, 20.0];
        hi_z_scat.scatter_functions = vec![0.0, 0.0, 53.0];
        hi_z_scat.rebuild_lut();
        let pure_compton_bs = make_bs_table(0.0, 5.0, 0.0, 0.0);
        let mut ph = Photon::new(DVec3::new(0.0, 0.0, 26.0), DVec3::Z, 140.0, 1.0);
        let _ = transport_backscatter_bounded(
            &mut ph,
            26.0,
            10.0,
            &pure_compton_bs,
            &hi_z_scat,
            0,
            1,
            10.0,
            |_, _| true,
            &mut rng,
        );
        // After 1 Compton scatter with x > 8 A^-1 at 140 keV, cos_theta < 0 (backscattered!), so energy < 110 keV
        assert!(
            ph.energy_kev < 110.0,
            "expected large-angle Compton from hi_z_scat override, got E={}",
            ph.energy_kev
        );
    }
}
