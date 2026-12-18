//! Specialized collimator geometries: Pinhole (`phcol`), Fan-beam, and Slit-Slat (`slit*`).

use glam::DVec3;
use simind_core::Photon;

/// Analytical knife-edge / keel-edge pinhole collimator (`phcol`).
#[derive(Debug, Clone, Copy)]
pub struct PinholeCollimator {
    /// Z position of the pinhole aperture plane (cm).
    pub z_aperture_cm: f64,
    /// Z position of the detector face (cm).
    pub z_detector_cm: f64,
    /// Aperture radius (cm).
    pub aperture_radius_cm: f64,
    /// Maximum acceptance half-angle of the pinhole cone (radians).
    pub half_cone_rad: f64,
    /// Aperture lateral offset `(x, y)` (cm).
    pub offset_xy_cm: [f64; 2],
}

impl PinholeCollimator {
    /// Project `photon` through the pinhole aperture onto the detector plane.
    #[inline]
    pub fn transmit(&self, photon: &mut Photon) -> bool {
        self.transmit_with_penetration(photon, 0.0)
    }

    /// Project `photon` through a symmetric double-cone knife-edge pinhole with linear
    /// attenuation `mu_cm_inv` (`0.0` = opaque geometric knife-edge; `> 0.0` = Metzler exponential
    /// edge penetration setting `collimator_flag = 1`).
    #[inline]
    pub fn transmit_with_penetration(&self, photon: &mut Photon, mu_cm_inv: f64) -> bool {
        if photon.dir.z <= 1.0e-12 || photon.weight <= 0.0 {
            return false;
        }
        let dz_ap = self.z_aperture_cm - photon.pos.z;
        if dz_ap <= 0.0 {
            return false;
        }
        let cos_theta = photon.dir.z;
        if cos_theta < self.half_cone_rad.cos() {
            photon.weight = 0.0;
            return false;
        }
        let t_ap = dz_ap / cos_theta;
        let x_ap = photon.pos.x + photon.dir.x * t_ap - self.offset_xy_cm[0];
        let y_ap = photon.pos.y + photon.dir.y * t_ap - self.offset_xy_cm[1];
        let r2 = x_ap * x_ap + y_ap * y_ap;
        let r0_sq = self.aperture_radius_cm * self.aperture_radius_cm;
        if r2 > r0_sq {
            if mu_cm_inv <= 0.0 {
                photon.weight = 0.0;
                return false;
            }
            let delta_r = r2.sqrt() - self.aperture_radius_cm;
            let tan_alpha = self.half_cone_rad.tan().max(1.0e-3);
            let chord = 2.0 * delta_r / (tan_alpha * cos_theta);
            let atten = (-mu_cm_inv * chord).exp();
            if atten <= 1.0e-12 {
                photon.weight = 0.0;
                return false;
            }
            photon.weight *= atten;
            photon.collimator_flag = 1;
        } else {
            photon.collimator_flag = 0;
        }
        // Advance to detector face
        let dz_det = self.z_detector_cm - photon.pos.z;
        photon.pos = DVec3::new(
            photon.pos.x + (photon.dir.x / cos_theta) * dz_det,
            photon.pos.y + (photon.dir.y / cos_theta) * dz_det,
            self.z_detector_cm,
        );
        photon.weight > 0.0
    }
}

/// Converging/diverging fan-beam collimator (focuses in Y toward focal line at `focal_length_cm`).
#[derive(Debug, Clone, Copy)]
pub struct FanBeamCollimator {
    pub z_detector_cm: f64,
    pub length_cm: f64,
    pub focal_length_cm: f64,
    pub equiv_hole_radius_cm: f64,
    pub unit_cell_area_cm2: f64,
}

impl FanBeamCollimator {
    /// Transmit `photon` analytically through a fan-beam collimator focusing in Y.
    #[inline]
    pub fn transmit(&self, photon: &mut Photon) -> bool {
        if photon.dir.z <= 1.0e-12
            || photon.weight <= 0.0
            || self.equiv_hole_radius_cm <= 0.0
            || self.unit_cell_area_cm2 <= 0.0
        {
            return false;
        }
        let z_front = self.z_detector_cm - self.length_cm;
        let dz_det = self.z_detector_cm - photon.pos.z;
        if photon.pos.z > z_front + 1.0e-9 || dz_det < 0.0 {
            photon.weight = 0.0;
            return false;
        }
        let slope_x = photon.dir.x / photon.dir.z;
        let slope_y = photon.dir.y / photon.dir.z;
        let x_det = photon.pos.x + slope_x * dz_det;
        let y_det = photon.pos.y + slope_y * dz_det;

        // Local hole axis tilts toward focal line (y = 0, z = z_detector - focal_length)
        let ideal_slope_y = if self.focal_length_cm.abs() > 1.0e-6 {
            y_det / self.focal_length_cm
        } else {
            0.0
        };
        let d_lat = self.length_cm
            * (slope_x * slope_x + (slope_y - ideal_slope_y).powi(2)).sqrt();
        let r = self.equiv_hole_radius_cm;
        let t = d_lat / (2.0 * r);
        if t >= 1.0 {
            photon.weight = 0.0;
            return false;
        }
        let overlap = 2.0 * r * r * (t.acos() - t * (1.0 - t * t).max(0.0).sqrt());
        photon.weight *= overlap / self.unit_cell_area_cm2;
        photon.pos = DVec3::new(x_det, y_det, self.z_detector_cm);
        photon.collimator_flag = 0;
        photon.weight > 0.0
    }
}

/// 2D converging (`focal_length_cm > 0`) or diverging (`focal_length_cm < 0`) cone-beam collimator
/// (`CollimatorType::Converging` / `CollimatorType::Diverging`, SIMIND Index 55 codes `1` and `2`).
#[derive(Debug, Clone, Copy)]
pub struct ConeBeamCollimator {
    pub z_detector_cm: f64,
    pub length_cm: f64,
    pub focal_length_cm: f64,
    pub equiv_hole_radius_cm: f64,
    pub unit_cell_area_cm2: f64,
}

impl ConeBeamCollimator {
    /// Transmit `photon` analytically through a 2D converging/diverging collimator focusing in `(X, Y)`.
    #[inline]
    pub fn transmit(&self, photon: &mut Photon) -> bool {
        if photon.dir.z <= 1.0e-12
            || photon.weight <= 0.0
            || self.equiv_hole_radius_cm <= 0.0
            || self.unit_cell_area_cm2 <= 0.0
        {
            return false;
        }
        let z_front = self.z_detector_cm - self.length_cm;
        let dz_det = self.z_detector_cm - photon.pos.z;
        if photon.pos.z > z_front + 1.0e-9 || dz_det < 0.0 {
            photon.weight = 0.0;
            return false;
        }
        let slope_x = photon.dir.x / photon.dir.z;
        let slope_y = photon.dir.y / photon.dir.z;
        let x_det = photon.pos.x + slope_x * dz_det;
        let y_det = photon.pos.y + slope_y * dz_det;

        let (ideal_slope_x, ideal_slope_y) = if self.focal_length_cm.abs() > 1.0e-6 {
            (x_det / self.focal_length_cm, y_det / self.focal_length_cm)
        } else {
            (0.0, 0.0)
        };
        let d_lat = self.length_cm
            * ((slope_x - ideal_slope_x).powi(2) + (slope_y - ideal_slope_y).powi(2)).sqrt();
        let r = self.equiv_hole_radius_cm;
        let t = d_lat / (2.0 * r);
        if t >= 1.0 {
            photon.weight = 0.0;
            return false;
        }
        let overlap = 2.0 * r * r * (t.acos() - t * (1.0 - t * t).max(0.0).sqrt());
        photon.weight *= overlap / self.unit_cell_area_cm2;
        photon.pos = DVec3::new(x_det, y_det, self.z_detector_cm);
        photon.collimator_flag = 0;
        photon.weight > 0.0
    }
}

/// Slit-slat collimator (`slit*` arrays in `/c_global1_/`): pinhole slit in Y + parallel slats in X.
#[derive(Debug, Clone, Copy)]
pub struct SlitSlatCollimator {
    pub z_slit_cm: f64,
    pub z_detector_cm: f64,
    pub slit_half_width_y_cm: f64,
    pub slat_length_cm: f64,
    pub slat_gap_x_cm: f64,
    pub slat_pitch_x_cm: f64,
}

impl SlitSlatCollimator {
    /// Transmit `photon` through slit in Y and parallel slats in X.
    #[inline]
    pub fn transmit(&self, photon: &mut Photon) -> bool {
        self.transmit_with_penetration(photon, 0.0)
    }

    /// Transmit `photon` through a knife-edge Y-slit (with optional exponential edge penetration
    /// when `mu_cm_inv > 0.0`) and parallel X-slats.
    #[inline]
    pub fn transmit_with_penetration(&self, photon: &mut Photon, mu_cm_inv: f64) -> bool {
        if photon.dir.z <= 1.0e-12 || photon.weight <= 0.0 {
            return false;
        }
        let dz_slit = self.z_slit_cm - photon.pos.z;
        if dz_slit <= 0.0 {
            return false;
        }
        let y_slit = photon.pos.y + (photon.dir.y / photon.dir.z) * dz_slit;
        let abs_y = y_slit.abs();
        let penetrated = if abs_y > self.slit_half_width_y_cm {
            if mu_cm_inv <= 0.0 {
                photon.weight = 0.0;
                return false;
            }
            let delta_y = abs_y - self.slit_half_width_y_cm;
            // Standard 60-degree full knife-edge opening (half-angle 30 deg, tan = 1/sqrt(3))
            let tan_alpha = 0.577_350_269_189_625_8;
            let chord = 2.0 * delta_y / (tan_alpha * photon.dir.z);
            let atten = (-mu_cm_inv * chord).exp();
            if atten <= 1.0e-12 {
                photon.weight = 0.0;
                return false;
            }
            photon.weight *= atten;
            true
        } else {
            false
        };
        // Parallel-slat triangular acceptance in X
        let dx_lat = self.slat_length_cm * (photon.dir.x / photon.dir.z).abs();
        if dx_lat >= self.slat_gap_x_cm {
            photon.weight = 0.0;
            return false;
        }
        let gtf_x = (self.slat_gap_x_cm - dx_lat) / self.slat_pitch_x_cm.max(1.0e-6);
        let dz_det = self.z_detector_cm - photon.pos.z;
        photon.pos = DVec3::new(
            photon.pos.x + (photon.dir.x / photon.dir.z) * dz_det,
            photon.pos.y + (photon.dir.y / photon.dir.z) * dz_det,
            self.z_detector_cm,
        );
        photon.weight *= gtf_x;
        photon.collimator_flag = i32::from(penetrated);
        photon.weight > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinhole_fanbeam_and_slitslat_magnification_and_cutoff_invariants() {
        // 1. Pinhole: magnification M = -(z_det - z_ap) / (z_ap - z_src) = -20 / 10 = -2.0
        let ph = PinholeCollimator {
            z_aperture_cm: 10.0,
            z_detector_cm: 30.0,
            aperture_radius_cm: 0.25,
            half_cone_rad: 35.0_f64.to_radians(),
            offset_xy_cm: [0.0, 0.0],
        };
        assert!(!ph.transmit(&mut Photon::new(DVec3::ZERO, DVec3::NEG_Z, 140.0, 1.0)));
        assert!(!ph.transmit(&mut Photon::new(DVec3::new(0.0, 0.0, 15.0), DVec3::Z, 140.0, 1.0)));

        let mut miss_ap = Photon::new(DVec3::new(2.0, 0.0, 0.0), DVec3::Z, 140.0, 1.0);
        assert!(!ph.transmit(&mut miss_ap) && miss_ap.weight == 0.0);

        let steep_dir = DVec3::new(10.0, 0.0, 10.0).normalize();
        let mut steep = Photon::new(DVec3::new(-10.0, 0.0, 0.0), steep_dir, 140.0, 1.0);
        assert!(!ph.transmit(&mut steep) && steep.weight == 0.0);

        let src_p = DVec3::new(-2.0, 1.0, 0.0);
        let dir_through_ap = (DVec3::new(0.0, 0.0, 10.0) - src_p).normalize();
        let mut hit_ph = Photon::new(src_p, dir_through_ap, 140.0, 1.0);
        assert!(ph.transmit(&mut hit_ph));
        assert!((hit_ph.pos.x - 4.0).abs() < 1e-12);
        assert!((hit_ph.pos.y - (-2.0)).abs() < 1e-12);
        assert!((hit_ph.pos.z - 30.0).abs() < 1e-12);

        // 2. FanBeam: focused ray aligned with focal line achieves peak GTF; f=0 acts as parallel-hole
        let fb = FanBeamCollimator {
            z_detector_cm: 25.0,
            length_cm: 4.0,
            focal_length_cm: 50.0,
            equiv_hole_radius_cm: 0.15,
            unit_cell_area_cm2: 0.10,
        };
        assert!(!fb.transmit(&mut Photon::new(DVec3::ZERO, DVec3::NEG_Z, 140.0, 1.0)));
        let mut fb_wide = Photon::new(DVec3::ZERO, DVec3::new(0.5, 0.0, 0.866), 140.0, 1.0);
        assert!(!fb.transmit(&mut fb_wide) && fb_wide.weight == 0.0);

        // Ray from focal point (0, 0, z_det - focal = -25) hitting (0, 5, 25) has slope_y == y_det / focal => t == 0!
        let f_dir = DVec3::new(0.0, 5.0, 50.0).normalize();
        let mut fb_focus = Photon::new(DVec3::new(0.0, 0.0, -25.0), f_dir, 140.0, 1.0);
        assert!(fb.transmit(&mut fb_focus));
        let expected_open = std::f64::consts::PI * 0.15 * 0.15 / 0.10;
        assert!((fb_focus.weight - expected_open).abs() < 1e-12);

        let fb_par = FanBeamCollimator { focal_length_cm: 0.0, ..fb };
        assert!(fb_par.transmit(&mut Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0)));

        // 3. SlitSlat: pinhole inversion in Y + triangular parallel-slat acceptance in X
        let ss = SlitSlatCollimator {
            z_slit_cm: 10.0,
            z_detector_cm: 25.0,
            slit_half_width_y_cm: 0.15,
            slat_length_cm: 4.0,
            slat_gap_x_cm: 0.20,
            slat_pitch_x_cm: 0.25,
        };
        assert!(!ss.transmit(&mut Photon::new(DVec3::ZERO, DVec3::NEG_Z, 140.0, 1.0)));
        assert!(!ss.transmit(&mut Photon::new(DVec3::new(0.0, 0.0, 12.0), DVec3::Z, 140.0, 1.0)));
        let mut ss_miss_y = Photon::new(DVec3::new(0.0, 2.0, 0.0), DVec3::Z, 140.0, 1.0);
        assert!(!ss.transmit(&mut ss_miss_y) && ss_miss_y.weight == 0.0);
        let mut ss_miss_x = Photon::new(DVec3::ZERO, DVec3::new(0.2, 0.0, 0.9798).normalize(), 140.0, 1.0);
        assert!(!ss.transmit(&mut ss_miss_x) && ss_miss_x.weight == 0.0);

        let mut ss_hit = Photon::new(DVec3::new(3.0, 0.0, 0.0), DVec3::Z, 140.0, 1.0);
        assert!(ss.transmit(&mut ss_hit));
        assert!((ss_hit.pos.x - 3.0).abs() < 1e-12 && (ss_hit.weight - 0.8).abs() < 1e-12);

        // Zero-radius / zero-area FanBeam must return false cleanly without NaN weight corruption
        let fb_zero = FanBeamCollimator {
            z_detector_cm: 25.0,
            length_cm: 4.0,
            focal_length_cm: 50.0,
            equiv_hole_radius_cm: 0.0,
            unit_cell_area_cm2: 0.0,
        };
        let mut p_fbz = Photon::new(DVec3::ZERO, DVec3::Z, 140.0, 1.0);
        assert!(!fb_zero.transmit(&mut p_fbz));
        assert!(p_fbz.weight.is_finite());

        // 4. Knife-edge exponential penetration for Pinhole and SlitSlat (Metzler model):
        //    rays grazing just outside aperture_radius_cm attenuate as exp(-mu * d_edge) when mu > 0,
        //    setting collimator_flag = 1 (septal penetration), whereas mu <= 0 rejects cleanly.
        let mut graze_ph = Photon::new(DVec3::new(0.28, 0.0, 0.0), DVec3::Z, 364.0, 1.0);
        assert!(!ph.transmit_with_penetration(&mut graze_ph.clone(), 0.0));
        assert!(ph.transmit_with_penetration(&mut graze_ph, 25.0));
        assert!(graze_ph.weight > 0.0 && graze_ph.weight < 1.0);
        assert_eq!(graze_ph.collimator_flag, 1);

        let mut graze_ss = Photon::new(DVec3::new(0.0, 0.17, 0.0), DVec3::Z, 364.0, 1.0);
        assert!(!ss.transmit_with_penetration(&mut graze_ss.clone(), 0.0));
        assert!(ss.transmit_with_penetration(&mut graze_ss, 25.0));
        assert!(graze_ss.weight > 0.0 && graze_ss.weight < 0.8);
        assert_eq!(graze_ss.collimator_flag, 1);
    }
}
