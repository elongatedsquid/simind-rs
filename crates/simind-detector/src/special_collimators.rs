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
        if photon.dir.z <= 1.0e-12 || photon.weight <= 0.0 {
            return false;
        }
        let dz_ap = self.z_aperture_cm - photon.pos.z;
        if dz_ap <= 0.0 {
            return false;
        }
        let t_ap = dz_ap / photon.dir.z;
        let x_ap = photon.pos.x + photon.dir.x * t_ap - self.offset_xy_cm[0];
        let y_ap = photon.pos.y + photon.dir.y * t_ap - self.offset_xy_cm[1];
        if x_ap * x_ap + y_ap * y_ap > self.aperture_radius_cm * self.aperture_radius_cm {
            photon.weight = 0.0;
            return false;
        }
        let cos_theta = photon.dir.z;
        if cos_theta < self.half_cone_rad.cos() {
            photon.weight = 0.0;
            return false;
        }
        // Advance to detector face
        let dz_det = self.z_detector_cm - photon.pos.z;
        photon.pos = DVec3::new(
            photon.pos.x + (photon.dir.x / photon.dir.z) * dz_det,
            photon.pos.y + (photon.dir.y / photon.dir.z) * dz_det,
            self.z_detector_cm,
        );
        photon.collimator_flag = 0;
        true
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
        if photon.dir.z <= 1.0e-12 || photon.weight <= 0.0 {
            return false;
        }
        let dz_det = self.z_detector_cm - photon.pos.z;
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
        if photon.dir.z <= 1.0e-12 || photon.weight <= 0.0 {
            return false;
        }
        let dz_slit = self.z_slit_cm - photon.pos.z;
        if dz_slit <= 0.0 {
            return false;
        }
        let y_slit = photon.pos.y + (photon.dir.y / photon.dir.z) * dz_slit;
        if y_slit.abs() > self.slit_half_width_y_cm {
            photon.weight = 0.0;
            return false;
        }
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
        photon.collimator_flag = 0;
        photon.weight > 0.0
    }
}
