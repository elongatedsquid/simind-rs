//! Modern TOML simulation specification (`sim.toml`) replacing `.smc`, `simind.ini`,
//! `.erf`, `.win`, `.inp`, `.zub`, and `ranmar.num`.

use crate::error::{IoError, Result};
use crate::pack::PhysicsDatabase;
use serde::{Deserialize, Serialize};
use simind_core::{EnergyResModel, EnergyWindow, IniConfig, SimConfig};
use std::fs;
use std::path::Path;

/// Complete human-readable TOML simulation specification (`sim.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[derive(Default)]
pub struct SimSpec {
    pub simulation: SimulationSection,
    pub source: SourceSection,
    pub phantom: PhantomSection,
    pub collimator: CollimatorSection,
    pub detector: DetectorSection,
    pub orbit: OrbitSection,
    pub scoring: ScoringSection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SimulationSection {
    pub histories: u64,
    pub seed: u64,
    pub max_scatter_orders: u32,
    pub cutoff_kev: f64,
    pub linear_theta_sampling: bool,
    pub simulate_phantom_scatter: bool,
    /// Optional opt-in Fortran SIMIND V8.0 binary compatibility mode (`false` by default).
    pub fortran_v8_compat: bool,
}

impl Default for SimulationSection {
    fn default() -> Self {
        Self {
            histories: 1_000_000,
            seed: 42,
            max_scatter_orders: 3,
            cutoff_kev: 0.0,
            linear_theta_sampling: true,
            simulate_phantom_scatter: true,
            fortran_v8_compat: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JaszczakSphereSpec {
    pub center_cm: [f64; 3],
    pub radii_cm: [f64; 3],
    pub activity_rel: f64,
}

impl Default for JaszczakSphereSpec {
    fn default() -> Self {
        Self {
            center_cm: [0.0, 0.0, 0.0],
            radii_cm: [1.0, 1.0, 1.0],
            activity_rel: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SourceSection {
    /// `"point"`, `"ellipsoid"`, `"box"`, `"horizontal_cylinder"`, `"vertical_cylinder"`,
    /// `"voxel"`, `"jaszczak"`, `"myocardium"`, or `"transmission"`.
    pub kind: String,
    /// Monoenergetic photon energy in keV (used when `isotope` is `None`).
    pub energy_kev: f64,
    /// Optional isotope name from `physics.pack` (e.g. `"tc99m"`, `"i131"`).
    pub isotope: Option<String>,
    pub activity_mbq: f64,
    pub photons_per_decay: f64,
    pub half_dims_cm: [f64; 3],
    pub position_cm: [f64; 3],
    /// Optional `NIfTI` voxel activity volume (`.nii` / `.nii.gz`) when `kind = "voxel"`.
    pub file: Option<String>,
    /// Jaszczak hot spheres when `kind = "jaszczak"`.
    pub spheres: Vec<JaszczakSphereSpec>,
    /// Left-ventricle wall thickness (cm) when `kind = "myocardium"`.
    pub myocard_wall_thickness_cm: f64,
    /// Optional perfusion defect angular wedge `[phi_min_deg, phi_max_deg]` when `kind = "myocardium"`.
    pub myocard_defect_deg: Option<[f64; 2]>,
    /// Optional explicit half-cone emission angle in degrees (`(0, 90]`, mapping to `.smc` Index 19 = `-deg`).
    pub cone_angle_deg: Option<f64>,
}

impl Default for SourceSection {
    fn default() -> Self {
        Self {
            kind: "point".to_owned(),
            energy_kev: 140.0,
            isotope: None,
            activity_mbq: 1.0,
            photons_per_decay: 1.0,
            half_dims_cm: [0.0, 0.0, 0.0],
            position_cm: [0.0, 0.0, 0.0],
            file: None,
            spheres: Vec::new(),
            myocard_wall_thickness_cm: 1.0,
            myocard_defect_deg: None,
            cone_angle_deg: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhantomSection {
    /// `"horizontal_cylinder"`, `"vertical_cylinder"`, `"ellipsoid"`, `"box"`, or `"voxel"`.
    pub kind: String,
    pub material: String,
    pub secondary_material: Option<String>,
    pub half_dims_cm: [f64; 3],
    /// Optional `NIfTI` voxel density volume (`.nii` / `.nii.gz`) when `kind = "voxel"`.
    pub file: Option<String>,
}

impl Default for PhantomSection {
    fn default() -> Self {
        Self {
            kind: "horizontal_cylinder".to_owned(),
            material: "h2o".to_owned(),
            secondary_material: None,
            half_dims_cm: [8.32, 11.0, 11.0],
            file: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CollimatorSection {
    /// Preset code from `physics.pack` (e.g. `"ge-legp"`, `"ge-lehr"`, or `"none"`).
    pub preset: Option<String>,
    /// `"analytical"`, `"monte_carlo"`, `"dual"`, `"pinhole"`, `"fan_beam"`, `"converging"`, `"diverging"`, `"slit_slat"`, or `"none"`.
    pub mode: String,
    pub material: String,
    pub gap_cm: f64,
    pub hole_x_cm: Option<f64>,
    pub hole_y_cm: Option<f64>,
    pub septa_x_cm: Option<f64>,
    pub septa_y_cm: Option<f64>,
    pub thickness_cm: Option<f64>,
    pub shift_x_cm: Option<f64>,
    pub shift_y_cm: Option<f64>,
    /// `"circular"`, `"square"`, `"hexagonal"`, `"hexagonal_rotated"`.
    pub hole_shape: Option<String>,
    /// Focal length (cm) for `pinhole` (aperture-to-detector) or `fan_beam`/`converging`/`diverging` collimators.
    pub focal_length_cm: f64,
    /// Pinhole aperture radius (cm) when `mode = "pinhole"`.
    pub aperture_radius_cm: f64,
    /// Pinhole acceptance half-cone angle (degrees) when `mode = "pinhole"`.
    pub half_cone_deg: f64,
    /// Enable Metzler 3D oblique double-cone knife-edge penetration on `pinhole` / `slit_slat` using `collimator.material`.
    pub pinhole_penetration: bool,
    /// Slit-slat parameters when `mode = "slit_slat"`.
    pub slit_width_cm: f64,
    pub slat_height_cm: f64,
    pub slat_gap_cm: f64,
    pub slat_septa_cm: f64,
    /// Randomize parallel-hole Monte Carlo collimator lattice phase per photon (`collim_1_`, default `true`).
    pub random_movement: bool,
}

impl Default for CollimatorSection {
    fn default() -> Self {
        Self {
            preset: Some("ge-legp".to_owned()),
            mode: "analytical".to_owned(),
            material: "pb_sb2".to_owned(),
            gap_cm: 0.0,
            hole_x_cm: None,
            hole_y_cm: None,
            septa_x_cm: None,
            septa_y_cm: None,
            thickness_cm: None,
            shift_x_cm: None,
            shift_y_cm: None,
            hole_shape: None,
            focal_length_cm: 20.0,
            aperture_radius_cm: 0.25,
            half_cone_deg: 30.0,
            pinhole_penetration: false,
            slit_width_cm: 0.3,
            slat_height_cm: 3.0,
            slat_gap_cm: 0.2,
            slat_septa_cm: 0.05,
            random_movement: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DetectorSection {
    /// `"scintillation"` (default) or `"czt"` (solid-state CZT with Hecht trapping).
    pub model: String,
    pub crystal: String,
    pub thickness_cm: f64,
    pub half_length_x_cm: f64,
    /// `0.0` means circular detector of radius `half_length_x_cm`.
    pub half_width_y_cm: f64,
    pub distance_cm: f64,
    pub cover_material: Option<String>,
    pub cover_thickness_cm: f64,
    pub backscatter_material: Option<String>,
    pub backscatter_thickness_cm: f64,
    pub simulate_backscatter: bool,
    pub simulate_xrays: bool,
    pub simulate_resolution: bool,
    pub forced_interaction: bool,
    pub energy_resolution_fwhm_pct: f64,
    pub intrinsic_spatial_fwhm_cm: f64,
    pub energy_res_model: EnergyResModel,
    /// CZT anode pixel pitch (cm), electron/hole mean drift paths (cm), electronic noise FWHM (keV),
    /// lateral Gaussian electron-cloud sigma (cm), and independent multi-anode pixel readout toggle.
    pub czt_pixel_pitch_cm: f64,
    pub czt_electron_mpath_cm: f64,
    pub czt_hole_mpath_cm: f64,
    pub czt_fwhm_electronic_kev: f64,
    pub czt_cloud_sigma_cm: f64,
    pub czt_multi_pixel: bool,
}

impl Default for DetectorSection {
    fn default() -> Self {
        Self {
            model: "scintillation".to_owned(),
            crystal: "nai".to_owned(),
            thickness_cm: 0.953,
            half_length_x_cm: 25.0,
            half_width_y_cm: 0.0,
            distance_cm: 25.0,
            cover_material: None,
            cover_thickness_cm: 0.0,
            backscatter_material: Some("pmt".to_owned()),
            backscatter_thickness_cm: 10.0,
            simulate_backscatter: true,
            simulate_xrays: false,
            simulate_resolution: true,
            forced_interaction: false,
            energy_resolution_fwhm_pct: 8.8,
            intrinsic_spatial_fwhm_cm: 0.34,
            energy_res_model: EnergyResModel::default(),
            czt_pixel_pitch_cm: 0.246,
            czt_electron_mpath_cm: 10.0,
            czt_hole_mpath_cm: 0.5,
            czt_fwhm_electronic_kev: 3.0,
            czt_cloud_sigma_cm: 0.0,
            czt_multi_pixel: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OrbitSection {
    pub spect_mode: bool,
    pub num_projections: usize,
    pub start_angle_deg: f64,
    pub rotation_mode: i32,
    /// Optional per-projection radius of rotation (cm) for non-circular body-contouring SPECT.
    pub radii_cm: Option<Vec<f64>>,
}

impl Default for OrbitSection {
    fn default() -> Self {
        Self {
            spect_mode: false,
            num_projections: 1,
            start_angle_deg: 0.0,
            rotation_mode: 0,
            radii_cm: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScoringSection {
    pub matrix_i: usize,
    pub matrix_j: usize,
    pub pixel_size_cm: f64,
    pub num_energy_channels: usize,
    pub kev_per_channel: f64,
    pub energy_window_low_kev: f64,
    pub energy_window_high_kev: f64,
    pub extra_windows: Vec<EnergyWindow>,
    /// Write per-event list-mode output (`listmode.csv`).
    pub listmode: bool,
    /// Record list-mode events across the full pulse-height spectrum instead of gating inside the main energy window.
    pub listmode_full_spectrum: bool,
    /// Write pixel-wise Monte Carlo standard error (`std_error.nii.gz`).
    pub std_error: bool,
    /// Write geometric / septal-penetration / septal-scatter split projections (`penetrate_*.nii.gz`).
    pub penetrate: bool,
    /// Optional paralyzable dead-time in microseconds (`> 0.0` records pileup loss metrics).
    pub pileup_dead_time_us: f64,
    /// Simulate two-photon Poisson coincident sum pulses (`E1 + E2` and energy-weighted Anger centroid) when `pileup_dead_time_us > 0.0`.
    pub pileup_pulse_summing: bool,
    /// Optional 2D FFT Gaussian collimator PSF blur sigma in pixels (`iscore_routine == 3`, `> 0.0` writes `collim_forced.nii.gz`).
    pub collim_forced_sigma_pix: f64,
    /// Record per-pixel pulse-height spectra (`iscore_routine == 7`, writes `pix_spectra.nii.gz`).
    pub pix_spectra: bool,
    /// Number of radial bins (`dr = pixel_size_cm`) for radial/MBP `LukeScorer` (`iscore_routine == 11`, `> 0` writes `luke_radial.csv`).
    pub luke_num_bins: usize,
}

impl Default for ScoringSection {
    fn default() -> Self {
        Self {
            matrix_i: 64,
            matrix_j: 64,
            pixel_size_cm: 0.44,
            num_energy_channels: 512,
            kev_per_channel: 0.5,
            energy_window_low_kev: 126.0,
            energy_window_high_kev: 154.0,
            extra_windows: Vec::new(),
            listmode: false,
            listmode_full_spectrum: false,
            std_error: false,
            penetrate: false,
            pileup_dead_time_us: 0.0,
            pileup_pulse_summing: false,
            collim_forced_sigma_pix: 0.0,
            pix_spectra: false,
            luke_num_bins: 0,
        }
    }
}

impl SimSpec {
    /// Load a `SimSpec` from a `.toml` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_path(path.as_ref())
    }

    fn from_file_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|source| IoError::ReadFile {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text, &path.display().to_string())
    }

    /// Parse a `SimSpec` from a TOML string.
    pub fn from_toml_str(text: &str, label: &str) -> Result<Self> {
        toml::from_str(text).map_err(|e| IoError::Parse {
            file: label.to_owned(),
            line: 0,
            message: format!("invalid TOML simulation spec: {e}"),
        })
    }

    /// Serialize this `SimSpec` to a formatted TOML string.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).map_err(|e| IoError::Parse {
            file: "<sim.toml>".to_owned(),
            line: 0,
            message: format!("failed to serialize TOML spec: {e}"),
        })
    }

    /// Write this `SimSpec` to a `.toml` file.
    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let text = self.to_toml_string()?;
        fs::write(path, text).map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Lower this high-level `SimSpec` into the core engine's `SimConfig`, `IniConfig`,
    /// `EnergyResModel`, and extra `EnergyWindow` list using `db` to resolve presets.
    pub fn to_engine_configs(
        &self,
        db: &PhysicsDatabase,
    ) -> Result<(SimConfig, IniConfig, EnergyResModel, Vec<EnergyWindow>)> {
        let mut cfg = SimConfig::default();
        let ini = IniConfig {
            max_scatter_phantom: self.simulation.max_scatter_orders,
            linear_theta_sampling: self.simulation.linear_theta_sampling,
            xrays_crystal: self.detector.simulate_xrays,
            default_collimator_material: self.collimator.material.clone(),
            fortran_v8_compat: self.simulation.fortran_v8_compat,
            ..IniConfig::default()
        };

        if let Some(code) = &self.collimator.preset {
            let trimmed = code.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("none") {
                cfg.text_vars[0].clone_from(&trimmed.to_owned());
            }
        }
        cfg.text_vars[1].clone_from(&self.source.kind);
        if let Some(iso) = &self.source.isotope {
            cfg.text_vars[3].clone_from(iso);
        }
        cfg.data_files[0].clone_from(&self.phantom.material);
        if let Some(sec) = &self.phantom.secondary_material {
            cfg.data_files[1].clone_from(sec);
        }
        if let Some(cov) = &self.detector.cover_material {
            cfg.data_files[2].clone_from(cov);
        }
        cfg.data_files[3].clone_from(&self.detector.crystal);
        if let Some(pf) = &self.phantom.file {
            cfg.data_files[4].clone_from(pf);
        }
        if let Some(sf) = &self.source.file {
            cfg.data_files[5].clone_from(sf);
        }
        if let Some(bs) = &self.detector.backscatter_material {
            cfg.data_files[6].clone_from(bs);
        }

        let det_model_lower = self.detector.model.trim().to_ascii_lowercase();
        if !matches!(det_model_lower.as_str(), "scintillation" | "nai" | "czt") {
            return Err(IoError::Parse {
                file: "sim.toml".to_owned(),
                line: 0,
                message: format!(
                    "unknown detector.model '{}' (expected 'scintillation' or 'czt')",
                    self.detector.model
                ),
            });
        }
        if !self.detector.czt_cloud_sigma_cm.is_finite() || self.detector.czt_cloud_sigma_cm < 0.0 {
            return Err(IoError::Parse {
                file: "sim.toml".to_owned(),
                line: 0,
                message: format!(
                    "invalid detector.czt_cloud_sigma_cm {} (expected finite >= 0.0)",
                    self.detector.czt_cloud_sigma_cm
                ),
            });
        }

        if let Some(cone_deg) = self.source.cone_angle_deg
            && (!cone_deg.is_finite() || cone_deg <= 0.0 || cone_deg > 90.0)
        {
            return Err(IoError::Parse {
                file: "sim.toml".to_owned(),
                line: 0,
                message: format!(
                    "invalid source.cone_angle_deg {cone_deg} (expected finite in (0.0, 90.0])"
                ),
            });
        }
        if !self.scoring.energy_window_low_kev.is_finite()
            || !self.scoring.energy_window_high_kev.is_finite()
            || (self.scoring.energy_window_low_kev >= 0.0
                && self.scoring.energy_window_high_kev >= 0.0
                && self.scoring.energy_window_low_kev > self.scoring.energy_window_high_kev)
        {
            return Err(IoError::Parse {
                file: "sim.toml".to_owned(),
                line: 0,
                message: format!(
                    "invalid energy window [{}, {}] keV (expected finite low <= high)",
                    self.scoring.energy_window_low_kev, self.scoring.energy_window_high_kev
                ),
            });
        }
        for (w_idx, w) in self.scoring.extra_windows.iter().enumerate() {
            if !w.lower_kev.is_finite()
                || !w.upper_kev.is_finite()
                || (w.lower_kev >= 0.0 && w.upper_kev >= 0.0 && w.lower_kev > w.upper_kev)
            {
                return Err(IoError::Parse {
                    file: "sim.toml".to_owned(),
                    line: 0,
                    message: format!(
                        "invalid scoring.extra_windows[{w_idx}] [{}, {}] keV",
                        w.lower_kev, w.upper_kev
                    ),
                });
            }
        }
        if let Some(radii) = &self.orbit.radii_cm
            && !radii.is_empty()
        {
            let expected_n = if self.orbit.spect_mode {
                self.orbit.num_projections.max(1)
            } else {
                1
            };
            if radii.len() != expected_n || radii.iter().any(|&r| !r.is_finite() || r <= 0.0) {
                return Err(IoError::Parse {
                    file: "sim.toml".to_owned(),
                    line: 0,
                    message: format!(
                        "orbit.radii_cm (len={}) must contain {expected_n} finite positive radii matching num_projections",
                        radii.len()
                    ),
                });
            }
        }

        let phantom_kind_code = self.phantom.try_kind_code()?;
        let source_kind_code = self.source.try_kind_code()?;

        let (hvinit, resolved_photons_per_decay) = if let Some(iso_name) = &self.source.isotope {
            let iso_tbl = db.isotope(iso_name)?;
            let primary_kev = iso_tbl
                .lines
                .iter()
                .find(|l| l.is_primary_peak && l.energy_kev > 0.0)
                .or_else(|| {
                    iso_tbl
                        .lines
                        .iter()
                        .filter(|l| l.abundance > 0.0 && l.energy_kev > 0.0)
                        .max_by(|a, b| a.abundance.total_cmp(&b.abundance))
                })
                .map_or_else(
                    || {
                        let e_ref = self.source.energy_kev.abs();
                        if e_ref > 0.0 { e_ref } else { 140.0 }
                    },
                    |l| l.energy_kev,
                );
            let total_yield: f64 = iso_tbl
                .lines
                .iter()
                .filter(|l| l.abundance > 0.0 && l.energy_kev > 0.0)
                .map(|l| l.abundance)
                .sum();
            let ppd = if total_yield > 0.0 {
                total_yield
            } else {
                self.source.photons_per_decay
            };
            (-primary_kev, ppd)
        } else {
            (self.source.energy_kev, self.source.photons_per_decay)
        };

        let p = &mut cfg.params;
        let _ = p.set(1, hvinit);
        let _ = p.set(2, self.source.half_dims_cm[0]);
        let _ = p.set(3, self.source.half_dims_cm[1]);
        let _ = p.set(4, self.source.half_dims_cm[2]);
        let _ = p.set(5, self.phantom.half_dims_cm[0]);
        let _ = p.set(6, self.phantom.half_dims_cm[1]);
        let _ = p.set(7, self.phantom.half_dims_cm[2]);
        let _ = p.set(8, self.detector.half_length_x_cm);
        let _ = p.set(9, self.detector.thickness_cm);
        let _ = p.set(10, self.detector.half_width_y_cm);
        let _ = p.set(11, self.detector.backscatter_thickness_cm);
        let _ = p.set(12, self.detector.distance_cm);
        let _ = p.set(13, self.detector.cover_thickness_cm);
        let _ = p.set(14, phantom_kind_code);
        let _ = p.set(15, source_kind_code);
        let _ = p.set(16, self.source.position_cm[0]);
        let _ = p.set(17, self.source.position_cm[1]);
        let _ = p.set(18, self.source.position_cm[2]);
        if let Some(cone_deg) = self.source.cone_angle_deg {
            let _ = p.set(19, -cone_deg);
        }
        let _ = p.set(20, self.scoring.energy_window_high_kev);
        let _ = p.set(21, self.scoring.energy_window_low_kev);
        let _ = p.set(22, self.detector.energy_resolution_fwhm_pct);
        let _ = p.set(23, self.detector.intrinsic_spatial_fwhm_cm);
        let _ = p.set(24, resolved_photons_per_decay);
        let _ = p.set(25, self.source.activity_mbq);
        let _ = p.set(26, self.simulation.histories as f64 / 1.0e6);
        let _ = p.set(27, self.scoring.kev_per_channel);
        let _ = p.set(28, self.scoring.pixel_size_cm);
        let _ = p.set(29, self.orbit.num_projections as f64);
        let _ = p.set(30, f64::from(self.orbit.rotation_mode));
        let _ = p.set(41, self.orbit.start_angle_deg);
        let _ = p.set(56, self.collimator.gap_cm);
        let _ = p.set(76, self.scoring.matrix_i as f64);
        let _ = p.set(77, self.scoring.matrix_j as f64);
        let _ = p.set(80, self.scoring.num_energy_channels as f64);
        let _ = p.set(83, self.simulation.cutoff_kev);

        // Collimator preset + optional overrides (`preset = "none"` or `""` clears the default preset)
        let active_preset = self
            .collimator
            .preset
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
        if let Some(code) = active_preset {
            let rec = db.collimator(code)?;
            cfg.text_vars[0].clone_from(&rec.code);
            let (hx, hy) = match rec.hole_shape_code {
                3 => (
                    rec.hole_diam_cm,
                    rec.hole_diam_cm / (std::f64::consts::PI / 6.0).cos(),
                ),
                -3 => (
                    rec.hole_diam_cm / (std::f64::consts::PI / 6.0).cos(),
                    rec.hole_diam_cm,
                ),
                _ => (rec.hole_diam_cm, rec.hole_diam_cm),
            };
            // In Fortran SIMIND `reaini_` (0x4329be, 0x432ac8), `offset_x/y` in `collim.col`
            // are staggered hole center-shifts ONLY for hexagonal lattices (`|shape| == 3`);
            // for rectangular/circular presets (e.g. `*HH-MEGP`, `*GZ-LEHR`), they are CZT
            // pixel-registration offsets and `center_shift_x = center_shift_y = 0.0`.
            let (off_x, off_y) = if rec.hole_shape_code.abs() == 3 {
                (rec.offset_x_cm, rec.offset_y_cm)
            } else {
                (0.0, 0.0)
            };
            let _ = p.set(46, hx);
            let _ = p.set(47, hy);
            let _ = p.set(48, rec.septa_cm);
            let _ = p.set(49, rec.septa_cm);
            let _ = p.set(50, off_x);
            let _ = p.set(51, off_y);
            let _ = p.set(52, rec.length_cm);
            let _ = p.set(54, f64::from(rec.hole_shape_code));
            let _ = p.set(55, f64::from(rec.col_type_code));
            if rec.focal_length_cm > 0.0 {
                let _ = p.set(57, rec.focal_length_cm);
            }
            if rec.cutoff_kev > 0.0 {
                let _ = p.set(58, rec.cutoff_kev);
            }
        }
        let custom_geom_override = self.collimator.hole_x_cm.is_some()
            || self.collimator.hole_y_cm.is_some()
            || self.collimator.septa_x_cm.is_some()
            || self.collimator.septa_y_cm.is_some()
            || self.collimator.thickness_cm.is_some()
            || self.collimator.hole_shape.is_some();
        if custom_geom_override {
            let _ = p.set(58, 0.0);
        }
        if let Some(v) = self.collimator.hole_x_cm {
            let _ = p.set(46, v);
        }
        if let Some(v) = self.collimator.hole_y_cm {
            let _ = p.set(47, v);
        }
        if let Some(v) = self.collimator.septa_x_cm {
            let _ = p.set(48, v);
        }
        if let Some(v) = self.collimator.septa_y_cm {
            let _ = p.set(49, v);
        }
        if let Some(v) = self.collimator.shift_x_cm {
            let _ = p.set(50, v);
        }
        if let Some(v) = self.collimator.shift_y_cm {
            let _ = p.set(51, v);
        }
        if let Some(v) = self.collimator.thickness_cm {
            let _ = p.set(52, v);
        }
        if let Some(shape) = &self.collimator.hole_shape {
            let shape_norm = shape.trim().to_ascii_lowercase();
            let code = match shape_norm.as_str() {
                "circular" | "elliptical" => 2.0,
                "square" | "rectangular" => 4.0,
                "hexagonal" => 3.0,
                "hexagonal_rotated" => -3.0,
                "triangular" => 1.0,
                _ => {
                    return Err(IoError::Parse {
                        file: "sim.toml".to_owned(),
                        line: 0,
                        message: format!(
                            "unknown collimator.hole_shape '{shape}' (expected 'circular', 'square', 'hexagonal', or 'hexagonal_rotated')"
                        ),
                    });
                }
            };
            let _ = p.set(54, code);
            // Prevent default `"ge-legp"` hexagonal `hole_y`, `septa_y`, and `shift_x/y` from polluting
            // non-hexagonal custom overrides when `preset` was omitted.
            if matches!(shape_norm.as_str(), "circular" | "elliptical" | "square" | "rectangular") {
                if self.collimator.hole_y_cm.is_none()
                    && let Some(hx) = self.collimator.hole_x_cm
                {
                    let _ = p.set(47, hx);
                }
                if self.collimator.septa_y_cm.is_none()
                    && let Some(sx) = self.collimator.septa_x_cm
                {
                    let _ = p.set(49, sx);
                }
                if self.collimator.shift_x_cm.is_none() {
                    let _ = p.set(50, 0.0);
                }
                if self.collimator.shift_y_cm.is_none() {
                    let _ = p.set(51, 0.0);
                }
            }
        }

        let mode_lower = self.collimator.mode.trim().to_ascii_lowercase();
        let routine_code = match mode_lower.as_str() {
            "analytical" | "none" => 0.0,
            "monte_carlo" | "mc" => 1.0,
            "dual" => 2.0,
            "pinhole" => {
                let _ = p.set(55, 4.0);
                let _ = p.set(57, self.collimator.focal_length_cm);
                3.0
            }
            "fan_beam" | "fanbeam" => {
                let _ = p.set(55, 3.0);
                let _ = p.set(57, self.collimator.focal_length_cm);
                0.0
            }
            "slit_slat" | "slitslat" => {
                let _ = p.set(55, 5.0);
                let _ = p.set(57, self.collimator.focal_length_cm);
                3.0
            }
            "converging" => {
                let _ = p.set(55, 1.0);
                let _ = p.set(57, self.collimator.focal_length_cm);
                0.0
            }
            "diverging" => {
                let _ = p.set(55, 2.0);
                let _ = p.set(57, self.collimator.focal_length_cm);
                0.0
            }
            _ => {
                return Err(IoError::Parse {
                    file: "sim.toml".to_owned(),
                    line: 0,
                    message: format!(
                        "unknown collimator.mode '{}' (expected 'analytical', 'monte_carlo', 'dual', 'pinhole', 'fan_beam', 'slit_slat', 'converging', 'diverging', or 'none')",
                        self.collimator.mode
                    ),
                });
            }
        };
        let _ = p.set(53, routine_code);
        if matches!(mode_lower.as_str(), "monte_carlo" | "mc" | "dual") {
            let _ = p.set(59, if self.collimator.random_movement { 1.0 } else { -1.0 });
        }

        let (scorer_code, scorer_name) = if !self.scoring.extra_windows.is_empty() {
            (1.0, "scattwin")
        } else if self.scoring.listmode {
            (2.0, "listmode")
        } else if self.scoring.collim_forced_sigma_pix > 0.0 {
            (3.0, "collim_forced")
        } else if self.scoring.penetrate {
            (4.0, "penetrate")
        } else if self.scoring.std_error {
            (5.0, "std_error")
        } else if self.scoring.pileup_dead_time_us > 0.0 {
            (6.0, "pileup")
        } else if self.scoring.pix_spectra {
            (7.0, "pix_spectra")
        } else if self.scoring.luke_num_bins > 0 {
            (11.0, "luke")
        } else {
            (0.0, "none")
        };
        let _ = p.set(84, scorer_code);
        scorer_name.clone_into(&mut cfg.text_vars[2]);

        // Flags (1-based)
        let f = &mut cfg.flags;
        let _ = f.set(4, !self.collimator.mode.eq_ignore_ascii_case("none"));
        let _ = f.set(5, self.orbit.spect_mode);
        let _ = f.set(6, self.detector.simulate_xrays);
        let _ = f.set(7, self.detector.simulate_backscatter);
        let _ = f.set(9, self.source.kind.eq_ignore_ascii_case("transmission"));
        let _ = f.set(
            10,
            self.detector.cover_material.is_some() && self.detector.cover_thickness_cm > 0.0,
        );
        let _ = f.set(11, self.simulation.simulate_phantom_scatter);
        let _ = f.set(12, self.detector.simulate_resolution);
        let _ = f.set(13, self.detector.forced_interaction);

        Ok((
            cfg,
            ini,
            self.detector.energy_res_model,
            self.scoring.extra_windows.clone(),
        ))
    }
}

impl SourceSection {
    fn try_kind_code(&self) -> Result<f64> {
        match self.kind.trim().to_ascii_lowercase().as_str() {
            "ellipsoid" => Ok(1.0),
            "box" | "rectangular_box" => Ok(2.0),
            "vertical_cylinder" => Ok(3.0),
            "horizontal_cylinder" => Ok(4.0),
            "point" | "transmission" => Ok(5.0),
            "voxel" => Ok(6.0),
            "jaszczak" => Ok(9.0),
            "myocardium" | "myocard" => Ok(10.0),
            _ => Err(IoError::Parse {
                file: "sim.toml".to_owned(),
                line: 0,
                message: format!(
                    "unknown source.kind '{}' (expected 'point', 'ellipsoid', 'box', 'horizontal_cylinder', 'vertical_cylinder', 'voxel', 'jaszczak', 'myocardium', or 'transmission')",
                    self.kind
                ),
            }),
        }
    }
}

impl PhantomSection {
    fn try_kind_code(&self) -> Result<f64> {
        match self.kind.trim().to_ascii_lowercase().as_str() {
            "ellipsoid" => Ok(1.0),
            "box" | "rectangular_box" => Ok(2.0),
            "vertical_cylinder" => Ok(3.0),
            "horizontal_cylinder" => Ok(4.0),
            "voxel" => Ok(5.0),
            _ => Err(IoError::Parse {
                file: "sim.toml".to_owned(),
                line: 0,
                message: format!(
                    "unknown phantom.kind '{}' (expected 'horizontal_cylinder', 'vertical_cylinder', 'ellipsoid', 'box', or 'voxel')",
                    self.kind
                ),
            }),
        }
    }
}
