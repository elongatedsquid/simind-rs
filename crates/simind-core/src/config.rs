//! Typed simulation configuration replacing `COMMON /c_smc_/` and `simind.ini`.

use crate::error::{CoreError, Result};

/// Number of floating-point parameters in an `.smc` file (`hvinit`..`smc120`).
pub const SMC_PARAM_COUNT: usize = 120;
/// Number of boolean flags in an `.smc` file (`flag(1:30)`).
pub const SMC_FLAG_COUNT: usize = 30;
/// Number of text variable slots in an `.smc` V2 file.
pub const SMC_TEXT_COUNT: usize = 8;
/// Number of data file slots in an `.smc` V2 file.
pub const SMC_DATAFILE_COUNT: usize = 12;

#[inline]
const fn round_i32(v: f64) -> i32 {
    if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    }
}

#[inline]
const fn round_usize(v: f64) -> usize {
    if v <= 0.0 {
        0
    } else {
        (v + 0.5) as usize
    }
}

/// Raw 120-element `.smc` parameter array with typed accessors matching `COMMON /c_smc_/`.
#[derive(Debug, Clone, PartialEq)]
pub struct SmcParams {
    raw: [f64; SMC_PARAM_COUNT],
}

impl Default for SmcParams {
    fn default() -> Self {
        Self {
            raw: [0.0; SMC_PARAM_COUNT],
        }
    }
}

impl SmcParams {
    /// Create from a 120-element array.
    pub const fn new(raw: [f64; SMC_PARAM_COUNT]) -> Self {
        Self { raw }
    }

    /// Borrow the underlying 0-based slice of 120 parameters.
    pub fn as_slice(&self) -> &[f64; SMC_PARAM_COUNT] {
        &self.raw
    }

    /// Get a parameter by its 1-based SIMIND index (`1..=120`).
    pub fn get(&self, index_1based: usize) -> Result<f64> {
        if !(1..=SMC_PARAM_COUNT).contains(&index_1based) {
            return Err(CoreError::InvalidSmcIndex {
                index: index_1based,
            });
        }
        Ok(self.raw[index_1based - 1])
    }

    /// Set a parameter by its 1-based SIMIND index (`1..=120`).
    pub fn set(&mut self, index_1based: usize, value: f64) -> Result<()> {
        if !(1..=SMC_PARAM_COUNT).contains(&index_1based) {
            return Err(CoreError::InvalidSmcIndex {
                index: index_1based,
            });
        }
        self.raw[index_1based - 1] = value;
        Ok(())
    }

    /// Index 1: Initial photon energy in keV (negative => sample from isotope routine).
    pub const fn photon_energy_kev(&self) -> f64 {
        self.raw[0]
    }
    /// Indices 2, 3, 4: Source half-dimensions (x, y, z) in cm.
    pub const fn source_half_dims_cm(&self) -> [f64; 3] {
        [self.raw[1], self.raw[2], self.raw[3]]
    }
    /// Indices 5, 6, 7: Phantom half-dimensions (x, y, z) in cm.
    pub const fn phantom_half_dims_cm(&self) -> [f64; 3] {
        [self.raw[4], self.raw[5], self.raw[6]]
    }
    /// Index 8: Detector crystal length X (cm).
    pub const fn detector_length_x_cm(&self) -> f64 {
        self.raw[7]
    }
    /// Index 9: Detector crystal thickness Z (cm).
    pub const fn detector_thickness_z_cm(&self) -> f64 {
        self.raw[8]
    }
    /// Index 10: Detector crystal width Y (cm); `0.0` means circular detector of radius `detx`.
    pub const fn detector_width_y_cm(&self) -> f64 {
        self.raw[9]
    }
    /// Index 11: Backscatter compartment thickness (cm).
    pub const fn backscatter_thickness_cm(&self) -> f64 {
        self.raw[10]
    }
    /// Index 12: Distance from origin to detector surface (cm).
    pub const fn distance_to_detector_cm(&self) -> f64 {
        self.raw[11]
    }
    /// Index 13: Protective cover thickness (cm).
    pub const fn cover_thickness_cm(&self) -> f64 {
        self.raw[12]
    }
    /// Index 14: Phantom geometry type code.
    pub fn phantom_type(&self) -> PhantomType {
        PhantomType::from_code(self.raw[13].round() as i32)
    }
    /// Index 15: Source geometry type code.
    pub fn source_type(&self) -> SourceType {
        SourceType::from_code(self.raw[14].round() as i32)
    }
    /// Indices 16, 17, 18: Source translation (x, y, z) in cm.
    pub const fn source_shift_cm(&self) -> [f64; 3] {
        [self.raw[15], self.raw[16], self.raw[17]]
    }
    /// Index 19: Emission acceptance solid-angle mode (`tetdeg`; negative values specify fixed cone half-angle in degrees).
    pub const fn emission_mode(&self) -> i32 {
        round_i32(self.raw[18])
    }
    /// Raw floating-point Index 19 (`tetdeg`; negative values specify explicit emission cone half-angle `-theta_deg`).
    pub const fn emission_mode_raw(&self) -> f64 {
        self.raw[18]
    }
    /// Index 20: Upper energy window threshold (keV, or `%` if negative).
    pub const fn upper_energy_window_raw(&self) -> f64 {
        self.raw[19]
    }
    /// Index 21: Lower energy window threshold (keV, or `%` if negative).
    pub const fn lower_energy_window_raw(&self) -> f64 {
        self.raw[20]
    }
    /// Index 22: Energy resolution FWHM (%) at `abs(hvinit)`.
    pub const fn energy_resolution_fwhm_pct(&self) -> f64 {
        self.raw[21]
    }
    /// Index 23: Intrinsic spatial resolution FWHM (cm).
    pub const fn intrinsic_spatial_fwhm_cm(&self) -> f64 {
        self.raw[22]
    }
    /// Index 24: Photons emitted per decay (`gamma`).
    pub const fn photons_per_decay(&self) -> f64 {
        self.raw[23]
    }
    /// Index 25: Source activity in `MBq` (`aktiv`).
    pub const fn activity_mbq(&self) -> f64 {
        self.raw[24]
    }
    /// Index 26: Photon histories scaling factor (`photon1`).
    pub const fn histories_factor(&self) -> f64 {
        self.raw[25]
    }
    /// Index 27: Energy spectrum bin width in keV/channel (`chanel`).
    pub const fn kev_per_channel(&self) -> f64 {
        self.raw[26]
    }
    /// Index 28: Projection pixel size (cm).
    pub const fn pixel_size_cm(&self) -> f64 {
        self.raw[27]
    }
    /// Index 29: Number of SPECT projections.
    pub const fn num_projections(&self) -> usize {
        let n = round_usize(self.raw[28]);
        if n == 0 { 1 } else { n }
    }
    /// Index 30: SPECT rotation mode.
    pub const fn rotation_mode(&self) -> i32 {
        round_i32(self.raw[29])
    }
    /// Index 41: Starting SPECT angle (degrees).
    pub const fn start_angle_deg(&self) -> f64 {
        self.raw[40]
    }
    /// Index 43–44: Camera head offset X, Y (cm).
    pub const fn camera_offset_cm(&self) -> [f64; 2] {
        [self.raw[42], self.raw[43]]
    }
    /// Indices 46–52: Collimator hole X/Y, septa X/Y, center shift X/Y, thickness Z (cm).
    pub const fn collimator_hole_x_cm(&self) -> f64 {
        self.raw[45]
    }
    pub const fn collimator_hole_y_cm(&self) -> f64 {
        self.raw[46]
    }
    pub const fn collimator_septa_x_cm(&self) -> f64 {
        self.raw[47]
    }
    pub const fn collimator_septa_y_cm(&self) -> f64 {
        self.raw[48]
    }
    pub const fn collimator_shift_x_cm(&self) -> f64 {
        self.raw[49]
    }
    pub const fn collimator_shift_y_cm(&self) -> f64 {
        self.raw[50]
    }
    pub const fn collimator_thickness_cm(&self) -> f64 {
        self.raw[51]
    }
    /// Index 53: Collimator routine selector.
    pub fn collimator_routine(&self) -> CollimatorRoutine {
        CollimatorRoutine::from_code(self.raw[52].round() as i32)
    }
    /// Index 54: Collimator hole shape selector.
    pub fn hole_shape(&self) -> HoleShape {
        HoleShape::from_code(self.raw[53].round() as i32)
    }
    /// Index 55: Collimator type selector.
    pub fn collimator_type(&self) -> CollimatorType {
        CollimatorType::from_code(self.raw[54].round() as i32)
    }
    /// Index 56: Space between collimator and detector (cm).
    pub const fn collimator_to_detector_gap_cm(&self) -> f64 {
        self.raw[55]
    }
    /// Indices 76–77: Projection image matrix size (I, J).
    pub const fn matrix_size_i(&self) -> usize {
        let n = round_usize(self.raw[75]);
        if n == 0 { 64 } else { n }
    }
    pub const fn matrix_size_j(&self) -> usize {
        let n = round_usize(self.raw[76]);
        if n == 0 { 64 } else { n }
    }
    /// Index 80: Number of energy spectrum channels (`nrchan`).
    pub const fn num_energy_channels(&self) -> usize {
        let n = round_usize(self.raw[79]);
        if n == 0 { 512 } else { n }
    }
    /// Index 31: Density/source map pixel size (cm).
    pub const fn ct_pixel_size_cm(&self) -> f64 {
        self.raw[30]
    }
    /// Index 33: First slice index in voxel phantom (1-based).
    pub const fn ct_start_slice(&self) -> usize {
        let s = round_usize(self.raw[32]);
        if s == 0 { 1 } else { s }
    }
    /// Index 34: Number of slices in voxel phantom.
    pub const fn ct_num_slices(&self) -> usize {
        let n = round_usize(self.raw[33]);
        if n == 0 { 1 } else { n }
    }
    /// Index 38: Ray-trace step size in voxel phantom (cm).
    pub const fn ct_step_size_cm(&self) -> f64 {
        let s = self.raw[37];
        if s <= 0.0 { 0.2 } else { s }
    }
    /// Index 78–79, 81–82: Density and source map matrix sizes (I, J).
    pub const fn density_matrix_i(&self) -> usize {
        let n = round_usize(self.raw[77]);
        if n == 0 { 128 } else { n }
    }
    pub const fn density_matrix_j(&self) -> usize {
        let n = round_usize(self.raw[80]);
        if n == 0 { self.density_matrix_i() } else { n }
    }
    pub const fn source_matrix_i(&self) -> usize {
        let n = round_usize(self.raw[78]);
        if n == 0 { 128 } else { n }
    }
    pub const fn source_matrix_j(&self) -> usize {
        let n = round_usize(self.raw[81]);
        if n == 0 { self.source_matrix_i() } else { n }
    }
    /// Index 45: Zubal code section number.
    pub const fn zubal_section(&self) -> i32 {
        round_i32(self.raw[44])
    }
    /// Raw Index 14 (negative values select voxel/Zubal phantoms: -1=smi, -2=zubal .dat, -3=xcat .bin).
    pub const fn phantom_type_raw(&self) -> i32 {
        round_i32(self.raw[13])
    }
    /// Raw Index 15 (negative values select voxel/Zubal sources: -1=smi, -2=zubal .dat, -3=xcat .bin).
    pub const fn source_type_raw(&self) -> i32 {
        round_i32(self.raw[14])
    }
    /// Whether photon energy should be sampled from an isotope decay table (`Index 1 < 0`).
    pub const fn is_isotope_mode(&self) -> bool {
        self.raw[0] < 0.0
    }
    /// Index 83: Photon cutoff energy (keV).
    pub const fn cutoff_energy_kev(&self) -> f64 {
        self.raw[82]
    }
    /// Index 84: Scoring routine selector (`iscore_routine`).
    pub fn scorer_kind(&self) -> ScorerKind {
        ScorerKind::from_code(self.raw[83].round() as i32)
    }

    /// Resolve effective `(lower_kev, upper_kev)` photopeak energy window.
    /// Negative values in indices 20/21 are interpreted as percentages around `abs(hvinit)`.
    pub fn resolved_energy_window_kev(&self) -> (f64, f64) {
        let e0 = self.photon_energy_kev().abs();
        let u_raw = self.upper_energy_window_raw();
        let l_raw = self.lower_energy_window_raw();
        let upper = if u_raw < 0.0 {
            e0 * (1.0 + u_raw.abs() / 200.0)
        } else {
            u_raw
        };
        let lower = if l_raw < 0.0 {
            e0 * (1.0 - l_raw.abs() / 200.0)
        } else {
            l_raw
        };
        (lower, upper)
    }
}

/// 30 boolean simulation flags (`flag(1:30)` in `COMMON /c_smc_/`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmcFlags {
    raw: [bool; SMC_FLAG_COUNT],
}

impl Default for SmcFlags {
    fn default() -> Self {
        Self {
            raw: [false; SMC_FLAG_COUNT],
        }
    }
}

impl SmcFlags {
    pub const fn new(raw: [bool; SMC_FLAG_COUNT]) -> Self {
        Self { raw }
    }

    pub const fn as_slice(&self) -> &[bool; SMC_FLAG_COUNT] {
        &self.raw
    }

    pub fn get(&self, index_1based: usize) -> Result<bool> {
        if !(1..=SMC_FLAG_COUNT).contains(&index_1based) {
            return Err(CoreError::InvalidSmcFlag {
                index: index_1based,
            });
        }
        Ok(self.raw[index_1based - 1])
    }

    pub fn set(&mut self, index_1based: usize, value: bool) -> Result<()> {
        if !(1..=SMC_FLAG_COUNT).contains(&index_1based) {
            return Err(CoreError::InvalidSmcFlag {
                index: index_1based,
            });
        }
        self.raw[index_1based - 1] = value;
        Ok(())
    }

    pub const fn terminal_output(&self) -> bool {
        self.raw[0]
    }
    pub const fn write_image(&self) -> bool {
        self.raw[1]
    }
    pub const fn write_spectrum(&self) -> bool {
        self.raw[2]
    }
    pub const fn use_collimator(&self) -> bool {
        self.raw[3]
    }
    pub const fn spect_mode(&self) -> bool {
        self.raw[4]
    }
    pub const fn simulate_xrays(&self) -> bool {
        self.raw[5]
    }
    pub const fn simulate_backscatter(&self) -> bool {
        self.raw[6]
    }
    pub const fn random_seed_mode(&self) -> bool {
        self.raw[7]
    }
    pub const fn transmission_spect(&self) -> bool {
        self.raw[8]
    }
    pub const fn simulate_cover(&self) -> bool {
        self.raw[9]
    }
    pub const fn simulate_phantom_scatter(&self) -> bool {
        self.raw[10]
    }
    pub const fn simulate_resolution(&self) -> bool {
        self.raw[11]
    }
    pub const fn forced_crystal_interaction(&self) -> bool {
        self.raw[12]
    }
    pub const fn interfile_output(&self) -> bool {
        self.raw[13]
    }
    pub const fn save_aligned_phantom(&self) -> bool {
        self.raw[14]
    }
}

/// Complete `.smc` simulation configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SimConfig {
    pub title: String,
    pub params: SmcParams,
    pub flags: SmcFlags,
    /// 8 text variables: `[0]` collimator code, `[1]` source routine, `[2]` score routine,
    /// `[3]` isotope file, `[4..8]` auxiliary files.
    pub text_vars: [String; SMC_TEXT_COUNT],
    /// 12 data file names: `[0]` phantom mat 1, `[1]` phantom mat 2, `[2]` cover, `[3]` crystal,
    /// `[4]` density map, `[5]` source map, `[6]` backscatter, `[7..12]` extra.
    pub data_files: [String; SMC_DATAFILE_COUNT],
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            title: String::new(),
            params: SmcParams::default(),
            flags: SmcFlags::default(),
            text_vars: std::array::from_fn(|_| "none".to_owned()),
            data_files: std::array::from_fn(|_| "none".to_owned()),
        }
    }
}

impl SimConfig {
    pub fn collimator_code(&self) -> &str {
        self.text_vars[0].trim()
    }
    pub fn phantom_material_primary(&self) -> &str {
        self.data_files[0].trim()
    }
    pub fn phantom_material_secondary(&self) -> &str {
        self.data_files[1].trim()
    }
    pub fn cover_material(&self) -> &str {
        self.data_files[2].trim()
    }
    pub fn crystal_material(&self) -> &str {
        self.data_files[3].trim()
    }
    pub fn density_map_name(&self) -> &str {
        self.data_files[4].trim()
    }
    pub fn source_map_name(&self) -> &str {
        self.data_files[5].trim()
    }
    pub fn backscatter_material(&self) -> &str {
        self.data_files[6].trim()
    }

    /// Resolve effective `(phantom_cutoff_kev, max_phantom_scatter)` matching Fortran SIMIND V8.0
    /// `read_smc_file_` (`0x4395b0..0x4395ee`) and `reaini_` (`0x43335e..0x4333aa`):
    /// - Any non-zero `Index 83` (`cutoff_energy_kev != 0.0`) switches the phantom scatter cap
    ///   from `ini.max_scatter_phantom` to `ini.max_scatter_cutoff` (`10`).
    /// - Negative `Index 83` (`-delta`) resolves to `(lowest_window_low_kev - delta).max(0.0)`.
    /// - A positive cutoff `>= lowest_window_low_kev` (when a positive window is configured) is
    ///   clamped to `0.0` so photopeak photons are never suppressed.
    pub fn resolved_phantom_cutoff_and_max_scatter(
        &self,
        ini: &IniConfig,
        extra_windows: &[crate::EnergyWindow],
    ) -> (f64, u32) {
        let (ewin_low, _) = self.params.resolved_energy_window_kev();
        let mut lowest_win = ewin_low;
        for w in extra_windows {
            if w.lower_kev > 0.0 && (lowest_win <= 0.0 || w.lower_kev < lowest_win) {
                lowest_win = w.lower_kev;
            }
        }
        let raw = self.params.cutoff_energy_kev();
        let cutoff_kev = if !raw.is_finite() || raw == 0.0 {
            0.0
        } else if raw < 0.0 {
            if lowest_win > 0.0 {
                (lowest_win - raw.abs()).max(0.0)
            } else {
                0.0
            }
        } else if lowest_win > 0.0 && raw >= lowest_win {
            0.0
        } else {
            raw
        };
        let max_scatter = if !self.flags.simulate_phantom_scatter() {
            0
        } else if raw.is_finite() && raw != 0.0 {
            ini.max_scatter_cutoff
        } else {
            ini.max_scatter_phantom
        };
        (cutoff_kev, max_scatter)
    }
}

/// Global defaults parsed from `smc_dir/simind.ini`.
#[derive(Debug, Clone, PartialEq)]
pub struct IniConfig {
    pub print_interval_k: u64,
    pub max_scatter_phantom: u32,
    pub max_scatter_cutoff: u32,
    pub max_scatter_backscatter: u32,
    pub create_standard_spect_file: bool,
    pub linear_theta_sampling: bool,
    pub dual_collimator_penetration_pct: f64,
    pub pixel_size_i_override: f64,
    pub pixel_size_j_override: f64,
    pub scattwin_mode: i32,
    pub write_res_file: bool,
    pub czt_module_matrix_size: usize,
    pub ct_unit_number: i32,
    /// Per-compartment interaction exclusions (0=none, 1=Coherent, 2=Compton, 3=Pair, 4=All):
    /// `[0]` phantom1, `[1]` phantom2, `[2]` layer, `[3]` crystal, `[4]` backscatter,
    /// `[5]` collimator, `[6]` collimator shield.
    pub exclude_interactions: [u8; 7],
    pub bone_density_threshold_mg_cm3: i32,
    pub aligned_map_unit: i32,
    pub aligned_map_interp_mode: i32,
    pub aligned_map_slice_divider: i32,
    pub auto_contour_threshold_mg_cm3: i32,
    pub xrays_collimator: bool,
    pub xrays_layer: bool,
    pub xrays_crystal: bool,
    pub default_collimator_material: String,
    pub default_pinhole_material: String,
    pub normalize_to_1mbq: bool,
    pub ncat_average_attmap: bool,
    pub center_shifts: [f64; 8],
    pub tumor_type: i32,
    pub restrict_initial_scatter_polar: f64,
    pub study_date: String,
    pub study_time: String,
    pub ene_a: f64,
    pub ene_b: f64,
    pub ene_c: f64,
    pub ranlux_level: u8,
    /// Delimiter for `.spe` CSV files; `'N'` means legacy binary `.bis` format.
    pub spe_delimiter: char,
    pub flag15_scout: bool,
    pub flag15_filename_mode: i32,
    pub czt_cloud_samples: usize,
    pub source_code_map_resample: i32,
    pub write_mhd_header: bool,
    /// Opt-in legacy Fortran SIMIND V8.0 binary compatibility mode (`false` by default).
    /// When `true`, reproduces Fortran SIMIND V8.0's un-restored `c_user_+0x364` (`IMAT = 3`)
    /// crystal scatter-function/form-factor lookup during multi-order phantom and PMT analog scattering.
    pub fortran_v8_compat: bool,
}

impl Default for IniConfig {
    fn default() -> Self {
        Self {
            print_interval_k: 1000,
            max_scatter_phantom: 3,
            max_scatter_cutoff: 10,
            max_scatter_backscatter: 10,
            create_standard_spect_file: true,
            linear_theta_sampling: true,
            dual_collimator_penetration_pct: 2.0,
            pixel_size_i_override: -1.0,
            pixel_size_j_override: -1.0,
            scattwin_mode: 0,
            write_res_file: true,
            czt_module_matrix_size: 16,
            ct_unit_number: 4,
            exclude_interactions: [0; 7],
            bone_density_threshold_mg_cm3: 1170,
            aligned_map_unit: 1,
            aligned_map_interp_mode: 0,
            aligned_map_slice_divider: 1,
            auto_contour_threshold_mg_cm3: 100,
            xrays_collimator: true,
            xrays_layer: false,
            xrays_crystal: true,
            default_collimator_material: "pb_sb2".to_owned(),
            default_pinhole_material: "w".to_owned(),
            normalize_to_1mbq: true,
            ncat_average_attmap: false,
            center_shifts: [0.0; 8],
            tumor_type: 1,
            restrict_initial_scatter_polar: -1.0,
            study_date: "2023:01:01".to_owned(),
            study_time: "08:00:00".to_owned(),
            ene_a: 0.0,
            ene_b: 0.0,
            ene_c: 0.0,
            ranlux_level: 2,
            spe_delimiter: ';',
            flag15_scout: false,
            flag15_filename_mode: 2,
            czt_cloud_samples: 20,
            source_code_map_resample: 0,
            write_mhd_header: true,
            fortran_v8_compat: false,
        }
    }
}

/// Phantom geometry type (`.smc` Index 14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhantomType {
    Ellipsoid,
    RectangularBox,
    VerticalCylinder,
    HorizontalCylinder,
    VoxelMap,
    ZubalOrCodeMap,
    Other(i32),
}

impl PhantomType {
    pub const fn from_code(code: i32) -> Self {
        match code {
            0 | 1 => Self::Ellipsoid,
            2 => Self::RectangularBox,
            3 => Self::VerticalCylinder,
            4 => Self::HorizontalCylinder,
            -1 | 5..=8 => Self::VoxelMap,
            -3 | -2 | 9..=12 => Self::ZubalOrCodeMap,
            other => Self::Other(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Ellipsoid => "Ellipsoid",
            Self::RectangularBox => "Box",
            Self::VerticalCylinder => "VerCylinder",
            Self::HorizontalCylinder => "HorCylinder",
            Self::VoxelMap => "VoxelMap",
            Self::ZubalOrCodeMap => "CodeMap",
            Self::Other(_) => "Custom",
        }
    }
}

/// Source geometry type (`.smc` Index 15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceType {
    Ellipsoid,
    RectangularBox,
    VerticalCylinder,
    HorizontalCylinder,
    Point,
    VoxelMap,
    Jaszczak,
    Myocardium,
    Other(i32),
}

impl SourceType {
    pub const fn from_code(code: i32) -> Self {
        match code {
            0 | 1 => Self::Ellipsoid,
            2 => Self::RectangularBox,
            3 => Self::VerticalCylinder,
            4 => Self::HorizontalCylinder,
            5 => Self::Point,
            -3..=-1 | 6..=8 => Self::VoxelMap,
            9 => Self::Jaszczak,
            10 => Self::Myocardium,
            other => Self::Other(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Ellipsoid => "Ellipsoid",
            Self::RectangularBox => "Box",
            Self::VerticalCylinder => "VerCylinder",
            Self::HorizontalCylinder => "HorCylinder",
            Self::Point => "PointSrc",
            Self::VoxelMap => "VoxelSrc",
            Self::Jaszczak => "Jaszczak",
            Self::Myocardium => "Myocard",
            Self::Other(_) => "Custom",
        }
    }
}

/// Collimator simulation routine (`icollim_routine`, Index 53).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollimatorRoutine {
    Analytical,
    MonteCarlo,
    Dual,
    PinholeOrExternal(i32),
}

impl CollimatorRoutine {
    pub const fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Analytical,
            1 => Self::MonteCarlo,
            2 => Self::Dual,
            other => Self::PinholeOrExternal(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Analytical => "Analytical",
            Self::MonteCarlo => "MonteCarlo",
            Self::Dual => "Dual",
            Self::PinholeOrExternal(_) => "External",
        }
    }
}

/// Collimator hole shape (Index 54).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoleShape {
    Circular,
    Square,
    Hexagonal,
    HexagonalRotated,
    Other(i32),
}

impl HoleShape {
    pub const fn from_code(code: i32) -> Self {
        match code {
            2 | -2 => Self::Circular,
            3 => Self::Hexagonal,
            -3 => Self::HexagonalRotated,
            4 | -4 => Self::Square,
            other => Self::Other(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Circular => "Circular",
            Self::Square => "Square",
            Self::Hexagonal | Self::HexagonalRotated => "Hexagonal",
            Self::Other(_) => "Custom",
        }
    }
}

/// Collimator geometry type (Index 55).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollimatorType {
    Parallel,
    Converging,
    Diverging,
    FanBeam,
    Pinhole,
    SlitSlat,
    Other(i32),
}

impl CollimatorType {
    pub const fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Parallel,
            1 => Self::Converging,
            2 => Self::Diverging,
            3 => Self::FanBeam,
            4 => Self::Pinhole,
            5 => Self::SlitSlat,
            other => Self::Other(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Parallel => "Parallel",
            Self::Converging => "Converging",
            Self::Diverging => "Diverging",
            Self::FanBeam => "FanBeam",
            Self::Pinhole => "Pinhole",
            Self::SlitSlat => "SlitSlat",
            Self::Other(_) => "Custom",
        }
    }
}

/// Scoring plugin selector (`iscore_routine`, Index 84).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScorerKind {
    None,
    ScattWin,
    Listmode,
    CollimForced,
    Penetrate,
    StdError,
    Pileup,
    PixSpectra,
    Luke,
}

impl ScorerKind {
    pub const fn from_code(code: i32) -> Self {
        match code {
            1 => Self::ScattWin,
            2 => Self::Listmode,
            3 => Self::CollimForced,
            4 => Self::Penetrate,
            5 => Self::StdError,
            6 => Self::Pileup,
            7 => Self::PixSpectra,
            11 => Self::Luke,
            _ => Self::None,
        }
    }
}

/// Isotope decay routine selector (`isotope_routine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsotopeRoutine {
    TableIsd,
    I123,
    I131,
    In111,
    Monoenergetic,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smc_params_flags_and_config_indexing_and_window_invariants() {
        let mut raw = [0.0_f64; SMC_PARAM_COUNT];
        raw[0] = -140.0;
        let mut p = SmcParams::new(raw);
        assert_eq!(p.as_slice().len(), SMC_PARAM_COUNT);
        assert!(p.is_isotope_mode());

        // 1-based bounds invariants (0 and 121 must error)
        assert!(p.get(0).is_err());
        assert!(p.get(SMC_PARAM_COUNT + 1).is_err());
        assert!(p.set(0, 1.0).is_err());
        assert!(p.set(SMC_PARAM_COUNT + 1, 1.0).is_err());

        // Default fallbacks when zeroed
        assert_eq!(p.num_projections(), 1);
        assert_eq!(p.matrix_size_i(), 64);
        assert_eq!(p.matrix_size_j(), 64);
        assert_eq!(p.num_energy_channels(), 512);
        assert_eq!(p.ct_start_slice(), 1);
        assert_eq!(p.ct_num_slices(), 1);
        assert!((p.ct_step_size_cm() - 0.2).abs() < 1e-12);
        assert_eq!(p.density_matrix_i(), 128);
        assert_eq!(p.density_matrix_j(), 128);
        assert_eq!(p.source_matrix_i(), 128);
        assert_eq!(p.source_matrix_j(), 128);

        // Negative percentage window invariant: -20% around |-140| keV => [126, 154]
        assert!(p.set(20, -20.0).is_ok());
        assert!(p.set(21, -20.0).is_ok());
        let (lo, hi) = p.resolved_energy_window_kev();
        assert!((lo - 126.0).abs() < 1e-12 && (hi - 154.0).abs() < 1e-12 && lo < hi);

        // Explicit non-zero values for all typed 1-based accessors
        for idx in 1..=SMC_PARAM_COUNT {
            assert!(p.set(idx, idx as f64).is_ok());
            assert_eq!(p.get(idx).ok(), Some(idx as f64));
        }
        assert!(!p.is_isotope_mode());
        assert_eq!(p.source_half_dims_cm(), [2.0, 3.0, 4.0]);
        assert_eq!(p.phantom_half_dims_cm(), [5.0, 6.0, 7.0]);
        assert_eq!(p.detector_length_x_cm(), 8.0);
        assert_eq!(p.detector_thickness_z_cm(), 9.0);
        assert_eq!(p.detector_width_y_cm(), 10.0);
        assert_eq!(p.backscatter_thickness_cm(), 11.0);
        assert_eq!(p.distance_to_detector_cm(), 12.0);
        assert_eq!(p.cover_thickness_cm(), 13.0);
        assert_eq!(p.phantom_type(), PhantomType::Other(14));
        assert_eq!(p.source_type(), SourceType::Other(15));
        assert_eq!(p.phantom_type_raw(), 14);
        assert_eq!(p.source_type_raw(), 15);
        assert_eq!(p.source_shift_cm(), [16.0, 17.0, 18.0]);
        assert_eq!(p.emission_mode(), 19);
        assert_eq!(p.resolved_energy_window_kev(), (21.0, 20.0));
        assert_eq!(p.energy_resolution_fwhm_pct(), 22.0);
        assert_eq!(p.intrinsic_spatial_fwhm_cm(), 23.0);
        assert_eq!(p.photons_per_decay(), 24.0);
        assert_eq!(p.activity_mbq(), 25.0);
        assert_eq!(p.histories_factor(), 26.0);
        assert_eq!(p.kev_per_channel(), 27.0);
        assert_eq!(p.pixel_size_cm(), 28.0);
        assert_eq!(p.num_projections(), 29);
        assert_eq!(p.rotation_mode(), 30);
        assert_eq!(p.ct_pixel_size_cm(), 31.0);
        assert_eq!(p.ct_start_slice(), 33);
        assert_eq!(p.ct_num_slices(), 34);
        assert_eq!(p.ct_step_size_cm(), 38.0);
        assert_eq!(p.start_angle_deg(), 41.0);
        assert_eq!(p.camera_offset_cm(), [43.0, 44.0]);
        assert_eq!(p.zubal_section(), 45);
        assert_eq!(p.collimator_hole_x_cm(), 46.0);
        assert_eq!(p.collimator_hole_y_cm(), 47.0);
        assert_eq!(p.collimator_septa_x_cm(), 48.0);
        assert_eq!(p.collimator_septa_y_cm(), 49.0);
        assert_eq!(p.collimator_shift_x_cm(), 50.0);
        assert_eq!(p.collimator_shift_y_cm(), 51.0);
        assert_eq!(p.collimator_thickness_cm(), 52.0);
        assert_eq!(p.collimator_routine(), CollimatorRoutine::PinholeOrExternal(53));
        assert_eq!(p.hole_shape(), HoleShape::Other(54));
        assert_eq!(p.collimator_type(), CollimatorType::Other(55));
        assert_eq!(p.collimator_to_detector_gap_cm(), 56.0);
        assert_eq!(p.matrix_size_i(), 76);
        assert_eq!(p.matrix_size_j(), 77);
        assert_eq!(p.density_matrix_i(), 78);
        assert_eq!(p.source_matrix_i(), 79);
        assert_eq!(p.num_energy_channels(), 80);
        assert_eq!(p.density_matrix_j(), 81);
        assert_eq!(p.source_matrix_j(), 82);
        assert_eq!(p.cutoff_energy_kev(), 83.0);
        assert_eq!(p.scorer_kind(), ScorerKind::None);

        // SmcFlags bounds and getters
        let mut flags = SmcFlags::new([false; SMC_FLAG_COUNT]);
        assert_eq!(flags.as_slice().len(), SMC_FLAG_COUNT);
        assert!(flags.get(0).is_err());
        assert!(flags.get(SMC_FLAG_COUNT + 1).is_err());
        assert!(flags.set(0, true).is_err());
        assert!(flags.set(SMC_FLAG_COUNT + 1, true).is_err());
        for i in 1..=15 {
            assert!(flags.set(i, true).is_ok());
            assert_eq!(flags.get(i).ok(), Some(true));
        }
        assert!(
            flags.terminal_output()
                && flags.write_image()
                && flags.write_spectrum()
                && flags.use_collimator()
                && flags.spect_mode()
                && flags.simulate_xrays()
                && flags.simulate_backscatter()
                && flags.random_seed_mode()
                && flags.transmission_spect()
                && flags.simulate_cover()
                && flags.simulate_phantom_scatter()
                && flags.simulate_resolution()
                && flags.forced_crystal_interaction()
                && flags.interfile_output()
                && flags.save_aligned_phantom()
        );

        // SimConfig trimmed string getters & IniConfig default sanity
        let mut cfg = SimConfig::default();
        cfg.text_vars[0] = " ge-legp ".to_owned();
        cfg.data_files[0] = " h2o ".to_owned();
        cfg.data_files[1] = " bone ".to_owned();
        cfg.data_files[2] = " al ".to_owned();
        cfg.data_files[3] = " nai ".to_owned();
        cfg.data_files[4] = " dens.nii.gz ".to_owned();
        cfg.data_files[5] = " act.nii.gz ".to_owned();
        cfg.data_files[6] = " pmt ".to_owned();
        assert_eq!(cfg.collimator_code(), "ge-legp");
        assert_eq!(cfg.phantom_material_primary(), "h2o");
        assert_eq!(cfg.phantom_material_secondary(), "bone");
        assert_eq!(cfg.cover_material(), "al");
        assert_eq!(cfg.crystal_material(), "nai");
        assert_eq!(cfg.density_map_name(), "dens.nii.gz");
        assert_eq!(cfg.source_map_name(), "act.nii.gz");
        assert_eq!(cfg.backscatter_material(), "pmt");
        assert_eq!(IniConfig::default().bone_density_threshold_mg_cm3, 1170);
    }

    #[test]
    fn enum_code_decoders_and_labels_are_exhaustive() {
        for (code, expected, lbl) in [
            (0, PhantomType::Ellipsoid, "Ellipsoid"),
            (2, PhantomType::RectangularBox, "Box"),
            (3, PhantomType::VerticalCylinder, "VerCylinder"),
            (4, PhantomType::HorizontalCylinder, "HorCylinder"),
            (6, PhantomType::VoxelMap, "VoxelMap"),
            (10, PhantomType::ZubalOrCodeMap, "CodeMap"),
            (99, PhantomType::Other(99), "Custom"),
        ] {
            let v = PhantomType::from_code(code);
            assert_eq!(v, expected);
            assert_eq!(v.label(), lbl);
        }

        for (code, expected, lbl) in [
            (1, SourceType::Ellipsoid, "Ellipsoid"),
            (2, SourceType::RectangularBox, "Box"),
            (3, SourceType::VerticalCylinder, "VerCylinder"),
            (4, SourceType::HorizontalCylinder, "HorCylinder"),
            (5, SourceType::Point, "PointSrc"),
            (7, SourceType::VoxelMap, "VoxelSrc"),
            (9, SourceType::Jaszczak, "Jaszczak"),
            (10, SourceType::Myocardium, "Myocard"),
            (99, SourceType::Other(99), "Custom"),
        ] {
            let v = SourceType::from_code(code);
            assert_eq!(v, expected);
            assert_eq!(v.label(), lbl);
        }

        for (code, expected, lbl) in [
            (0, CollimatorRoutine::Analytical, "Analytical"),
            (1, CollimatorRoutine::MonteCarlo, "MonteCarlo"),
            (2, CollimatorRoutine::Dual, "Dual"),
            (4, CollimatorRoutine::PinholeOrExternal(4), "External"),
        ] {
            let v = CollimatorRoutine::from_code(code);
            assert_eq!(v, expected);
            assert_eq!(v.label(), lbl);
        }

        for (code, expected, lbl) in [
            (2, HoleShape::Circular, "Circular"),
            (-2, HoleShape::Circular, "Circular"),
            (4, HoleShape::Square, "Square"),
            (-4, HoleShape::Square, "Square"),
            (3, HoleShape::Hexagonal, "Hexagonal"),
            (-3, HoleShape::HexagonalRotated, "Hexagonal"),
            (1, HoleShape::Other(1), "Custom"),
            (9, HoleShape::Other(9), "Custom"),
        ] {
            let v = HoleShape::from_code(code);
            assert_eq!(v, expected);
            assert_eq!(v.label(), lbl);
        }

        for (code, expected, lbl) in [
            (0, CollimatorType::Parallel, "Parallel"),
            (1, CollimatorType::Converging, "Converging"),
            (2, CollimatorType::Diverging, "Diverging"),
            (3, CollimatorType::FanBeam, "FanBeam"),
            (4, CollimatorType::Pinhole, "Pinhole"),
            (5, CollimatorType::SlitSlat, "SlitSlat"),
            (9, CollimatorType::Other(9), "Custom"),
        ] {
            let v = CollimatorType::from_code(code);
            assert_eq!(v, expected);
            assert_eq!(v.label(), lbl);
        }

        for (code, expected) in [
            (0, ScorerKind::None),
            (1, ScorerKind::ScattWin),
            (2, ScorerKind::Listmode),
            (3, ScorerKind::CollimForced),
            (4, ScorerKind::Penetrate),
            (5, ScorerKind::StdError),
            (6, ScorerKind::Pileup),
            (7, ScorerKind::PixSpectra),
            (11, ScorerKind::Luke),
        ] {
            assert_eq!(ScorerKind::from_code(code), expected);
        }

        // Negative SIMIND voxel/Zubal codes (-1, -2, -3) and float-rounding resilience
        assert_eq!(PhantomType::from_code(-1), PhantomType::VoxelMap);
        assert_eq!(PhantomType::from_code(-2), PhantomType::ZubalOrCodeMap);
        assert_eq!(PhantomType::from_code(-3), PhantomType::ZubalOrCodeMap);
        assert_eq!(SourceType::from_code(-1), SourceType::VoxelMap);
        assert_eq!(SourceType::from_code(-2), SourceType::VoxelMap);
        assert_eq!(SourceType::from_code(-3), SourceType::VoxelMap);

        let mut p = SmcParams::default();
        assert!(p.set(29, 63.999_999).is_ok());
        assert!(p.set(76, 127.999_999).is_ok());
        assert_eq!(p.num_projections(), 64);
        assert_eq!(p.matrix_size_i(), 128);
    }
}
