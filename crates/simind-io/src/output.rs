//! Output writers matching SIMIND V8.0 `.spe`/`.bis`, `.a00`/`.h00`, `.mhd`, and `.res` formats.

use crate::error::{IoError, Result};
use byteorder::{LittleEndian, WriteBytesExt};
use ndarray::Array3;
use simind_core::{IniConfig, SimConfig};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Summary metrics written to `.res` (matching `smcoutput_` / `simind.res`).
#[derive(Debug, Clone, Default)]
pub struct SimulationSummary {
    pub input_name: String,
    pub output_name: String,
    pub total_histories: u64,
    pub detector_hits: u64,
    pub elapsed_secs: f64,
    pub acceptance_angle_deg: f64,
    pub initial_weight: f64,
    pub max_value_spectrum: f64,
    pub max_value_projection: f64,
    pub count_rate_spectrum: f64,
    pub count_rate_ewindow: f64,
    pub scatter_to_primary: f64,
    pub scatter_to_total: f64,
    pub scatter_order_pct: Vec<f64>,
    pub efficiency_ewindow: f64,
    pub efficiency_spectrum: f64,
    pub sensitivity_cps_mbq: f64,
    pub sensitivity_cpm_uci: f64,
    pub rng_name: String,
    pub command_line: String,
}

/// Write an energy spectrum in SIMIND `.spe` CSV format (when `delimiter != 'N'`)
/// or legacy `.bis` binary `f32` format (when `delimiter == 'N'`).
pub fn write_spectrum(
    path: impl AsRef<Path>,
    spectrum: &[f64],
    kev_per_channel: f64,
    delimiter: char,
) -> Result<()> {
    let path = path.as_ref();
    let file = File::create(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut writer = BufWriter::new(file);

    if delimiter == 'N' || delimiter == 'n' {
        for &val in spectrum {
            writer
                .write_f32::<LittleEndian>(val as f32)
                .map_err(|source| IoError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
        }
    } else {
        for (idx, &val) in spectrum.iter().enumerate() {
            let energy_kev = ((idx + 1) as f64) * kev_per_channel;
            writeln!(
                writer,
                "{}{delimiter}{}",
                format_fortran_e15_8(energy_kev),
                format_fortran_e15_8(val)
            )
            .map_err(|source| IoError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        }
    }
    writer.flush().map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn format_fortran_e15_8(v: f64) -> String {
    if v == 0.0 {
        return " 0.00000000E+00".to_owned();
    }
    let sign = if v < 0.0 { '-' } else { ' ' };
    let abs = v.abs();
    let exp = abs.log10().floor() as i32 + 1;
    let mantissa = abs / 10.0_f64.powi(exp);
    format!("{sign}{mantissa:0.8}E{exp:+03}")
}

/// Write a 3D projection stack `[nr_proj, j, i]` as raw little-endian `f32` (`.a00` / `.bim`).
pub fn write_projection_f32(path: impl AsRef<Path>, mtx: &Array3<f32>) -> Result<()> {
    let path = path.as_ref();
    let file = File::create(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut writer = BufWriter::new(file);
    for &v in mtx {
        writer
            .write_f32::<LittleEndian>(v)
            .map_err(|source| IoError::Io {
                path: path.to_path_buf(),
                source,
            })?;
    }
    writer.flush().map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Write an Interfile 3.3 header (`.h00`) matching `write_header_`.
pub fn write_interfile_header(
    path: impl AsRef<Path>,
    data_filename: &str,
    cfg: &SimConfig,
    summary: &SimulationSummary,
) -> Result<()> {
    let path = path.as_ref();
    let (low_kev, high_kev) = cfg.params.resolved_energy_window_kev();
    let nr_proj = if cfg.flags.spect_mode() {
        cfg.params.num_projections()
    } else {
        1
    };
    let pix_mm = cfg.params.pixel_size_cm() * 10.0;
    let mut s = String::new();
    let _ = writeln!(s, "!INTERFILE  :=");
    let _ = writeln!(s, "!imaging modality := nucmed");
    let _ = writeln!(s, "!originating system := simind-rs");
    let _ = writeln!(s, "!version of keys := 3.3");
    let _ = writeln!(s, "program author := simind-rs");
    let _ = writeln!(s, "program version := 8.0");
    let _ = writeln!(s, "!GENERAL DATA :=");
    let _ = writeln!(s, "!name of data file := {data_filename}");
    let _ = writeln!(s, "!GENERAL IMAGE DATA :=");
    let _ = writeln!(
        s,
        "!type of data := {}",
        if cfg.flags.spect_mode() { "Tomographic" } else { "Static" }
    );
    let _ = writeln!(s, "!total number of images := {nr_proj}");
    let _ = writeln!(s, "imagedata byte order := LITTLEENDIAN");
    let _ = writeln!(s, "!number format := short float");
    let _ = writeln!(s, "!number of bytes per pixel := 4");
    let _ = writeln!(s, "!matrix size [1] := {}", cfg.params.matrix_size_i());
    let _ = writeln!(s, "!matrix size [2] := {}", cfg.params.matrix_size_j());
    let _ = writeln!(s, "scaling factor (mm/pixel) [1] := {pix_mm:.5}");
    let _ = writeln!(s, "scaling factor (mm/pixel) [2] := {pix_mm:.5}");
    let _ = writeln!(s, ";energy window lower level := {low_kev:.2}");
    let _ = writeln!(s, ";energy window upper level := {high_kev:.2}");
    let _ = writeln!(s, ";# SIMIND: Photon Energy := {:.2}", cfg.params.photon_energy_kev().abs());
    let _ = writeln!(s, ";# Camera Sensitivity cps/MBq := {:.4}", summary.sensitivity_cps_mbq);
    let _ = writeln!(s, "!END OF INTERFILE :=");

    fs::write(path, s).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Write a SIMIND `.res` simulation report matching `smcoutput_`.
pub fn write_res_file(
    path: impl AsRef<Path>,
    cfg: &SimConfig,
    ini: &IniConfig,
    summary: &SimulationSummary,
) -> Result<()> {
    let path = path.as_ref();
    let (low_kev, high_kev) = cfg.params.resolved_energy_window_kev();
    let sdims = cfg.params.source_half_dims_cm();
    let pdims = cfg.params.phantom_half_dims_cm();
    let shift = cfg.params.source_shift_cm();
    let cam_off = cfg.params.camera_offset_cm();
    let hits_per_sec = if summary.elapsed_secs > 0.0 {
        (summary.detector_hits as f64 / summary.elapsed_secs).round() as u64
    } else {
        summary.detector_hits
    };

    let mut out = String::with_capacity(4096);
    out.push_str("\n\n\n              SIMIND Monte Carlo Simulation Program    V8.0 (simind-rs)\n");
    out.push_str("------------------------------------------------------------------------------\n");
    let _ = writeln!(
        out,
        " Phantom S : {:<10}Crystal...: {:<10}InputFile.: {}",
        cfg.phantom_material_primary(),
        cfg.crystal_material(),
        summary.input_name
    );
    let _ = writeln!(
        out,
        " Phantom B : {:<10}BackScatt.: {:<10}OutputFile: {}",
        cfg.phantom_material_secondary(),
        cfg.backscatter_material(),
        summary.output_name
    );
    let _ = writeln!(
        out,
        " Collimator: {:<10}SourceRout: {:<10}SourceImg.: {}",
        ini.default_collimator_material,
        cfg.text_vars[1].trim(),
        cfg.source_map_name()
    );
    let _ = writeln!(
        out,
        " Cover.....: {:<10}ScoreRout.: {:<10}DensityImg: {}",
        cfg.cover_material(),
        cfg.text_vars[2].trim(),
        cfg.density_map_name()
    );
    out.push_str("------------------------------------------------------------------------------\n");
    let _ = writeln!(
        out,
        " PhotonEnergy.......: {:<13} {:<9} PhotonsPerProj....: {}",
        cfg.params.photon_energy_kev().abs(),
        if cfg.flags.write_spectrum() { "Spectra" } else { "" },
        summary.total_histories
    );
    let _ = writeln!(
        out,
        " EnergyResolution...: {:<13} {:<9} Activity..........: {}",
        cfg.params.energy_resolution_fwhm_pct(),
        cfg.collimator_code(),
        cfg.params.activity_mbq()
    );
    let _ = writeln!(
        out,
        " MaxScatterOrder....: {:<13} {:<9} DetectorLenght....: {}",
        ini.max_scatter_phantom,
        if cfg.flags.simulate_backscatter() { "BScatt" } else { "" },
        cfg.params.detector_length_x_cm()
    );
    let _ = writeln!(
        out,
        " DetectorWidth......: {:<13} {:<9} DetectorHeight....: {}",
        cfg.params.detector_width_y_cm(),
        if cfg.flags.simulate_phantom_scatter() { "Phantom" } else { "" },
        cfg.params.detector_thickness_z_cm()
    );
    let _ = writeln!(
        out,
        " UpperEneWindowTresh: {:<13} {:<9} Distance to det...: {}",
        high_kev,
        if cfg.flags.simulate_resolution() { "Resolut" } else { "" },
        cfg.params.distance_to_detector_cm()
    );
    let _ = writeln!(
        out,
        " LowerEneWindowTresh: {:<23} ShiftSource X.....: {}",
        low_kev, shift[0]
    );
    let _ = writeln!(
        out,
        " PixelSize  I.......: {:<23} ShiftSource Y.....: {}",
        cfg.params.pixel_size_cm(),
        shift[1]
    );
    let _ = writeln!(
        out,
        " PixelSize  J.......: {:<23} ShiftSource Z.....: {}",
        cfg.params.pixel_size_cm(),
        shift[2]
    );
    let _ = writeln!(
        out,
        " HalfLength S.......: {:<23} HalfLength P......: {}",
        sdims[0], pdims[0]
    );
    let _ = writeln!(
        out,
        " HalfWidth  S.......: {:<23} HalfWidth  P......: {}",
        sdims[1], pdims[1]
    );
    let _ = writeln!(
        out,
        " HalfHeight S.......: {:<23} HalfHeight P......: {}",
        sdims[2], pdims[2]
    );
    let _ = writeln!(
        out,
        " SourceType.........: {:<23} PhantomType.......: {}",
        cfg.params.source_type().label(),
        cfg.params.phantom_type().label()
    );
    out.push_str("------------------------------------------------------------------------------\n");
    out.push_str(" GENERAL DATA\n");
    let _ = writeln!(
        out,
        " keV/channel........: {:<23} CutoffEnergy......: {}",
        cfg.params.kev_per_channel(),
        cfg.params.cutoff_energy_kev()
    );
    let _ = writeln!(
        out,
        " Photons/Bq.........: {:<23} StartingAngle.....: {}",
        cfg.params.photons_per_decay(),
        cfg.params.start_angle_deg()
    );
    let _ = writeln!(
        out,
        " CameraOffset X.....: {:<23} CoverThickness....: {}",
        cam_off[0],
        cfg.params.cover_thickness_cm()
    );
    let _ = writeln!(
        out,
        " CameraOffset Y.....: {:<23} BackscatterThickn.: {}",
        cam_off[1],
        cfg.params.backscatter_thickness_cm()
    );
    let _ = writeln!(
        out,
        " MatrixSize I.......: {:<23} IntrinsicResolut..: {}",
        cfg.params.matrix_size_i(),
        cfg.params.intrinsic_spatial_fwhm_cm()
    );
    let _ = writeln!(
        out,
        " MatrixSize J.......: {:<23} AcceptanceAngle...: {:.5}",
        cfg.params.matrix_size_j(),
        summary.acceptance_angle_deg
    );
    let _ = writeln!(
        out,
        " Emission type......: {:<23} Initial Weight....: {:.4}",
        cfg.params.emission_mode(),
        summary.initial_weight
    );
    let _ = writeln!(
        out,
        " Energy Channels....: {}",
        cfg.params.num_energy_channels()
    );
    out.push_str("\n COLLIMATOR DATA FOR ROUTINE: ");
    let _ = writeln!(out, "{}", cfg.params.collimator_routine().label());
    let _ = writeln!(
        out,
        " CollimatorCode.....: {:<23} CollimatorType....: {}",
        cfg.collimator_code(),
        cfg.params.collimator_type().label()
    );
    let _ = writeln!(
        out,
        " HoleSize X.........: {:<23} Distance X........: {}",
        cfg.params.collimator_hole_x_cm(),
        cfg.params.collimator_septa_x_cm()
    );
    let _ = writeln!(
        out,
        " HoleSize Y.........: {:<23} Distance Y........: {}",
        cfg.params.collimator_hole_y_cm(),
        cfg.params.collimator_septa_y_cm()
    );
    let _ = writeln!(
        out,
        " CenterShift X......: {:<23} X-Ray flag........: {}",
        cfg.params.collimator_shift_x_cm(),
        if cfg.flags.simulate_xrays() { "T" } else { "F" }
    );
    let _ = writeln!(
        out,
        " CenterShift Y......: {:<23} CollimThickness...: {}",
        cfg.params.collimator_shift_y_cm(),
        cfg.params.collimator_thickness_cm()
    );
    let _ = writeln!(
        out,
        " HoleShape..........: {:<23} Space Coll2Det....: {}",
        cfg.params.hole_shape().label(),
        cfg.params.collimator_to_detector_gap_cm()
    );
    out.push_str("\n INTERACTIONS IN THE CRYSTAL\n");
    let _ = writeln!(out, " MaxValue spectrum..: {:.3}", summary.max_value_spectrum);
    let _ = writeln!(out, " MaxValue projection: {:.3}", summary.max_value_projection);
    let _ = writeln!(out, " CountRate spectrum.: {:.1}", summary.count_rate_spectrum);
    let _ = writeln!(out, " CountRate E-Window.: {:.2}", summary.count_rate_ewindow);
    out.push_str("\n SCATTER IN ENERGY WINDOW\n");
    let _ = writeln!(out, " Scatter/Primary....: {:.5}", summary.scatter_to_primary);
    let _ = writeln!(out, " Scatter/Total......: {:.5}", summary.scatter_to_total);
    for (k, pct) in summary.scatter_order_pct.iter().enumerate() {
        let _ = writeln!(out, " Scatter order {}....: {:.2} %", k + 1, pct);
    }
    out.push_str("\n CALCULATED DETECTOR PARAMETERS\n");
    let _ = writeln!(out, " Efficiency E-window: {:.4}", summary.efficiency_ewindow);
    let _ = writeln!(out, " Efficiency spectrum: {:.4}", summary.efficiency_spectrum);
    let _ = writeln!(out, " Sensitivity Cps/MBq: {:.4}", summary.sensitivity_cps_mbq);
    let _ = writeln!(out, " Sensitivity Cpm/uCi: {:.4}", summary.sensitivity_cpm_uci);
    out.push('\n');
    let _ = writeln!(out, " Elapsed time.......: {:.3} s", summary.elapsed_secs);
    let _ = writeln!(out, " DetectorHits.......: {}", summary.detector_hits);
    let _ = writeln!(out, " DetectorHits/CPUsec: {hits_per_sec}");
    out.push_str("\n OTHER INFORMATION\n");
    let _ = writeln!(out, " {}", cfg.title);
    let _ = writeln!(out, " Current random number generator: {}", summary.rng_name);
    let _ = writeln!(out, " Command: {}", summary.command_line);

    fs::write(path, out).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })
}
