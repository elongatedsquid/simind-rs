//! Self-describing NIfTI-1 (`.nii` / `.nii.gz`) and `MetaImage` (`.mhd` + `.raw`) 3D volume I/O.
//!
//! Replaces all legacy headerless voxel formats (`.smi`, `.dat`, `.bin`, `.a00`/`.h00`, `.bim`/`.him`).

use crate::error::{IoError, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use ndarray::Array3;
use std::fs::{self, File};
use std::io::{BufReader, Cursor, Read, Write};
use std::path::Path;

const NIFTI1_HEADER_SIZE: usize = 348;
const NIFTI_DT_UINT8: i16 = 2;
const NIFTI_DT_INT16: i16 = 4;
const NIFTI_DT_FLOAT32: i16 = 16;
const NIFTI_DT_FLOAT64: i16 = 64;

fn is_gz_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
}

fn read_raw_nifti_bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut raw = Vec::new();
    if is_gz_path(path) {
        GzDecoder::new(BufReader::new(file)).read_to_end(&mut raw)?;
    } else {
        BufReader::new(file).read_to_end(&mut raw)?;
    }
    Ok(raw)
}

fn write_bytes_to_file(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::write(path, bytes).map_err(|source| IoError::WriteFile {
        path: path.to_path_buf(),
        source,
    })
}

/// Read a 3D NIfTI-1 volume (`.nii` or `.nii.gz`) into an `Array3<f32>` with shape `(nz, ny, nx)`
/// and voxel spacing `[dx_cm, dy_cm, dz_cm]` (converted from `NIfTI` mm to cm).
pub fn read_nifti_f32(path: impl AsRef<Path>) -> Result<(Array3<f32>, [f64; 3])> {
    let path = path.as_ref();
    let raw = read_raw_nifti_bytes(path).map_err(|source| IoError::ReadFile {
        path: path.to_path_buf(),
        source,
    })?;

    if raw.len() < NIFTI1_HEADER_SIZE {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("file too small for NIfTI-1 header ({} bytes)", raw.len()),
        });
    }

    let sizeof_hdr = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if sizeof_hdr != 348 {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("unsupported NIfTI sizeof_hdr={sizeof_hdr} (expected 348 little-endian)"),
        });
    }

    let mut cur = Cursor::new(&raw);
    // dim[0..8] at offset 40
    cur.set_position(40);
    let mut dim = [0_i16; 8];
    for d in &mut dim {
        *d = cur.read_i16::<LittleEndian>().unwrap_or(0);
    }
    let (Some(nx), Some(ny), Some(nz)) = (
        usize::try_from(dim[1]).ok().filter(|&v| v > 0),
        usize::try_from(dim[2]).ok().filter(|&v| v > 0),
        usize::try_from(dim[3]).ok().filter(|&v| v > 0),
    ) else {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!(
                "invalid non-positive NIfTI dimensions dim[1..=3]=({}, {}, {})",
                dim[1], dim[2], dim[3]
            ),
        });
    };

    // datatype at offset 70
    cur.set_position(70);
    let datatype = cur.read_i16::<LittleEndian>().unwrap_or(NIFTI_DT_FLOAT32);

    // pixdim[0..8] at offset 76, xyzt_units at offset 123
    cur.set_position(76);
    let mut pixdim = [0.0_f32; 8];
    for p in &mut pixdim {
        *p = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
    }
    let unit_to_cm = match raw.get(123).copied().unwrap_or(2) & 0x07 {
        1 => 100.0,   // NIFTI_UNITS_METER
        3 => 1.0e-4,  // NIFTI_UNITS_MICRON
        _ => 0.1,     // NIFTI_UNITS_MM (2) or unspecified (0)
    };
    let spacing_cm = [
        f64::from(pixdim[1].abs()) * unit_to_cm,
        f64::from(pixdim[2].abs()) * unit_to_cm,
        f64::from(pixdim[3].abs()) * unit_to_cm,
    ];
    if spacing_cm.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!(
                "invalid non-positive or non-finite NIfTI voxel spacing pixdim[1..=3]=({}, {}, {})",
                pixdim[1], pixdim[2], pixdim[3]
            ),
        });
    }

    // vox_offset at offset 108, scl_slope at 112, scl_inter at 116
    cur.set_position(108);
    let vox_offset_raw = cur.read_f32::<LittleEndian>().unwrap_or(352.0);
    if !vox_offset_raw.is_finite() || vox_offset_raw < 348.0 {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("invalid NIfTI vox_offset={vox_offset_raw} (expected >= 348)"),
        });
    }
    let vox_offset = vox_offset_raw as usize;
    let scl_slope_raw = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
    let scl_inter_raw = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
    // Per NIfTI-1 spec: if scl_slope == 0.0 (or non-finite), neither slope nor intercept is applied.
    let apply_scaling =
        scl_slope_raw != 0.0 && scl_slope_raw.is_finite() && scl_inter_raw.is_finite();

    let bytes_per_voxel = match datatype {
        NIFTI_DT_FLOAT32 => 4_usize,
        NIFTI_DT_FLOAT64 => 8_usize,
        NIFTI_DT_INT16 => 2_usize,
        NIFTI_DT_UINT8 => 1_usize,
        other => {
            return Err(IoError::Parse {
                file: path.display().to_string(),
                line: 0,
                message: format!("unsupported NIfTI datatype code {other}"),
            });
        }
    };

    let num_voxels = nx.saturating_mul(ny).saturating_mul(nz);
    let required_end = vox_offset.saturating_add(num_voxels.saturating_mul(bytes_per_voxel));
    if required_end > raw.len() {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!(
                "truncated NIfTI payload: need {required_end} bytes (vox_offset={vox_offset}, {nx}x{ny}x{nz}), file has {}",
                raw.len()
            ),
        });
    }

    let mut arr = Array3::<f32>::zeros((nz, ny, nx));
    cur.set_position(vox_offset as u64);

    for dst in &mut arr {
        let v = match datatype {
            NIFTI_DT_FLOAT32 => cur.read_f32::<LittleEndian>().unwrap_or(0.0),
            NIFTI_DT_FLOAT64 => cur.read_f64::<LittleEndian>().unwrap_or(0.0) as f32,
            NIFTI_DT_INT16 => f32::from(cur.read_i16::<LittleEndian>().unwrap_or(0)),
            _ => f32::from(cur.read_u8().unwrap_or(0)),
        };
        let scaled = if apply_scaling {
            v * scl_slope_raw + scl_inter_raw
        } else {
            v
        };
        if !scaled.is_finite() {
            return Err(IoError::Parse {
                file: path.display().to_string(),
                line: 0,
                message: format!("non-finite voxel value ({scaled}) in NIfTI payload"),
            });
        }
        *dst = scaled;
    }

    Ok((arr, spacing_cm))
}

/// Write a 3D `Array3<f32>` volume with shape `(nz, ny, nx)` and voxel spacing `[dx_cm, dy_cm, dz_cm]`
/// as a standard NIfTI-1 `.nii` or gzip-compressed `.nii.gz` file.
pub fn write_nifti_f32(
    path: impl AsRef<Path>,
    volume: &Array3<f32>,
    spacing_cm: [f64; 3],
) -> Result<()> {
    let path = path.as_ref();
    let (nz, ny, nx) = volume.dim();
    let (Ok(nx_i16), Ok(ny_i16), Ok(nz_i16)) =
        (i16::try_from(nx), i16::try_from(ny), i16::try_from(nz))
    else {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("NIfTI-1 dimensions ({nx}, {ny}, {nz}) exceed i16::MAX"),
        });
    };

    let mut hdr = vec![0_u8; 352];
    {
        let mut cur = Cursor::new(&mut hdr[..]);
        let _ = cur.write_i32::<LittleEndian>(348);
        cur.set_position(40);
        for d in [3_i16, nx_i16, ny_i16, nz_i16, 1, 1, 1, 1] {
            let _ = cur.write_i16::<LittleEndian>(d);
        }
        cur.set_position(70);
        let _ = cur.write_i16::<LittleEndian>(NIFTI_DT_FLOAT32);
        let _ = cur.write_i16::<LittleEndian>(32);

        cur.set_position(76);
        let _ = cur.write_f32::<LittleEndian>(1.0);
        for s in spacing_cm {
            let _ = cur.write_f32::<LittleEndian>((s * 10.0) as f32);
        }

        cur.set_position(108);
        for f in [352.0_f32, 1.0, 0.0] {
            let _ = cur.write_f32::<LittleEndian>(f);
        }
        cur.set_position(123);
        let _ = cur.write_u8(2);

        cur.set_position(254);
        let _ = cur.write_i16::<LittleEndian>(1);
        for (pos, s) in [(280_u64, spacing_cm[0]), (300, spacing_cm[1]), (320, spacing_cm[2])] {
            cur.set_position(pos);
            let _ = cur.write_f32::<LittleEndian>((s * 10.0) as f32);
        }
        cur.set_position(344);
        let _ = cur.write_all(b"n+1\0");
    }

    let mut raw_payload = Vec::with_capacity(hdr.len() + volume.len() * 4);
    raw_payload.extend_from_slice(&hdr);
    for &v in volume {
        let _ = raw_payload.write_f32::<LittleEndian>(v);
    }

    if is_gz_path(path) {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw_payload)
            .map_err(|source| IoError::WriteFile {
                path: path.to_path_buf(),
                source,
            })?;
        let compressed = enc.finish().map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
        write_bytes_to_file(path, &compressed)
    } else {
        write_bytes_to_file(path, &raw_payload)
    }
}

/// Write a 3D `Array3<f32>` volume as ITK `MetaImage` (`.mhd` header + `.raw` little-endian payload).
pub fn write_mhd_f32(
    mhd_path: impl AsRef<Path>,
    volume: &Array3<f32>,
    spacing_cm: [f64; 3],
) -> Result<()> {
    let mhd_path = mhd_path.as_ref();
    let raw_path = mhd_path.with_extension("raw");
    let raw_name = raw_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("projections.raw");

    let (nz, ny, nx) = volume.dim();
    let header = format!(
        "ObjectType = Image\n\
         NDims = 3\n\
         BinaryData = True\n\
         BinaryDataByteOrderMSB = False\n\
         CompressedData = False\n\
         TransformMatrix = 1 0 0 0 1 0 0 0 1\n\
         Offset = 0 0 0\n\
         CenterOfRotation = 0 0 0\n\
         ElementSpacing = {:.6} {:.6} {:.6}\n\
         DimSize = {nx} {ny} {nz}\n\
         ElementType = MET_FLOAT\n\
         ElementDataFile = {raw_name}\n",
        spacing_cm[0] * 10.0,
        spacing_cm[1] * 10.0,
        spacing_cm[2] * 10.0,
    );

    write_bytes_to_file(mhd_path, header.as_bytes())?;

    let mut raw_bytes = Vec::with_capacity(volume.len() * 4);
    for &v in volume {
        let _ = raw_bytes.write_f32::<LittleEndian>(v);
    }
    write_bytes_to_file(&raw_path, &raw_bytes)
}
