//! Self-describing NIfTI-1 (`.nii` / `.nii.gz`) and `MetaImage` (`.mhd` + `.raw`) 3D volume I/O.
//!
//! Replaces all legacy headerless voxel formats (`.smi`, `.dat`, `.bin`, `.a00`/`.h00`, `.bim`/`.him`).

use crate::error::{IoError, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use ndarray::Array3;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::Path;

const NIFTI1_HEADER_SIZE: usize = 348;
const NIFTI_DT_UINT8: i16 = 2;
const NIFTI_DT_INT16: i16 = 4;
const NIFTI_DT_FLOAT32: i16 = 16;
const NIFTI_DT_FLOAT64: i16 = 64;

/// Read a 3D NIfTI-1 volume (`.nii` or `.nii.gz`) into an `Array3<f32>` with shape `(nz, ny, nx)`
/// and voxel spacing `[dx_cm, dy_cm, dz_cm]` (converted from `NIfTI` mm to cm).
pub fn read_nifti_f32(path: impl AsRef<Path>) -> Result<(Array3<f32>, [f64; 3])> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|source| IoError::ReadFile {
        path: path.to_path_buf(),
        source,
    })?;
    let mut raw = Vec::new();
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));

    if is_gz {
        GzDecoder::new(BufReader::new(file))
            .read_to_end(&mut raw)
            .map_err(|source| IoError::ReadFile {
                path: path.to_path_buf(),
                source,
            })?;
    } else {
        BufReader::new(file)
            .read_to_end(&mut raw)
            .map_err(|source| IoError::ReadFile {
                path: path.to_path_buf(),
                source,
            })?;
    }

    if raw.len() < NIFTI1_HEADER_SIZE {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("file too small for NIfTI-1 header ({} bytes)", raw.len()),
        });
    }

    let mut cur = Cursor::new(&raw);
    let sizeof_hdr = cur.read_i32::<LittleEndian>().map_err(|source| IoError::ReadFile {
        path: path.to_path_buf(),
        source,
    })?;
    if sizeof_hdr != 348 {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("unsupported NIfTI sizeof_hdr={sizeof_hdr} (expected 348 little-endian)"),
        });
    }

    // dim[0..8] at offset 40
    cur.set_position(40);
    let mut dim = [0_i16; 8];
    for d in &mut dim {
        *d = cur.read_i16::<LittleEndian>().unwrap_or(0);
    }
    let nx = usize::try_from(dim[1].max(1)).unwrap_or(1);
    let ny = usize::try_from(dim[2].max(1)).unwrap_or(1);
    let nz = usize::try_from(dim[3].max(1)).unwrap_or(1);

    // datatype at offset 70
    cur.set_position(70);
    let datatype = cur.read_i16::<LittleEndian>().unwrap_or(NIFTI_DT_FLOAT32);

    // pixdim[0..8] at offset 76 (in mm -> convert to cm)
    cur.set_position(76);
    let mut pixdim = [0.0_f32; 8];
    for p in &mut pixdim {
        *p = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
    }
    let spacing_cm = [
        f64::from(pixdim[1].abs()) * 0.1,
        f64::from(pixdim[2].abs()) * 0.1,
        f64::from(pixdim[3].abs()) * 0.1,
    ];

    // vox_offset at offset 108, scl_slope at 112, scl_inter at 116
    cur.set_position(108);
    let vox_offset = cur.read_f32::<LittleEndian>().unwrap_or(352.0).max(348.0) as usize;
    let scl_slope_raw = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
    let scl_inter = cur.read_f32::<LittleEndian>().unwrap_or(0.0);
    let scl_slope = if scl_slope_raw == 0.0 { 1.0 } else { scl_slope_raw };

    if vox_offset > raw.len() {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: format!("NIfTI vox_offset {vox_offset} exceeds file length {}", raw.len()),
        });
    }

    let n_vox = nx * ny * nz;
    let mut data = Vec::with_capacity(n_vox);
    cur.set_position(vox_offset as u64);

    for _ in 0..n_vox {
        let v = match datatype {
            NIFTI_DT_FLOAT32 => cur.read_f32::<LittleEndian>().unwrap_or(0.0),
            NIFTI_DT_FLOAT64 => cur.read_f64::<LittleEndian>().unwrap_or(0.0) as f32,
            NIFTI_DT_INT16 => f32::from(cur.read_i16::<LittleEndian>().unwrap_or(0)),
            NIFTI_DT_UINT8 => f32::from(cur.read_u8().unwrap_or(0)),
            other => {
                return Err(IoError::Parse {
                    file: path.display().to_string(),
                    line: 0,
                    message: format!("unsupported NIfTI datatype code {other}"),
                });
            }
        };
        data.push(v * scl_slope + scl_inter);
    }

    let arr = Array3::from_shape_vec((nz, ny, nx), data).map_err(|e| IoError::Parse {
        file: path.display().to_string(),
        line: 0,
        message: format!("shape mismatch: {e}"),
    })?;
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

    let mut hdr = vec![0_u8; 352];
    {
        let mut cur = Cursor::new(&mut hdr[..]);
        // sizeof_hdr = 348
        cur.write_i32::<LittleEndian>(348).map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
        // dim[0..4] at offset 40
        cur.set_position(40);
        cur.write_i16::<LittleEndian>(3).ok();
        cur.write_i16::<LittleEndian>(nx as i16).ok();
        cur.write_i16::<LittleEndian>(ny as i16).ok();
        cur.write_i16::<LittleEndian>(nz as i16).ok();
        cur.write_i16::<LittleEndian>(1).ok();
        cur.write_i16::<LittleEndian>(1).ok();
        cur.write_i16::<LittleEndian>(1).ok();
        cur.write_i16::<LittleEndian>(1).ok();

        // datatype = FLOAT32 (16), bitpix = 32 at offset 70
        cur.set_position(70);
        cur.write_i16::<LittleEndian>(NIFTI_DT_FLOAT32).ok();
        cur.write_i16::<LittleEndian>(32).ok();

        // pixdim[0..4] at offset 76 (cm -> mm)
        cur.set_position(76);
        cur.write_f32::<LittleEndian>(1.0).ok();
        cur.write_f32::<LittleEndian>((spacing_cm[0] * 10.0) as f32).ok();
        cur.write_f32::<LittleEndian>((spacing_cm[1] * 10.0) as f32).ok();
        cur.write_f32::<LittleEndian>((spacing_cm[2] * 10.0) as f32).ok();

        // vox_offset = 352.0, scl_slope = 1.0, scl_inter = 0.0 at offset 108
        cur.set_position(108);
        cur.write_f32::<LittleEndian>(352.0).ok();
        cur.write_f32::<LittleEndian>(1.0).ok();
        cur.write_f32::<LittleEndian>(0.0).ok();

        // xyzt_units = NIFTI_UNITS_MM (2) at offset 123
        cur.set_position(123);
        cur.write_u8(2).ok();

        // sform_code = 1 and diagonal affine (mm) at offset 254 / 280
        cur.set_position(254);
        cur.write_i16::<LittleEndian>(1).ok();
        cur.set_position(280);
        cur.write_f32::<LittleEndian>((spacing_cm[0] * 10.0) as f32).ok();
        cur.set_position(300);
        cur.write_f32::<LittleEndian>((spacing_cm[1] * 10.0) as f32).ok();
        cur.set_position(320);
        cur.write_f32::<LittleEndian>((spacing_cm[2] * 10.0) as f32).ok();

        // magic = "n+1\0" at offset 344
        cur.set_position(344);
        cur.write_all(b"n+1\0").ok();
    }

    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));

    let file = File::create(path).map_err(|source| IoError::WriteFile {
        path: path.to_path_buf(),
        source,
    })?;

    if is_gz {
        let mut enc = GzEncoder::new(BufWriter::new(file), Compression::fast());
        enc.write_all(&hdr).map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
        for &v in volume {
            enc.write_f32::<LittleEndian>(v)
                .map_err(|source| IoError::WriteFile {
                    path: path.to_path_buf(),
                    source,
                })?;
        }
        enc.finish().map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
    } else {
        let mut w = BufWriter::new(file);
        w.write_all(&hdr).map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
        for &v in volume {
            w.write_f32::<LittleEndian>(v)
                .map_err(|source| IoError::WriteFile {
                    path: path.to_path_buf(),
                    source,
                })?;
        }
        w.flush().map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
    }
    Ok(())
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

    fs::write(mhd_path, header).map_err(|source| IoError::WriteFile {
        path: mhd_path.to_path_buf(),
        source,
    })?;

    let file = File::create(&raw_path).map_err(|source| IoError::WriteFile {
        path: raw_path.clone(),
        source,
    })?;
    let mut w = BufWriter::new(file);
    for &v in volume {
        w.write_f32::<LittleEndian>(v)
            .map_err(|source| IoError::WriteFile {
                path: raw_path.clone(),
                source,
            })?;
    }
    w.flush().map_err(|source| IoError::WriteFile {
        path: raw_path,
        source,
    })?;
    Ok(())
}
