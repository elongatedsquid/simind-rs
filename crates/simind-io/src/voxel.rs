//! Binary 3D voxel volume readers (`.smi` `i16`, `.dat` `u8` Zubal, `.bin` `f32` XCAT)
//! and `MetaImage` (`.mhd`) header writer.

use crate::error::{IoError, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use ndarray::Array3;
use simind_core::ZubalOrgan;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Read a raw little-endian `i16` 3D volume (`.smi`) of shape `[n_slices, nj, ni]`.
pub fn read_voxel_i16(
    path: impl AsRef<Path>,
    ni: usize,
    nj: usize,
    start_slice_1based: usize,
    n_slices: usize,
) -> Result<Array3<f32>> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let slice_bytes = (ni * nj * 2) as u64;
    let offset = (start_slice_1based.saturating_sub(1) as u64) * slice_bytes;
    file.seek(SeekFrom::Start(offset)).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut vol = Array3::<f32>::zeros((n_slices, nj, ni));
    for v in &mut vol {
        let raw = reader
            .read_i16::<LittleEndian>()
            .map_err(|source| IoError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        *v = f32::from(raw);
    }
    Ok(vol)
}

/// Read a raw little-endian `f32` 3D volume (XCAT `.bin`) of shape `[n_slices, nj, ni]`.
pub fn read_voxel_f32(
    path: impl AsRef<Path>,
    ni: usize,
    nj: usize,
    start_slice_1based: usize,
    n_slices: usize,
) -> Result<Array3<f32>> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let slice_bytes = (ni * nj * 4) as u64;
    let offset = (start_slice_1based.saturating_sub(1) as u64) * slice_bytes;
    file.seek(SeekFrom::Start(offset)).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut vol = Array3::<f32>::zeros((n_slices, nj, ni));
    for v in &mut vol {
        *v = reader
            .read_f32::<LittleEndian>()
            .map_err(|source| IoError::Io {
                path: path.to_path_buf(),
                source,
            })?;
    }
    Ok(vol)
}

/// Read a byte-coded Zubal `.dat` phantom (`u8` organ codes) of shape `[n_slices, nj, ni]`.
pub fn read_voxel_u8(
    path: impl AsRef<Path>,
    ni: usize,
    nj: usize,
    start_slice_1based: usize,
    n_slices: usize,
) -> Result<Array3<u8>> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let slice_bytes = (ni * nj) as u64;
    let offset = (start_slice_1based.saturating_sub(1) as u64) * slice_bytes;
    file.seek(SeekFrom::Start(offset)).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let total = n_slices * nj * ni;
    let mut buf = vec![0u8; total];
    file.read_exact(&mut buf).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Array3::from_shape_vec((n_slices, nj, ni), buf).map_err(|e| IoError::Parse {
        path: path.to_path_buf(),
        line: 0,
        message: format!("invalid voxel shape: {e}"),
    })
}

/// Convert a Zubal byte-code volume to `(density_g_cm3, activity_rel)` volumes using `.zub` organ table.
pub fn decode_zubal_volume(
    codes: &Array3<u8>,
    organs: &[ZubalOrgan],
) -> (Array3<f32>, Array3<f32>) {
    let mut density_map = HashMap::<u8, f32>::new();
    let mut activity_map = HashMap::<u8, f32>::new();
    for org in organs {
        if let Ok(code) = u8::try_from(org.code) {
            density_map.insert(code, (org.density_mg_cm3 as f32) * 1.0e-3);
            activity_map.insert(code, org.activity_rel as f32);
        }
    }

    let density = codes.mapv(|c| density_map.get(&c).copied().unwrap_or(0.0));
    let activity = codes.mapv(|c| activity_map.get(&c).copied().unwrap_or(0.0));
    (density, activity)
}

/// Write an ITK `MetaImage` (`.mhd`) header file (`write_header_` when `write_mhd_header == true`).
pub fn write_mhd_header(
    path: impl AsRef<Path>,
    data_filename: &str,
    dims: [usize; 3],
    spacing_mm: [f64; 3],
    element_type: &str,
) -> Result<()> {
    let path = path.as_ref();
    let mut s = String::new();
    let _ = writeln!(s, "ObjectType = Image");
    let _ = writeln!(s, "NDims = 3");
    let _ = writeln!(s, "BinaryData = True");
    let _ = writeln!(s, "BinaryDataByteOrderMSB = False");
    let _ = writeln!(s, "CompressedData = False");
    let _ = writeln!(
        s,
        "ElementSpacing = {:.5} {:.5} {:.5}",
        spacing_mm[0], spacing_mm[1], spacing_mm[2]
    );
    let _ = writeln!(s, "DimSize = {} {} {}", dims[0], dims[1], dims[2]);
    let _ = writeln!(s, "ElementType = {element_type}");
    let _ = writeln!(s, "ElementDataFile = {data_filename}");
    fs::write(path, s).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })
}
