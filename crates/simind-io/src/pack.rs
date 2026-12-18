//! Embedded and external indexed `physics.pack` v2 database loader with lazy per-entry decompression.
//!
//! Only the compact table of contents (~6 KB) is decompressed at startup; individual materials
//! and isotopes are decompressed on demand (~0.3 ms each instead of ~25 ms for the full archive).

use crate::error::{IoError, Result};
use byteorder::{LittleEndian, WriteBytesExt};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use simind_core::{
    CollimatorRecord, CrossSectionTable, CtUnit, IsotopeTable, MaterialRecord, PackEntry,
    PhysicsPack, PhysicsPackToc,
};
use std::borrow::Cow;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

const PACK_V2_MAGIC: &[u8; 4] = b"SPK2";

/// Built-in indexed compressed physics pack (90 materials, 223 isotopes, 113 collimators, 8 CT units).
const EMBEDDED_PHYSICS_PACK: &[u8] = include_bytes!("../../../data/physics.pack");

/// Read-only physics reference database backed by a zero-copy `physics.pack` v2 archive.
#[derive(Debug, Clone)]
pub struct PhysicsDatabase {
    raw: Cow<'static, [u8]>,
    toc: PhysicsPackToc,
}

impl PhysicsDatabase {
    /// Load the built-in embedded physics pack (decompresses only the ~6 KB table of contents).
    pub fn embedded() -> Result<Self> {
        Self::from_bytes(Cow::Borrowed(EMBEDDED_PHYSICS_PACK), "<embedded physics.pack>")
    }

    /// Load a custom external `physics.pack` v2 file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_path(path.as_ref())
    }

    fn from_file_path(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|source| IoError::ReadFile {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(Cow::Owned(bytes), &path.display().to_string())
    }

    fn from_bytes(raw: Cow<'static, [u8]>, label: &str) -> Result<Self> {
        if raw.len() < 8 || &raw[0..4] != PACK_V2_MAGIC {
            return Err(IoError::Parse {
                file: label.to_owned(),
                line: 0,
                message: "invalid physics.pack header (expected SPK2 v2 format)".to_owned(),
            });
        }
        let toc_len = usize::try_from(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]))
            .map_err(|_| IoError::Parse {
                file: label.to_owned(),
                line: 0,
                message: "physics.pack ToC length exceeds platform address space".to_owned(),
            })?;
        let Some(toc_end) = 8_usize.checked_add(toc_len).filter(|&end| end <= raw.len()) else {
            return Err(IoError::Parse {
                file: label.to_owned(),
                line: 0,
                message: "truncated physics.pack ToC".to_owned(),
            });
        };
        let toc_raw = gunzip_slice(&raw[8..toc_end], label)?;
        let toc: PhysicsPackToc = postcard::from_bytes(&toc_raw).map_err(|e| IoError::Parse {
            file: label.to_owned(),
            line: 0,
            message: format!("failed to decode physics.pack ToC: {e}"),
        })?;
        if toc.format_version != 2 {
            return Err(IoError::Parse {
                file: label.to_owned(),
                line: 0,
                message: format!(
                    "unsupported physics.pack format_version={} (expected 2)",
                    toc.format_version
                ),
            });
        }
        Ok(Self { raw, toc })
    }

    /// Encode an in-memory `PhysicsPack` into the indexed lazy v2 binary format (`SPK2`).
    pub fn write_v2(path: impl AsRef<Path>, pack: &PhysicsPack) -> Result<()> {
        let path = path.as_ref();
        let mut payload = Vec::new();
        let mut mat_entries = Vec::with_capacity(pack.materials.len());
        let mut iso_entries = Vec::with_capacity(pack.isotopes.len());

        for m in &pack.materials {
            let encoded = postcard::to_stdvec(m)?;
            let gz = gzip_bytes(&encoded, path)?;
            let offset = u32::try_from(payload.len()).map_err(|_| IoError::Parse {
                file: path.display().to_string(),
                line: 0,
                message: "physics.pack payload exceeds 4 GiB u32 offset limit".to_owned(),
            })?;
            let len = u32::try_from(gz.len()).map_err(|_| IoError::Parse {
                file: path.display().to_string(),
                line: 0,
                message: "physics.pack material entry exceeds 4 GiB u32 length limit".to_owned(),
            })?;
            payload.extend_from_slice(&gz);
            mat_entries.push(PackEntry {
                name: m.material.clone(),
                offset,
                len,
            });
        }
        for iso in &pack.isotopes {
            let encoded = postcard::to_stdvec(iso)?;
            let gz = gzip_bytes(&encoded, path)?;
            let offset = u32::try_from(payload.len()).map_err(|_| IoError::Parse {
                file: path.display().to_string(),
                line: 0,
                message: "physics.pack payload exceeds 4 GiB u32 offset limit".to_owned(),
            })?;
            let len = u32::try_from(gz.len()).map_err(|_| IoError::Parse {
                file: path.display().to_string(),
                line: 0,
                message: "physics.pack isotope entry exceeds 4 GiB u32 length limit".to_owned(),
            })?;
            payload.extend_from_slice(&gz);
            iso_entries.push(PackEntry {
                name: iso.name.clone(),
                offset,
                len,
            });
        }

        let toc = PhysicsPackToc {
            format_version: 2,
            materials: mat_entries,
            isotopes: iso_entries,
            collimators: pack.collimators.clone(),
            ct_units: pack.ct_units.clone(),
        };
        let toc_encoded = postcard::to_stdvec(&toc)?;
        let toc_gz = gzip_bytes(&toc_encoded, path)?;
        let toc_gz_len = u32::try_from(toc_gz.len()).map_err(|_| IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: "physics.pack ToC exceeds 4 GiB u32 length limit".to_owned(),
        })?;

        let mut out = Vec::with_capacity(8_usize.saturating_add(toc_gz.len()).saturating_add(payload.len()));
        out.extend_from_slice(PACK_V2_MAGIC);
        let _ = out.write_u32::<LittleEndian>(toc_gz_len);
        out.extend_from_slice(&toc_gz);
        out.extend_from_slice(&payload);

        fs::write(path, out).map_err(|source| IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })
    }

    #[inline]
    fn entry_slice(&self, entry: &PackEntry, kind: &str, needle: &str) -> Result<&[u8]> {
        let toc_u32 = u32::from_le_bytes([self.raw[4], self.raw[5], self.raw[6], self.raw[7]]);
        let slice_opt = usize::try_from(toc_u32)
            .ok()
            .and_then(|t| 8_usize.checked_add(t))
            .and_then(|base| usize::try_from(entry.offset).ok().and_then(|o| base.checked_add(o)))
            .and_then(|start| {
                usize::try_from(entry.len)
                    .ok()
                    .and_then(|l| start.checked_add(l))
                    .and_then(|end| self.raw.get(start..end))
            });
        slice_opt.ok_or_else(|| IoError::Parse {
            file: "physics.pack".to_owned(),
            line: 0,
            message: format!("corrupt {kind} entry '{needle}'"),
        })
    }

    /// Look up a material by name (case-insensitive, e.g. `"h2o"`, `"nai"`, `"pb_sb2"`, `"pmt"`)
    /// and lazily decompress only that entry.
    pub fn material(&self, name: &str) -> Result<CrossSectionTable> {
        let needle = name.trim();
        let entry = self
            .toc
            .materials
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(needle))
            .ok_or_else(|| IoError::Parse {
                file: "physics.pack".to_owned(),
                line: 0,
                message: format!("unknown material '{needle}'"),
            })?;
        let slice = self.entry_slice(entry, "material", needle)?;
        let raw = gunzip_slice(slice, needle)?;
        let rec: MaterialRecord = postcard::from_bytes(&raw).map_err(|e| IoError::Parse {
            file: "physics.pack".to_owned(),
            line: 0,
            message: format!("failed to decode material '{needle}': {e}"),
        })?;
        let n_e = rec.photo.len();
        if n_e == 0
            || rec.compton.len() != n_e
            || rec.coherent.len() != n_e
            || rec.pair.len() != n_e
            || rec.scatter_functions.len() != rec.x_momentum.len()
            || rec.form_factors.len() != rec.x_momentum.len()
        {
            return Err(IoError::Parse {
                file: "physics.pack".to_owned(),
                line: 0,
                message: format!("inconsistent table vector lengths for material '{needle}'"),
            });
        }
        let table = rec.to_table();
        table.validate()?;
        Ok(table)
    }

    /// Look up an isotope decay table by name (case-insensitive, e.g. `"tc99m"`, `"i131"`)
    /// and lazily decompress only that entry.
    pub fn isotope(&self, name: &str) -> Result<IsotopeTable> {
        let needle = name.trim();
        let entry = self
            .toc
            .isotopes
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(needle))
            .ok_or_else(|| IoError::Parse {
                file: "physics.pack".to_owned(),
                line: 0,
                message: format!("unknown isotope '{needle}'"),
            })?;
        let slice = self.entry_slice(entry, "isotope", needle)?;
        let raw = gunzip_slice(slice, needle)?;
        postcard::from_bytes(&raw).map_err(|e| IoError::Parse {
            file: "physics.pack".to_owned(),
            line: 0,
            message: format!("failed to decode isotope '{needle}': {e}"),
        })
    }

    /// Look up a collimator preset by code (case-insensitive, e.g. `"ge-legp"`, `"ge-lehr"`).
    pub fn collimator(&self, code: &str) -> Result<&CollimatorRecord> {
        let needle = code.trim();
        self.toc
            .collimators
            .iter()
            .find(|c| c.code.eq_ignore_ascii_case(needle))
            .ok_or_else(|| IoError::Parse {
                file: "physics.pack".to_owned(),
                line: 0,
                message: format!("unknown collimator preset '{needle}'"),
            })
    }

    /// Look up a CT scanner effective energy entry by ID.
    pub fn ct_unit(&self, id: i32) -> Option<&CtUnit> {
        self.toc.ct_units.iter().find(|u| u.id == id)
    }

    /// Access the table of contents (`materials`, `isotopes`, `collimators`, `ct_units`).
    pub const fn toc(&self) -> &PhysicsPackToc {
        &self.toc
    }
}

fn gunzip_slice(bytes: &[u8], label: &str) -> Result<Vec<u8>> {
    let mut decoder = GzDecoder::new(bytes);
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| IoError::Parse {
        file: label.to_owned(),
        line: 0,
        message: format!("failed to decompress entry: {e}"),
    })?;
    Ok(out)
}

fn gzip_bytes(bytes: &[u8], path: &Path) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(bytes).map_err(|source| IoError::WriteFile {
        path: path.to_path_buf(),
        source,
    })?;
    enc.finish().map_err(|source| IoError::WriteFile {
        path: path.to_path_buf(),
        source,
    })
}
