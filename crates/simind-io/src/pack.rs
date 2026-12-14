//! Embedded and external `physics.pack` database loader (replaces 313 loose `.cr4`/`.isd`/`collim.col`/`ctunits.ini` files).

use crate::error::{IoError, Result};
use flate2::read::GzDecoder;
use simind_core::{CollimatorRecord, CrossSectionTable, CtUnit, IsotopeTable, PhysicsPack};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Built-in compressed physics pack (90 materials, 223 isotopes, 113 collimators, 8 CT units).
const EMBEDDED_PHYSICS_PACK: &[u8] = include_bytes!("../../../data/physics.pack");

/// Read-only physics reference database hydrated from `physics.pack`.
#[derive(Debug, Clone)]
pub struct PhysicsDatabase {
    pack: PhysicsPack,
}

impl PhysicsDatabase {
    /// Load the built-in embedded physics pack (zero external files or env vars required).
    pub fn embedded() -> Result<Self> {
        Self::from_gzip_bytes(EMBEDDED_PHYSICS_PACK, "<embedded physics.pack>")
    }

    /// Load a custom external `physics.pack` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|source| IoError::ReadFile {
                path: path.to_path_buf(),
                source,
            })?
            .read_to_end(&mut bytes)
            .map_err(|source| IoError::ReadFile {
                path: path.to_path_buf(),
                source,
            })?;
        Self::from_gzip_bytes(&bytes, &path.display().to_string())
    }

    fn from_gzip_bytes(bytes: &[u8], label: &str) -> Result<Self> {
        let mut decoder = GzDecoder::new(bytes);
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw).map_err(|e| IoError::Parse {
            file: label.to_owned(),
            line: 0,
            message: format!("failed to decompress physics.pack: {e}"),
        })?;
        let pack: PhysicsPack = postcard::from_bytes(&raw).map_err(|e| IoError::Parse {
            file: label.to_owned(),
            line: 0,
            message: format!("failed to decode physics.pack: {e}"),
        })?;
        Ok(Self { pack })
    }

    /// Look up a material by name (case-insensitive, e.g. `"h2o"`, `"nai"`, `"pb_sb2"`, `"pmt"`)
    /// and hydrate its fast lookup tables.
    pub fn material(&self, name: &str) -> Result<CrossSectionTable> {
        let needle = name.trim();
        self.pack
            .materials
            .iter()
            .find(|m| m.material.eq_ignore_ascii_case(needle))
            .map(simind_core::MaterialRecord::to_table)
            .ok_or_else(|| IoError::Parse {
                file: "physics.pack".to_owned(),
                line: 0,
                message: format!("unknown material '{needle}'"),
            })
    }

    /// Look up an isotope decay table by name (case-insensitive, e.g. `"tc99m"`, `"i131"`).
    pub fn isotope(&self, name: &str) -> Result<&IsotopeTable> {
        let needle = name.trim();
        self.pack
            .isotopes
            .iter()
            .find(|iso| iso.name.eq_ignore_ascii_case(needle))
            .ok_or_else(|| IoError::Parse {
                file: "physics.pack".to_owned(),
                line: 0,
                message: format!("unknown isotope '{needle}'"),
            })
    }

    /// Look up a collimator preset by code (case-insensitive, e.g. `"ge-legp"`, `"ge-lehr"`).
    pub fn collimator(&self, code: &str) -> Result<&CollimatorRecord> {
        let needle = code.trim();
        self.pack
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
        self.pack.ct_units.iter().find(|u| u.id == id)
    }

    /// Access the underlying `PhysicsPack` catalog.
    pub const fn pack(&self) -> &PhysicsPack {
        &self.pack
    }
}
