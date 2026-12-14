//! Parser for isotope decay tables (`smc_dir/*.isd`).

use crate::error::{IoError, Result};
use simind_core::{IsotopeLine, IsotopeTable};
use std::fs;
use std::path::Path;

/// Load an `.isd` isotope decay file from disk.
pub fn read_isd_file(path: impl AsRef<Path>) -> Result<IsotopeTable> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_owned();

    let mut halflife_hours = 0.0;
    let mut energy_levels = 0usize;
    let mut lines = Vec::new();

    for (idx, raw) in content.lines().enumerate() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("halflife:") {
            halflife_hours = rest.trim().parse::<f64>().unwrap_or(0.0);
            continue;
        }
        if let Some(rest) = t.strip_prefix("EnergyLevels:") {
            energy_levels = rest.trim().parse::<usize>().unwrap_or(0);
            continue;
        }
        if t.starts_with("PhotonEnergies:") {
            continue;
        }

        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let raw_energy = parts[0].parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: format!("invalid isotope energy '{}': {e}", parts[0]),
        })?;
        let abundance = parts[1].parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: format!("invalid isotope abundance '{}': {e}", parts[1]),
        })?;
        let level_from = parts.get(2).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
        let level_to = parts.get(3).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);

        lines.push(IsotopeLine {
            energy_kev: raw_energy.abs(),
            abundance,
            level_from,
            level_to,
            is_primary_peak: raw_energy < 0.0,
        });
    }

    Ok(IsotopeTable {
        name,
        halflife_hours,
        energy_levels,
        lines,
    })
}
