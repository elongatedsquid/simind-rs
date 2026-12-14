//! Parsers for auxiliary SIMIND files: `.erf`, `.win`, `.inp`, `.zub`, and `ranmar.num`.

use crate::error::{IoError, Result};
use simind_core::{EnergyResModel, EnergyWindow, JaszczakSphere, RanmarRng, ZubalOrgan};
use std::fs;
use std::path::Path;

/// Parse an `.erf` energy resolution model file.
pub fn read_erf_file(path: impl AsRef<Path>) -> Result<EnergyResModel> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut model = EnergyResModel::default();
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "ER_MODEL" => {
                    model.model_id = val.parse::<i32>().map_err(|e| IoError::Parse {
                        path: path.to_path_buf(),
                        line: idx + 1,
                        message: format!("invalid ER_MODEL: {e}"),
                    })?;
                }
                "ER_A" => {
                    model.a = val.parse::<f64>().map_err(|e| IoError::Parse {
                        path: path.to_path_buf(),
                        line: idx + 1,
                        message: format!("invalid ER_A: {e}"),
                    })?;
                }
                "ER_B" => {
                    model.b = val.parse::<f64>().map_err(|e| IoError::Parse {
                        path: path.to_path_buf(),
                        line: idx + 1,
                        message: format!("invalid ER_B: {e}"),
                    })?;
                }
                "ER_C" => {
                    model.c = val.parse::<f64>().map_err(|e| IoError::Parse {
                        path: path.to_path_buf(),
                        line: idx + 1,
                        message: format!("invalid ER_C: {e}"),
                    })?;
                }
                _ => {}
            }
        }
    }
    Ok(model)
}

/// Parse a `.win` energy window CSV file (`lower_kev,upper_kev,scatter_flag`).
pub fn read_win_file(path: impl AsRef<Path>) -> Result<Vec<EnergyWindow>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut windows = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split(',').map(str::trim).collect();
        if parts.len() < 2 {
            continue;
        }
        let lower_kev = parts[0].parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: format!("invalid lower_kev: {e}"),
        })?;
        let upper_kev = parts[1].parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: format!("invalid upper_kev: {e}"),
        })?;
        let scatter_flag = parts
            .get(2)
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        windows.push(EnergyWindow {
            lower_kev,
            upper_kev,
            scatter_flag,
        });
    }
    Ok(windows)
}

/// Parse a `.inp` Jaszczak spheres/insert file.
pub fn read_jaszak_inp(path: impl AsRef<Path>) -> Result<Vec<JaszczakSphere>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut spheres = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split(',').map(str::trim).collect();
        if parts.len() < 8 {
            continue;
        }
        let pf = |i: usize| -> Result<f64> {
            parts[i].parse::<f64>().map_err(|e| IoError::Parse {
                path: path.to_path_buf(),
                line: idx + 1,
                message: format!("invalid jaszak float '{}': {e}", parts[i]),
            })
        };
        spheres.push(JaszczakSphere {
            radii_cm: [pf(0)?, pf(1)?, pf(2)?],
            center_cm: [pf(3)?, pf(4)?, pf(5)?],
            wall_or_param: pf(6)?,
            activity_rel: pf(7)?,
        });
    }
    Ok(spheres)
}

/// Parse a `.zub` organ density/activity table (first section or all sections).
pub fn read_zub_file(path: impl AsRef<Path>) -> Result<Vec<ZubalOrgan>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut organs = Vec::new();
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("==") || t.starts_with('#') {
            continue;
        }
        // Last 3 whitespace-separated tokens are code, density*1000, activity_rel;
        // everything before is the organ name.
        let tokens: Vec<&str> = t.split_whitespace().collect();
        if tokens.len() < 4 {
            continue;
        }
        let n = tokens.len();
        let Ok(code) = tokens[n - 3].parse::<i32>() else {
            continue;
        };
        let Ok(density_mg_cm3) = tokens[n - 2].parse::<i32>() else {
            continue;
        };
        let Ok(activity_rel) = tokens[n - 1].parse::<f64>() else {
            continue;
        };
        let name = tokens[..n - 3].join(" ");
        organs.push(ZubalOrgan {
            name,
            code,
            density_mg_cm3,
            activity_rel,
        });
    }
    Ok(organs)
}

/// Load a saved `ranmar.num` RNG state file.
pub fn read_ranmar_state(path: impl AsRef<Path>) -> Result<RanmarRng> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let tokens: Vec<&str> = content.split_whitespace().collect();
    if tokens.len() < 102 {
        return Err(IoError::Parse {
            path: path.to_path_buf(),
            line: 1,
            message: format!("expected 102 tokens in ranmar.num, found {}", tokens.len()),
        });
    }
    let mut u = [0.0_f64; 97];
    for (i, slot) in u.iter_mut().enumerate() {
        *slot = tokens[i].parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: 1,
            message: format!("invalid u[{i}]: {e}"),
        })?;
    }
    let pf = |i: usize| -> Result<f64> {
        tokens[i].parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: 1,
            message: format!("invalid ranmar float[{i}]: {e}"),
        })
    };
    let c = pf(97)?;
    let cd = pf(98)?;
    let cm = pf(99)?;
    let i97 = tokens[100].parse::<usize>().map_err(|e| IoError::Parse {
        path: path.to_path_buf(),
        line: 1,
        message: format!("invalid i97: {e}"),
    })?;
    let j97 = tokens[101].parse::<usize>().map_err(|e| IoError::Parse {
        path: path.to_path_buf(),
        line: 1,
        message: format!("invalid j97: {e}"),
    })?;
    Ok(RanmarRng::from_state(u, c, cd, cm, i97, j97)?)
}
