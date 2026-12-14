//! Parser for `smc_dir/collim.col` collimator database.

use crate::error::{IoError, Result};
use simind_core::CollimatorRecord;
use std::fs;
use std::path::Path;

/// Load all collimator records from `collim.col`.
pub fn read_collim_db(path: impl AsRef<Path>) -> Result<Vec<CollimatorRecord>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let mut records = Vec::new();
    let mut in_pinhole_section = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            if trimmed.to_ascii_lowercase().contains("p-hole") {
                in_pinhole_section = true;
            }
            continue;
        }
        let Some(rest) = trimmed.strip_prefix('*') else {
            continue;
        };
        let parts: Vec<&str> = rest.split_whitespace().collect();
        let parse_f = |i: usize| -> Result<f64> {
            parts[i].parse::<f64>().map_err(|e| IoError::Parse {
                path: path.to_path_buf(),
                line: idx + 1,
                message: format!("invalid collimator float '{}': {e}", parts[i]),
            })
        };
        let parse_i = |i: usize| -> Result<i32> {
            parts[i].parse::<i32>().map_err(|e| IoError::Parse {
                path: path.to_path_buf(),
                line: idx + 1,
                message: format!("invalid collimator int '{}': {e}", parts[i]),
            })
        };

        if in_pinhole_section {
            // P-Hole format:
            // Code, HoleDiamX, HoleDiamY, insertthick, low2edge, upp2edge, det_dist, Angle, OffsetX, OffsetY, Unused, Comments
            if parts.len() < 11 {
                continue;
            }
            records.push(CollimatorRecord {
                code: parts[0].to_owned(),
                hole_diam_cm: parse_f(1)?,
                septa_cm: parse_f(2)?,
                length_cm: parse_f(3)?,
                hole_shape_code: 1,
                col_type_code: 4, // Pinhole
                focal_length_cm: parse_f(6)?,
                cvar: [parse_f(4)?, parse_f(5)?, parse_f(7)?, parse_f(10)?],
                offset_x_cm: parse_f(8)?,
                offset_y_cm: parse_f(9)?,
                cutoff_kev: 0.0,
                comment: if parts.len() > 11 {
                    parts[11..].join(" ")
                } else {
                    String::new()
                },
            });
            continue;
        }

        if parts.len() < 13 {
            continue;
        }

        let code = parts[0].to_owned();
        let hole_diam_cm = parse_f(1)?;
        let septa_cm = parse_f(2)?;
        let length_cm = parse_f(3)?;
        let hole_shape_code = parse_i(4)?;
        let col_type_code = parse_i(5)?;
        let focal_length_cm = parse_f(6)?;
        let cvar = [parse_f(7)?, parse_f(8)?, parse_f(9)?, parse_f(10)?];
        let offset_x_cm = parse_f(11)?;
        let (offset_y_cm, cutoff_kev, comment_start) =
            if parts.len() > 13 && parts[13].parse::<f64>().is_ok() {
                (parse_f(12)?, parse_f(13)?, 14)
            } else {
                (0.0, parse_f(12)?, 13)
            };
        let comment = if comment_start < parts.len() {
            parts[comment_start..].join(" ")
        } else {
            String::new()
        };

        records.push(CollimatorRecord {
            code,
            hole_diam_cm,
            septa_cm,
            length_cm,
            hole_shape_code,
            col_type_code,
            focal_length_cm,
            cvar,
            offset_x_cm,
            offset_y_cm,
            cutoff_kev,
            comment,
        });
    }

    Ok(records)
}

/// Find a collimator by case-insensitive code (e.g., `"ge-legp"`).
pub fn find_collimator<'a>(
    records: &'a [CollimatorRecord],
    code: &str,
) -> Option<&'a CollimatorRecord> {
    let target = code.trim();
    records
        .iter()
        .find(|r| r.code.eq_ignore_ascii_case(target))
}
