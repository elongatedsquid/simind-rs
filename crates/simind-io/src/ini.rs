//! Parsers for `smc_dir/simind.ini` and `smc_dir/ctunits.ini`.

use crate::error::{IoError, Result};
use simind_core::{CtUnit, IniConfig};
use std::fs;
use std::path::Path;

/// Parse `simind.ini` (55 positional entries after the 3 header lines `-1`, `-2`, `-3`).
pub fn read_ini_file(path: impl AsRef<Path>) -> Result<IniConfig> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let mut values: Vec<(usize, String)> = Vec::new();
    for (line_idx, raw_line) in content.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let val_part = raw_line.split('!').next().unwrap_or("").trim();
        if val_part.is_empty() {
            continue;
        }
        values.push((line_idx + 1, val_part.to_owned()));
    }

    // Skip the leading -1, -2, -3 marker lines if present.
    let start = if values.len() >= 3
        && values[0].1 == "-1"
        && values[1].1 == "-2"
        && values[2].1 == "-3"
    {
        3
    } else {
        0
    };

    let entries = &values[start..];
    let mut cfg = IniConfig::default();

    let get_str = |i: usize| -> Option<(usize, &str)> {
        entries.get(i).map(|(ln, s)| (*ln, s.as_str()))
    };
    let parse_f64 = |i: usize| -> Result<Option<f64>> {
        if let Some((ln, s)) = get_str(i) {
            let v = s.parse::<f64>().map_err(|e| IoError::Parse {
                path: path.to_path_buf(),
                line: ln,
                message: format!("invalid f64 '{s}': {e}"),
            })?;
            Ok(Some(v))
        } else {
            Ok(None)
        }
    };
    let parse_i32 = |i: usize| -> Result<Option<i32>> {
        if let Some((ln, s)) = get_str(i) {
            let v = s.parse::<i32>().map_err(|e| IoError::Parse {
                path: path.to_path_buf(),
                line: ln,
                message: format!("invalid i32 '{s}': {e}"),
            })?;
            Ok(Some(v))
        } else {
            Ok(None)
        }
    };
    let parse_bool = |i: usize| -> Option<bool> {
        get_str(i).map(|(_, s)| matches!(s.chars().next(), Some('T' | 't')))
    };

    if let Some(v) = parse_i32(0)? {
        cfg.print_interval_k = v.max(1) as u64;
    }
    if let Some(v) = parse_i32(1)? {
        cfg.max_scatter_phantom = v.max(0) as u32;
    }
    if let Some(v) = parse_i32(2)? {
        cfg.max_scatter_cutoff = v.max(0) as u32;
    }
    if let Some(v) = parse_i32(3)? {
        cfg.max_scatter_backscatter = v.max(0) as u32;
    }
    if let Some(b) = parse_bool(4) {
        cfg.create_standard_spect_file = b;
    }
    if let Some(b) = parse_bool(5) {
        cfg.linear_theta_sampling = b;
    }
    if let Some(v) = parse_f64(6)? {
        cfg.dual_collimator_penetration_pct = v;
    }
    if let Some(v) = parse_f64(7)? {
        cfg.pixel_size_i_override = v;
    }
    if let Some(v) = parse_f64(8)? {
        cfg.pixel_size_j_override = v;
    }
    if let Some(v) = parse_i32(9)? {
        cfg.scattwin_mode = v;
    }
    if let Some(b) = parse_bool(10) {
        cfg.write_res_file = b;
    }
    if let Some(v) = parse_i32(11)? {
        cfg.czt_module_matrix_size = v.max(1) as usize;
    }
    if let Some(v) = parse_i32(12)? {
        cfg.ct_unit_number = v;
    }
    for (k, dst) in cfg.exclude_interactions.iter_mut().enumerate() {
        if let Some(v) = parse_i32(13 + k)? {
            *dst = v.clamp(0, 4) as u8;
        }
    }
    if let Some(v) = parse_i32(20)? {
        cfg.bone_density_threshold_mg_cm3 = v;
    }
    if let Some(v) = parse_i32(21)? {
        cfg.aligned_map_unit = v;
    }
    if let Some(v) = parse_i32(22)? {
        cfg.aligned_map_interp_mode = v;
    }
    if let Some(v) = parse_i32(23)? {
        cfg.aligned_map_slice_divider = v;
    }
    if let Some(v) = parse_i32(24)? {
        cfg.auto_contour_threshold_mg_cm3 = v;
    }
    // Index 25 is "Free"
    if let Some(b) = parse_bool(26) {
        cfg.xrays_collimator = b;
    }
    if let Some(b) = parse_bool(27) {
        cfg.xrays_layer = b;
    }
    if let Some(b) = parse_bool(28) {
        cfg.xrays_crystal = b;
    }
    if let Some((_, s)) = get_str(29) {
        s.clone_into(&mut cfg.default_collimator_material);
    }
    if let Some((_, s)) = get_str(30) {
        s.clone_into(&mut cfg.default_pinhole_material);
    }
    if let Some(b) = parse_bool(31) {
        cfg.normalize_to_1mbq = b;
    }
    if let Some(b) = parse_bool(32) {
        cfg.ncat_average_attmap = b;
    }
    for (k, dst) in cfg.center_shifts.iter_mut().enumerate() {
        if let Some(v) = parse_f64(33 + k)? {
            *dst = v;
        }
    }
    if let Some(v) = parse_i32(41)? {
        cfg.tumor_type = v;
    }
    if let Some(v) = parse_f64(42)? {
        cfg.restrict_initial_scatter_polar = v;
    }
    if let Some((_, s)) = get_str(43) {
        s.clone_into(&mut cfg.study_date);
    }
    if let Some((_, s)) = get_str(44) {
        s.clone_into(&mut cfg.study_time);
    }
    if let Some(v) = parse_f64(45)? {
        cfg.ene_a = v;
    }
    if let Some(v) = parse_f64(46)? {
        cfg.ene_b = v;
    }
    if let Some(v) = parse_f64(47)? {
        cfg.ene_c = v;
    }
    if let Some(v) = parse_i32(48)? {
        cfg.ranlux_level = v.clamp(0, 4) as u8;
    }
    if let Some((_, s)) = get_str(49)
        && let Some(ch) = s.chars().next()
    {
        cfg.spe_delimiter = ch;
    }
    if let Some(b) = parse_bool(50) {
        cfg.flag15_scout = b;
    }
    if let Some(v) = parse_i32(51)? {
        cfg.flag15_filename_mode = v;
    }
    if let Some(v) = parse_i32(52)? {
        cfg.czt_cloud_samples = v.max(1) as usize;
    }
    if let Some(v) = parse_i32(53)? {
        cfg.source_code_map_resample = v;
    }
    if let Some(v) = parse_i32(54)? {
        cfg.write_mhd_header = v == 1;
    }

    Ok(cfg)
}

/// Parse `ctunits.ini`.
pub fn read_ct_units(path: impl AsRef<Path>) -> Result<Vec<CtUnit>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let mut units = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let parse_err = |msg: String| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: msg,
        };
        let id = parts[0]
            .parse::<i32>()
            .map_err(|e| parse_err(format!("invalid ct unit id: {e}")))?;
        let kvp = parts[1]
            .parse::<i32>()
            .map_err(|e| parse_err(format!("invalid kVp: {e}")))?;
        let effective_energy_kev = parts[2]
            .parse::<f64>()
            .map_err(|e| parse_err(format!("invalid effective energy: {e}")))?;
        let manufacturer = parts[3..].join(" ");
        units.push(CtUnit {
            id,
            kvp,
            effective_energy_kev,
            manufacturer,
        });
    }
    Ok(units)
}
