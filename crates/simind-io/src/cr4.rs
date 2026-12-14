//! Parser for NIST XCOM cross-section & form-factor tables (`smc_dir/*.cr4`).

use crate::error::{IoError, Result};
use simind_core::CrossSectionTable;
use std::fs;
use std::path::Path;

/// Load a `.cr4` material cross-section table from disk.
pub fn read_cr4_file(path: impl AsRef<Path>) -> Result<CrossSectionTable> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let material = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_owned();

    let lines: Vec<&str> = content.lines().collect();
    if lines.len() < 40 {
        return Err(IoError::Parse {
            path: path.to_path_buf(),
            line: 1,
            message: "truncated .cr4 file".to_owned(),
        });
    }

    let parse_leading_f64 = |line_idx: usize| -> Result<f64> {
        let line = lines.get(line_idx).ok_or_else(|| IoError::Parse {
            path: path.to_path_buf(),
            line: line_idx + 1,
            message: "unexpected EOF in .cr4 header".to_owned(),
        })?;
        let tok = line.split_whitespace().next().ok_or_else(|| IoError::Parse {
            path: path.to_path_buf(),
            line: line_idx + 1,
            message: "missing numeric value in .cr4 header".to_owned(),
        })?;
        tok.parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: line_idx + 1,
            message: format!("invalid f64 '{tok}': {e}"),
        })
    };

    let mut density_g_cm3 = 0.0;
    let mut effective_z = 0.0;
    let mut fluorescence_yield = [0.0; 3];
    let mut k_xray_energy_kev = [0.0; 6];
    let mut k_xray_rel_prob = [0.0; 3];
    let mut max_energy_kev = 3023.5;
    let mut is_solid_state = false;
    let mut rel_mass = [0.0; 3];
    let mut k_binding_energy_kev = [0.0; 3];
    let mut n_ff = 0usize;
    let mut n_e = 0usize;

    let header_end = lines
        .iter()
        .enumerate()
        .skip(3)
        .find(|(_, l)| l.trim().starts_with("===="))
        .map_or(30, |(i, _)| i);

    if header_end >= 29 {
        density_g_cm3 = parse_leading_f64(3)?;
        effective_z = parse_leading_f64(4)?;
        fluorescence_yield = [
            parse_leading_f64(5)?,
            parse_leading_f64(6)?,
            parse_leading_f64(7)?,
        ];
        k_xray_energy_kev = [
            parse_leading_f64(8)?,
            parse_leading_f64(9)?,
            parse_leading_f64(10)?,
            parse_leading_f64(11)?,
            parse_leading_f64(12)?,
            parse_leading_f64(13)?,
        ];
        k_xray_rel_prob = [
            parse_leading_f64(14)?,
            parse_leading_f64(15)?,
            parse_leading_f64(16)?,
        ];
        max_energy_kev = parse_leading_f64(17)?;
        is_solid_state = parse_leading_f64(18)? >= 0.5;
        rel_mass = [
            parse_leading_f64(19)?,
            parse_leading_f64(20)?,
            parse_leading_f64(21)?,
        ];
        k_binding_energy_kev = [
            parse_leading_f64(22)?,
            parse_leading_f64(23)?,
            parse_leading_f64(24)?,
        ];
        n_ff = parse_leading_f64(28)? as usize;
        n_e = parse_leading_f64(29)? as usize;
    } else {
        // Legacy / intermediate .cr4 headers (e.g. mlj.cr4, pb_sb.cr4): parse by label
        for (i, line) in lines.iter().enumerate().take(header_end).skip(3) {
            let lower = line.to_ascii_lowercase();
            let val = parse_leading_f64(i)?;
            if lower.contains("density") {
                density_g_cm3 = val;
            } else if lower.contains("effective atomic number") {
                effective_z = val;
            } else if lower.contains("form factors") {
                n_ff = val as usize;
            } else if lower.contains("energy bins") {
                n_e = val as usize;
            } else if lower.contains("fluorescence yield") {
                if lower.contains('1') {
                    fluorescence_yield[0] = val;
                } else if lower.contains('2') {
                    fluorescence_yield[1] = val;
                } else if lower.contains('3') {
                    fluorescence_yield[2] = val;
                }
            } else if lower.contains("k-edge") || lower.contains("binding energy") {
                if lower.contains('1') {
                    k_binding_energy_kev[0] = val;
                } else if lower.contains('2') {
                    k_binding_energy_kev[1] = val;
                } else if lower.contains('3') {
                    k_binding_energy_kev[2] = val;
                }
            } else if lower.contains("x-ray photon") {
                for (slot, dst) in k_xray_energy_kev.iter_mut().enumerate() {
                    if lower.contains(&format!("photon {}", slot + 1)) {
                        *dst = val;
                    }
                }
            } else if lower.contains("relative probability") {
                if lower.contains('1') {
                    k_xray_rel_prob[0] = val;
                } else if lower.contains('2') {
                    k_xray_rel_prob[1] = val;
                } else if lower.contains('3') {
                    k_xray_rel_prob[2] = val;
                }
            }
        }
        if n_e > 0 {
            max_energy_kev = ((n_e - 1) as f64) * 0.5;
        }
    }

    // Locate the form-factor table header ("XMomentum")
    let mut idx = header_end;
    while idx < lines.len() && !lines[idx].contains("XMomentum") {
        idx += 1;
    }
    // Skip "XMomentum" line and the following "====" separator line
    idx += 2;

    let mut x_momentum = Vec::with_capacity(n_ff);
    let mut scatter_functions = Vec::with_capacity(n_ff);
    let mut form_factors = Vec::with_capacity(n_ff);

    for _ in 0..n_ff {
        let line = lines.get(idx).ok_or_else(|| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: "unexpected EOF in form-factor table".to_owned(),
        })?;
        let mut it = line.split_whitespace();
        let x = next_f64(&mut it, idx + 1, path)?;
        let sf = next_f64(&mut it, idx + 1, path)?;
        let ff = next_f64(&mut it, idx + 1, path)?;
        x_momentum.push(x);
        scatter_functions.push(sf);
        form_factors.push(ff);
        idx += 1;
    }

    // Locate the cross-section table header ("Energy          Photo")
    while idx < lines.len() && !(lines[idx].contains("Energy") && lines[idx].contains("Photo")) {
        idx += 1;
    }
    idx += 1;

    let mut photo = Vec::with_capacity(n_e);
    let mut compton = Vec::with_capacity(n_e);
    let mut coherent = Vec::with_capacity(n_e);
    let mut pair = Vec::with_capacity(n_e);

    for _ in 0..n_e {
        let line = lines.get(idx).ok_or_else(|| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: "unexpected EOF in cross-section table".to_owned(),
        })?;
        let mut it = line.split_whitespace();
        let _energy = next_f64(&mut it, idx + 1, path)?;
        photo.push(next_f64(&mut it, idx + 1, path)?);
        compton.push(next_f64(&mut it, idx + 1, path)?);
        coherent.push(next_f64(&mut it, idx + 1, path)?);
        pair.push(next_f64(&mut it, idx + 1, path)?);
        idx += 1;
    }

    let mut table = CrossSectionTable {
        material,
        density_g_cm3,
        effective_z,
        fluorescence_yield,
        k_xray_energy_kev,
        k_xray_rel_prob,
        max_energy_kev,
        is_solid_state,
        rel_mass,
        k_binding_energy_kev,
        x_momentum,
        scatter_functions,
        form_factors,
        photo,
        compton,
        coherent,
        pair,
        linear_lut: Vec::new(),
        scatter_ratio_fast: Vec::new(),
        rayleigh_q_grid: Vec::new(),
        rayleigh_cdf: Vec::new(),
    };
    table.validate()?;
    table.rebuild_lut();
    Ok(table)
}

fn next_f64<'a>(
    it: &mut impl Iterator<Item = &'a str>,
    line_no: usize,
    path: &Path,
) -> Result<f64> {
    let tok = it.next().ok_or_else(|| IoError::Parse {
        path: path.to_path_buf(),
        line: line_no,
        message: "missing column in .cr4 table".to_owned(),
    })?;
    tok.parse::<f64>().map_err(|e| IoError::Parse {
        path: path.to_path_buf(),
        line: line_no,
        message: format!("invalid f64 '{tok}': {e}"),
    })
}
