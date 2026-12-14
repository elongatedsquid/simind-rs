//! Parser and serializer for SIMIND `.smc` configuration files (`SMCV2` and legacy V1).

use crate::error::{IoError, Result};
use simind_core::config::{
    SMC_DATAFILE_COUNT, SMC_FLAG_COUNT, SMC_PARAM_COUNT, SMC_TEXT_COUNT, SimConfig, SmcFlags,
    SmcParams,
};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Parse an `.smc` file from disk.
pub fn read_smc_file(path: impl AsRef<Path>) -> Result<SimConfig> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|source| IoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_smc(&content, path)
}

/// Parse `.smc` content from a string.
pub fn parse_smc(content: &str, path: &Path) -> Result<SimConfig> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Err(IoError::Parse {
            path: path.to_path_buf(),
            line: 1,
            message: "empty .smc file".to_owned(),
        });
    }

    let mut idx = 0;
    let is_v2 = lines[0].trim() == "SMCV2";
    if is_v2 {
        idx += 1;
    }

    let title = lines
        .get(idx)
        .copied()
        .unwrap_or_default()
        .trim_end()
        .to_owned();
    idx += 1;

    // Parameter count line (e.g., "   120  # Basic Change data")
    let param_count = parse_leading_usize(&lines, idx, path)?;
    idx += 1;

    let mut raw_params = [0.0_f64; SMC_PARAM_COUNT];
    let mut parsed = 0usize;
    while parsed < param_count && idx < lines.len() {
        // Fortran format 5E12.5 can have adjacent negative numbers like "0.20000E+01-0.20000E+02"
        // without spaces between them, so split fixed-width 12-char chunks first, falling back to whitespace.
        let line = lines[idx];
        let vals = parse_fortran_floats(line, idx + 1, path)?;
        for v in vals {
            if parsed < SMC_PARAM_COUNT {
                raw_params[parsed] = v;
            }
            parsed += 1;
            if parsed >= param_count {
                break;
            }
        }
        idx += 1;
    }

    // Flags section
    let flag_count = parse_leading_usize(&lines, idx, path)?;
    idx += 1;
    let flag_line = lines.get(idx).copied().unwrap_or_default().trim();
    idx += 1;
    let mut raw_flags = [false; SMC_FLAG_COUNT];
    for (i, ch) in flag_line.chars().take(flag_count.min(SMC_FLAG_COUNT)).enumerate() {
        raw_flags[i] = matches!(ch, 'T' | 't');
    }

    // Text variables section
    let mut text_vars: [String; SMC_TEXT_COUNT] = std::array::from_fn(|_| "none".to_owned());
    if idx < lines.len() {
        let text_count = parse_leading_usize(&lines, idx, path)?;
        idx += 1;
        for slot in text_vars.iter_mut().take(text_count.min(SMC_TEXT_COUNT)) {
            if let Some(&l) = lines.get(idx) {
                l.trim().clone_into(slot);
                idx += 1;
            }
        }
        if text_count > SMC_TEXT_COUNT {
            idx += text_count - SMC_TEXT_COUNT;
        }
    }

    // Data files section
    let mut data_files: [String; SMC_DATAFILE_COUNT] = std::array::from_fn(|_| "none".to_owned());
    if idx < lines.len() {
        let df_count = parse_leading_usize(&lines, idx, path)?;
        idx += 1;
        for slot in data_files.iter_mut().take(df_count.min(SMC_DATAFILE_COUNT)) {
            if let Some(&l) = lines.get(idx) {
                l.trim().clone_into(slot);
                idx += 1;
            }
        }
    }

    Ok(SimConfig {
        title,
        params: SmcParams::new(raw_params),
        flags: SmcFlags::new(raw_flags),
        text_vars,
        data_files,
    })
}

/// Serialize a `SimConfig` back to exact `SMCV2` format.
pub fn format_smc_v2(cfg: &SimConfig) -> String {
    let mut out = String::with_capacity(2600);
    out.push_str("SMCV2\n");
    let _ = writeln!(out, "{:<70}", cfg.title);
    let _ = writeln!(out, "{SMC_PARAM_COUNT:>6}  # Basic Change data");
    for chunk in cfg.params.as_slice().chunks(5) {
        for &v in chunk {
            let _ = write!(out, "{}", format_fortran_e12_5(v));
        }
        out.push('\n');
    }
    let _ = writeln!(out, "{SMC_FLAG_COUNT:>6}  # Simulation flags");
    for &f in cfg.flags.as_slice() {
        out.push(if f { 'T' } else { 'F' });
    }
    out.push('\n');
    let _ = writeln!(out, "{SMC_TEXT_COUNT:>6}  # Text Variables");
    for tv in &cfg.text_vars {
        let _ = writeln!(out, "{tv}");
    }
    let _ = writeln!(out, "{SMC_DATAFILE_COUNT:>6} # Data files");
    for df in &cfg.data_files {
        let _ = writeln!(out, "{df:<60}");
    }
    out
}

fn format_fortran_e12_5(v: f64) -> String {
    if v == 0.0 {
        return " 0.00000E+00".to_owned();
    }
    let sign = if v < 0.0 { '-' } else { ' ' };
    let abs = v.abs();
    let exp = abs.log10().floor() as i32 + 1;
    let mantissa = abs / 10.0_f64.powi(exp);
    format!("{sign}{mantissa:0.5}E{exp:+03}")
}

fn parse_leading_usize(lines: &[&str], idx: usize, path: &Path) -> Result<usize> {
    let line = lines.get(idx).ok_or_else(|| IoError::Parse {
        path: path.to_path_buf(),
        line: idx + 1,
        message: "unexpected EOF while reading section count".to_owned(),
    })?;
    let tok = line
        .split_whitespace()
        .next()
        .ok_or_else(|| IoError::Parse {
            path: path.to_path_buf(),
            line: idx + 1,
            message: "expected integer section count".to_owned(),
        })?;
    tok.parse::<usize>().map_err(|e| IoError::Parse {
        path: path.to_path_buf(),
        line: idx + 1,
        message: format!("invalid section count '{tok}': {e}"),
    })
}

/// Parse Fortran `5E12.5` lines where negative signs can abut the previous exponent
/// (e.g. ` 0.20000E+01-0.20000E+02`).
fn parse_fortran_floats(line: &str, line_no: usize, path: &Path) -> Result<Vec<f64>> {
    let mut vals = Vec::with_capacity(5);
    let bytes = line.as_bytes();
    if bytes.len() >= 12 && bytes.len() <= 65 {
        let mut pos = 0;
        let mut ok = true;
        while pos < bytes.len() {
            let end = (pos + 12).min(bytes.len());
            let slice = line[pos..end].trim();
            if slice.is_empty() {
                pos = end;
                continue;
            }
            if let Ok(v) = slice.replace('D', "E").parse::<f64>() {
                vals.push(v);
                pos = end;
            } else {
                ok = false;
                break;
            }
        }
        if ok && !vals.is_empty() {
            return Ok(vals);
        }
    }

    vals.clear();
    for tok in line.split_whitespace() {
        let v = tok.replace('D', "E").parse::<f64>().map_err(|e| IoError::Parse {
            path: path.to_path_buf(),
            line: line_no,
            message: format!("invalid float '{tok}': {e}"),
        })?;
        vals.push(v);
    }
    Ok(vals)
}
