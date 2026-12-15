//! Modern structured outputs: `summary.json` and `spectrum.csv`.

use crate::error::{IoError, Result};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Structured simulation run summary written to `summary.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationSummary {
    pub input_name: String,
    pub output_name: String,
    pub total_histories: u64,
    pub detector_hits: u64,
    pub elapsed_secs: f64,
    pub acceptance_angle_deg: f64,
    pub initial_weight: f64,
    pub max_value_spectrum: f64,
    pub max_value_projection: f64,
    pub count_rate_spectrum: f64,
    pub count_rate_ewindow: f64,
    pub scatter_to_primary: f64,
    pub scatter_to_total: f64,
    pub scatter_order_pct: Vec<f64>,
    pub efficiency_ewindow: f64,
    pub efficiency_spectrum: f64,
    pub sensitivity_cps_mbq: f64,
    pub sensitivity_cpm_uci: f64,
    pub rng_name: String,
    pub command_line: String,
}

impl SimulationSummary {
    /// Verify all reported floating-point quantities are finite (no `NaN` or `Infinity` serialized as JSON `null`).
    pub fn is_all_finite(&self) -> bool {
        [
            self.elapsed_secs,
            self.acceptance_angle_deg,
            self.initial_weight,
            self.max_value_spectrum,
            self.max_value_projection,
            self.count_rate_spectrum,
            self.count_rate_ewindow,
            self.scatter_to_primary,
            self.scatter_to_total,
            self.efficiency_ewindow,
            self.efficiency_spectrum,
            self.sensitivity_cps_mbq,
            self.sensitivity_cpm_uci,
        ]
        .into_iter()
        .all(f64::is_finite)
            && self.scatter_order_pct.iter().copied().all(f64::is_finite)
    }
}

/// Write a pretty-printed JSON simulation summary (`summary.json`).
pub fn write_summary_json(path: impl AsRef<Path>, summary: &SimulationSummary) -> Result<()> {
    let path = path.as_ref();
    if !summary.is_all_finite() {
        return Err(IoError::Parse {
            file: path.display().to_string(),
            line: 0,
            message: "refusing to serialize non-finite (NaN/Inf) metric in SimulationSummary".to_owned(),
        });
    }
    let json = serde_json::to_string_pretty(summary)?;
    fs::write(path, json).map_err(|source| IoError::WriteFile {
        path: path.to_path_buf(),
        source,
    })
}

/// Write an energy pulse-height spectrum as standard comma-separated CSV (`spectrum.csv`).
pub fn write_spectrum_csv(
    path: impl AsRef<Path>,
    spectrum: &[f64],
    kev_per_channel: f64,
) -> Result<()> {
    let path = path.as_ref();
    let mut out = String::with_capacity(spectrum.len() * 28 + 32);
    out.push_str("channel,energy_kev,counts\n");
    for (idx, &val) in spectrum.iter().enumerate() {
        let energy = (idx as f64 + 0.5) * kev_per_channel;
        let _ = writeln!(out, "{idx},{energy:.3},{val:.6e}");
    }
    fs::write(path, out).map_err(|source| IoError::WriteFile {
        path: path.to_path_buf(),
        source,
    })
}
