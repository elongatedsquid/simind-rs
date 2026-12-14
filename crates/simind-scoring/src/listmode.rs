//! Event-by-event listmode scoring with structured CSV output.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Single listmode detection event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListmodeEvent {
    pub x_cm: f32,
    pub y_cm: f32,
    pub energy_kev: f32,
    pub weight: f32,
    pub proj_index: u16,
    pub scatter_order: u8,
    pub collimator_flag: i8,
    pub is_xray: bool,
}

/// Thread-local listmode event buffer.
#[derive(Debug, Clone, Default)]
pub struct ListmodeScorer {
    pub events: Vec<ListmodeEvent>,
}

impl ListmodeScorer {
    pub fn new() -> Self {
        Self::default()
    }

    #[expect(clippy::too_many_arguments, reason = "flat listmode event fields")]
    #[inline]
    pub fn record(
        &mut self,
        x_cm: f64,
        y_cm: f64,
        energy_kev: f64,
        weight: f64,
        proj_index: usize,
        scatter_order: u32,
        collimator_flag: i32,
        is_xray: bool,
    ) {
        self.events.push(ListmodeEvent {
            x_cm: x_cm as f32,
            y_cm: y_cm as f32,
            energy_kev: energy_kev as f32,
            weight: weight as f32,
            proj_index: proj_index as u16,
            scatter_order: scatter_order.min(255) as u8,
            collimator_flag: collimator_flag.clamp(-128, 127) as i8,
            is_xray,
        });
    }

    pub fn merge(&mut self, mut other: Self) {
        self.events.append(&mut other.events);
    }

    /// Write events as standard self-describing CSV (`listmode.csv`).
    pub fn write_csv(&self, path: impl AsRef<Path>) -> simind_io::Result<()> {
        let path = path.as_ref();
        let file = File::create(path).map_err(|source| simind_io::IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
        let mut w = BufWriter::new(file);
        writeln!(w, "x_cm,y_cm,energy_kev,weight,proj_index,scatter_order,collimator_flag,is_xray")
            .map_err(|source| simind_io::IoError::WriteFile {
                path: path.to_path_buf(),
                source,
            })?;
        for ev in &self.events {
            writeln!(
                w,
                "{:.5},{:.5},{:.3},{:.6e},{},{},{},{}",
                ev.x_cm,
                ev.y_cm,
                ev.energy_kev,
                ev.weight,
                ev.proj_index,
                ev.scatter_order,
                ev.collimator_flag,
                u8::from(ev.is_xray),
            )
            .map_err(|source| simind_io::IoError::WriteFile {
                path: path.to_path_buf(),
                source,
            })?;
        }
        w.flush().map_err(|source| simind_io::IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })
    }
}
