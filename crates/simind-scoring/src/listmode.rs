//! Binary listmode event scoring (`output_listmode_fsc_`, `.lmf` format).

use byteorder::{LittleEndian, WriteBytesExt};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Single listmode event record with bit-packed interaction flags (`ibits_set_`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListmodeEvent {
    pub x_cm: f32,
    pub y_cm: f32,
    pub energy_kev: f32,
    pub weight: f32,
    pub proj_index: u16,
    /// Bit-packed flags: bits 0..3 = `scatter_order`, bits 4..5 = `collimator_flag`, bit 6 = `is_xray`.
    pub flags: u16,
}

impl ListmodeEvent {
    #[inline]
    pub fn pack_flags(scatter_order: u32, collimator_flag: i32, is_xray: bool) -> u16 {
        let sc = (scatter_order.min(15) as u16) & 0x0F;
        let col = ((collimator_flag.clamp(0, 3) as u16) & 0x03) << 4;
        let xr = u16::from(is_xray) << 6;
        sc | col | xr
    }
}

/// Thread-local listmode event buffer (`iscore_routine == 2`).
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
            flags: ListmodeEvent::pack_flags(scatter_order, collimator_flag, is_xray),
        });
    }

    pub fn merge(&mut self, mut other: Self) {
        self.events.append(&mut other.events);
    }

    /// Write events as a compact little-endian binary `.lmf` stream (20 bytes/event).
    pub fn write_lmf(&self, path: impl AsRef<Path>) -> simind_io::Result<()> {
        let path = path.as_ref();
        let file = File::create(path).map_err(|source| simind_io::IoError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut w = BufWriter::new(file);
        for ev in &self.events {
            let map_err = |source| simind_io::IoError::Io {
                path: path.to_path_buf(),
                source,
            };
            w.write_f32::<LittleEndian>(ev.x_cm).map_err(map_err)?;
            w.write_f32::<LittleEndian>(ev.y_cm).map_err(map_err)?;
            w.write_f32::<LittleEndian>(ev.energy_kev).map_err(map_err)?;
            w.write_f32::<LittleEndian>(ev.weight).map_err(map_err)?;
            w.write_u16::<LittleEndian>(ev.proj_index).map_err(map_err)?;
            w.write_u16::<LittleEndian>(ev.flags).map_err(map_err)?;
        }
        w.flush().map_err(|source| simind_io::IoError::Io {
            path: path.to_path_buf(),
            source,
        })
    }
}
