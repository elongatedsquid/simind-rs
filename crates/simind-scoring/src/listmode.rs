//! Event-by-event listmode accumulator with bounded-memory streaming CSV output.

use crate::Scorer;
use simind_core::Photon;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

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

/// Streaming disk-backed CSV writer for bounded-memory listmode acquisition across arbitrarily
/// large history counts and multi-projection SPECT orbits.
#[derive(Debug)]
pub struct ListmodeCsvWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    events_written: u64,
}

impl ListmodeCsvWriter {
    /// Open `path` and write the CSV header row.
    pub fn create(path: impl AsRef<Path>) -> simind_io::Result<Self> {
        let p = path.as_ref().to_path_buf();
        let file = File::create(&p).map_err(|source| simind_io::IoError::WriteFile {
            path: p.clone(),
            source,
        })?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        writer
            .write_all(
                b"x_cm,y_cm,energy_kev,weight,proj_index,scatter_order,collimator_flag,is_xray\n",
            )
            .map_err(|source| simind_io::IoError::WriteFile {
                path: p.clone(),
                source,
            })?;
        Ok(Self {
            path: p,
            writer,
            events_written: 0,
        })
    }

    /// Append a slice of listmode events directly to the buffered file stream.
    pub fn append_events(&mut self, events: &[ListmodeEvent]) -> simind_io::Result<()> {
        for ev in events {
            writeln!(
                self.writer,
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
                path: self.path.clone(),
                source,
            })?;
        }
        self.events_written += events.len() as u64;
        Ok(())
    }

    /// Drain all buffered events from `scorer` to disk, freeing in-memory event storage.
    pub fn drain_scorer(&mut self, scorer: &mut ListmodeScorer) -> simind_io::Result<()> {
        if !scorer.events.is_empty() {
            self.append_events(&scorer.events)?;
            scorer.streamed_events += scorer.events.len() as u64;
            scorer.events.clear();
        }
        Ok(())
    }

    /// Total number of events flushed to disk so far.
    pub const fn events_written(&self) -> u64 {
        self.events_written
    }

    /// Flush buffered bytes to disk and return total events written.
    pub fn finish(mut self) -> simind_io::Result<u64> {
        self.writer
            .flush()
            .map_err(|source| simind_io::IoError::WriteFile {
                path: self.path,
                source,
            })?;
        Ok(self.events_written)
    }
}

/// Thread-local listmode event buffer (supports both in-memory accumulation and batch streaming
/// via [`ListmodeCsvWriter::drain_scorer`]).
#[derive(Debug, Clone, Default)]
pub struct ListmodeScorer {
    pub events: Vec<ListmodeEvent>,
    /// Count of events already flushed to a [`ListmodeCsvWriter`] stream.
    pub streamed_events: u64,
}

impl ListmodeScorer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Total events recorded (in-memory + already streamed to disk).
    pub fn total_recorded(&self) -> u64 {
        self.streamed_events + (self.events.len() as u64)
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
        if !x_cm.is_finite()
            || !y_cm.is_finite()
            || !energy_kev.is_finite()
            || !weight.is_finite()
        {
            return;
        }
        self.events.push(ListmodeEvent {
            x_cm: x_cm as f32,
            y_cm: y_cm as f32,
            energy_kev: energy_kev as f32,
            weight: weight as f32,
            proj_index: u16::try_from(proj_index).unwrap_or(u16::MAX),
            scatter_order: scatter_order.min(255) as u8,
            collimator_flag: collimator_flag.clamp(-128, 127) as i8,
            is_xray,
        });
    }

    pub fn merge(&mut self, mut other: Self) {
        self.streamed_events += other.streamed_events;
        self.events.append(&mut other.events);
    }

    /// Write currently buffered events as standard self-describing CSV (`listmode.csv`).
    pub fn write_csv(&self, path: impl AsRef<Path>) -> simind_io::Result<()> {
        let mut writer = ListmodeCsvWriter::create(path)?;
        writer.append_events(&self.events)?;
        let _ = writer.finish()?;
        Ok(())
    }
}

impl Scorer for ListmodeScorer {
    fn on_crystal_interact(&mut self, photon: &Photon) {
        if photon.deposited_energy_kev <= 0.0 {
            return;
        }
        let c = photon.interaction_centroid();
        self.record(
            c.x,
            c.y,
            photon.deposited_energy_kev,
            photon.weight,
            0,
            photon.scatter_order,
            photon.collimator_flag,
            photon.is_xray,
        );
    }

    fn merge(&mut self, other: Self) {
        Self::merge(self, other);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn listmode_record_clamping_merge_and_csv_roundtrip() -> simind_io::Result<()> {
        let mut a = ListmodeScorer::new();
        let mut b = ListmodeScorer::new();
        a.record(1.25, -2.5, 140.5, 0.75, 100_000, 999, 1, false);
        a.record(f64::NAN, 0.0, 140.5, 0.75, 0, 0, 0, false);
        b.record(0.0, 0.5, 74.2, 0.25, 3, 2, 200, true);
        a.merge(b);
        assert_eq!(a.events.len(), 2);
        assert_eq!(a.events[0].proj_index, u16::MAX);
        assert_eq!(a.events[0].scatter_order, 255);
        assert_eq!(a.events[1].collimator_flag, 127);

        let tmp_dir = std::env::temp_dir().join("simind_rs_lm_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let csv_p = tmp_dir.join("listmode.csv");
        assert!(a.write_csv(&csv_p).is_ok());
        let txt = fs::read_to_string(&csv_p).unwrap_or_default();
        assert_eq!(txt.lines().count(), 3);
        assert!(txt.contains(",255,1,0") && txt.contains(",2,127,1"));
        assert!(a.write_csv(tmp_dir.join("no_dir/listmode.csv")).is_err());

        // Streaming ListmodeCsvWriter drains in-memory Vec while preserving total_recorded & CSV rows
        let stream_p = tmp_dir.join("listmode_stream.csv");
        let mut writer = ListmodeCsvWriter::create(&stream_p)?;
        writer.drain_scorer(&mut a)?;
        assert_eq!(a.events.len(), 0);
        assert_eq!(a.total_recorded(), 2);
        a.record(-1.0, 2.0, 140.0, 0.5, 1, 0, 0, false);
        writer.drain_scorer(&mut a)?;
        assert_eq!(a.total_recorded(), 3);
        assert_eq!(writer.events_written(), 3);
        assert_eq!(writer.finish()?, 3);
        let stream_txt = fs::read_to_string(&stream_p).unwrap_or_default();
        assert_eq!(stream_txt.lines().count(), 4);
        Ok(())
    }
}
