//! Event-by-event listmode scoring with structured CSV output.

use std::fmt::Write as _;
use std::fs;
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
        self.write_csv_path(path.as_ref())
    }

    fn write_csv_path(&self, path: &Path) -> simind_io::Result<()> {
        let mut out = String::with_capacity(self.events.len() * 56 + 80);
        out.push_str("x_cm,y_cm,energy_kev,weight,proj_index,scatter_order,collimator_flag,is_xray\n");
        for ev in &self.events {
            let _ = writeln!(
                out,
                "{:.5},{:.5},{:.3},{:.6e},{},{},{},{}",
                ev.x_cm,
                ev.y_cm,
                ev.energy_kev,
                ev.weight,
                ev.proj_index,
                ev.scatter_order,
                ev.collimator_flag,
                u8::from(ev.is_xray),
            );
        }
        fs::write(path, out).map_err(|source| simind_io::IoError::WriteFile {
            path: path.to_path_buf(),
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listmode_record_clamping_merge_and_csv_roundtrip() {
        let mut a = ListmodeScorer::new();
        let mut b = ListmodeScorer::new();
        a.record(1.25, -2.5, 140.5, 0.75, 0, 999, 1, false);
        b.record(0.0, 0.5, 74.2, 0.25, 3, 2, 200, true);
        a.merge(b);
        assert_eq!(a.events.len(), 2);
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
    }
}
