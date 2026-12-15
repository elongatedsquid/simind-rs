//! Multi-energy-window / scatter-window scoring with NIfTI-1 output.

use ndarray::Array3;
use simind_core::{EnergyWindow, SimConfig};
use simind_io::write_nifti_f32;
use std::path::Path;

/// Multi-window projection accumulator.
#[derive(Debug, Clone)]
pub struct ScattWinScorer {
    pub windows: Vec<EnergyWindow>,
    /// Total counts per window `[win_idx, j, i]`.
    pub total_proj: Array3<f64>,
    /// Scattered counts (`scatter_order > 0`) per window `[win_idx, j, i]`.
    pub scatter_proj: Array3<f64>,
    pub pixel_size_cm: f64,
}

impl ScattWinScorer {
    pub fn new(windows: Vec<EnergyWindow>, cfg: &SimConfig) -> Self {
        let nw = windows.len();
        let nj = cfg.params.matrix_size_j();
        let ni = cfg.params.matrix_size_i();
        Self {
            windows,
            total_proj: Array3::zeros((nw, nj, ni)),
            scatter_proj: Array3::zeros((nw, nj, ni)),
            pixel_size_cm: cfg.params.pixel_size_cm(),
        }
    }

    /// Record a crystal detection event across all matching energy windows.
    #[inline]
    pub fn record_hit(
        &mut self,
        energy_kev: f64,
        xy_cm: [f64; 2],
        weight: f64,
        scatter_order: u32,
    ) {
        let (_, nj, ni) = self.total_proj.dim();
        let i = ((xy_cm[0] / self.pixel_size_cm) + (ni as f64) * 0.5).floor() as isize;
        let j = ((xy_cm[1] / self.pixel_size_cm) + (nj as f64) * 0.5).floor() as isize;
        if i < 0 || (i as usize) >= ni || j < 0 || (j as usize) >= nj {
            return;
        }
        let iu = i as usize;
        let ju = j as usize;

        for (w_idx, win) in self.windows.iter().enumerate() {
            if energy_kev >= win.lower_kev && energy_kev <= win.upper_kev {
                self.total_proj[[w_idx, ju, iu]] += weight;
                if scatter_order > 0 {
                    self.scatter_proj[[w_idx, ju, iu]] += weight;
                }
            }
        }
    }

    /// Merge another thread's `ScattWinScorer` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.total_proj += &other.total_proj;
        self.scatter_proj += &other.scatter_proj;
    }

    /// Write per-window NIfTI-1 volumes (`<out_dir>/window_N_total.nii.gz` and `window_N_scatter.nii.gz`).
    pub fn write_window_nifti(&self, out_dir: impl AsRef<Path>) -> simind_io::Result<()> {
        self.write_window_nifti_path(out_dir.as_ref())
    }

    fn write_window_nifti_path(&self, out_dir: &Path) -> simind_io::Result<()> {
        let (nw, nj, ni) = self.total_proj.dim();
        let spacing = [self.pixel_size_cm, self.pixel_size_cm, self.pixel_size_cm];
        for w in 0..nw {
            let mut tot = Array3::<f32>::zeros((1, nj, ni));
            let mut sca = Array3::<f32>::zeros((1, nj, ni));
            for j in 0..nj {
                for i in 0..ni {
                    tot[[0, j, i]] = self.total_proj[[w, j, i]] as f32;
                    sca[[0, j, i]] = self.scatter_proj[[w, j, i]] as f32;
                }
            }
            write_nifti_f32(out_dir.join(format!("window_{}_total.nii.gz", w + 1)), &tot, spacing)?;
            write_nifti_f32(
                out_dir.join(format!("window_{}_scatter.nii.gz", w + 1)),
                &sca,
                spacing,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simind_io::read_nifti_f32;

    #[test]
    fn scattwin_primary_scatter_ordering_merge_and_nifti_export() {
        let mut cfg = SimConfig::default();
        let _ = cfg.params.set(28, 1.0);
        let _ = cfg.params.set(76, 4.0);
        let _ = cfg.params.set(77, 4.0);
        let wins = vec![
            EnergyWindow { lower_kev: 126.0, upper_kev: 154.0, scatter_flag: 0 },
            EnergyWindow { lower_kev: 100.0, upper_kev: 125.0, scatter_flag: 1 },
        ];
        let mut sw_a = ScattWinScorer::new(wins.clone(), &cfg);
        let mut sw_b = ScattWinScorer::new(wins, &cfg);

        // Out-of-bounds XY and out-of-window energy are ignored
        sw_a.record_hit(140.0, [99.0, 0.0], 5.0, 0);
        sw_a.record_hit(50.0, [0.1, 0.1], 5.0, 0);

        // Primary hit adds only to total_proj; scattered hit adds to both total_proj and scatter_proj
        sw_a.record_hit(140.0, [0.1, 0.1], 3.0, 0);
        sw_b.record_hit(140.0, [0.1, 0.1], 2.0, 1);
        sw_b.record_hit(115.0, [0.1, 0.1], 1.5, 2);
        sw_a.merge(&sw_b);

        assert!((sw_a.total_proj[[0, 2, 2]] - 5.0).abs() < 1e-12);
        assert!((sw_a.scatter_proj[[0, 2, 2]] - 2.0).abs() < 1e-12);
        assert!(sw_a.scatter_proj.iter().zip(&sw_a.total_proj).all(|(s, t)| s <= t));

        let tmp_dir = std::env::temp_dir().join("simind_rs_sw_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let _ = std::fs::create_dir_all(&tmp_dir);
        assert!(sw_a.write_window_nifti(&tmp_dir).is_ok());
        assert!(read_nifti_f32(tmp_dir.join("window_1_total.nii.gz"))
            .is_ok_and(|(t1, _)| (t1[[0, 2, 2]] - 5.0).abs() < 1e-5));

        // Failure writing total file & failure writing scatter file
        assert!(sw_a.write_window_nifti(tmp_dir.join("missing_subdir")).is_err());
        let partial_dir = tmp_dir.join("partial");
        let _ = std::fs::create_dir_all(partial_dir.join("window_1_scatter.nii.gz"));
        assert!(sw_a.write_window_nifti(&partial_dir).is_err());
    }
}
