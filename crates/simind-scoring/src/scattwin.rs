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
        let out_dir = out_dir.as_ref();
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
