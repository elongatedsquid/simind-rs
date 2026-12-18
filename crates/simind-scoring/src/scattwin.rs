//! Multi-energy-window / scatter-window scoring with 4D SPECT NIfTI-1 output.

use crate::Scorer;
use ndarray::{Array3, Array4};
use simind_core::{EnergyWindow, Photon, SimConfig};
use simind_io::write_nifti_f32;
use std::path::Path;

/// Multi-window 4D SPECT projection accumulator (`[win_idx, proj_idx, j, i]`).
#[derive(Debug, Clone)]
pub struct ScattWinScorer {
    pub windows: Vec<EnergyWindow>,
    /// Total counts per window and projection `[win_idx, proj_idx, j, i]`.
    pub total_proj: Array4<f64>,
    /// Scattered counts (`scatter_order > 0`) per window and projection `[win_idx, proj_idx, j, i]`.
    pub scatter_proj: Array4<f64>,
    pub pixel_size_cm: f64,
}

impl ScattWinScorer {
    pub fn new(windows: Vec<EnergyWindow>, cfg: &SimConfig) -> Self {
        let nr_proj = if cfg.flags.spect_mode() {
            cfg.params.num_projections().max(1)
        } else {
            1
        };
        Self::with_projections(windows, cfg, nr_proj)
    }

    pub fn with_projections(windows: Vec<EnergyWindow>, cfg: &SimConfig, nr_proj: usize) -> Self {
        let nw = windows.len();
        let np = nr_proj.max(1);
        let nj = cfg.params.matrix_size_j();
        let ni = cfg.params.matrix_size_i();
        Self {
            windows,
            total_proj: Array4::zeros((nw, np, nj, ni)),
            scatter_proj: Array4::zeros((nw, np, nj, ni)),
            pixel_size_cm: cfg.params.pixel_size_cm(),
        }
    }

    /// Record a crystal detection event into projection slice `0`.
    #[inline]
    pub fn record_hit(
        &mut self,
        energy_kev: f64,
        xy_cm: [f64; 2],
        weight: f64,
        scatter_order: u32,
    ) {
        self.record_hit_proj(0, energy_kev, xy_cm, weight, scatter_order);
    }

    /// Record a crystal detection event into `proj_idx` across all matching energy windows.
    #[inline]
    pub fn record_hit_proj(
        &mut self,
        proj_idx: usize,
        energy_kev: f64,
        xy_cm: [f64; 2],
        weight: f64,
        scatter_order: u32,
    ) {
        if self.pixel_size_cm <= 0.0
            || !self.pixel_size_cm.is_finite()
            || !energy_kev.is_finite()
            || !xy_cm[0].is_finite()
            || !xy_cm[1].is_finite()
            || !weight.is_finite()
        {
            return;
        }
        let (_, np, nj, ni) = self.total_proj.dim();
        if proj_idx >= np {
            return;
        }
        let fx = (xy_cm[0] / self.pixel_size_cm) + (ni as f64) * 0.5;
        let fy = (xy_cm[1] / self.pixel_size_cm) + (nj as f64) * 0.5;
        if !fx.is_finite() || !fy.is_finite() || fx < 0.0 || fy < 0.0 {
            return;
        }
        let iu = fx.floor() as usize;
        let ju = fy.floor() as usize;
        if iu >= ni || ju >= nj {
            return;
        }

        for (w_idx, win) in self.windows.iter().enumerate() {
            if energy_kev >= win.lower_kev && energy_kev <= win.upper_kev {
                self.total_proj[[w_idx, proj_idx, ju, iu]] += weight;
                if scatter_order > 0 {
                    self.scatter_proj[[w_idx, proj_idx, ju, iu]] += weight;
                }
            }
        }
    }

    /// Primary-only (`total - scatter`, clamped `>= 0.0`) 3D sinogram `[proj_idx, j, i]` for window `win_idx`.
    pub fn primary_proj(&self, win_idx: usize) -> Array3<f64> {
        let (_, np, nj, ni) = self.total_proj.dim();
        let mut out = Array3::<f64>::zeros((np, nj, ni));
        if win_idx >= self.windows.len() {
            return out;
        }
        for p in 0..np {
            for j in 0..nj {
                for i in 0..ni {
                    out[[p, j, i]] =
                        (self.total_proj[[win_idx, p, j, i]] - self.scatter_proj[[win_idx, p, j, i]])
                            .max(0.0);
                }
            }
        }
        out
    }

    /// Merge another thread's `ScattWinScorer` of identical 4D dimensions into `self`
    /// (rejecting mismatched shapes rather than broadcasting across projections).
    pub fn merge(&mut self, other: &Self) {
        if self.total_proj.dim() != other.total_proj.dim()
            || self.scatter_proj.dim() != other.scatter_proj.dim()
        {
            return;
        }
        self.total_proj += &other.total_proj;
        self.scatter_proj += &other.scatter_proj;
    }

    /// Copy/accumulate slice `0` of a single-projection `other` into slice `proj_idx` of `self`.
    pub fn merge_projection(&mut self, proj_idx: usize, other: &Self) {
        let (nw, np, nj, ni) = self.total_proj.dim();
        let (onw, onp, onj, oni) = other.total_proj.dim();
        if proj_idx >= np || onp == 0 || nw != onw || nj != onj || ni != oni {
            return;
        }
        for w in 0..nw {
            for j in 0..nj {
                for i in 0..ni {
                    self.total_proj[[w, proj_idx, j, i]] += other.total_proj[[w, 0, j, i]];
                    self.scatter_proj[[w, proj_idx, j, i]] += other.scatter_proj[[w, 0, j, i]];
                }
            }
        }
    }

    /// Write per-window 3D SPECT NIfTI-1 volumes (`<out_dir>/window_N_total.nii.gz`,
    /// `window_N_scatter.nii.gz`, and `window_N_primary.nii.gz` when `scatter_flag > 0`).
    pub fn write_window_nifti(&self, out_dir: impl AsRef<Path>) -> simind_io::Result<()> {
        self.write_window_nifti_path(out_dir.as_ref())
    }

    fn write_window_nifti_path(&self, out_dir: &Path) -> simind_io::Result<()> {
        let (nw, np, nj, ni) = self.total_proj.dim();
        let pix = if self.pixel_size_cm > 0.0 && self.pixel_size_cm.is_finite() {
            self.pixel_size_cm
        } else {
            1.0
        };
        let spacing = [pix, pix, pix];
        for w in 0..nw {
            let mut tot = Array3::<f32>::zeros((np, nj, ni));
            let mut sca = Array3::<f32>::zeros((np, nj, ni));
            for p in 0..np {
                for j in 0..nj {
                    for i in 0..ni {
                        tot[[p, j, i]] = self.total_proj[[w, p, j, i]] as f32;
                        sca[[p, j, i]] = self.scatter_proj[[w, p, j, i]] as f32;
                    }
                }
            }
            write_nifti_f32(
                out_dir.join(format!("window_{}_total.nii.gz", w + 1)),
                &tot,
                spacing,
            )?;
            write_nifti_f32(
                out_dir.join(format!("window_{}_scatter.nii.gz", w + 1)),
                &sca,
                spacing,
            )?;
            if self.windows[w].scatter_flag > 0 {
                let mut pri = Array3::<f32>::zeros((np, nj, ni));
                for p in 0..np {
                    for j in 0..nj {
                        for i in 0..ni {
                            pri[[p, j, i]] = (self.total_proj[[w, p, j, i]]
                                - self.scatter_proj[[w, p, j, i]])
                                .max(0.0) as f32;
                        }
                    }
                }
                write_nifti_f32(
                    out_dir.join(format!("window_{}_primary.nii.gz", w + 1)),
                    &pri,
                    spacing,
                )?;
            }
        }
        Ok(())
    }
}

impl Scorer for ScattWinScorer {
    fn on_crystal_interact(&mut self, photon: &Photon) {
        if photon.deposited_energy_kev <= 0.0 {
            return;
        }
        let c = photon.interaction_centroid();
        self.record_hit(
            photon.deposited_energy_kev,
            [c.x, c.y],
            photon.weight,
            photon.scatter_order,
        );
    }

    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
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

        // Out-of-bounds XY, NaN inputs, and out-of-window energy are ignored (never binned into pixel 0!)
        sw_a.record_hit(140.0, [99.0, 0.0], 5.0, 0);
        sw_a.record_hit(140.0, [f64::NAN, 0.0], 5.0, 0);
        sw_a.record_hit(f64::NAN, [0.1, 0.1], 5.0, 0);
        sw_a.record_hit(140.0, [0.1, 0.1], f64::NAN, 0);
        sw_a.record_hit(50.0, [0.1, 0.1], 5.0, 0);

        // Mismatched 4D projection count must NOT broadcast during merge
        let mut sw_3p = ScattWinScorer::with_projections(sw_a.windows.clone(), &cfg, 3);
        sw_3p.merge(&sw_a);
        assert_eq!(sw_3p.total_proj.sum(), 0.0);

        // Primary hit adds only to total_proj; scattered hit adds to both total_proj and scatter_proj
        sw_a.record_hit(140.0, [0.1, 0.1], 3.0, 0);
        sw_b.record_hit(140.0, [0.1, 0.1], 2.0, 1);
        sw_b.record_hit(115.0, [0.1, 0.1], 1.5, 2);
        sw_a.merge(&sw_b);

        assert!((sw_a.total_proj[[0, 0, 2, 2]] - 5.0).abs() < 1e-12);
        assert!((sw_a.scatter_proj[[0, 0, 2, 2]] - 2.0).abs() < 1e-12);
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

        // Multi-projection SPECT (nr_proj = 3) preserves per-angle slices in 4D [nw, nr_proj, nj, ni],
        // writes window_2_primary.nii.gz when scatter_flag > 0, and guards pixel_size_cm <= 0.
        let mut sw_spect = ScattWinScorer::with_projections(
            vec![
                EnergyWindow { lower_kev: 126.0, upper_kev: 154.0, scatter_flag: 0 },
                EnergyWindow { lower_kev: 100.0, upper_kev: 125.0, scatter_flag: 1 },
            ],
            &cfg,
            3,
        );
        sw_spect.record_hit_proj(0, 140.0, [0.1, 0.1], 4.0, 0);
        sw_spect.record_hit_proj(2, 140.0, [0.1, 0.1], 7.0, 1);
        sw_spect.record_hit_proj(1, 110.0, [0.1, 0.1], 5.0, 0);
        sw_spect.record_hit_proj(1, 110.0, [0.1, 0.1], 2.0, 1);
        assert_eq!(sw_spect.total_proj.dim(), (2, 3, 4, 4));
        assert!((sw_spect.total_proj[[0, 0, 2, 2]] - 4.0).abs() < 1e-12);
        assert!((sw_spect.total_proj[[0, 1, 2, 2]] - 0.0).abs() < 1e-12);
        assert!((sw_spect.total_proj[[0, 2, 2, 2]] - 7.0).abs() < 1e-12);
        assert!((sw_spect.primary_proj(1)[[1, 2, 2]] - 5.0).abs() < 1e-12);

        let spect_dir = tmp_dir.join("spect3");
        let _ = std::fs::create_dir_all(&spect_dir);
        assert!(sw_spect.write_window_nifti(&spect_dir).is_ok());
        assert!(read_nifti_f32(spect_dir.join("window_1_total.nii.gz")).is_ok_and(|(t1_3d, _)| {
            t1_3d.dim() == (3, 4, 4)
                && (t1_3d[[0, 2, 2]] - 4.0).abs() < 1e-5
                && (t1_3d[[2, 2, 2]] - 7.0).abs() < 1e-5
        }));
        assert!(
            read_nifti_f32(spect_dir.join("window_2_primary.nii.gz"))
                .is_ok_and(|(p2_3d, _)| (p2_3d[[1, 2, 2]] - 5.0).abs() < 1e-5)
        );

        let mut zero_pix_cfg = cfg.clone();
        let _ = zero_pix_cfg.params.set(28, 0.0);
        let mut sw_zero = ScattWinScorer::new(vec![EnergyWindow { lower_kev: 0.0, upper_kev: 200.0, scatter_flag: 0 }], &zero_pix_cfg);
        sw_zero.record_hit(140.0, [0.1, 0.1], 1.0, 0);
        assert_eq!(sw_zero.total_proj.sum(), 0.0);
    }
}
