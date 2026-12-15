//! Remaining 5 scoring backends: `PenetrateScorer` (`penetrate_fsc_`), `StdErrorScorer`
//! (`std_score_`), `PileupScorer` (`pileup_fsc_`), `PixSpectraScorer` (`pix_spectra_fsc_`),
//! and `LukeScorer` (`luke_fsc_`).

use ndarray::{Array2, Array3};

/// Septal penetration & collimator scatter component separator (`penetrate_fsc_`, `iscore_routine == 4`).
#[derive(Debug, Clone)]
pub struct PenetrateScorer {
    /// Geometric (unpenetrated) events (`icolflg == 0`).
    pub geometric: Array2<f64>,
    /// Septal penetration events (`icolflg == 1`).
    pub penetrated: Array2<f64>,
    /// Collimator-scattered / X-ray events (`icolflg == 2`).
    pub scattered: Array2<f64>,
}

impl PenetrateScorer {
    pub fn new(nj: usize, ni: usize) -> Self {
        Self {
            geometric: Array2::zeros((nj, ni)),
            penetrated: Array2::zeros((nj, ni)),
            scattered: Array2::zeros((nj, ni)),
        }
    }

    #[inline]
    pub fn record(&mut self, j: usize, i: usize, weight: f64, collimator_flag: i32) {
        match collimator_flag {
            0 => self.geometric[[j, i]] += weight,
            1 => self.penetrated[[j, i]] += weight,
            _ => self.scattered[[j, i]] += weight,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.geometric += &other.geometric;
        self.penetrated += &other.penetrated;
        self.scattered += &other.scattered;
    }
}

/// Pixel-wise Monte Carlo standard error estimator (`std_score_` / `std_error_`, `iscore_routine == 5`).
#[derive(Debug, Clone)]
pub struct StdErrorScorer {
    /// Sum of weights $\sum w$.
    pub sum_w: Array2<f64>,
    /// Sum of squared weights $\sum w^2$.
    pub sum_w2: Array2<f64>,
}

impl StdErrorScorer {
    pub fn new(nj: usize, ni: usize) -> Self {
        Self {
            sum_w: Array2::zeros((nj, ni)),
            sum_w2: Array2::zeros((nj, ni)),
        }
    }

    #[inline]
    pub fn record(&mut self, j: usize, i: usize, weight: f64) {
        self.sum_w[[j, i]] += weight;
        self.sum_w2[[j, i]] += weight * weight;
    }

    pub fn merge(&mut self, other: &Self) {
        self.sum_w += &other.sum_w;
        self.sum_w2 += &other.sum_w2;
    }

    /// Compute pixel-wise standard error $\sigma_{j,i} = \sqrt{\sum w^2}$.
    pub fn std_error_map(&self) -> Array2<f64> {
        self.sum_w2.mapv(f64::sqrt)
    }
}

/// Pulse pileup & dead-time simulator (`pileup_fsc_`, `iscore_routine == 6`).
#[derive(Debug, Clone)]
pub struct PileupScorer {
    /// Resolving time $\tau$ (seconds).
    pub dead_time_s: f64,
    pub true_rate_cps: f64,
    pub total_events: u64,
    pub piled_events: u64,
}

impl PileupScorer {
    pub const fn new(dead_time_s: f64, true_rate_cps: f64) -> Self {
        Self {
            dead_time_s,
            true_rate_cps,
            total_events: 0,
            piled_events: 0,
        }
    }

    /// Paralyzable dead-time survival probability $e^{-R \tau}$.
    #[inline]
    pub fn survival_fraction(&self) -> f64 {
        (-self.true_rate_cps * self.dead_time_s).exp()
    }

    pub fn merge(&mut self, other: &Self) {
        self.total_events += other.total_events;
        self.piled_events += other.piled_events;
    }
}

/// Per-pixel energy pulse-height spectra (`pix_spectra_fsc_`, `iscore_routine == 7`).
#[derive(Debug, Clone)]
pub struct PixSpectraScorer {
    /// `[j, i, channel]` spectrum cube.
    pub spectra: Array3<f64>,
    pub kev_per_channel: f64,
}

impl PixSpectraScorer {
    pub fn new(nj: usize, ni: usize, nrchan: usize, kev_per_channel: f64) -> Self {
        Self {
            spectra: Array3::zeros((nj, ni, nrchan)),
            kev_per_channel,
        }
    }

    #[inline]
    pub fn record(&mut self, j: usize, i: usize, energy_kev: f64, weight: f64) {
        if self.kev_per_channel <= 0.0 {
            return;
        }
        let ch = (energy_kev / self.kev_per_channel).floor() as isize;
        let (_, _, nc) = self.spectra.dim();
        if ch >= 0 && (ch as usize) < nc {
            self.spectra[[j, i, ch as usize]] += weight;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.spectra += &other.spectra;
    }
}

/// Radial / MBP custom scorer (`luke_fsc_`, `iscore_routine == 11`).
#[derive(Debug, Clone)]
pub struct LukeScorer {
    pub radial_bins: Vec<f64>,
    pub dr_cm: f64,
}

impl LukeScorer {
    pub fn new(num_bins: usize, dr_cm: f64) -> Self {
        Self {
            radial_bins: vec![0.0; num_bins],
            dr_cm: dr_cm.max(1.0e-6),
        }
    }

    #[inline]
    pub fn record(&mut self, x_cm: f64, y_cm: f64, weight: f64) {
        let r = x_cm.hypot(y_cm);
        let idx = (r / self.dr_cm).floor() as usize;
        if idx < self.radial_bins.len() {
            self.radial_bins[idx] += weight;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        for (a, b) in self.radial_bins.iter_mut().zip(&other.radial_bins) {
            *a += *b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penetrate_std_error_pileup_pix_spectra_and_luke_conservation_invariants() {
        // 1. PenetrateScorer: additive merge & partition conservation
        let mut pen_a = PenetrateScorer::new(4, 4);
        let mut pen_b = PenetrateScorer::new(4, 4);
        pen_a.record(1, 2, 3.0, 0);
        pen_a.record(1, 2, 1.5, 1);
        pen_b.record(1, 2, 0.5, 2);
        pen_a.merge(&pen_b);
        let sum_parts =
            pen_a.geometric[[1, 2]] + pen_a.penetrated[[1, 2]] + pen_a.scattered[[1, 2]];
        assert!((sum_parts - 5.0).abs() < 1e-12);

        // 2. StdErrorScorer: sqrt(sum w^2) == sqrt(N) for N unit-weight events
        let mut se_a = StdErrorScorer::new(2, 2);
        let mut se_b = StdErrorScorer::new(2, 2);
        for _ in 0..5 {
            se_a.record(0, 1, 1.0);
        }
        for _ in 0..4 {
            se_b.record(0, 1, 1.0);
        }
        se_a.merge(&se_b);
        let map = se_a.std_error_map();
        assert!((se_a.sum_w[[0, 1]] - 9.0).abs() < 1e-12);
        assert!((map[[0, 1]] - 3.0).abs() < 1e-12);

        // 3. PileupScorer: paralyzable survival exp(-R * tau) & event counter merge
        let mut pu_a = PileupScorer::new(2.0e-6, 500_000.0);
        pu_a.total_events = 10;
        pu_a.piled_events = 3;
        let mut pu_b = PileupScorer::new(2.0e-6, 500_000.0);
        pu_b.total_events = 5;
        pu_b.piled_events = 2;
        pu_a.merge(&pu_b);
        assert_eq!(pu_a.total_events, 15);
        assert_eq!(pu_a.piled_events, 5);
        assert!((pu_a.survival_fraction() - (-1.0_f64).exp()).abs() < 1e-12);

        // 4. PixSpectraScorer: channel binning, out-of-range & zero-width guards, and merge
        let mut zero_ps = PixSpectraScorer::new(2, 2, 8, 0.0);
        zero_ps.record(0, 0, 5.0, 1.0);
        assert_eq!(zero_ps.spectra.sum(), 0.0);

        let mut ps_a = PixSpectraScorer::new(2, 2, 8, 10.0);
        let mut ps_b = PixSpectraScorer::new(2, 2, 8, 10.0);
        ps_a.record(0, 0, -5.0, 9.0);
        ps_a.record(0, 0, 999.0, 9.0);
        ps_a.record(1, 1, 25.0, 2.5);
        ps_b.record(1, 1, 28.0, 1.5);
        ps_a.merge(&ps_b);
        assert!((ps_a.spectra[[1, 1, 2]] - 4.0).abs() < 1e-12);
        assert!((ps_a.spectra.sum() - 4.0).abs() < 1e-12);

        // 5. LukeScorer: radial hypot binning, out-of-bounds guard, and merge
        let mut lk_a = LukeScorer::new(5, 1.0);
        let mut lk_b = LukeScorer::new(5, 1.0);
        lk_a.record(3.0, 4.0, 9.0); // r = 5.0 -> idx = 5 (out of bounds)
        lk_a.record(0.6, 0.8, 2.0); // r = 1.0 -> idx = 1
        lk_b.record(0.0, 1.5, 3.0); // r = 1.5 -> idx = 1
        lk_a.merge(&lk_b);
        assert!((lk_a.radial_bins[1] - 5.0).abs() < 1e-12);
        assert!((lk_a.radial_bins.iter().sum::<f64>() - 5.0).abs() < 1e-12);
    }
}
