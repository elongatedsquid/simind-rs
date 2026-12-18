//! Remaining 5 scoring backends: `PenetrateScorer` (`penetrate_fsc_`), `StdErrorScorer`
//! (`std_score_`), `PileupScorer` (`pileup_fsc_`), `PixSpectraScorer` (`pix_spectra_fsc_`),
//! and `LukeScorer` (`luke_fsc_`).

use crate::Scorer;
use ndarray::{Array2, Array3};
use simind_core::{Photon, SimRng, XoshiroRng};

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
        let (nj, ni) = self.geometric.dim();
        if j >= nj || i >= ni || !weight.is_finite() {
            return;
        }
        match collimator_flag {
            0 => self.geometric[[j, i]] += weight,
            1 => self.penetrated[[j, i]] += weight,
            _ => self.scattered[[j, i]] += weight,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        if self.geometric.dim() != other.geometric.dim() {
            return;
        }
        self.geometric += &other.geometric;
        self.penetrated += &other.penetrated;
        self.scattered += &other.scattered;
    }
}

impl Scorer for PenetrateScorer {
    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
    }
}

/// Pixel-wise Monte Carlo standard error estimator (`std_score_` / `std_error_`, `iscore_routine == 5`).
#[derive(Debug, Clone)]
pub struct StdErrorScorer {
    /// Sum of per-history pixel weights `sum_h W[h, j, i]`.
    pub sum_w: Array2<f64>,
    /// Sum of squared per-history pixel weights `sum_h (W[h, j, i])^2` (including within-history
    /// multi-branch covariance when [`Self::record_in_history`] + [`Self::end_history`] are used).
    pub sum_w2: Array2<f64>,
    /// Sparse per-history staging list `(j, i, accumulated_weight)` avoiding any 2D grid clearing.
    pending: Vec<(u32, u32, f64)>,
}

impl StdErrorScorer {
    pub fn new(nj: usize, ni: usize) -> Self {
        Self {
            sum_w: Array2::zeros((nj, ni)),
            sum_w2: Array2::zeros((nj, ni)),
            pending: Vec::with_capacity(8),
        }
    }

    /// Record an independent event directly into `(sum_w, sum_w2)`.
    #[inline]
    pub fn record(&mut self, j: usize, i: usize, weight: f64) {
        let (nj, ni) = self.sum_w.dim();
        if j >= nj || i >= ni || !weight.is_finite() {
            return;
        }
        self.sum_w[[j, i]] += weight;
        self.sum_w2[[j, i]] += weight * weight;
    }

    /// Stage a branch hit belonging to the current primary history so multiple scatter orders
    /// landing in the same pixel `(j, i)` accumulate `(w_0 + w_1 + ...)^2` with exact covariance.
    #[inline]
    pub fn record_in_history(&mut self, j: usize, i: usize, weight: f64) {
        let (nj, ni) = self.sum_w.dim();
        if j >= nj || i >= ni || !weight.is_finite() {
            return;
        }
        let ju = j as u32;
        let iu = i as u32;
        if let Some(slot) = self.pending.iter_mut().find(|p| p.0 == ju && p.1 == iu) {
            slot.2 += weight;
        } else {
            self.pending.push((ju, iu, weight));
        }
    }

    /// Commit all staged hits from the current primary history into `(sum_w, sum_w2)`.
    #[inline]
    pub fn end_history(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        for (ju, iu, w_hist) in self.pending.drain(..) {
            let j = ju as usize;
            let i = iu as usize;
            self.sum_w[[j, i]] += w_hist;
            self.sum_w2[[j, i]] += w_hist * w_hist;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.end_history();
        if self.sum_w.dim() != other.sum_w.dim() {
            return;
        }
        self.sum_w += &other.sum_w;
        self.sum_w2 += &other.sum_w2;
        for &(ju, iu, w_hist) in &other.pending {
            let j = ju as usize;
            let i = iu as usize;
            self.sum_w[[j, i]] += w_hist;
            self.sum_w2[[j, i]] += w_hist * w_hist;
        }
    }

    /// Compute pixel-wise Poisson Monte Carlo standard error `sqrt(sum_h W_h^2)`
    /// (matching Fortran SIMIND `std_error_` and native GPU `std_error`).
    pub fn std_error_map(&self) -> Array2<f64> {
        let mut s2 = self.sum_w2.clone();
        for &(ju, iu, w_hist) in &self.pending {
            s2[[ju as usize, iu as usize]] += w_hist * w_hist;
        }
        s2.mapv(|v| v.max(0.0).sqrt())
    }

    /// Compute exact unbiased finite-sample standard error across `n_histories`:
    /// `sqrt((N / (N - 1)) * max(sum_h W_h^2 - (sum_h W_h)^2 / N, 0))`.
    pub fn sample_std_error_map(&self, n_histories: u64) -> Array2<f64> {
        if n_histories <= 1 {
            return self.std_error_map();
        }
        let n = n_histories as f64;
        let bessel = n / (n - 1.0);
        let (nj, ni) = self.sum_w2.dim();
        let mut sw_all = self.sum_w.clone();
        let mut sw2_all = self.sum_w2.clone();
        for &(ju, iu, w_hist) in &self.pending {
            sw_all[[ju as usize, iu as usize]] += w_hist;
            sw2_all[[ju as usize, iu as usize]] += w_hist * w_hist;
        }
        let mut out = Array2::<f64>::zeros((nj, ni));
        for j in 0..nj {
            for i in 0..ni {
                let sw = sw_all[[j, i]];
                let sw2 = sw2_all[[j, i]];
                let var = (sw2 - (sw * sw) / n).max(0.0) * bessel;
                out[[j, i]] = var.sqrt();
            }
        }
        out
    }
}

impl Scorer for StdErrorScorer {
    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
    }
}

/// Single weighted crystal detection sample used for Poisson coincident pulse-summing (`pileup_fsc_`).
#[derive(Debug, Clone, Copy)]
pub struct PileupSample {
    pub energy_kev: f32,
    pub x_cm: f32,
    pub y_cm: f32,
    pub weight: f32,
}

const MAX_PILEUP_SAMPLES_PER_CHUNK: usize = 16_384;

/// Pulse pileup & dead-time simulator (`pileup_fsc_`, `iscore_routine == 6`).
#[derive(Debug, Clone)]
pub struct PileupScorer {
    /// Resolving time $\tau$ (seconds).
    pub dead_time_s: f64,
    pub true_rate_cps: f64,
    pub total_events: u64,
    pub piled_events: u64,
    pub samples: Vec<PileupSample>,
    sample_weight_sum: f64,
    reservoir_state: u64,
}

impl PileupScorer {
    pub const fn new(dead_time_s: f64, true_rate_cps: f64) -> Self {
        Self {
            dead_time_s,
            true_rate_cps,
            total_events: 0,
            piled_events: 0,
            samples: Vec::new(),
            sample_weight_sum: 0.0,
            reservoir_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Record a crystal detection `(energy_kev, x_cm, y_cm, weight)` into a bounded-memory
    /// reservoir for downstream Poisson multi-photon pulse-summing simulation.
    #[inline]
    pub fn record_sample(&mut self, energy_kev: f64, x_cm: f64, y_cm: f64, weight: f64) {
        if !energy_kev.is_finite()
            || energy_kev <= 0.0
            || !x_cm.is_finite()
            || !y_cm.is_finite()
            || !weight.is_finite()
            || weight <= 0.0
        {
            return;
        }
        self.total_events += 1;
        self.sample_weight_sum += weight;
        let sample = PileupSample {
            energy_kev: energy_kev as f32,
            x_cm: x_cm as f32,
            y_cm: y_cm as f32,
            weight: weight as f32,
        };
        if self.samples.len() < MAX_PILEUP_SAMPLES_PER_CHUNK {
            self.samples.push(sample);
        } else {
            self.reservoir_state = self
                .reservoir_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let idx = (self.reservoir_state as usize) % (self.total_events as usize);
            if idx < MAX_PILEUP_SAMPLES_PER_CHUNK {
                self.samples[idx] = sample;
            }
        }
    }

    /// Paralyzable dead-time survival probability $e^{-R \tau}$ (clamping negative/non-finite inputs to `0.0`).
    #[inline]
    pub fn survival_fraction(&self) -> f64 {
        let r = if self.true_rate_cps.is_finite() {
            self.true_rate_cps.max(0.0)
        } else {
            0.0
        };
        let tau = if self.dead_time_s.is_finite() {
            self.dead_time_s.max(0.0)
        } else {
            0.0
        };
        (-r * tau).exp()
    }

    /// Observed paralyzed count rate $R_{\text{obs}} = R_{\text{true}} e^{-R_{\text{true}} \tau}$.
    #[inline]
    pub fn observed_rate_cps(&self) -> f64 {
        let r = if self.true_rate_cps.is_finite() {
            self.true_rate_cps.max(0.0)
        } else {
            0.0
        };
        r * self.survival_fraction()
    }

    /// Apply paralyzable dead-time throughput loss $e^{-R \tau}$ to a 3D projection stack.
    pub fn apply_paralyzable_projection(&self, proj: &Array3<f32>) -> Array3<f32> {
        let surv = self.survival_fraction() as f32;
        proj.mapv(|v| v * surv)
    }

    /// Simulate Knoll/Muller paralyzable coincident pulse summing (`pileup_fsc_`) for a single projection:
    /// partitions the paralyzable output trigger stream `R * exp(-R * tau)` into:
    /// - isolated `m = 1` unpiled pulses at rate `R * exp(-2 * R * tau)` (exact zero-variance scaling of `raw_proj` & `raw_spec`), and
    /// - coincident `m >= 2` piled-up bursts at rate `R * exp(-R * tau) * (1 - exp(-R * tau))`, drawing `m ~ 2 + Geometric(exp(-R * tau))`
    ///   independent crystal hits from `self.samples` and summing `E_sum = sum(E_k)` and
    ///   Anger centroid `r_sum = sum(E_k * r_k) / E_sum`.
    #[expect(clippy::too_many_arguments, reason = "projection + spectrum pulse-summing kernel")]
    pub fn simulate_pulse_summing_projection(
        &self,
        raw_proj: &Array2<f64>,
        raw_spec: &[f64],
        ewin_low_kev: f64,
        ewin_high_kev: f64,
        inv_pixsiz: f64,
        inv_kev_per_ch: f64,
        seed: u64,
    ) -> (Array2<f32>, Vec<f64>) {
        let p_surv = self.survival_fraction();
        if self.samples.is_empty() || p_surv >= 1.0 - 1.0e-12 || p_surv <= 0.0 {
            let s32 = p_surv as f32;
            return (
                raw_proj.mapv(|v| (v as f32) * s32),
                raw_spec.iter().map(|&v| v * p_surv).collect(),
            );
        }

        // Build empirical crystal-hit CDF over recorded samples
        let mut cdf = Vec::with_capacity(self.samples.len());
        let mut acc = 0.0_f64;
        for s in &self.samples {
            acc += f64::from(s.weight).max(0.0);
            cdf.push(acc);
        }
        if acc <= 0.0 {
            let s32 = p_surv as f32;
            return (
                raw_proj.mapv(|v| (v as f32) * s32),
                raw_spec.iter().map(|&v| v * p_surv).collect(),
            );
        }
        let inv_acc = acc.recip();
        for c in &mut cdf {
            *c *= inv_acc;
        }

        // 1. Exact zero-variance isolated m = 1 unpiled component: rate = R * exp(-2 * R * tau) = R * p_surv^2
        let p_isolated = p_surv * p_surv;
        let (nj, ni) = raw_proj.dim();
        let mut out_proj = raw_proj.mapv(|v| v * p_isolated);
        let mut out_spec: Vec<f64> = raw_spec.iter().map(|&v| v * p_isolated).collect();

        // 2. Piled-up m >= 2 bursts: total output rate = R * p_surv * (1 - p_surv)
        let r_true = self.true_rate_cps.max(0.0);
        let r_piled = r_true * p_surv * (1.0 - p_surv);
        if r_piled > 0.0 {
            let n_bursts = self.samples.len().clamp(4_096, 65_536);
            let w_burst = r_piled / (n_bursts as f64);
            let mut rng = XoshiroRng::from_seed_u64(seed ^ 0x5049_4C45_5550_2026);
            let last_idx = self.samples.len() - 1;
            let nrchan = out_spec.len();

            for _ in 0..n_bursts {
                // Multiplicity m = 2 + Geometric(p_surv), capped at 32 coincident photons
                let mut m = 2usize;
                while m < 32 && rng.uniform() > p_surv {
                    m += 1;
                }
                let mut e_sum = 0.0_f64;
                let mut ex_sum = 0.0_f64;
                let mut ey_sum = 0.0_f64;
                for _ in 0..m {
                    let u = rng.uniform();
                    let idx = cdf.partition_point(|&c| c < u).min(last_idx);
                    let hit = self.samples[idx];
                    let eh = f64::from(hit.energy_kev);
                    e_sum += eh;
                    ex_sum += eh * f64::from(hit.x_cm);
                    ey_sum += eh * f64::from(hit.y_cm);
                }
                if e_sum <= 0.0 {
                    continue;
                }
                if inv_kev_per_ch > 0.0 && nrchan > 0 {
                    let bin = (e_sum * inv_kev_per_ch).floor() as usize;
                    if bin < nrchan {
                        out_spec[bin] += w_burst;
                    }
                }
                if e_sum >= ewin_low_kev && e_sum <= ewin_high_kev && nj > 0 && ni > 0 {
                    let cx = ex_sum / e_sum;
                    let cy = ey_sum / e_sum;
                    let fx = cx * inv_pixsiz + (ni as f64) * 0.5;
                    let fy = cy * inv_pixsiz + (nj as f64) * 0.5;
                    if fx >= 0.0 && fy >= 0.0 {
                        let i = fx as usize;
                        let j = fy as usize;
                        if j < nj && i < ni {
                            out_proj[[j, i]] += w_burst;
                        }
                    }
                }
            }
        }

        (out_proj.mapv(|v| v as f32), out_spec)
    }

    pub fn merge(&mut self, other: &Self) {
        self.total_events += other.total_events;
        self.piled_events += other.piled_events;
        self.sample_weight_sum += other.sample_weight_sum;
        let remaining = (MAX_PILEUP_SAMPLES_PER_CHUNK * 4).saturating_sub(self.samples.len());
        if remaining > 0 {
            let take_n = other.samples.len().min(remaining);
            self.samples.extend_from_slice(&other.samples[..take_n]);
        }
    }
}

impl Scorer for PileupScorer {
    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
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
        if !self.kev_per_channel.is_finite()
            || self.kev_per_channel <= 0.0
            || !energy_kev.is_finite()
            || energy_kev < 0.0
            || !weight.is_finite()
        {
            return;
        }
        let (nj, ni, nc) = self.spectra.dim();
        if j >= nj || i >= ni {
            return;
        }
        let q = energy_kev / self.kev_per_channel;
        if !q.is_finite() || q < 0.0 {
            return;
        }
        let ch = q.floor() as usize;
        if ch < nc {
            self.spectra[[j, i, ch]] += weight;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        if self.spectra.dim() != other.spectra.dim() {
            return;
        }
        self.spectra += &other.spectra;
    }

    /// Export per-pixel spectra cube as `[nrchan, nj, ni]` NIfTI-1 (`pix_spectra.nii.gz`).
    pub fn write_nifti(
        &self,
        path: impl AsRef<std::path::Path>,
        spacing_cm: [f64; 3],
    ) -> simind_io::Result<()> {
        let (nj, ni, nc) = self.spectra.dim();
        let mut cube = Array3::<f32>::zeros((nc, nj, ni));
        for ch in 0..nc {
            for j in 0..nj {
                for i in 0..ni {
                    cube[[ch, j, i]] = self.spectra[[j, i, ch]] as f32;
                }
            }
        }
        simind_io::write_nifti_f32(path, &cube, spacing_cm)
    }
}

impl Scorer for PixSpectraScorer {
    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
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
        let clean_dr = if dr_cm.is_finite() && dr_cm > 0.0 {
            dr_cm.max(1.0e-6)
        } else {
            1.0
        };
        Self {
            radial_bins: vec![0.0; num_bins],
            dr_cm: clean_dr,
        }
    }

    #[inline]
    pub fn record(&mut self, x_cm: f64, y_cm: f64, weight: f64) {
        if !x_cm.is_finite() || !y_cm.is_finite() || !weight.is_finite() || self.dr_cm <= 0.0 {
            return;
        }
        let q = x_cm.hypot(y_cm) / self.dr_cm;
        if !q.is_finite() || q < 0.0 {
            return;
        }
        let idx = q.floor() as usize;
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

impl Scorer for LukeScorer {
    fn on_crystal_interact(&mut self, photon: &Photon) {
        if photon.deposited_energy_kev <= 0.0 {
            return;
        }
        let c = photon.interaction_centroid();
        self.record(c.x, c.y, photon.weight);
    }

    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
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

        // 6. StdErrorScorer::sample_std_error_map includes -(sum_w)^2 / N finite-sample variance correction
        //    (zero variance when every history deposits identical weight 1.0!)
        let mut se_const = StdErrorScorer::new(1, 1);
        for _ in 0..10 {
            se_const.record(0, 0, 1.0);
        }
        let sample_se = se_const.sample_std_error_map(10);
        assert!(sample_se[[0, 0]].abs() < 1e-12);

        // 7. PileupScorer::apply_paralyzable_projection scales projections by exp(-R * tau)
        let raw_proj = ndarray::Array3::<f32>::from_elem((1, 2, 2), 100.0);
        let piled_proj = pu_a.apply_paralyzable_projection(&raw_proj);
        assert!((f64::from(piled_proj[[0, 0, 0]]) - 100.0 * (-1.0_f64).exp()).abs() < 1e-4);
        assert!((pu_a.observed_rate_cps() - 500_000.0 * (-1.0_f64).exp()).abs() < 1e-6);

        // 8. Out-of-bounds pixel indices, NaN inputs, and negative dead-time guards never panic or corrupt bin 0
        pen_a.record(99, 99, 1.0, 0);
        pen_a.record(0, 0, f64::NAN, 0);
        se_a.record(99, 99, 1.0);
        se_a.record(0, 0, f64::NAN);
        ps_a.record(99, 99, 25.0, 1.0);
        ps_a.record(0, 0, f64::NAN, 1.0);
        lk_a.record(f64::NAN, 0.0, 1.0);
        assert_eq!(ps_a.spectra[[0, 0, 0]], 0.0);
        assert_eq!(lk_a.radial_bins[0], 0.0);
        assert_eq!(PileupScorer::new(-1.0, 1000.0).survival_fraction(), 1.0);

        // 9. StdErrorScorer::record_in_history + end_history captures exact within-history covariance:
        //    two branch hits (w=3.0 and w=2.0) in the same history at pixel (0, 0) yield (3+2)^2 = 25.0 (se = 5.0),
        //    whereas independent histories would yield 3^2 + 2^2 = 13.0!
        let mut se_cov = StdErrorScorer::new(2, 2);
        se_cov.record_in_history(0, 0, 3.0);
        se_cov.record_in_history(0, 0, 2.0);
        se_cov.end_history();
        assert!((se_cov.sum_w[[0, 0]] - 5.0).abs() < 1e-12);
        assert!((se_cov.sum_w2[[0, 0]] - 25.0).abs() < 1e-12);
        assert!((se_cov.std_error_map()[[0, 0]] - 5.0).abs() < 1e-12);

        // 10. PileupScorer::simulate_pulse_summing_projection produces 2*E0 = 280 keV sum peak,
        //     Anger midpoint bridge at (0, 0) between (-4 cm, 0) and (+4 cm, 0), and total spectrum rate == R * exp(-R * tau)!
        let mut pu_sum = PileupScorer::new(2.0e-6, 200_000.0);
        let mut raw_p = Array2::<f64>::zeros((1, 9)); // 9 pixels of 2.0 cm -> [-9..+9 cm]
        raw_p[[0, 2]] = 100_000.0; // x = -4 cm
        raw_p[[0, 6]] = 100_000.0; // x = +4 cm
        let mut raw_s = vec![0.0_f64; 4600]; // 1.0 keV/ch spanning up to 32 * 140 = 4480 keV sum bursts
        raw_s[140] = 200_000.0;
        pu_sum.record_sample(140.0, -4.0, 0.0, 100_000.0);
        pu_sum.record_sample(140.0, 4.0, 0.0, 100_000.0);
        let (p_img, p_spec) = pu_sum.simulate_pulse_summing_projection(
            &raw_p,
            &raw_s,
            126.0,
            300.0, // wide window capturing both 140 keV and 280 keV sum peak
            0.5,   // inv_pixsiz = 1 / 2.0 cm
            1.0,   // inv_kev_per_ch = 1.0 ch/keV
            42,
        );
        // Sum peak at 280 keV AND Anger bridge pixel at center i = 4 (x = 0.0 cm) must be populated!
        assert!(p_spec[280] > 1_000.0, "expected 280 keV pileup sum peak, got {}", p_spec[280]);
        assert!(p_img[[0, 4]] > 1_000.0, "expected Anger centroid bridge at x=0, got {}", p_img[[0, 4]]);
        let tot_piled_spec: f64 = p_spec.iter().sum();
        let expected_obs = pu_sum.observed_rate_cps();
        assert!(
            (tot_piled_spec - expected_obs).abs() / expected_obs < 1.0e-5,
            "total pulse-summed spectrum rate ({tot_piled_spec}) != R * exp(-R*tau) ({expected_obs})"
        );
    }
}
