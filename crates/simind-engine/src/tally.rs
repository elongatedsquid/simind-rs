//! Thread-local simulation tallies with exact deterministic `merge()` for `rayon`.

use ndarray::Array2;
use simind_core::SimConfig;
use simind_detector::DetectionOutcome;

/// Accumulated tallies for one projection (thread-local during parallel execution, then merged).
#[derive(Debug, Clone)]
pub struct Tally {
    /// 2D projection image `[j, i]` (accumulated in `f64` for precision, cast to `f32` on write).
    pub projection: Array2<f64>,
    /// Energy pulse-height spectrum (`nrchan` bins).
    pub spectrum: Vec<f64>,
    /// Total number of photons that deposited energy in the crystal.
    pub detector_hits: u64,
    /// Total weight of all photons entering the crystal (before detection efficiency).
    pub entering_crystal_weight: f64,
    /// Total weight of primary (`scatter_order == 0`) photons detected inside the energy window.
    pub primary_ewin_weight: f64,
    /// Total weight of scattered (`scatter_order > 0`) photons detected inside the energy window.
    pub scatter_ewin_weight: f64,
    /// Per-scatter-order weights inside the energy window (`order 1` at index 0, etc.).
    pub scatter_order_ewin: Vec<f64>,
    /// Total weight of all detected photons across the full spectrum.
    pub total_spectrum_weight: f64,
}

impl Tally {
    pub fn new(cfg: &SimConfig, max_scatter_orders: u32) -> Self {
        let ni = cfg.params.matrix_size_i();
        let nj = cfg.params.matrix_size_j();
        let nrchan = cfg.params.num_energy_channels();
        Self {
            projection: Array2::zeros((nj, ni)),
            spectrum: vec![0.0; nrchan],
            detector_hits: 0,
            entering_crystal_weight: 0.0,
            primary_ewin_weight: 0.0,
            scatter_ewin_weight: 0.0,
            scatter_order_ewin: vec![0.0; max_scatter_orders as usize],
            total_spectrum_weight: 0.0,
        }
    }

    /// Record a crystal detection event into the spectrum, projection matrix, and scatter counters.
    #[inline]
    pub fn record_detection(
        &mut self,
        outcome: &DetectionOutcome,
        inv_kev_per_channel: f64,
        ewin_low_kev: f64,
        ewin_high_kev: f64,
        inv_pixel_size_cm: f64,
    ) {
        self.detector_hits += 1;
        self.total_spectrum_weight += outcome.weight;

        // Bin energy spectrum
        if inv_kev_per_channel > 0.0 {
            let bin = (outcome.detected_energy_kev * inv_kev_per_channel) as isize;
            if bin >= 0 && (bin as usize) < self.spectrum.len() {
                self.spectrum[bin as usize] += outcome.weight;
            }
        }

        // Check photopeak energy window
        if outcome.detected_energy_kev >= ewin_low_kev
            && outcome.detected_energy_kev <= ewin_high_kev
        {
            if outcome.scatter_order == 0 {
                self.primary_ewin_weight += outcome.weight;
            } else {
                self.scatter_ewin_weight += outcome.weight;
                let idx = (outcome.scatter_order as usize).saturating_sub(1);
                if idx < self.scatter_order_ewin.len() {
                    self.scatter_order_ewin[idx] += outcome.weight;
                }
            }

            // Bin 2D projection pixel
            let (nj, ni) = self.projection.dim();
            let i = ((outcome.detected_xy_cm[0] * inv_pixel_size_cm) + (ni as f64) * 0.5).floor()
                as isize;
            let j = ((outcome.detected_xy_cm[1] * inv_pixel_size_cm) + (nj as f64) * 0.5).floor()
                as isize;
            if i >= 0 && (i as usize) < ni && j >= 0 && (j as usize) < nj {
                self.projection[[j as usize, i as usize]] += outcome.weight;
            }
        }
    }

    /// Merge another thread's `Tally` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.projection += &other.projection;
        for (a, b) in self.spectrum.iter_mut().zip(&other.spectrum) {
            *a += *b;
        }
        self.detector_hits += other.detector_hits;
        self.entering_crystal_weight += other.entering_crystal_weight;
        self.primary_ewin_weight += other.primary_ewin_weight;
        self.scatter_ewin_weight += other.scatter_ewin_weight;
        for (a, b) in self
            .scatter_order_ewin
            .iter_mut()
            .zip(&other.scatter_order_ewin)
        {
            *a += *b;
        }
        self.total_spectrum_weight += other.total_spectrum_weight;
    }
}
