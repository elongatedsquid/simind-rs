//! 2D FFT collimator PSF convolution scoring (`collim_forced_fsc_`) powered by `rustfft`,
//! replacing Numerical Recipes `four1_` / `fft_2d_` / `filtering_2d_`.

use crate::Scorer;
use ndarray::Array2;
use rustfft::{num_complex::Complex, FftPlanner};

/// 2D FFT convolution engine for depth-dependent collimator response (`iscore_routine == 3`).
#[derive(Debug, Clone)]
pub struct CollimForcedScorer {
    pub image: Array2<f64>,
}

impl CollimForcedScorer {
    pub fn new(nj: usize, ni: usize) -> Self {
        Self {
            image: Array2::zeros((nj, ni)),
        }
    }

    #[inline]
    pub fn record(&mut self, j: usize, i: usize, weight: f64) {
        let (nj, ni) = self.image.dim();
        if j < nj && i < ni && weight.is_finite() {
            self.image[[j, i]] += weight;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        if self.image.dim() != other.image.dim() {
            return;
        }
        self.image += &other.image;
    }

    /// Convolve `self.image` with a normalized 2D Gaussian PSF of standard deviation `sigma_pix`
    /// using separable 2D FFTs via `rustfft`.
    pub fn convolve_gaussian_2d(&self, sigma_pix: f64) -> Array2<f64> {
        let (nj, ni) = self.image.dim();
        if !sigma_pix.is_finite() || sigma_pix <= 0.0 || nj == 0 || ni == 0 {
            return self.image.clone();
        }

        // Build centered wrap-around Gaussian kernel
        let mut kernel = vec![Complex::new(0.0_f64, 0.0); nj * ni];
        let mut ksum = 0.0_f64;
        for j in 0..nj {
            let dy = if j <= nj / 2 {
                j as f64
            } else {
                (j as f64) - (nj as f64)
            };
            for i in 0..ni {
                let dx = if i <= ni / 2 {
                    i as f64
                } else {
                    (i as f64) - (ni as f64)
                };
                let g = (-(dx * dx + dy * dy) / (2.0 * sigma_pix * sigma_pix)).exp();
                kernel[j * ni + i] = Complex::new(g, 0.0);
                ksum += g;
            }
        }
        let inv_ksum = ksum.recip();
        for v in &mut kernel {
            v.re *= inv_ksum;
        }

        let mut data: Vec<Complex<f64>> = self
            .image
            .iter()
            .map(|&v| Complex::new(v, 0.0))
            .collect();

        fft_2d_in_place(&mut data, nj, ni, false);
        fft_2d_in_place(&mut kernel, nj, ni, false);
        for (d, k) in data.iter_mut().zip(&kernel) {
            *d *= *k;
        }
        fft_2d_in_place(&mut data, nj, ni, true);

        let scale = 1.0 / ((nj * ni) as f64);
        let mut out = Array2::<f64>::zeros((nj, ni));
        for j in 0..nj {
            for i in 0..ni {
                out[[j, i]] = data[j * ni + i].re * scale;
            }
        }
        out
    }
}

impl Scorer for CollimForcedScorer {
    fn merge(&mut self, other: Self) {
        Self::merge(self, &other);
    }
}

fn fft_2d_in_place(buf: &mut [Complex<f64>], nj: usize, ni: usize, inverse: bool) {
    let mut planner = FftPlanner::<f64>::new();
    let fft_row = if inverse {
        planner.plan_fft_inverse(ni)
    } else {
        planner.plan_fft_forward(ni)
    };
    let fft_col = if inverse {
        planner.plan_fft_inverse(nj)
    } else {
        planner.plan_fft_forward(nj)
    };

    // Row transforms
    for j in 0..nj {
        fft_row.process(&mut buf[j * ni..(j + 1) * ni]);
    }
    // Column transforms
    let mut col = vec![Complex::new(0.0, 0.0); nj];
    for i in 0..ni {
        for j in 0..nj {
            col[j] = buf[j * ni + i];
        }
        fft_col.process(&mut col);
        for j in 0..nj {
            buf[j * ni + i] = col[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_2d_gaussian_convolution_preserves_total_counts() {
        let mut sc = CollimForcedScorer::new(32, 32);
        sc.image[[16, 16]] = 60.0;
        let mut sc2 = CollimForcedScorer::new(32, 32);
        sc2.image[[16, 16]] = 40.0;
        sc.merge(&sc2);

        // Zero/negative/NaN sigma or empty matrix returns exact unmodified image
        assert_eq!(sc.convolve_gaussian_2d(0.0), sc.image);
        assert_eq!(sc.convolve_gaussian_2d(f64::NAN), sc.image);
        assert_eq!(CollimForcedScorer::new(0, 0).convolve_gaussian_2d(2.0).len(), 0);

        let blurred = sc.convolve_gaussian_2d(2.0);
        assert!((blurred.sum() - 100.0).abs() < 1e-9);
        assert!(blurred[[16, 16]] < 100.0 && blurred[[16, 16]] > 0.0);
        // Isotropy invariant: 4 axial neighbors at distance 1 pixel must be identical
        assert!((blurred[[16, 17]] - blurred[[17, 16]]).abs() < 1e-12);
        assert!((blurred[[16, 15]] - blurred[[15, 16]]).abs() < 1e-12);
    }
}
