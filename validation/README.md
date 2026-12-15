# `simind-rs` Validation & Parity Suite

Self-contained test environment verifying **CPU 1-thread**, **CPU multi-thread (`rayon` + `f32x8` SIMD)**, and **GPU (`wgpu` WGSL compute)** against the original Fortran SIMIND V8.0 oracle (`.res`, `.spe`, `.bim`), rigorous Monte Carlo statistical tests, analytical nuclear-medicine physics laws, and static Rust code-safety invariants.

## Folder Structure

```text
validation/
├── README.md                  # This guide
├── run_all.sh                 # One-command runner (clippy --all-targets + 76 Rust tests + 77 parity checks)
├── validate_parity.py         # Automated 77-check statistical, mathematical & code validation suite
├── configs/
│   ├── tc99m_legp.toml        # Tc-99m 140 keV point source in water, GE-LEGP (matches Fortran simind.smc)
│   └── i131_hegp_mc.toml      # High-energy I-131, GE-HEGP Monte Carlo collimator + Al cover + non-circular orbit
├── oracle/
│   ├── fortran_simind.smc     # Original Fortran SIMIND V8.0 input config
│   ├── fortran_simind.res     # Original Fortran SIMIND V8.0 reference summary metrics (14 scalars)
│   ├── fortran_simind.spe     # Original Fortran SIMIND V8.0 reference 512-channel spectrum
│   └── fortran_simind.bim     # Original Fortran SIMIND V8.0 reference 64×64 float32 2D projection
└── reports/                   # Generated outputs (validation_report.png, validation_summary.json)
```

## Prerequisites

- **Rust** (`cargo` / `rustc`, edition 2024)
- **Python 3.10+** with `numpy` (and `matplotlib` for the 12-panel dashboard PNG; pass `--no-plots` to skip plots)
- **GPU driver** supporting Vulkan, Metal, or DX12 (for `--gpu` checks)

## Quickstart

Run everything (Clippy `--all-targets -D warnings`, 76 Rust unit/integration/GPU/CLI tests at 100.00% `cargo-llvm-cov` line & function coverage across all 35 source files, release build, and all 77 scientific/statistical/code checks + 12-panel PNG):

```bash
./validation/run_all.sh
```

Or run only the Python validation & plotting suite against an already-built release binary:

```bash
python3 validation/validate_parity.py
# Skip matplotlib plots:
python3 validation/validate_parity.py --no-plots
```

## What Is Verified (153 Total Automated Checks, 100.00% Line & Function Coverage)

- **76 Rust Workspace Tests (`cargo test --workspace`, `8,528 / 8,528` lines = 100.00%, `524 / 524` functions = 100.00%, `11,952 / 11,976` regions = 99.80%):** fast-math & `const fn` LUT accuracy, degree-7 Chebyshev `f32x8` SIMD kernels, $SO(3)$ rotation & polar-singularity invariants, unbiased cone importance-sampling weights, Klein-Nishina normalization & inverse-CDF moments, Rayleigh $q$-CDF & single/multi-element K-X-rays, exact ray-surface hit equations, 3D Amanatides-Woo DDA & macro-voxel Woodcock optical-depth inverse identities, MC collimator hexagonal/square/circular lattice hole IDs & septal-penetration partitioning, CZT Hecht/CIE, Jaszczak/Myocard/DynamicTAC, FFT PSF count conservation, NIfTI/MHD/TOML/`physics.pack` round-trips & NaN/corruption rejection, CLI library + binary end-to-end workflows, deterministic seed reproducibility, and CPU-vs-GPU parity across analytical, 3D voxel SPECT, Dual/None/MC collimators, native GPU `penetrate` & `std_error` scorers, and I-131 runs.
- **77 Statistical, Mathematical, Physical & Code Checks (`validate_parity.py` + 12-Panel PNG):**
  1. **All 14 Fortran `simind.res` Metrics (CPU 1T, CPU MT, GPU):** `AcceptanceAngle`, `Sensitivity` (`cps/MBq` & `cpm/µCi`), `CountRate` (E-window & spectrum), `Efficiency` (spectrum & E-window), `MaxValue` (spectrum & projection), `Scatter/Primary`, `Scatter/Total`, and `Scatter orders 1/2/3 (%)`.
  2. **512-Channel Energy Spectrum & Klein-Nishina Landmarks:** Full-spectrum $L_2$, Pearson $R^2 > 0.9986$, photopeak FWHM, $180^\circ$ backscatter peak (`92.2 keV`), and Compton edge valley (`47.8 keV`).
  3. **Direct 2D Pixel-by-Pixel Projection vs. Fortran `.bim` (`64×64`):** 2D $L_2 < 0.7\%$, Pearson $R^2 = 0.99997$, 2D Gamma index $\Gamma(2\%, 2\text{ mm}) = 100.0\%$, and 2D PSF FWHM (`1.94 cm`).
  4. **Statistical Pull Distribution $z_i$, $\chi^2/\text{ndf}$ & Kolmogorov-Smirnov Normality:** Exact unit-normal pixel pulls ($\mu_z \approx 0, \sigma_z \approx 1, \chi^2/\text{ndf} \approx 1.02$, KS $p > 0.05$) and cross-code pulls against Fortran `.bim`.
  5. **Azimuthal Quadrupole Parity, Spherical Isotropy, Determinism & 8-Seed Ensemble:** 8-sector cylinder quadrupole match vs. Fortran (`0.40%`), discrete-ring-normalized spherical phantom isotropy (`0.12%` across $360^\circ$), bit-exact parallel seed determinism (`0.0`), and 8-seed ensemble unbiasedness.
  6. **NEMA NU 1 Air Spatial Resolution & Pinhole Magnification Law:** $R_{\text{sys}}(b) = \sqrt{R_{\text{int}}^2 + R_{\text{col}}(b)^2}$ at $b = 10, 20, 30\text{ cm}$ and pinhole centroid inversion $x_{\text{det}} = -(f/b)\,x_{\text{src}}$ ($M = -2.0$).
  7. **Beer-Lambert Attenuation & Scintillation $\text{FWHM}(E) \propto \sqrt{E}$:** Fitted $\mu(\text{H}_2\text{O}, 140\text{ keV}) = 0.1539\text{ cm}^{-1}$ vs. NIST XCOM `0.1538 cm⁻¹` (`0.04%`), and Poisson photoelectron scaling across `80..364.5 keV`.
  8. **Clinical Collimator Preset Scaling (CPU vs. GPU):** Geometric sensitivity across `GE-LEHR`, `GE-LEGP`, `GE-MEGP`, and `GE-HEGP`.
  9. **Monte Carlo $1/\sqrt{N}$ Variance Convergence:** 4-decade log-log slope $\beta = -0.505$ vs. exact $-0.500$ (`10⁴ → 10⁷` histories).
  10. **I-131 Septal Penetration Split, Listmode Conservation & CZT Hecht Tailing:** Exact component additivity (`geom + pen + scat == total` to $6.7\times 10^{-8}$), exact listmode event weight sum (`0.000%`), 1T/MT/GPU parity with Al cover + non-circular orbit, and solid-state CZT Hecht hole-trapping negative skewness.
  11. **3D Heterogeneous Voxel SPECT Sinogram & Paralyzable Dead-Time Law:** 12-angle tissue+bone 3D DDA sinogram (`0.33%` CPU vs. GPU $L_2$) and exact paralyzable pileup throughput $e^{-R\tau}$.
  12. **Static Code, Safety & Throughput Audit:** `#![forbid(unsafe_code)]` across all 8 crates (`0` `unsafe` blocks), `0` production `.unwrap()`s, `0` Clippy warnings, and monotonic throughput scaling (`Fortran 2.5M → CPU 1T 9.8M → CPU MT 196M → GPU 3.2–5.0B hits/s`).
