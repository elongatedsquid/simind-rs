# `simind-rs` Validation & Parity Suite

Self-contained test environment verifying **CPU 1-thread**, **CPU multi-thread (`rayon`)**, and **GPU (`wgpu`)** against Fortran SIMIND V8.0 and analytical nuclear-medicine physics laws.

## Folder Structure

```text
validation/
├── README.md                  # This guide
├── run_all.sh                 # One-command runner (clippy + 34 Rust tests + 54 parity checks)
├── validate_parity.py         # Automated 54-check scientific validation harness
├── configs/
│   ├── tc99m_legp.toml        # Tc-99m 140 keV point source in water, GE-LEGP (matches Fortran simind.smc)
│   └── i131_hegp_mc.toml      # High-energy I-131, GE-HEGP Monte Carlo collimator + Al cover + non-circular orbit
├── oracle/
│   ├── fortran_simind.smc     # Original Fortran SIMIND V8.0 input config
│   ├── fortran_simind.res     # Original Fortran SIMIND V8.0 reference summary metrics
│   └── fortran_simind.spe     # Original Fortran SIMIND V8.0 reference 512-channel spectrum
└── reports/                   # Generated outputs (validation_report.png, validation_summary.json)
```

## Prerequisites

- **Rust** (`cargo` / `rustc`, edition 2024)
- **Python 3.10+** with `numpy` (and `matplotlib` for plots; pass `--no-plots` to skip plots)
- **GPU driver** supporting Vulkan, Metal, or DX12 (for `--gpu` checks)

## Quickstart

Run everything (Clippy, 34 Rust unit/integration/GPU tests, release build, and all 54 scientific parity checks + plots):

```bash
./validation/run_all.sh
```

Or run only the Python scientific validation suite against an already-built release binary:

```bash
python3 validation/validate_parity.py
# Skip matplotlib plots:
python3 validation/validate_parity.py --no-plots
```

## What Is Verified (88 Total Checks)

- **34 Rust Workspace Tests (`cargo test --workspace`):** fast-math accuracy, SIMD `f32x8` kernels, Klein-Nishina normalization & inverse-CDF moments, 3D Amanatides-Woo DDA & macro-voxel Woodcock tracking, CZT Hecht/CIE, Jaszczak/Myocard/DynamicTAC, FFT PSF convolution, NIfTI/MHD/TOML/physics.pack I/O, deterministic seed reproducibility, and CPU-vs-GPU parity for analytical, 3D voxel SPECT, and I-131 MC collimator runs.
- **54 Scientific Validation Checks (`validate_parity.py`):**
  1. **Every metric in Fortran `simind.res` + `simind.spe`** across **CPU 1T**, **CPU MT**, and **GPU** (`AcceptanceAngle`, `Sensitivity` in `cps/MBq` & `cpm/µCi`, `CountRate` E-window & spectrum, `Efficiency` spectrum & E-window, `MaxValue` spectrum & projection, `Scatter/Primary`, `Scatter/Total`, `Scatter orders 1/2/3`, full 512-channel spectrum L2 & photopeak FWHM, and cross-mode 2D projection L2 + PSF FWHM/FWTM).
  2. **NEMA NU 1** air spatial resolution `FWHM(b)` at `10 / 20 / 30 cm` vs. analytical collimator+intrinsic resolution.
  3. **Beer-Lambert** primary attenuation $\mu(\text{H}_2\text{O}, 140\text{ keV})$ vs. NIST XCOM (`0.1538 cm⁻¹`).
  4. **Monte Carlo $1/\sqrt{N}$ variance convergence** (`100k → 1M → 10M` with `std_error = true`).
  5. **High-energy I-131** Monte Carlo collimator + aluminum cover + non-circular orbit across CPU 1T, CPU MT, and GPU.
