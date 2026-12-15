#!/usr/bin/env python3
"""
Scientific Validation & Parity Suite for `simind-rs` (CPU & GPU) vs. Fortran SIMIND V8.0
and analytical nuclear-medicine physics laws (NEMA NU 1, Beer-Lambert, 1/sqrt(N) MC convergence).

Usage:
    python3 scripts/validate_parity.py [--plots output/validation_report.png]
"""

import argparse
import csv
import gzip
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FORTRAN_DIR = REPO_ROOT.parent
BIN_RELEASE = REPO_ROOT / "target" / "release" / "simind-rs"
EXAMPLE_TOML = REPO_ROOT / "examples" / "simind.toml"
FORTRAN_RES = FORTRAN_DIR / "simind.res"
FORTRAN_SPE = FORTRAN_DIR / "simind.spe"


def read_nifti_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    dims = struct.unpack_from("<8h", raw, 40)
    nx, ny, nz = dims[1], dims[2], dims[3]
    vox_off = int(struct.unpack_from("<f", raw, 108)[0])
    arr = np.frombuffer(raw, dtype="<f4", offset=vox_off, count=nx * ny * nz)
    return arr.reshape((nz, ny, nx))


def read_fortran_spe(path: Path) -> tuple[np.ndarray, np.ndarray]:
    energies, counts = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or ";" not in line:
                continue
            e_s, c_s = line.split(";")
            energies.append(float(e_s))
            counts.append(float(c_s))
    return np.array(energies, dtype=np.float64), np.array(counts, dtype=np.float64)


def read_fortran_res(path: Path) -> dict[str, float]:
    txt = path.read_text()
    patterns = {
        "sensitivity_cps_mbq": r"Sensitivity Cps/MBq:\s*([0-9.eE+-]+)",
        "efficiency_spectrum": r"Efficiency spectrum:\s*([0-9.eE+-]+)",
        "efficiency_ewindow": r"Efficiency E-window:\s*([0-9.eE+-]+)",
        "scatter_to_primary": r"Scatter/Primary\.*:\s*([0-9.eE+-]+)",
        "count_rate_spectrum": r"CountRate spectrum\.:\s*([0-9.eE+-]+)",
        "max_value_spectrum": r"MaxValue spectrum\.\.:\s*([0-9.eE+-]+)",
        "max_value_projection": r"MaxValue projection:\s*([0-9.eE+-]+)",
    }
    out = {}
    for k, pat in patterns.items():
        m = re.search(pat, txt)
        if m:
            out[k] = float(m.group(1))
    return out


def read_rust_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    energies, counts = [], []
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            energies.append(float(row["energy_kev"]))
            counts.append(float(row["counts"]))
    return np.array(energies, dtype=np.float64), np.array(counts, dtype=np.float64)


def measure_fwhm_1d(profile: np.ndarray, dx: float) -> tuple[float, float]:
    """Compute linear-interpolated FWHM and FWTM of a 1D peak profile."""
    peak_idx = int(np.argmax(profile))
    peak = float(profile[peak_idx])
    if peak <= 0.0:
        return 0.0, 0.0

    def width_at(frac: float) -> float:
        thr = peak * frac
        # Left crossing
        left = float(peak_idx)
        for i in range(peak_idx, 0, -1):
            if profile[i - 1] <= thr <= profile[i]:
                denom = max(profile[i] - profile[i - 1], 1e-30)
                left = (i - 1) + (thr - profile[i - 1]) / denom
                break
        # Right crossing
        right = float(peak_idx)
        for i in range(peak_idx, len(profile) - 1):
            if profile[i] >= thr >= profile[i + 1]:
                denom = max(profile[i] - profile[i + 1], 1e-30)
                right = i + (profile[i] - thr) / denom
                break
        return (right - left) * dx

    return width_at(0.5), width_at(0.1)


def run_simind_rs(toml_path: Path, out_dir: Path, gpu: bool = False, histories: int | None = None) -> dict:
    cmd = [str(BIN_RELEASE), str(toml_path), "-o", str(out_dir)]
    if gpu:
        cmd.append("--gpu")
    if histories is not None:
        cmd.extend(["-n", str(histories)])
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with open(out_dir / "summary.json") as f:
        return json.load(f)


class Validator:
    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def check(self, name: str, cond: bool, detail: str) -> None:
        self.results.append((name, cond, detail))
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name:<44} {detail}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots", type=Path, default=None, help="Optional PNG path for validation plots")
    args = parser.parse_args()

    if not BIN_RELEASE.exists():
        print(f"ERROR: Release binary not found at {BIN_RELEASE}. Run `cargo build --release` first.")
        return 1

    v = Validator()
    plot_data: dict = {}

    with tempfile.TemporaryDirectory(prefix="simind_val_") as tmp:
        tmp_dir = Path(tmp)

        # =====================================================================
        # 1. Head-to-Head vs. Fortran SIMIND V8.0 (Scalars + Full 512-ch Spectrum)
        # =====================================================================
        print("\n=== 1. Head-to-Head vs. Fortran SIMIND V8.0 (Tc-99m, GE-LEGP, 10M hist) ===")
        f_res = read_fortran_res(FORTRAN_RES)
        f_e, f_spe = read_fortran_spe(FORTRAN_SPE)

        cpu_dir = tmp_dir / "bench_cpu"
        gpu_dir = tmp_dir / "bench_gpu"
        cpu_sum = run_simind_rs(EXAMPLE_TOML, cpu_dir, gpu=False, histories=10_000_000)
        gpu_sum = run_simind_rs(EXAMPLE_TOML, gpu_dir, gpu=True, histories=50_000_000)

        c_e, c_spe = read_rust_spectrum(cpu_dir / "spectrum.csv")
        g_e, g_spe = read_rust_spectrum(gpu_dir / "spectrum.csv")
        c_proj = read_nifti_gz(cpu_dir / "projections.nii.gz")[0]
        g_proj = read_nifti_gz(gpu_dir / "projections.nii.gz")[0]

        for label, s in [("CPU", cpu_sum), ("GPU", gpu_sum)]:
            rel_sens = abs(s["sensitivity_cps_mbq"] - f_res["sensitivity_cps_mbq"]) / f_res["sensitivity_cps_mbq"]
            v.check(
                f"{label} Sensitivity vs Fortran",
                rel_sens < 0.01,
                f"{s['sensitivity_cps_mbq']:.4f} vs {f_res['sensitivity_cps_mbq']:.4f} ({rel_sens*100:+.2f}%)",
            )
            diff_eff = abs(s["efficiency_spectrum"] - f_res["efficiency_spectrum"])
            v.check(
                f"{label} Eff(Spectrum) vs Fortran",
                diff_eff < 0.005,
                f"{s['efficiency_spectrum']:.4f} vs {f_res['efficiency_spectrum']:.4f} (Δ={diff_eff:.4f})",
            )
            rel_spr = abs(s["scatter_to_primary"] - f_res["scatter_to_primary"]) / f_res["scatter_to_primary"]
            v.check(
                f"{label} Scatter/Primary vs Fortran",
                rel_spr < 0.02,
                f"{s['scatter_to_primary']:.5f} vs {f_res['scatter_to_primary']:.5f} ({rel_spr*100:.2f}%)",
            )

        # Full 512-channel spectrum shape comparison (L2 relative error & photopeak FWHM)
        for label, spe in [("CPU", c_spe), ("GPU", g_spe)]:
            # Photopeak region 126..154 keV (bins 252..308) and full 20..160 keV
            mask_full = (c_e >= 20.0) & (c_e <= 160.0)
            rel_l2 = float(np.linalg.norm(spe[mask_full] - f_spe[mask_full]) / np.linalg.norm(f_spe[mask_full]))
            f_fwhm, _ = measure_fwhm_1d(f_spe[240:320], 0.5)
            r_fwhm, _ = measure_fwhm_1d(spe[240:320], 0.5)
            v.check(
                f"{label} Full Spectrum L2 vs Fortran (20-160keV)",
                rel_l2 < 0.03,
                f"rel_L2={rel_l2*100:.2f}%, peak_FWHM={r_fwhm:.2f} vs {f_fwhm:.2f} keV",
            )

        # CPU vs GPU 2D projection profile parity
        c_prof = c_proj[31:33, :].mean(axis=0)
        g_prof = g_proj[31:33, :].mean(axis=0)
        proj_l2 = float(np.linalg.norm(g_proj - c_proj) / np.linalg.norm(c_proj))
        c_fwhm_cm, c_fwtm_cm = measure_fwhm_1d(c_prof, 0.44)
        g_fwhm_cm, g_fwtm_cm = measure_fwhm_1d(g_prof, 0.44)
        v.check(
            "CPU vs GPU 2D Projection L2 & PSF FWHM",
            proj_l2 < 0.02 and abs(c_fwhm_cm - g_fwhm_cm) < 0.05,
            f"2D_L2={proj_l2*100:.2f}%, FWHM={c_fwhm_cm:.3f}/{g_fwhm_cm:.3f} cm, FWTM={c_fwtm_cm:.3f}/{g_fwtm_cm:.3f} cm",
        )
        plot_data["spectrum"] = (c_e, f_spe, c_spe, g_spe)
        plot_data["profile"] = (c_prof, g_prof)

        # =====================================================================
        # 2. Analytical Physics Law: NEMA Spatial Resolution FWHM(z) in Air
        # =====================================================================
        print("\n=== 2. NEMA NU 1 Spatial Resolution vs. Distance in Air (GE-LEGP) ===")
        # GE-LEGP: hole_x = 0.25 cm, L = 4.1 cm, intrinsic FWHM = 0.34 cm
        # Theoretical collimator FWHM: R_col(z) = d * (L + b) / L where b = z - L
        # (At z_det = d_det, point source at origin -> distance to collimator front face b = d_det - L)
        fwhm_measured = []
        fwhm_theory = []
        distances = [10.0, 20.0, 30.0]
        for dist in distances:
            t_path = tmp_dir / f"nema_d{int(dist)}.toml"
            t_path.write_text(
                f"""
[simulation]
histories = 1_000_000
seed = 11
max_scatter_orders = 0
simulate_phantom_scatter = false
[source]
kind = "point"
energy_kev = 140.0
[phantom]
kind = "ellipsoid"
material = "air"
half_dims_cm = [1.0, 1.0, 1.0]
[collimator]
preset = "ge-legp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = {dist}
simulate_backscatter = false
intrinsic_spatial_fwhm_cm = 0.34
[scoring]
matrix_i = 128
matrix_j = 128
pixel_size_cm = 0.15
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
"""
            )
            out_d = tmp_dir / f"nema_out_{int(dist)}"
            run_simind_rs(t_path, out_d, gpu=True)
            img = read_nifti_gz(out_d / "projections.nii.gz")[0]
            prof = img[63:65, :].mean(axis=0)
            meas_fwhm, _ = measure_fwhm_1d(prof, 0.15)
            # Exact Frey GTF half-max: (2/pi)*(acos(t) - t*sqrt(1-t^2)) = 0.5 at t = 0.4040
            # For GE-LEGP hexagonal hole (hole_x=0.25, hole_y=0.28868, L=4.1, mean NaI depth ~0.35 cm):
            # FWHM_col(z) = 2 * 0.4040 * (d_eff / L) * (z + 0.35)
            d_eff = 0.28868
            r_col = 2.0 * 0.4040 * (d_eff / 4.1) * (dist + 0.35)
            r_sys = math.hypot(0.34, r_col)
            fwhm_measured.append(meas_fwhm)
            fwhm_theory.append(r_sys)
            rel_err = abs(meas_fwhm - r_sys) / r_sys
            v.check(
                f"NEMA Air PSF FWHM at z={dist:.0f} cm",
                rel_err < 0.08,
                f"measured={meas_fwhm:.3f} cm vs analytical={r_sys:.3f} cm ({rel_err*100:.1f}%)",
            )
        # Monotonic linear growth with distance
        v.check(
            "NEMA FWHM increases monotonically with z",
            fwhm_measured[0] < fwhm_measured[1] < fwhm_measured[2],
            f"{fwhm_measured[0]:.3f} < {fwhm_measured[1]:.3f} < {fwhm_measured[2]:.3f} cm",
        )
        plot_data["nema"] = (distances, fwhm_measured, fwhm_theory)

        # =====================================================================
        # 3. Beer-Lambert Exponential Attenuation Law (e^{-mu * x})
        # =====================================================================
        print("\n=== 3. Beer-Lambert Primary Attenuation Law (Water Slab) ===")
        # Primary counts from point source at z=0 through water box of thickness d_z in [2, 6, 10] cm
        # mu(H2O, 140 keV) ~ 0.1538 cm^-1
        depths = [2.0, 6.0, 10.0]
        rates = []
        for dz in depths:
            t_path = tmp_dir / f"atten_{int(dz)}.toml"
            t_path.write_text(
                f"""
[simulation]
histories = 1_000_000
seed = 22
max_scatter_orders = 0
simulate_phantom_scatter = false
[source]
kind = "point"
energy_kev = 140.0
[phantom]
kind = "box"
material = "h2o"
half_dims_cm = [15.0, 15.0, {dz}]
[collimator]
preset = "ge-lehr"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
distance_cm = 25.0
[scoring]
matrix_i = 64
matrix_j = 64
pixel_size_cm = 0.44
"""
            )
            s = run_simind_rs(t_path, tmp_dir / f"atten_out_{int(dz)}", gpu=True)
            rates.append(s["sensitivity_cps_mbq"])

        # Fit effective linear attenuation mu = -ln(R2 / R1) / (d2 - d1)
        mu_fit = -math.log(rates[2] / rates[0]) / (depths[2] - depths[0])
        mu_nist = 0.1538  # NIST XCOM H2O at 140 keV (cm^-1)
        rel_mu = abs(mu_fit - mu_nist) / mu_nist
        v.check(
            "Beer-Lambert mu(H2O, 140 keV) vs NIST",
            rel_mu < 0.02,
            f"fitted mu={mu_fit:.4f} cm^-1 vs NIST={mu_nist:.4f} cm^-1 ({rel_mu*100:.2f}%)",
        )

        # =====================================================================
        # 4. Monte Carlo 1/sqrt(N) Variance Convergence (std_error = true)
        # =====================================================================
        print("\n=== 4. Monte Carlo 1/sqrt(N) Convergence Check ===")
        ns = [100_000, 1_000_000, 10_000_000]
        se_vals = []
        sens_vals = []
        for n_hist in ns:
            t_path = tmp_dir / f"conv_{n_hist}.toml"
            t_path.write_text(
                EXAMPLE_TOML.read_text()
                + "\nstd_error = true\n"
            )
            out_d = tmp_dir / f"conv_out_{n_hist}"
            s = run_simind_rs(t_path, out_d, gpu=False, histories=n_hist)
            se_img = read_nifti_gz(out_d / "std_error.nii.gz")[0]
            # Mean standard error over center 4x4 pixels
            se_center = float(se_img[30:34, 30:34].mean())
            se_vals.append(se_center)
            sens_vals.append(s["sensitivity_cps_mbq"])

        ratio_1 = se_vals[0] / se_vals[1]
        ratio_2 = se_vals[1] / se_vals[2]
        sqrt10 = math.sqrt(10.0)
        v.check(
            "MC 1/sqrt(N) scaling (100k -> 1M -> 10M)",
            abs(ratio_1 - sqrt10) / sqrt10 < 0.08 and abs(ratio_2 - sqrt10) / sqrt10 < 0.08,
            f"ratios={ratio_1:.3f}, {ratio_2:.3f} (ideal sqrt(10)={sqrt10:.3f}); sens={[round(x,2) for x in sens_vals]}",
        )
        plot_data["conv"] = (ns, se_vals)

        # =====================================================================
        # 5. High-Energy I-131 MC Collimator + Cover + Non-Circular Orbit (CPU vs GPU)
        # =====================================================================
        print("\n=== 5. Multi-Mode CPU vs. GPU Cross-Check (I-131 MC Collimator & Non-Circular) ===")
        mc_toml = tmp_dir / "mc_i131.toml"
        mc_toml.write_text(
            """
[simulation]
histories = 1_500_000
seed = 123
max_scatter_orders = 2
[source]
kind = "ellipsoid"
isotope = "i131"
activity_mbq = 2.0
half_dims_cm = [1.0, 1.0, 1.0]
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.0, 10.0, 10.0]
[collimator]
preset = "ge-hegp"
mode = "monte_carlo"
material = "pb_sb2"
[detector]
crystal = "nai"
thickness_cm = 1.588
half_length_x_cm = 25.0
distance_cm = 25.0
cover_material = "al"
cover_thickness_cm = 0.2
simulate_xrays = true
[orbit]
spect_mode = true
num_projections = 2
radii_cm = [22.0, 28.0]
[scoring]
matrix_i = 64
matrix_j = 64
pixel_size_cm = 0.44
num_energy_channels = 1024
kev_per_channel = 1.0
energy_window_low_kev = 328.0
energy_window_high_kev = 400.0
"""
        )
        mc_cpu = run_simind_rs(mc_toml, tmp_dir / "mc_cpu", gpu=False)
        mc_gpu = run_simind_rs(mc_toml, tmp_dir / "mc_gpu", gpu=True)
        rel_mc = abs(mc_gpu["sensitivity_cps_mbq"] - mc_cpu["sensitivity_cps_mbq"]) / mc_cpu["sensitivity_cps_mbq"]
        v.check(
            "I-131 MC Collimator + Cover + Non-Circ Orbit",
            rel_mc < 0.04 and abs(mc_gpu["efficiency_ewindow"] - mc_cpu["efficiency_ewindow"]) < 0.005,
            f"CPU={mc_cpu['sensitivity_cps_mbq']:.2f} vs GPU={mc_gpu['sensitivity_cps_mbq']:.2f} ({rel_mc*100:.2f}%), EffEwin={mc_cpu['efficiency_ewindow']:.4f}/{mc_gpu['efficiency_ewindow']:.4f}",
        )

    # Optional visual report
    if args.plots is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
        # Panel 1: Full Energy Spectrum
        e, f_s, c_s, g_s = plot_data["spectrum"]
        ax = axes[0, 0]
        ax.semilogy(e, np.maximum(f_s, 1e-5), "k-", lw=1.8, label="Fortran SIMIND V8.0")
        ax.semilogy(e, np.maximum(c_s, 1e-5), "C0--", lw=1.4, label="simind-rs (CPU)")
        ax.semilogy(e, np.maximum(g_s, 1e-5), "C1:", lw=1.6, label="simind-rs (GPU)")
        ax.set_xlim(10, 175)
        ax.set_ylim(1e-3, 3.0)
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel("Counts / (s·MBq·bin)")
        ax.set_title("1. 512-Channel Energy Spectrum Parity")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 2: PSF Line Profile
        c_p, g_p = plot_data["profile"]
        xs = (np.arange(len(c_p)) - len(c_p) / 2.0 + 0.5) * 0.44
        ax = axes[0, 1]
        ax.semilogy(xs, np.maximum(c_p, 1e-5), "C0-", lw=1.6, label="simind-rs (CPU)")
        ax.semilogy(xs, np.maximum(g_p, 1e-5), "C1--", lw=1.4, label="simind-rs (GPU)")
        ax.set_xlabel("Lateral Position (cm)")
        ax.set_ylabel("Counts")
        ax.set_title("2. 1D PSF Profile & Scatter Tails (CPU vs GPU)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 3: NEMA Spatial Resolution
        dists, meas, theo = plot_data["nema"]
        ax = axes[1, 0]
        ax.plot(dists, meas, "o-", lw=1.8, label="simind-rs (GPU)")
        ax.plot(dists, theo, "s--", lw=1.4, label="Analytical NEMA R_sys(z)")
        ax.set_xlabel("Source-to-Detector Distance z (cm)")
        ax.set_ylabel("PSF FWHM (cm)")
        ax.set_title("3. NEMA NU 1 Spatial Resolution vs. Distance")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 4: MC 1/sqrt(N) Convergence
        ns, ses = plot_data["conv"]
        ax = axes[1, 1]
        ax.loglog(ns, ses, "o-", lw=1.8, label="Measured pixel StdError")
        ideal = [ses[0] * math.sqrt(ns[0] / n) for n in ns]
        ax.loglog(ns, ideal, "k--", lw=1.2, label="Ideal 1/sqrt(N)")
        ax.set_xlabel("Histories N")
        ax.set_ylabel("Center Pixel Std Error")
        ax.set_title("4. Monte Carlo 1/sqrt(N) Variance Convergence")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)

        fig.suptitle("simind-rs Scientific Validation & Fortran SIMIND V8.0 Parity Report", fontsize=13, fontweight="bold")
        fig.tight_layout()
        args.plots.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plots, dpi=150)
        print(f"\nSaved validation plots to: {args.plots}")

    n_pass = sum(1 for _, ok, _ in v.results if ok)
    n_tot = len(v.results)
    print(f"\n=== SUMMARY: {n_pass} / {n_tot} validation checks PASSED ===")
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    sys.exit(main())
