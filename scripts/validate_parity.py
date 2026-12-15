#!/usr/bin/env python3
"""
Complete Scientific Validation & Parity Suite for `simind-rs` (CPU 1T, CPU MT, GPU)
vs. Fortran SIMIND V8.0 across EVERY metric reported in `simind.res` + `simind.spe`,
plus NEMA NU 1 resolution, Beer-Lambert attenuation, 1/sqrt(N) MC convergence, and
high-energy I-131 MC collimator + cover + non-circular orbit cross-checks.

Usage:
    python3 scripts/validate_parity.py [--plots output/validation_report.png]
"""

import argparse
import csv
import gzip
import json
import math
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
        "acceptance_angle_deg": r"AcceptanceAngle\.*:\s*([0-9.eE+-]+)",
        "sensitivity_cps_mbq": r"Sensitivity Cps/MBq:\s*([0-9.eE+-]+)",
        "sensitivity_cpm_uci": r"Sensitivity Cpm/uCi:\s*([0-9.eE+-]+)",
        "efficiency_spectrum": r"Efficiency spectrum:\s*([0-9.eE+-]+)",
        "efficiency_ewindow": r"Efficiency E-window:\s*([0-9.eE+-]+)",
        "scatter_to_primary": r"Scatter/Primary\.*:\s*([0-9.eE+-]+)",
        "scatter_to_total": r"Scatter/Total\.*:\s*([0-9.eE+-]+)",
        "scatter_ord1": r"Scatter order 1\.*:\s*([0-9.eE+-]+)",
        "scatter_ord2": r"Scatter order 2\.*:\s*([0-9.eE+-]+)",
        "scatter_ord3": r"Scatter order 3\.*:\s*([0-9.eE+-]+)",
        "count_rate_spectrum": r"CountRate spectrum\.:\s*([0-9.eE+-]+)",
        "count_rate_ewindow": r"CountRate E-Window\.:\s*([0-9.eE+-]+)",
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
        left = float(peak_idx)
        for i in range(peak_idx, 0, -1):
            if profile[i - 1] <= thr <= profile[i]:
                denom = max(profile[i] - profile[i - 1], 1e-30)
                left = (i - 1) + (thr - profile[i - 1]) / denom
                break
        right = float(peak_idx)
        for i in range(peak_idx, len(profile) - 1):
            if profile[i] >= thr >= profile[i + 1]:
                denom = max(profile[i] - profile[i + 1], 1e-30)
                right = i + (profile[i] - thr) / denom
                break
        return (right - left) * dx

    return width_at(0.5), width_at(0.1)


def run_simind_rs(
    toml_path: Path,
    out_dir: Path,
    gpu: bool = False,
    threads: int | None = None,
    histories: int | None = None,
) -> dict:
    cmd = [str(BIN_RELEASE), str(toml_path), "-o", str(out_dir)]
    if gpu:
        cmd.append("--gpu")
    if threads is not None:
        cmd.extend(["-j", str(threads)])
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
        print(f"  [{status}] {name:<48} {detail}")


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
        # 1. Head-to-Head vs. Fortran SIMIND V8.0 across ALL 3 modes (CPU 1T, CPU MT, GPU)
        #    and EVERY scalar + spectral + projection measure from simind.res
        # =====================================================================
        print("\n=== 1. Full Metric Matrix vs. Fortran SIMIND V8.0 (CPU 1T, CPU MT, GPU) ===")
        f_res = read_fortran_res(FORTRAN_RES)
        f_e, f_spe = read_fortran_spe(FORTRAN_SPE)
        f_peak_fwhm, _ = measure_fwhm_1d(f_spe[240:320], 0.5)

        modes = [
            ("CPU 1T", dict(gpu=False, threads=1, histories=10_000_000)),
            ("CPU MT", dict(gpu=False, threads=None, histories=10_000_000)),
            ("GPU", dict(gpu=True, threads=None, histories=50_000_000)),
        ]
        mode_runs: dict[str, tuple[dict, np.ndarray, np.ndarray, np.ndarray]] = {}

        for label, kw in modes:
            out_d = tmp_dir / f"bench_{label.lower().replace(' ', '_')}"
            s = run_simind_rs(EXAMPLE_TOML, out_d, **kw)
            r_e, r_spe = read_rust_spectrum(out_d / "spectrum.csv")
            r_proj = read_nifti_gz(out_d / "projections.nii.gz")[0]
            mode_runs[label] = (s, r_e, r_spe, r_proj)

            # Check EVERY metric printed in Fortran simind.res
            checks = [
                ("AcceptanceAngle (deg)", s["acceptance_angle_deg"], f_res["acceptance_angle_deg"], 1e-4, True),
                ("Sensitivity (cps/MBq)", s["sensitivity_cps_mbq"], f_res["sensitivity_cps_mbq"], 0.01, True),
                ("Sensitivity (cpm/uCi)", s["sensitivity_cpm_uci"], f_res["sensitivity_cpm_uci"], 0.01, True),
                ("CountRate E-Window", s["count_rate_ewindow"], f_res["count_rate_ewindow"], 0.01, True),
                ("CountRate spectrum", s["count_rate_spectrum"], f_res["count_rate_spectrum"], 0.02, True),
                ("Efficiency spectrum", s["efficiency_spectrum"], f_res["efficiency_spectrum"], 0.005, False),
                ("Efficiency E-window", s["efficiency_ewindow"], f_res["efficiency_ewindow"], 0.01, False),
                ("MaxValue spectrum", s["max_value_spectrum"], f_res["max_value_spectrum"], 0.01, True),
                ("MaxValue projection", s["max_value_projection"], f_res["max_value_projection"], 0.02, True),
                ("Scatter/Primary", s["scatter_to_primary"], f_res["scatter_to_primary"], 0.02, True),
                ("Scatter/Total", s["scatter_to_total"], f_res["scatter_to_total"], 0.02, True),
                ("Scatter order 1 (%)", s["scatter_order_pct"][0], f_res["scatter_ord1"], 1.5, False),
                ("Scatter order 2 (%)", s["scatter_order_pct"][1], f_res["scatter_ord2"], 1.5, False),
                ("Scatter order 3 (%)", s["scatter_order_pct"][2], f_res["scatter_ord3"], 0.5, False),
            ]
            print(f"  -- Mode: {label} ({s['elapsed_secs']:.3f} s) --")
            for m_name, got, ref, tol, is_rel in checks:
                if is_rel:
                    err = abs(got - ref) / max(abs(ref), 1e-30)
                    v.check(f"{label} {m_name}", err < tol, f"{got:.4f} vs {ref:.4f} ({err*100:.2f}%)")
                else:
                    err = abs(got - ref)
                    v.check(f"{label} {m_name}", err < tol, f"{got:.4f} vs {ref:.4f} (Δ={err:.4f})")

            mask_full = (r_e >= 20.0) & (r_e <= 160.0)
            rel_l2 = float(np.linalg.norm(r_spe[mask_full] - f_spe[mask_full]) / np.linalg.norm(f_spe[mask_full]))
            r_peak_fwhm, _ = measure_fwhm_1d(r_spe[240:320], 0.5)
            v.check(
                f"{label} 512-ch Spectrum L2 (20-160keV)",
                rel_l2 < 0.03 and abs(r_peak_fwhm - f_peak_fwhm) < 0.2,
                f"rel_L2={rel_l2*100:.2f}%, peak_FWHM={r_peak_fwhm:.2f} vs {f_peak_fwhm:.2f} keV",
            )

        # Cross-mode 2D projection agreement: CPU 1T vs CPU MT vs GPU
        p_1t = mode_runs["CPU 1T"][3]
        p_mt = mode_runs["CPU MT"][3]
        p_gpu = mode_runs["GPU"][3]
        l2_1t_mt = float(np.linalg.norm(p_mt - p_1t) / np.linalg.norm(p_1t))
        l2_mt_gpu = float(np.linalg.norm(p_gpu - p_mt) / np.linalg.norm(p_mt))
        fwhm_1t, fwtm_1t = measure_fwhm_1d(p_1t[31:33, :].mean(axis=0), 0.44)
        fwhm_mt, fwtm_mt = measure_fwhm_1d(p_mt[31:33, :].mean(axis=0), 0.44)
        fwhm_gpu, fwtm_gpu = measure_fwhm_1d(p_gpu[31:33, :].mean(axis=0), 0.44)
        v.check(
            "Cross-Mode 2D Projection L2 (1T vs MT vs GPU)",
            l2_1t_mt < 0.015 and l2_mt_gpu < 0.015,
            f"1T↔MT={l2_1t_mt*100:.2f}%, MT↔GPU={l2_mt_gpu*100:.2f}%",
        )
        v.check(
            "Cross-Mode PSF FWHM/FWTM (1T / MT / GPU)",
            abs(fwhm_1t - fwhm_gpu) < 0.05 and abs(fwhm_mt - fwhm_gpu) < 0.05,
            f"FWHM={fwhm_1t:.3f}/{fwhm_mt:.3f}/{fwhm_gpu:.3f} cm, FWTM={fwtm_1t:.3f}/{fwtm_mt:.3f}/{fwtm_gpu:.3f} cm",
        )
        plot_data["spectrum"] = (mode_runs["CPU MT"][1], f_spe, mode_runs["CPU MT"][2], mode_runs["GPU"][2])
        plot_data["profile"] = (p_mt[31:33, :].mean(axis=0), p_gpu[31:33, :].mean(axis=0))

        # =====================================================================
        # 2. Analytical Physics Law: NEMA Spatial Resolution FWHM(z) in Air
        # =====================================================================
        print("\n=== 2. NEMA NU 1 Spatial Resolution vs. Distance in Air (GE-LEGP) ===")
        fwhm_measured, fwhm_theory = [], []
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
            meas_fwhm, _ = measure_fwhm_1d(img[63:65, :].mean(axis=0), 0.15)
            # Crystal face sits at dist + L(4.1) + mean NaI depth(0.35)
            d_eff = 0.28868
            r_col = 2.0 * 0.4040 * (d_eff / 4.1) * (dist + 4.1 + 0.35)
            r_sys = math.hypot(0.34, r_col)
            fwhm_measured.append(meas_fwhm)
            fwhm_theory.append(r_sys)
            rel_err = abs(meas_fwhm - r_sys) / r_sys
            v.check(
                f"NEMA Air PSF FWHM at b={dist:.0f} cm",
                rel_err < 0.08,
                f"measured={meas_fwhm:.3f} cm vs analytical={r_sys:.3f} cm ({rel_err*100:.1f}%)",
            )
        v.check(
            "NEMA FWHM increases monotonically with b",
            fwhm_measured[0] < fwhm_measured[1] < fwhm_measured[2],
            f"{fwhm_measured[0]:.3f} < {fwhm_measured[1]:.3f} < {fwhm_measured[2]:.3f} cm",
        )
        plot_data["nema"] = (distances, fwhm_measured, fwhm_theory)

        # =====================================================================
        # 3. Beer-Lambert Exponential Attenuation Law (e^{-mu * x})
        # =====================================================================
        print("\n=== 3. Beer-Lambert Primary Attenuation Law (Water Slab) ===")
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

        mu_fit = -math.log(rates[2] / rates[0]) / (depths[2] - depths[0])
        mu_nist = 0.1538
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
        se_vals, sens_vals = [], []
        for n_hist in ns:
            t_path = tmp_dir / f"conv_{n_hist}.toml"
            t_path.write_text(EXAMPLE_TOML.read_text() + "\nstd_error = true\n")
            out_d = tmp_dir / f"conv_out_{n_hist}"
            s = run_simind_rs(t_path, out_d, gpu=False, histories=n_hist)
            se_img = read_nifti_gz(out_d / "std_error.nii.gz")[0]
            se_vals.append(float(se_img[30:34, 30:34].mean()))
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
        # 5. High-Energy I-131 MC Collimator + Cover + Non-Circular Orbit (CPU 1T vs MT vs GPU)
        # =====================================================================
        print("\n=== 5. High-Energy I-131 MC Collimator + Cover + Non-Circular Orbit ===")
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
        mc_1t = run_simind_rs(mc_toml, tmp_dir / "mc_1t", gpu=False, threads=1)
        mc_mt = run_simind_rs(mc_toml, tmp_dir / "mc_mt", gpu=False)
        mc_gpu = run_simind_rs(mc_toml, tmp_dir / "mc_gpu", gpu=True)
        rel_1t_mt = abs(mc_mt["sensitivity_cps_mbq"] - mc_1t["sensitivity_cps_mbq"]) / mc_1t["sensitivity_cps_mbq"]
        rel_mt_gpu = abs(mc_gpu["sensitivity_cps_mbq"] - mc_mt["sensitivity_cps_mbq"]) / mc_mt["sensitivity_cps_mbq"]
        v.check(
            "I-131 MC+Cover+NonCirc (1T vs MT vs GPU)",
            rel_1t_mt < 0.04 and rel_mt_gpu < 0.04,
            f"1T={mc_1t['sensitivity_cps_mbq']:.2f}, MT={mc_mt['sensitivity_cps_mbq']:.2f}, GPU={mc_gpu['sensitivity_cps_mbq']:.2f}",
        )

    if args.plots is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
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

        dists, meas, theo = plot_data["nema"]
        ax = axes[1, 0]
        ax.plot(dists, meas, "o-", lw=1.8, label="simind-rs (GPU)")
        ax.plot(dists, theo, "s--", lw=1.4, label="Analytical NEMA R_sys(b)")
        ax.set_xlabel("Source-to-Collimator Distance b (cm)")
        ax.set_ylabel("PSF FWHM (cm)")
        ax.set_title("3. NEMA NU 1 Spatial Resolution vs. Distance")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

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

        fig.suptitle("simind-rs Full Parity Report (CPU 1T, CPU MT, GPU vs. Fortran SIMIND V8.0)", fontsize=13, fontweight="bold")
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
