# `simind-rs` Configuration & Data Formats Reference

`simind-rs` uses a clean **4-format** data model with zero external environment variables required:

| File / Artifact | Format | Role |
|---|---|---|
| `sim.toml` | TOML | Complete simulation specification (geometry, source, collimator, detector, orbit, scoring). |
| `data/physics.pack` | Gzip + Postcard | Embedded reference database (90 materials, 223 isotopes, 113 collimator presets, 8 CT units). |
| `*.nii` / `*.nii.gz` (+ optional `.mhd`) | NIfTI-1 / MetaImage | Self-describing 3D voxel phantoms, voxel activity sources, and projection volumes. |
| `summary.json`, `spectrum.csv`, `listmode.csv` | JSON / CSV | Structured run metrics, pulse-height energy spectrum, and event-by-event list-mode output. |

---

## 1. CLI Usage

```bash
simind-rs <INPUT_TOML> [OPTIONS]
```

| Flag | Short | Type | Default | Description |
|---|---|---|---|---|
| `<INPUT_TOML>` | — | `PathBuf` | *(required)* | Path to the simulation specification (`sim.toml`). |
| `--output <DIR>` | `-o` | `PathBuf` | `output` | Output directory (created automatically). Writes `summary.json`, `spectrum.csv`, and `projections.nii.gz`. |
| `--physics-pack <FILE>` | — | `PathBuf` | *(embedded)* | Optional external `physics.pack` file overriding the built-in embedded database. |
| `--threads <N>` | `-j` | `usize` | `0` | Number of worker threads (`0` = all logical CPU cores via `rayon`). |
| `--seed <U64>` | — | `u64` | `[simulation].seed` | Override the master PRNG seed (`xoshiro256++`). |
| `--histories <N>` | `-n` | `u64` | `[simulation].histories` | Override total photon histories per projection. |
| `--mhd` | — | `bool` | `false` | Also export ITK MetaImage (`projections.mhd` + `projections.raw`). |
| `--gpu` | — | `bool` | `false` | Execute on the GPU via `wgpu` (Vulkan / Metal / DX12), including native GPU 4D `extra_windows`, `penetrate`, `std_error`, and analytical `pileup_dead_time_us` scoring (falls back automatically to multi-core CPU for CPU-only modes such as `listmode`, `czt`, `pileup_pulse_summing`, `collim_forced_sigma_pix`, `pix_spectra`, `luke_num_bins`, or specialized pinhole/Jaszczak geometries). |

---

## 2. `sim.toml` Complete Reference

Every section and field in `sim.toml` is optional — omitted fields fall back to their documented defaults. Schema validation is strict (`#[serde(deny_unknown_fields)]` across all sections, `spheres`, `energy_res_model`, and `extra_windows`), so unknown or misspelled keys fail fast at parse time instead of being silently ignored.

### `[simulation]` — Global Transport Controls

| Field | Type | Default | Description |
|---|---|---|---|
| `histories` | `u64` | `1_000_000` | Number of primary photon histories simulated **per projection**. |
| `seed` | `u64` | `42` | Master seed for deterministic `xoshiro256++` chunk substreams. |
| `max_scatter_orders` | `u32` | `3` | Maximum photon scatter orders tracked inside the phantom (`0` disables scatter). |
| `cutoff_kev` | `f64` | `0.0` | Phantom scatter low-energy cutoff in keV (`0.0` tracks up to `max_scatter_orders`; non-zero switches default max scatter orders to `10`, filters out isotope decay lines `<= cutoff_kev` while preserving total decay yield normalization, and never force-absorbs crystal or collimator K-X-rays; negative values resolve as `lowest_window_kev - abs(cutoff_kev)`). |
| `linear_theta_sampling` | `bool` | `true` | If `true`, samples forced-detection polar angle $\theta$ linearly in $[0, \theta_{\max}]$ with weight $\frac{1}{2}\theta_{\max}\sin\theta$; if `false`, samples $\cos\theta$ uniformly in solid angle. |
| `simulate_phantom_scatter` | `bool` | `true` | Master toggle for phantom Compton/Rayleigh scattering. |
| `fortran_v8_compat` | `bool` | `false` | Opt-in legacy Fortran SIMIND V8.0 binary compatibility mode (`false` uses physically exact phantom and PMT scatter functions $S(x,Z)$, unit-normalized continuous Rayleigh phase functions, square-grid unshifted circular-hole area, and immediate post-Compton cutoff termination; `true` reproduces upstream Fortran V8.0's 31-bin `w_scattering_` $\sin(0)=0$ Rayleigh table, `IMAT=3` crystal table lookup on multi-order analog continuation, `hole_shape_` hexagonal close-packed unit-cell area on circular-hole presets, and `MAIN__` pre-Compton cutoff loop termination for exact V8.0 oracle benchmarking). |

---

### `[source]` — Radiation Source & Isotope

| Field | Type | Default | Description |
|---|---|---|---|
| `kind` | `string` | `"point"` | Source geometry (strictly validated): `"point"`, `"ellipsoid"`, `"box"`, `"horizontal_cylinder"` (axis along X), `"vertical_cylinder"` (axis along Z), `"voxel"`, `"jaszczak"`, `"myocardium"`, or `"transmission"` (camera-mounted gantry-frame sheet/line source). |
| `energy_kev` | `f64` | `140.0` | Monoenergetic emission energy in keV (used when `isotope` is omitted, or to set the beam energy when `kind = "transmission"`). |
| `isotope` | `string?` | *(none)* | Optional isotope name resolved from `physics.pack` (case-insensitive, e.g. `"tc99m"`, `"i131"`, `"i123"`, `"in111"`, `"lu177"`). When set, energies and total decay yield are sampled from the `.isd` table, negative percentage energy windows center on the primary emission peak, and `energy_resolution_fwhm_pct` remains calibrated at `140.5 keV` (`reaini_`). |
| `activity_mbq` | `f64` | `1.0` | Total source activity in MBq (used to normalize count rates and sensitivity in `cps/MBq`). |
| `photons_per_decay` | `f64` | `1.0` | Photon emission yield per decay ($\gamma$, e.g. `0.879` for Tc-99m 140 keV). Overridden automatically when `isotope` is set. |
| `half_dims_cm` | `[f64; 3]` | `[0.0, 0.0, 0.0]` | Half-dimensions `[hx, hy, hz]` in cm for analytical extended sources (`ellipsoid`, `box`, cylinders). |
| `position_cm` | `[f64; 3]` | `[0.0, 0.0, 0.0]` | Source center translation `[x, y, z]` in cm in the phantom frame. |
| `file` | `string?` | *(none)* | Path to a 3D NIfTI activity volume (`.nii` / `.nii.gz`), resolved relative to `sim.toml`. Required when `kind = "voxel"`. |
| `spheres` | `Array<Table>` | `[]` | Jaszczak spheres (`{ center_cm, radii_cm, activity_rel }`) when `kind = "jaszczak"`. |
| `myocard_wall_thickness_cm` | `f64` | `1.0` | Left-ventricle wall thickness (cm) when `kind = "myocardium"`. |
| `myocard_defect_deg` | `[f64; 2]?` | *(none)* | Optional perfusion defect wedge `[phi_min_deg, phi_max_deg]` when `kind = "myocardium"`. |
| `cone_angle_deg` | `f64?` | *(none)* | Optional explicit forced-detection emission half-cone angle in degrees (`(0.0, 90.0]`, mapping to SIMIND Index 19 `= -deg`) for wide-angle Monte Carlo septal-penetration runs. |

---

### `[phantom]` — Attenuating Medium

| Field | Type | Default | Description |
|---|---|---|---|
| `kind` | `string` | `"horizontal_cylinder"` | Phantom geometry: `"horizontal_cylinder"` (axis along X), `"vertical_cylinder"` (axis along Z), `"ellipsoid"`, `"box"` (or `"rectangular_box"`), or `"voxel"`. |
| `material` | `string` | `"h2o"` | Primary phantom material from `physics.pack` (e.g. `"h2o"`, `"tissue"`, `"air"`). |
| `secondary_material` | `string?` | *(none)* | Optional high-density material (e.g. `"bone"`) used in voxel phantoms wherever voxel density exceeds `1.17 g/cm^3`. |
| `half_dims_cm` | `[f64; 3]` | `[8.32, 11.0, 11.0]` | Half-dimensions `[hx, hy, hz]` in cm for analytical phantoms. |
| `file` | `string?` | *(none)* | Path to a 3D NIfTI density volume (`.nii` / `.nii.gz`, values in `g/cm^3`), resolved relative to `sim.toml`. Required when `kind = "voxel"`. |

---

### `[collimator]` — Collimator Geometry & Transport Mode

| Field | Type | Default | Description |
|---|---|---|---|
| `preset` | `string?` | `"ge-legp"` | Collimator preset code from `physics.pack` (case-insensitive, e.g. `"ge-legp"`, `"ge-lehr"`, `"ge-megp"`, `"ge-hegp"`, or `"none"` to disable preset geometry). Populates hole size, septa, length, and hole shape; any explicit field below overrides the preset. |
| `mode` | `string` | `"analytical"` | Transport model (strictly validated): `"analytical"`, `"monte_carlo"` (Woodcock septa + penetration + K-X-rays), `"dual"` (Anger oblique-chord energy cutoff), `"pinhole"`, `"fan_beam"`, `"converging"`, `"diverging"`, `"slit_slat"`, or `"none"`. |
| `material` | `string` | `"pb_sb2"` | Septal material from `physics.pack` (used in `"monte_carlo"` and `"dual"` modes, e.g. `"pb_sb2"`, `"pb"`, `"w"`). |
| `gap_cm` | `f64` | `0.0` | Air gap between collimator exit face and crystal entrance face (cm). |
| `hole_x_cm` | `f64?` | *(from preset)* | Hole diameter / flat-to-flat size in X (cm). |
| `hole_y_cm` | `f64?` | *(from preset)* | Hole diameter / vertex-to-vertex size in Y (cm). |
| `septa_x_cm` | `f64?` | *(from preset)* | Septal wall thickness in X (cm). |
| `septa_y_cm` | `f64?` | *(from preset)* | Septal wall thickness in Y (cm). |
| `shift_x_cm` | `f64?` | *(from preset)* | Lattice half-pitch shift in X (cm). |
| `shift_y_cm` | `f64?` | *(from preset)* | Lattice half-pitch shift in Y (cm). |
| `thickness_cm` | `f64?` | *(from preset)* | Collimator bore length $L$ along Z (cm). |
| `hole_shape` | `string?` | *(from preset)* | Hole cross-section: `"circular"`, `"square"`, `"hexagonal"`, or `"hexagonal_rotated"`. |
| `focal_length_cm` | `f64` | `20.0` | Focal length (cm) for `pinhole` (aperture-to-detector) or `fan_beam` collimators. |
| `aperture_radius_cm` | `f64` | `0.25` | Pinhole aperture radius (cm) when `mode = "pinhole"`. |
| `half_cone_deg` | `f64` | `30.0` | Pinhole acceptance half-cone angle (degrees) when `mode = "pinhole"`. |
| `pinhole_penetration` | `bool` | `false` | Enable exact 3D Metzler oblique double-cone knife-edge attenuation for `mode = "pinhole"` (and oblique double-wedge knife-edge attenuation for `mode = "slit_slat"`), flagging attenuated edge rays with `collimator_flag = 1`. |
| `slit_width_cm`, `slat_height_cm`, `slat_gap_cm`, `slat_septa_cm` | `f64` | `0.3`, `3.0`, `0.2`, `0.05` | Slit-slat geometry (cm) when `mode = "slit_slat"`. |
| `random_movement` | `bool` | `true` | Randomize parallel-hole Monte Carlo collimator lattice phase uniformly over one periodic unit cell per entering photon (`collim_1_` Index 59), eliminating fixed septal-crossing shadows and Moiré artifacts on CPU and GPU. |

---

### `[detector]` — Scintillation Crystal, Cover & Backscatter

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | `string` | `"scintillation"` | Detector physics model: `"scintillation"` (NaI/BGO/LaBr3) or `"czt"` (solid-state CZT with Hecht charge trapping & anode pixel pitch). |
| `crystal` | `string` | `"nai"` | Crystal material from `physics.pack` (e.g. `"nai"`, `"bgo"`, `"labr3"`, `"cdte"`, `"czt"`). |
| `thickness_cm` | `f64` | `0.953` | Crystal thickness along Z (cm). |
| `half_length_x_cm` | `f64` | `25.0` | Half-length along X (cm), or crystal radius when `half_width_y_cm == 0.0`. |
| `half_width_y_cm` | `f64` | `0.0` | Half-width along Y (cm). Set to `0.0` for a circular detector of radius `half_length_x_cm`. |
| `distance_cm` | `f64` | `25.0` | Distance from phantom origin `(0, 0, 0)` to the collimator entrance face along `+Z` (cm), matching SIMIND Index 12 (crystal front face sits at `distance_cm + collimator.thickness_cm + collimator.gap_cm`, or `distance_cm` when `collimator.mode = "none"`). |
| `cover_material` | `string?` | *(none)* | Optional entrance cover material (e.g. `"al"`). Active when set and `cover_thickness_cm > 0.0`. |
| `cover_thickness_cm` | `f64` | `0.0` | Protective cover thickness in front of the crystal (cm). |
| `backscatter_material` | `string?` | `"pmt"` | Backscatter compartment material behind the crystal (e.g. `"pmt"`, `"pyrex"`). |
| `backscatter_thickness_cm` | `f64` | `10.0` | Backscatter slab thickness along `+Z` behind the crystal (cm). |
| `simulate_backscatter` | `bool` | `true` | Enable photon transport through the backscatter compartment. |
| `simulate_xrays` | `bool` | `false` | Enable characteristic K-shell fluorescence X-ray emission in the crystal. |
| `simulate_resolution` | `bool` | `true` | Apply Gaussian energy resolution and intrinsic spatial resolution blurring. |
| `forced_interaction` | `bool` | `false` | Force the photon's first interaction to occur inside the crystal (variance reduction). |
| `energy_resolution_fwhm_pct` | `f64` | `8.8` | Energy resolution FWHM (%) at `140.5 keV` in isotope mode or `abs(energy_kev)` in monoenergetic mode (used when `energy_res_model.model_id == 0`). |
| `intrinsic_spatial_fwhm_cm` | `f64` | `0.34` | Intrinsic 2D spatial resolution FWHM on the crystal face (cm). |
| `czt_pixel_pitch_cm` | `f64` | `0.246` | Solid-state CZT anode pixel pitch in cm (used when `model = "czt"`). |
| `czt_electron_mpath_cm` | `f64` | `5.0` | CZT electron mean drift length $\lambda_e = \mu_e \tau_e E$ in cm for Hecht charge-induction modeling (`model = "czt"`). |
| `czt_hole_mpath_cm` | `f64` | `0.5` | CZT hole mean drift length $\lambda_h = \mu_h \tau_h E$ in cm for Hecht tailing (`model = "czt"`). |
| `czt_fwhm_electronic_kev` | `f64` | `3.0` | CZT baseline electronic readout noise FWHM in keV, combined in quadrature with Fano carrier-generation variance when `simulate_resolution = true` (`model = "czt"`). |
| `czt_cloud_sigma_cm` | `f64` | `0.0` | Lateral 2D Gaussian electron-cloud radius $\sigma$ in cm (`0.0` = point charge) for 3D CIE Gauss-Hermite averaging and separable `erf` inter-pixel charge sharing across adjacent anode pads (`model = "czt"`). |
| `czt_multi_pixel` | `bool` | `false` | When `true` (`model = "czt"`), reads out each triggered anode pad independently (with noise-floor ASIC discrimination, capturing multi-site Compton/K-X-ray splits and inter-pixel charge-sharing loss) instead of snapping the energy-weighted centroid to a single pixel. |

#### `[detector.energy_res_model]` (Optional Parametric Energy Resolution)

| Field | Type | Default | Description |
|---|---|---|---|
| `model_id` | `i32` | `0` | `0`: $\text{FWHM}(E) = (\text{pct}/100)\sqrt{E \cdot E_{\text{ref}}}$; `1`: $a + b\sqrt{E+c}$; `2`: $a + b\sqrt{E + cE^2}$; `3`: $a + b e^{cE}$; `4`: $a + bE$; `5`: $a + bE + cE^2$. |
| `a`, `b`, `c` | `f64` | `0.0` | Parametric coefficients (keV units) for models `1..=5`. |

---

### `[orbit]` — SPECT Camera Rotation

| Field | Type | Default | Description |
|---|---|---|---|
| `spect_mode` | `bool` | `false` | `false`: single static planar projection at `start_angle_deg`; `true`: multi-projection SPECT orbit. |
| `num_projections` | `usize` | `1` | Number of angular projections around the X axis. |
| `start_angle_deg` | `f64` | `0.0` | Initial camera angle in degrees. |
| `rotation_mode` | `i32` | `0` | `0`: 360° CCW; `1`: 360° CW; `2`: 180° CCW; `3`: 180° CW. |
| `radii_cm` | `Vec<f64>?` | *(none)* | Optional per-projection radius of rotation (cm) for non-circular body-contouring SPECT orbits (supported on both CPU and GPU). |

---

### `[scoring]` — Image Matrix, Spectrum & Energy Windows

| Field | Type | Default | Description |
|---|---|---|---|
| `matrix_i` | `usize` | `64` | Projection image width in pixels (X axis). |
| `matrix_j` | `usize` | `64` | Projection image height in pixels (Y axis). |
| `pixel_size_cm` | `f64` | `0.44` | Projection pixel pitch (cm). |
| `num_energy_channels` | `usize` | `512` | Number of bins in `spectrum.csv`. |
| `kev_per_channel` | `f64` | `0.5` | Energy bin width in keV/channel. |
| `energy_window_low_kev` | `f64` | `126.0` | Primary photopeak window lower bound (keV). |
| `energy_window_high_kev` | `f64` | `154.0` | Primary photopeak window upper bound (keV). |
| `extra_windows` | `Array<Table>` | `[]` | Optional list of additional energy windows (`{ lower_kev, upper_kev, scatter_flag }`) for 4D multi-window SPECT scatter scoring. Each window writes 3D `(num_projections, matrix_j, matrix_i)` volumes `window_N_total.nii.gz` and `window_N_scatter.nii.gz` (plus `window_N_primary.nii.gz` when `scatter_flag > 0`). |
| `listmode` | `bool` | `false` | Stream event-by-event list-mode detections directly to `listmode.csv` in bounded-memory deterministic wave chunks (CPU). |
| `listmode_full_spectrum` | `bool` | `false` | When `listmode = true`, record events across the full energy spectrum instead of gating inside `[energy_window_low_kev, energy_window_high_kev]`. |
| `std_error` | `bool` | `false` | Write pixel-wise Monte Carlo standard error volume (`std_error.nii.gz`, preserving exact within-history multi-branch pixel covariance on CPU and supported natively on `--gpu`). |
| `penetrate` | `bool` | `false` | Write geometric / septal-penetration / septal-scatter split volumes (`penetrate_geom.nii.gz`, `penetrate_pen.nii.gz`, `penetrate_scat.nii.gz`, supported natively on both CPU and `--gpu`). |
| `pileup_dead_time_us` | `f64` | `0.0` | Paralyzable dead-time resolving time in microseconds (`> 0.0` reports dead-time survival fraction and writes `pileup_projections.nii.gz`). |
| `pileup_pulse_summing` | `bool` | `false` | When `pileup_dead_time_us > 0.0`, simulate coincident $m \ge 2$ multi-photon sum-energy peaks ($E_{\text{sum}} = \sum E_k$) and energy-weighted Anger centroid shifts via exact Knoll/Muller paralyzable burst renewal statistics, writing sum-shifted `pileup_projections.nii.gz` and `pileup_spectrum.csv` (CPU). |
| `collim_forced_sigma_pix` | `f64` | `0.0` | Optional zero-padded linear 2D FFT Gaussian collimator PSF blur $\sigma$ in pixels (`> 0.0` writes `collim_forced.nii.gz` without periodic wrap-around, CPU). |
| `pix_spectra` | `bool` | `false` | Record per-pixel pulse-height spectra cube (`pix_spectra.nii.gz` of shape `(num_energy_channels, matrix_j, matrix_i)`, CPU). |
| `luke_num_bins` | `usize` | `0` | Radial / MBP histogram bin count (`> 0` writes `luke_radial.csv` with bin width `pixel_size_cm`, CPU). |

---

## 3. Embedded Physics Database (`data/physics.pack`)

`simind-rs` compiles [`data/physics.pack`](../data/physics.pack) directly into the binary via `include_bytes!`. It contains:
- **90 materials** (0.5 keV cross-section grid 0–3023.5 keV, densities, K-shell fluorescence yields/energies, incoherent $S(x,Z)$ and coherent $F(x,Z)$ tables): e.g. `h2o`, `air`, `bone`, `tissue`, `lung`, `al`, `pb`, `pb_sb2`, `w`, `nai`, `bgo`, `labr3`, `cdte`, `czt`, `pmt`.
- **223 isotopes** (gamma & X-ray emission lines and abundances): e.g. `tc99m`, `i123`, `i131`, `in111`, `lu177`, `tl201`, `ga67`, `f18`.
- **113 collimator presets**: e.g. `ge-legp`, `ge-lehr`, `ge-megp`, `ge-hegp`, `si-lehr`, `ph-lehr`.
- **8 CT unit effective energy records**.

Pass `--physics-pack /path/to/custom.pack` on the CLI to override the embedded database without recompiling.

---

## 4. Voxel Input Conventions (NIfTI-1)

When `phantom.kind = "voxel"` or `source.kind = "voxel"`:
- Supported file types: uncompressed `.nii` and gzip-compressed `.nii.gz` (little-endian NIfTI-1, datatypes `u8`, `i16`, `f32`, `f64`, with `scl_slope` / `scl_inter` applied automatically and strict validation rejecting non-positive dimensions/spacings or `NaN`/`Inf` voxels).
- Voxel spacing is read from NIfTI `pixdim[1..=3]` (`[dx, dy, dz]` in mm) and mapped to SIMIND's `(nz, ny, nx)` volume axes (`(dz, dx, dy)` in **cm**) so anisotropic CT/SPECT volumes preserve exact physical dimensions along every axis.
- Volume center is placed at the phantom origin `(0, 0, 0)`.
- **Density volumes** (`phantom.file`): voxel values represent mass density in **`g/cm^3`** (e.g. `0.0` = air, `1.0` = water/soft tissue, `> 1.17` = `secondary_material` if configured).
- **Activity volumes** (`source.file`): non-negative relative emission weights (normalized automatically into a 3D CDF).

---

## 5. Output Files Specification

Running `simind-rs sim.toml -o out/` creates:

| File | Format | Contents |
|---|---|---|
| `out/summary.json` | JSON | Pretty-printed `SimulationSummary` (`total_histories`, `detector_hits`, `elapsed_secs`, `acceptance_angle_deg`, `sensitivity_cps_mbq`, `sensitivity_cpm_uci`, `efficiency_ewindow`, `efficiency_spectrum`, `scatter_to_primary`, `scatter_to_total`, `scatter_order_pct`, `count_rate_spectrum`, `count_rate_ewindow`, `max_value_spectrum`, `max_value_projection`, `rng_name`, `command_line`). |
| `out/spectrum.csv` | CSV | Columns: `channel,energy_kev,counts` (1 row per energy channel). |
| `out/projections.nii.gz` | NIfTI-1 (`f32`) | 3D projection stack `(num_projections, matrix_j, matrix_i)` with `pixdim` set to `pixel_size_cm * 10` mm. |
| `out/projections.mhd` + `.raw` | MetaImage | Written when `--mhd` is passed (compatible with ITK / SimpleITK / 3D Slicer / OpenGATE). |
| `out/window_N_{total,scatter,primary}.nii.gz` | NIfTI-1 (`f32`) | 3D `(num_projections, matrix_j, matrix_i)` volumes written for each entry in `[scoring].extra_windows` (`primary` written when `scatter_flag > 0`). |
| `out/std_error.nii.gz` | NIfTI-1 (`f32`) | Pixel-wise standard error $\sqrt{\sum_h (\sum_{b \in h} w_{h,b})^2}$ volume when `[scoring].std_error = true` (CPU & `--gpu`). |
| `out/penetrate_{geom,pen,scat}.nii.gz` | NIfTI-1 (`f32`) | Geometric, septal-penetration, and collimator-scatter projection components when `[scoring].penetrate = true` (CPU & `--gpu`). |
| `out/pileup_projections.nii.gz` | NIfTI-1 (`f32`) | Dead-time attenuated projections ($e^{-R\tau}$ scaling, or Anger sum-pulse shifted projections when `pileup_pulse_summing = true`) when `[scoring].pileup_dead_time_us > 0.0`. |
| `out/pileup_spectrum.csv` | CSV | Paralyzable dead-time + coincident $m \ge 2$ sum-peak pulse-height spectrum (`channel,energy_kev,counts`) when `pileup_dead_time_us > 0.0` and `pileup_pulse_summing = true` (CPU). |
| `out/listmode.csv` | CSV | Wave-streamed event-by-event detections (`x_cm,y_cm,energy_kev,weight,proj_index,scatter_order,collimator_flag,is_xray`) when `[scoring].listmode = true` (CPU). |
| `out/collim_forced.nii.gz` | NIfTI-1 (`f32`) | Zero-padded linear 2D FFT Gaussian PSF-convolved projections when `[scoring].collim_forced_sigma_pix > 0.0` (CPU). |
| `out/pix_spectra.nii.gz` | NIfTI-1 (`f32`) | Per-pixel energy spectra `(num_energy_channels, matrix_j, matrix_i)` when `[scoring].pix_spectra = true` (CPU). |
| `out/luke_radial.csv` | CSV | Radial counts histogram when `[scoring].luke_num_bins > 0` (CPU). |

---

## 6. Complete Example Configs

### Example A: Analytical Tc-99m Benchmark (see [`examples/simind.toml`](../examples/simind.toml))

```toml
[simulation]
histories = 10_000_000
seed = 42
max_scatter_orders = 3

[source]
kind = "point"
energy_kev = 140.0
activity_mbq = 1.0
photons_per_decay = 0.879

[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.32, 11.0, 11.0]

[collimator]
preset = "ge-legp"
mode = "analytical"

[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 25.0
backscatter_material = "pmt"
backscatter_thickness_cm = 10.0
energy_resolution_fwhm_pct = 8.8
intrinsic_spatial_fwhm_cm = 0.34

[scoring]
matrix_i = 64
matrix_j = 64
pixel_size_cm = 0.44
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
```

### Example B: Multi-Projection Clinical Voxel SPECT with Dual-Window Scatter

```toml
[simulation]
histories = 500_000
seed = 101
max_scatter_orders = 3

[source]
kind = "voxel"
isotope = "tc99m"
activity_mbq = 10.0
file = "phantoms/patient_activity.nii.gz"

[phantom]
kind = "voxel"
material = "h2o"
secondary_material = "bone"
file = "phantoms/patient_density.nii.gz"

[collimator]
preset = "ge-lehr"
mode = "analytical"

[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
half_width_y_cm = 20.0
distance_cm = 22.0
simulate_xrays = true

[orbit]
spect_mode = true
num_projections = 60
start_angle_deg = 0.0
rotation_mode = 0

[scoring]
matrix_i = 128
matrix_j = 128
pixel_size_cm = 0.44
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
extra_windows = [
    { lower_kev = 126.0, upper_kev = 154.0, scatter_flag = 0 },
    { lower_kev = 92.0,  upper_kev = 125.0, scatter_flag = 1 },
]
```

### Example C: High-Energy I-131 with Monte Carlo Collimator Penetration

```toml
[simulation]
histories = 2_000_000
max_scatter_orders = 3
cutoff_kev = 20.0

[source]
kind = "ellipsoid"
isotope = "i131"
activity_mbq = 5.0
half_dims_cm = [1.5, 1.5, 1.5]
position_cm = [0.0, 2.0, 0.0]

[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [10.0, 11.0, 11.0]

[collimator]
preset = "ge-hegp"
mode = "monte_carlo"
material = "pb_sb2"

[detector]
crystal = "nai"
thickness_cm = 1.588
half_length_x_cm = 25.0
half_width_y_cm = 20.0
distance_cm = 25.0
simulate_xrays = true

[scoring]
matrix_i = 64
matrix_j = 64
pixel_size_cm = 0.44
num_energy_channels = 1024
kev_per_channel = 1.0
energy_window_low_kev = 328.0
energy_window_high_kev = 400.0
```
