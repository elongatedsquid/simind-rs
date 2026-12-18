//! Live differential integration tests comparing `simind-rs` (CPU & GPU) directly against the
//! upstream Fortran SIMIND V8.0 reference binary (`/home/malte/portfolio/simind/simind`) when
//! available on disk, gracefully skipping in standalone environments without the Fortran binary.

use ndarray::Array3;
use simind_cli::{run_cli, Cli};
use simind_io::output::SimulationSummary;
use simind_io::read_nifti_f32;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult = Result<(), Box<dyn Error>>;

const FORTRAN_BIN: &str = "/home/malte/portfolio/simind/simind";
const SMC_DIR: &str = "/home/malte/portfolio/simind/smc_dir/";
const REF_SMC: &str = "/home/malte/portfolio/simind/simind.smc";

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "simind_f8_diff_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p)?;
        Ok(Self(p))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
struct SmcFile {
    title: String,
    vals: Vec<f64>,
    flags: Vec<bool>,
    texts: Vec<String>,
    dfiles: Vec<String>,
}

impl SmcFile {
    fn parse(path: &Path) -> Result<Self, Box<dyn Error>> {
        let content = fs::read_to_string(path)?;
        let lines: Vec<&str> = content.lines().collect();
        if lines.len() < 51 || lines[0].trim() != "SMCV2" {
            return Err("invalid SMCV2 reference file".into());
        }
        let title = lines[1].to_owned();
        let mut vals = Vec::with_capacity(120);
        for ln in &lines[3..27] {
            for col in 0..5 {
                let start = col * 12;
                let end = (start + 12).min(ln.len());
                let slice = ln.get(start..end).unwrap_or("").trim();
                if !slice.is_empty() {
                    vals.push(slice.parse::<f64>()?);
                }
            }
        }
        if vals.len() != 120 {
            return Err(format!("expected 120 SMC params, got {}", vals.len()).into());
        }
        let flags: Vec<bool> = lines[28]
            .trim()
            .chars()
            .take(30)
            .map(|c| c == 'T')
            .collect();
        let texts: Vec<String> = lines[30..38].iter().map(|s| s.trim().to_owned()).collect();
        let dfiles: Vec<String> = lines[39..51].iter().map(|s| s.trim().to_owned()).collect();
        Ok(Self {
            title,
            vals,
            flags,
            texts,
            dfiles,
        })
    }

    fn apply_collim_preset(&mut self, smc_dir: &Path, code: &str) -> Result<(), Box<dyn Error>> {
        let target = format!("*{}", code.trim().to_ascii_lowercase());
        let col_txt = fs::read_to_string(smc_dir.join("collim.col"))?;
        for ln in col_txt.lines() {
            let s = ln.trim();
            if !s.starts_with('*') {
                continue;
            }
            let parts: Vec<&str> = s.split_whitespace().collect();
            if parts.len() >= 13 && parts[0].to_ascii_lowercase() == target {
                let diam: f64 = parts[1].parse()?;
                let septa: f64 = parts[2].parse()?;
                let length: f64 = parts[3].parse()?;
                let shape: i32 = parts[4].parse()?;
                let ctype: i32 = parts[5].parse()?;
                let focal: f64 = parts[6].parse()?;
                let mut off_x: f64 = parts[10].parse()?;
                let mut off_y: f64 = parts[11].parse()?;
                let cutoff: f64 = parts[12].parse()?;
                let (hx, hy) = match shape {
                    3 => {
                        if off_x == 0.0 && off_y == 0.0 {
                            let pitch = diam + septa;
                            off_x = 0.5 * pitch;
                            off_y = 0.5 * pitch * 3.0_f64.sqrt();
                        }
                        (diam, diam / (std::f64::consts::PI / 6.0).cos())
                    }
                    -3 => {
                        if off_x == 0.0 && off_y == 0.0 {
                            let pitch = diam + septa;
                            off_x = 0.5 * pitch * 3.0_f64.sqrt();
                            off_y = 0.5 * pitch;
                        }
                        (diam / (std::f64::consts::PI / 6.0).cos(), diam)
                    }
                    _ => {
                        off_x = 0.0;
                        off_y = 0.0;
                        (diam, diam)
                    }
                };
                self.vals[45] = hx;
                self.vals[46] = hy;
                self.vals[47] = septa;
                self.vals[48] = septa;
                self.vals[49] = off_x;
                self.vals[50] = off_y;
                self.vals[51] = length;
                self.vals[53] = f64::from(shape);
                self.vals[54] = f64::from(ctype);
                self.vals[56] = focal;
                self.vals[57] = cutoff;
                return Ok(());
            }
        }
        Err(format!("preset '{code}' not found in collim.col").into())
    }

    fn format_smcv2(&self) -> Result<String, Box<dyn Error>> {
        let mut out = String::with_capacity(4096);
        writeln!(out, "SMCV2")?;
        let mut t = self.title.clone();
        t.truncate(70);
        writeln!(out, "{t:<70}")?;
        writeln!(out, "   120  # Basic Change data")?;
        for row in 0..24 {
            for k in 0..5 {
                write!(out, "{:12.5E}", self.vals[row * 5 + k])?;
            }
            writeln!(out)?;
        }
        writeln!(out, "    30  # Simulation flags")?;
        for &f in &self.flags {
            out.push(if f { 'T' } else { 'F' });
        }
        writeln!(out)?;
        writeln!(out, "     8  # Text Variables")?;
        for tv in &self.texts {
            writeln!(out, "{tv:<10}")?;
        }
        writeln!(out, "    12 # Data files")?;
        for df in &self.dfiles {
            writeln!(out, "{df:<60}")?;
        }
        Ok(out)
    }
}

struct FortranMetrics {
    count_rate_spectrum: Option<f64>,
    scatter_to_primary: Option<f64>,
    efficiency_spectrum: Option<f64>,
    efficiency_ewindow: Option<f64>,
    sensitivity_cps_mbq: Option<f64>,
}

fn parse_res_value(txt: &str, prefix: &str) -> Option<f64> {
    for ln in txt.lines() {
        let lower = ln.to_ascii_lowercase();
        if let Some(pos) = lower.find(&prefix.to_ascii_lowercase())
            && let Some(after_colon) = ln[pos..].split_once(':').map(|(_, r)| r)
            && let Some(tok) = after_colon.split_whitespace().next()
            && let Ok(v) = tok.parse::<f64>()
            && v.is_finite()
        {
            return Some(v);
        }
    }
    None
}

fn parse_fortran_res(path: &Path) -> Result<FortranMetrics, Box<dyn Error>> {
    let txt = fs::read_to_string(path)?;
    Ok(FortranMetrics {
        count_rate_spectrum: parse_res_value(&txt, "CountRate spectrum"),
        scatter_to_primary: parse_res_value(&txt, "Scatter/Primary"),
        efficiency_spectrum: parse_res_value(&txt, "Efficiency spectr"),
        efficiency_ewindow: parse_res_value(&txt, "Efficiency E-wind"),
        sensitivity_cps_mbq: parse_res_value(&txt, "Sensitivity Cps/MBq"),
    })
}

fn read_fortran_binary_projections(
    dir: &Path,
    nproj: usize,
    nj: usize,
    ni: usize,
) -> Option<Array3<f32>> {
    let expected_elems = nproj * nj * ni;
    let expected_bytes = expected_elems * 4;
    for ext in ["fout.bim", "fout.a00"] {
        let p = dir.join(ext);
        if let Ok(bytes) = fs::read(&p)
            && bytes.len() == expected_bytes
        {
            let mut data = Vec::with_capacity(expected_elems);
            for &chunk in bytes.as_chunks::<4>().0 {
                data.push(f32::from_le_bytes(chunk));
            }
            if let Ok(arr) = Array3::from_shape_vec((nproj, nj, ni), data) {
                return Some(arr);
            }
        }
    }
    None
}

/// Compute `(total, cx, cy)` in Fortran Interfile `[p, j_f(-X), i_f(+Y)]` pixel coordinates.
fn centroids_fortran_frame(img: &Array3<f32>, from_nifti: bool) -> Vec<(f64, f64, f64)> {
    let (nproj, d1, d2) = img.dim();
    let mut out = Vec::with_capacity(nproj);
    for p in 0..nproj {
        let (nj_f, ni_f) = if from_nifti { (d2, d1) } else { (d1, d2) };
        let mut tot = 0.0_f64;
        let mut wx = 0.0_f64;
        let mut wy = 0.0_f64;
        for jf in 0..nj_f {
            for if_idx in 0..ni_f {
                let v = if from_nifti {
                    // NIfTI [p, j_n(+Y), i_n(+X)] -> Fortran [p, j_f(-X) = ni - 1 - i_n, i_f(+Y) = j_n]
                    f64::from(img[[p, if_idx, d2 - 1 - jf]])
                } else {
                    f64::from(img[[p, jf, if_idx]])
                };
                tot += v;
                wx += v * (if_idx as f64);
                wy += v * (jf as f64);
            }
        }
        if tot <= 1.0e-9 {
            out.push((0.0, 0.0, 0.0));
        } else {
            out.push((tot, wx / tot, wy / tot));
        }
    }
    out
}

fn pearson_corr_fortran_vs_nifti(f_img: &Array3<f32>, r_img: &Array3<f32>) -> f64 {
    let (nproj, nj_f, ni_f) = f_img.dim();
    let n = (nproj * nj_f * ni_f) as f64;
    if n <= 1.0 {
        return 1.0;
    }
    let mut sum_f = 0.0_f64;
    let mut sum_r = 0.0_f64;
    for p in 0..nproj {
        for jf in 0..nj_f {
            for if_idx in 0..ni_f {
                sum_f += f64::from(f_img[[p, jf, if_idx]]);
                sum_r += f64::from(r_img[[p, if_idx, nj_f - 1 - jf]]);
            }
        }
    }
    let mean_f = sum_f / n;
    let mean_r = sum_r / n;
    let mut cov = 0.0_f64;
    let mut var_f = 0.0_f64;
    let mut var_r = 0.0_f64;
    for p in 0..nproj {
        for jf in 0..nj_f {
            for if_idx in 0..ni_f {
                let df = f64::from(f_img[[p, jf, if_idx]]) - mean_f;
                let dr = f64::from(r_img[[p, if_idx, nj_f - 1 - jf]]) - mean_r;
                cov += df * dr;
                var_f += df * df;
                var_r += dr * dr;
            }
        }
    }
    let denom = (var_f * var_r).sqrt();
    if denom <= 1.0e-18 {
        1.0
    } else {
        cov / denom
    }
}

#[test]
fn live_fortran_v8_differential_parity_matrix() -> TestResult {
    let f_bin = Path::new(FORTRAN_BIN);
    let smc_dir = Path::new(SMC_DIR);
    let ref_smc = Path::new(REF_SMC);
    if !f_bin.exists() || !smc_dir.exists() || !ref_smc.exists() {
        eprintln!(
            "Skipping live Fortran V8.0 differential test ({FORTRAN_BIN} or {SMC_DIR} not present)."
        );
        return Ok(());
    }

    let mut base = SmcFile::parse(ref_smc)?;
    base.flags[1] = true; // Flag 2: write binary projection image (.bim / .a00)

    // 8 diverse physics scenarios spanning every critical subsystem audited against Fortran V8.0
    let mut scenarios: Vec<(&str, u64, SmcFile, &str)> = Vec::new();

    // 1. Anisotropic VerticalCylinder (200 keV, GE-MEGP, off-axis point source)
    {
        let mut s = base.clone();
        s.vals[0] = 200.0;
        s.vals[13] = 3.0;
        s.vals[4] = 8.0;
        s.vals[5] = 10.0;
        s.vals[6] = 9.0;
        s.vals[15] = 1.5;
        s.vals[16] = 2.0;
        s.vals[17] = -2.0;
        s.vals[19] = 220.0;
        s.vals[20] = 180.0;
        s.texts[0] = "ge-megp".to_owned();
        scenarios.push((
            "vert_cyl_200kev_megp",
            350_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
[source]
kind = "point"
energy_kev = 200.0
photons_per_decay = 0.879
position_cm = [1.5, 2.0, -2.0]
[phantom]
kind = "vertical_cylinder"
material = "h2o"
half_dims_cm = [8.0, 10.0, 9.0]
[collimator]
preset = "ge-megp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 25.0
[scoring]
energy_window_low_kev = 180.0
energy_window_high_kev = 220.0
"#,
        ));
    }

    // 2. Thin NaI forced crystal interaction + backscatter at 364 keV (GE-HEGP circular-hole packing)
    {
        let mut s = base.clone();
        s.vals[0] = 364.0;
        s.vals[8] = 0.5;
        s.vals[19] = 400.0;
        s.vals[20] = 328.0;
        s.vals[79] = 1024.0;
        s.texts[0] = "ge-hegp".to_owned();
        s.flags[12] = true;
        s.flags[6] = true;
        scenarios.push((
            "forced_crystal_bs_364kev",
            350_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
[source]
kind = "point"
energy_kev = 364.0
photons_per_decay = 0.879
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.32, 11.0, 11.0]
[collimator]
preset = "ge-hegp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.5
half_length_x_cm = 25.0
distance_cm = 25.0
forced_interaction = true
simulate_backscatter = true
[scoring]
num_energy_channels = 1024
energy_window_low_kev = 328.0
energy_window_high_kev = 400.0
"#,
        ));
    }

    // 3. Thin NaI crystal K-shell X-ray escape at 60 keV
    {
        let mut s = base.clone();
        s.vals[0] = 60.0;
        s.vals[8] = 0.2;
        s.vals[19] = 72.0;
        s.vals[20] = 48.0;
        s.dfiles[0] = "air".to_owned();
        s.flags[5] = true;
        s.flags[6] = false;
        s.flags[10] = false;
        scenarios.push((
            "crystal_kxray_escape_60kev",
            300_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
simulate_phantom_scatter = false
[source]
kind = "point"
energy_kev = 60.0
photons_per_decay = 0.879
[phantom]
kind = "horizontal_cylinder"
material = "air"
half_dims_cm = [8.32, 11.0, 11.0]
[collimator]
preset = "ge-legp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.2
half_length_x_cm = 25.0
distance_cm = 25.0
simulate_xrays = true
simulate_backscatter = false
[scoring]
energy_window_low_kev = 48.0
energy_window_high_kev = 72.0
"#,
        ));
    }

    // 4. Phantom scatter cutoff_kev = 85 keV at 140 keV (max_scatter_cutoff = 10 + pre-Compton V8 check)
    {
        let mut s = base.clone();
        s.vals[82] = 85.0;
        scenarios.push((
            "cutoff_85kev",
            350_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
cutoff_kev = 85.0
[source]
kind = "point"
energy_kev = 140.0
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
[scoring]
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
"#,
        ));
    }

    // 5. Monte Carlo collimator with unit-cell lattice dithering (GE-HEGP at 364.5 keV + Pb K-X-rays)
    {
        let mut s = base.clone();
        s.vals[0] = 364.5;
        s.vals[18] = -25.0;
        s.vals[19] = 401.0;
        s.vals[20] = 328.0;
        s.vals[52] = 1.0;
        s.vals[58] = 1.0; // Index 59: random collimator lattice dithering
        s.vals[79] = 1024.0;
        s.texts[0] = "ge-hegp".to_owned();
        s.flags[5] = true;
        scenarios.push((
            "mc_collim_dithered_364kev",
            1_500_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
[source]
kind = "point"
energy_kev = 364.5
photons_per_decay = 0.879
cone_angle_deg = 25.0
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.32, 11.0, 11.0]
[collimator]
preset = "ge-hegp"
mode = "monte_carlo"
material = "pb_sb2"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 25.0
simulate_xrays = true
[scoring]
num_energy_channels = 1024
energy_window_low_kev = 328.0
energy_window_high_kev = 401.0
"#,
        ));
    }

    // 5b. Stationary Monte Carlo collimator (`random_movement = false`, Fortran Index 59 = 0.0)
    //     high-resolution 0.04 cm/pixel hole-lattice contact radiograph: verifies pixel-by-pixel
    //     2D hexagonal hole & septal-wall alignment (Pearson R >= 0.97) with `(0, 0)` centered.
    {
        let mut s = base.clone();
        s.vals[0] = 95.0;
        s.vals[1] = 1.0;
        s.vals[2] = 1.0;
        s.vals[3] = 0.01;
        s.vals[11] = 0.2;
        s.vals[14] = 2.0;
        s.vals[18] = -2.0;
        s.vals[19] = 110.0;
        s.vals[20] = 80.0;
        s.vals[22] = 0.01;
        s.vals[27] = 0.04;
        s.vals[52] = 1.0;
        s.vals[58] = 0.0; // Index 59 = 0: stationary lattice with hole centered at (0, 0)
        s.dfiles[0] = "air".to_owned();
        s.flags[10] = false;
        s.texts[0] = "ge-megp".to_owned();
        scenarios.push((
            "mc_collim_stationary_lattice_microscope",
            600_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
simulate_phantom_scatter = false
[source]
kind = "box"
energy_kev = 95.0
photons_per_decay = 0.879
half_dims_cm = [1.0, 1.0, 0.01]
cone_angle_deg = 2.0
[phantom]
kind = "horizontal_cylinder"
material = "air"
half_dims_cm = [5.0, 5.0, 5.0]
[collimator]
preset = "ge-megp"
mode = "monte_carlo"
material = "pb_sb2"
random_movement = false
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 0.2
intrinsic_spatial_fwhm_cm = 0.01
[scoring]
pixel_size_cm = 0.04
energy_window_low_kev = 80.0
energy_window_high_kev = 110.0
"#,
        ));
    }

    // 6. Multi-line Lu-177 isotope with negative percentage window (-20 => +-10% around 208 keV)
    {
        let mut s = base.clone();
        s.vals[0] = -208.0;
        s.vals[19] = -20.0;
        s.vals[20] = -20.0;
        s.texts[0] = "ge-megp".to_owned();
        s.texts[3] = "lu177".to_owned();
        scenarios.push((
            "isotope_lu177_pct_win",
            400_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
[source]
kind = "point"
isotope = "lu177"
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.32, 11.0, 11.0]
[collimator]
preset = "ge-megp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 25.0
[scoring]
energy_window_low_kev = -20.0
energy_window_high_kev = -20.0
"#,
        ));
    }

    // 7. 4-projection SPECT rotation_mode = 2 (CW 180 deg) with off-axis point source
    {
        let mut s = base.clone();
        s.flags[4] = true;
        s.vals[13] = 1.0;
        s.vals[4] = 11.0;
        s.vals[5] = 8.0;
        s.vals[6] = 8.0;
        s.vals[15] = 2.2;
        s.vals[16] = 3.3;
        s.vals[17] = -2.5;
        s.vals[28] = 4.0;
        s.vals[29] = 2.0;
        s.vals[40] = 30.0;
        scenarios.push((
            "spect_4proj_rot_mode_2",
            150_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
[source]
kind = "point"
energy_kev = 140.0
photons_per_decay = 0.879
position_cm = [2.2, 3.3, -2.5]
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [11.0, 8.0, 8.0]
[collimator]
preset = "ge-legp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 25.0
[orbit]
spect_mode = true
num_projections = 4
rotation_mode = 2
start_angle_deg = 30.0
[scoring]
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
"#,
        ));
    }

    // 8. High-energy 1800 keV pair-production regime (> 1022 keV) in 2.5 cm BGO crystal
    {
        let mut s = base.clone();
        s.vals[0] = 1800.0;
        s.vals[8] = 2.5;
        s.vals[19] = 1950.0;
        s.vals[20] = 1650.0;
        s.vals[26] = 2.0;
        s.vals[79] = 1024.0;
        s.dfiles[3] = "bgo".to_owned();
        s.texts[0] = "ge-hegp".to_owned();
        scenarios.push((
            "pair_prod_1800kev_bgo",
            400_000,
            s,
            r#"
[simulation]
fortran_v8_compat = true
[source]
kind = "point"
energy_kev = 1800.0
photons_per_decay = 0.879
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.32, 11.0, 11.0]
[collimator]
preset = "ge-hegp"
mode = "analytical"
[detector]
crystal = "bgo"
thickness_cm = 2.5
half_length_x_cm = 25.0
distance_cm = 25.0
[scoring]
num_energy_channels = 1024
kev_per_channel = 2.0
energy_window_low_kev = 1650.0
energy_window_high_kev = 1950.0
"#,
        ));
    }

    let has_gpu = simind_gpu::GpuEngine::new().is_ok();

    for (name, histories, mut smc, toml_str) in scenarios {
        let td = TempDirGuard::new(name)?;
        smc.vals[25] = (histories as f64) / 1.0e6;
        let preset_code = smc.texts[0].trim().to_owned();
        if !preset_code.is_empty() && !preset_code.eq_ignore_ascii_case("none") {
            smc.apply_collim_preset(smc_dir, &preset_code)?;
        }
        fs::write(td.0.join("case.smc"), smc.format_smcv2()?)?;

        let iso = smc.texts[3].trim();
        let out_arg = if !iso.is_empty() && !iso.eq_ignore_ascii_case("none") {
            format!("fout/FI:{iso}")
        } else {
            "fout".to_owned()
        };
        let f_out = Command::new(f_bin)
            .current_dir(&td.0)
            .env("SMC_DIR", SMC_DIR)
            .arg("case")
            .arg(&out_arg)
            .output()?;
        assert!(
            f_out.status.success() && td.0.join("fout.res").exists(),
            "Fortran SIMIND failed on {name}: {}",
            String::from_utf8_lossy(&f_out.stderr)
        );
        let f_res = parse_fortran_res(&td.0.join("fout.res"))?;

        let toml_path = td.0.join("case.toml");
        fs::write(&toml_path, toml_str)?;

        let is_mc_col = smc.vals[52].round() as i32 == 1;
        let rate_tol = if is_mc_col { 0.06 } else { 0.045 };
        let spr_tol = if is_mc_col || smc.vals[0] >= 1500.0 {
            0.16
        } else {
            0.07
        };

        for &use_gpu in if has_gpu {
            &[false, true][..]
        } else {
            &[false][..]
        } {
            let mode_tag = if use_gpu { "GPU" } else { "CPU" };
            let r_dir = td.0.join(if use_gpu { "rout_gpu" } else { "rout_cpu" });
            let n_run = if use_gpu { histories * 2 } else { histories };
            run_cli(&Cli {
                input: toml_path.clone(),
                output: r_dir.clone(),
                physics_pack: None,
                threads: 0,
                seed: Some(2026),
                histories: Some(n_run),
                mhd: false,
                gpu: use_gpu,
            })?;

            let r_sum: SimulationSummary =
                serde_json::from_str(&fs::read_to_string(r_dir.join("summary.json"))?)?;
            assert!(r_sum.is_all_finite());

            if let Some(f_sens) = f_res.sensitivity_cps_mbq {
                let rel = (r_sum.sensitivity_cps_mbq - f_sens).abs() / f_sens.max(1.0e-9);
                assert!(
                    rel <= rate_tol,
                    "[{name} {mode_tag}] sensitivity_cps_mbq F={f_sens:.4} vs Rust={:.4} (rel={rel:.4})",
                    r_sum.sensitivity_cps_mbq
                );
            }
            if let Some(f_rsp) = f_res.count_rate_spectrum {
                let rel = (r_sum.count_rate_spectrum - f_rsp).abs() / f_rsp.max(1.0e-9);
                assert!(
                    rel <= rate_tol,
                    "[{name} {mode_tag}] count_rate_spectrum F={f_rsp:.4} vs Rust={:.4} (rel={rel:.4})",
                    r_sum.count_rate_spectrum
                );
            }
            if let Some(f_spr) = f_res.scatter_to_primary
                && f_spr > 0.0
            {
                let rel = (r_sum.scatter_to_primary - f_spr).abs() / f_spr.max(1.0e-9);
                assert!(
                    rel <= spr_tol,
                    "[{name} {mode_tag}] scatter_to_primary F={f_spr:.4} vs Rust={:.4} (rel={rel:.4})",
                    r_sum.scatter_to_primary
                );
            }
            if let Some(f_eew) = f_res.efficiency_ewindow {
                let diff = (r_sum.efficiency_ewindow - f_eew).abs();
                assert!(
                    diff <= 0.02,
                    "[{name} {mode_tag}] efficiency_ewindow F={f_eew:.4} vs Rust={:.4} (diff={diff:.4})",
                    r_sum.efficiency_ewindow
                );
            }
            if let Some(f_esp) = f_res.efficiency_spectrum {
                let diff = (r_sum.efficiency_spectrum - f_esp).abs();
                assert!(
                    diff <= 0.02,
                    "[{name} {mode_tag}] efficiency_spectrum F={f_esp:.4} vs Rust={:.4} (diff={diff:.4})",
                    r_sum.efficiency_spectrum
                );
            }

            let nproj = if smc.flags[4] {
                smc.vals[28].round() as usize
            } else {
                1
            };
            let ni = smc.vals[75].round() as usize;
            let nj = smc.vals[76].round() as usize;
            if let Some(f_img) = read_fortran_binary_projections(&td.0, nproj, nj, ni) {
                let (r_img, _) = read_nifti_f32(r_dir.join("projections.nii.gz"))?;
                let fc = centroids_fortran_frame(&f_img, false);
                let rc = centroids_fortran_frame(&r_img, true);
                for (p_idx, (&(ft, fcx, fcy), &(rt, rcx, rcy))) in fc.iter().zip(rc.iter()).enumerate() {
                    if ft > 1.0e-3 {
                        let rel_t = (rt - ft).abs() / ft;
                        let dpix = (rcx - fcx).hypot(rcy - fcy);
                        assert!(
                            rel_t <= 0.07 && dpix <= 0.65,
                            "[{name} {mode_tag} proj {p_idx}] F=({ft:.3}, {fcx:.2}, {fcy:.2}) vs Rust=({rt:.3}, {rcx:.2}, {rcy:.2})"
                        );
                    }
                }
                if name == "mc_collim_stationary_lattice_microscope" {
                    let r_corr = pearson_corr_fortran_vs_nifti(&f_img, &r_img);
                    assert!(
                        r_corr >= 0.97,
                        "[{name} {mode_tag}] 2D stationary hole lattice Pearson R={r_corr:.4} < 0.97"
                    );
                }
            }
        }
    }

    Ok(())
}
