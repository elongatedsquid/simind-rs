//! 4-way internal cross-path equivalence & variance-reduction unbiasedness tests:
//! verifies `f32x8` SIMD (`simulate_chunk_analytical`), scalar `f64` analytical
//! (`simulate_chunk_analytical`), general `f64` (`simulate_chunk`), and `wgpu` WGSL GPU
//! compute shader produce statistically indistinguishable physical observables, and that
//! variance-reduction techniques (`forced_interaction`, `linear_theta_sampling`),
//! `Dual` vs `MonteCarlo` vs `Analytical` collimators, `cutoff_kev` scoping, and
//! 3D DDA `VoxelPhantom` vs `AnalyticalPhantom` box intersections agree across paths.

use glam::DVec3;
use ndarray::Array3;
use simind_detector::{compute_dual_cutoff_kev, Collimator, ScintillationDetector};
use simind_engine::{
    run_simulation, ExtraScoringConfig, PhantomModel, RunOptions, SimulationContext,
    SimulationOutput, SourceModel,
};
use simind_gpu::GpuEngine;
use simind_io::{PhysicsDatabase, SimSpec};
use simind_physics::{
    AnalyticalPhantom, AnalyticalSource, IsotopeSampler, SpectOrbit, VoxelPhantom, VoxelSource,
};
use std::error::Error;
use std::sync::Arc;

type TestResult = Result<(), Box<dyn Error>>;

fn opts(seed: u64, histories: u64) -> RunOptions {
    RunOptions {
        seed,
        histories_override: Some(histories),
        input_name: "cross_path".to_owned(),
        output_name: "cross_path".to_owned(),
        command_line: "cargo test".to_owned(),
    }
}

fn build_ctx(db: &PhysicsDatabase, toml_str: &str) -> Result<SimulationContext, Box<dyn Error>> {
    let spec = SimSpec::from_toml_str(toml_str, "cross_path.toml")?;
    let (cfg, ini, erf, energy_windows) = spec.to_engine_configs(db)?;
    let phantom_table = db.material(&spec.phantom.material)?;
    let crystal_table = db.material(&spec.detector.crystal)?;
    let collimator_table = db.material(&spec.collimator.material)?;
    let cover_table = match &spec.detector.cover_material {
        Some(m) if spec.detector.cover_thickness_cm > 0.0 => Some(db.material(m)?),
        _ => None,
    };
    let backscatter_table = match &spec.detector.backscatter_material {
        Some(m) if spec.detector.simulate_backscatter => Some(db.material(m)?),
        _ => None,
    };
    let (phantom_cutoff_kev, _) =
        cfg.resolved_phantom_cutoff_and_max_scatter(&ini, &energy_windows);
    let isotope = match &spec.source.isotope {
        Some(iso) => IsotopeSampler::from_table_with_cutoff(&db.isotope(iso)?, phantom_cutoff_kev),
        None => IsotopeSampler::Monoenergetic(spec.source.energy_kev.abs()),
    };
    let source = SourceModel::Analytical(AnalyticalSource::from_config(&cfg));
    let phantom = PhantomModel::Analytical(AnalyticalPhantom::from_config(&cfg));
    let orbit = SpectOrbit::from_config(&cfg);
    let dual_cutoff = compute_dual_cutoff_kev(&cfg, &ini, Some(&collimator_table));
    let collimator = Collimator::from_config(&cfg, &ini, dual_cutoff);
    let mut detector = ScintillationDetector::from_config(&cfg, &ini, erf);
    let cover_off = if cfg.flags.simulate_cover() && cover_table.is_some() {
        cfg.params.cover_thickness_cm().max(0.0)
    } else {
        0.0
    };
    detector.z_front_cm = collimator.exit_z_cm() + cover_off;

    Ok(SimulationContext {
        config: cfg,
        ini,
        phantom_table,
        phantom_secondary_table: None,
        crystal_table,
        collimator_table: Some(collimator_table),
        cover_table,
        backscatter_table,
        source,
        phantom,
        isotope,
        orbit,
        collimator,
        detector,
        czt_detector: None,
        energy_windows,
        extra_scoring: ExtraScoringConfig {
            penetrate: spec.scoring.penetrate,
            luke_num_bins: spec.scoring.luke_num_bins,
            ..ExtraScoringConfig::default()
        },
    })
}

fn projection_centroid(proj: &Array3<f32>, idx: usize) -> (f64, f64, f64) {
    let (_, nj, ni) = proj.dim();
    let mut sum = 0.0_f64;
    let mut wx = 0.0_f64;
    let mut wy = 0.0_f64;
    for j in 0..nj {
        for i in 0..ni {
            let v = f64::from(proj[[idx, j, i]]);
            sum += v;
            wx += v * (i as f64);
            wy += v * (j as f64);
        }
    }
    if sum <= 1.0e-12 {
        (0.0, 0.0, 0.0)
    } else {
        (sum, wx / sum, wy / sum)
    }
}

fn assert_outputs_close(
    label_a: &str,
    a: &SimulationOutput,
    label_b: &str,
    b: &SimulationOutput,
    rel_rate_tol: f64,
    rel_spr_tol: f64,
    pix_tol: f64,
) {
    let sa = &a.summary;
    let sb = &b.summary;
    assert!(sa.is_all_finite() && sb.is_all_finite());

    for (metric, va, vb) in [
        (
            "sensitivity_cps_mbq",
            sa.sensitivity_cps_mbq,
            sb.sensitivity_cps_mbq,
        ),
        (
            "count_rate_spectrum",
            sa.count_rate_spectrum,
            sb.count_rate_spectrum,
        ),
        (
            "efficiency_ewindow",
            sa.efficiency_ewindow,
            sb.efficiency_ewindow,
        ),
        (
            "efficiency_spectrum",
            sa.efficiency_spectrum,
            sb.efficiency_spectrum,
        ),
    ] {
        let rel = (va - vb).abs() / va.abs().max(1.0e-12);
        assert!(
            rel <= rel_rate_tol,
            "{metric} mismatch between {label_a} ({va:.5}) and {label_b} ({vb:.5}): rel={rel:.4} > {rel_rate_tol}"
        );
    }

    if sa.scatter_to_primary > 1.0e-4 || sb.scatter_to_primary > 1.0e-4 {
        let rel_spr =
            (sa.scatter_to_primary - sb.scatter_to_primary).abs() / sa.scatter_to_primary.max(1.0e-6);
        assert!(
            rel_spr <= rel_spr_tol,
            "scatter_to_primary mismatch between {label_a} ({:.5}) and {label_b} ({:.5}): rel={rel_spr:.4} > {rel_spr_tol}",
            sa.scatter_to_primary,
            sb.scatter_to_primary
        );
    }

    let nproj = a.projections.dim().0;
    assert_eq!(nproj, b.projections.dim().0);
    for p in 0..nproj {
        let (ta, cxa, cya) = projection_centroid(&a.projections, p);
        let (tb, cxb, cyb) = projection_centroid(&b.projections, p);
        if ta > 1.0e-3 {
            let rel_t = (ta - tb).abs() / ta;
            let dpix = (cxa - cxb).hypot(cya - cyb);
            assert!(
                rel_t <= rel_rate_tol * 1.3 && dpix <= pix_tol,
                "proj[{p}] mismatch {label_a}=({ta:.3}, {cxa:.2}, {cya:.2}) vs {label_b}=({tb:.3}, {cxb:.2}, {cyb:.2}): rel_t={rel_t:.4}, dpix={dpix:.3}"
            );
        }
    }
}

#[test]
fn four_way_transport_path_equivalence_horizontal_cylinder() -> TestResult {
    let db = PhysicsDatabase::embedded()?;
    let gpu = GpuEngine::new().ok();

    let base_toml = r#"
[simulation]
max_scatter_orders = 3
linear_theta_sampling = true

[source]
kind = "point"
energy_kev = 140.5
photons_per_decay = 0.879
position_cm = [1.8, -1.4, 1.1]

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
"#;

    // Path 1: f32x8 SIMD analytical fast path (HorizontalCylinder + angle 0 + linear_theta + point source)
    let ctx_simd = Arc::new(build_ctx(&db, base_toml)?);
    let out_simd = run_simulation(&ctx_simd, &opts(1001, 250_000));

    // Path 2: Scalar f64 analytical fast path (linear_theta_sampling = false bypasses f32x8 SIMD)
    let mut ctx_scalar_inner = build_ctx(&db, base_toml)?;
    ctx_scalar_inner.ini.linear_theta_sampling = false;
    let ctx_scalar = Arc::new(ctx_scalar_inner);
    let out_scalar = run_simulation(&ctx_scalar, &opts(2002, 250_000));

    // Path 3: General f64 simulate_chunk path (extra_scoring.luke_num_bins > 0 forces simulate_chunk)
    let mut ctx_gen_inner = build_ctx(&db, base_toml)?;
    ctx_gen_inner.extra_scoring.luke_num_bins = 8;
    let ctx_gen = Arc::new(ctx_gen_inner);
    let out_gen = run_simulation(&ctx_gen, &opts(3003, 250_000));

    assert_outputs_close("f32x8_simd", &out_simd, "scalar_f64", &out_scalar, 0.025, 0.035, 0.20);
    assert_outputs_close("f32x8_simd", &out_simd, "general_f64", &out_gen, 0.025, 0.035, 0.20);

    // Path 4: wgpu WGSL GPU compute shader
    if let Some(gpu_eng) = &gpu {
        let out_gpu = gpu_eng.run_simulation(&ctx_simd, &opts(4004, 600_000))?;
        assert_outputs_close("f32x8_simd", &out_simd, "wgpu_gpu", &out_gpu, 0.025, 0.035, 0.20);
        assert_outputs_close("general_f64", &out_gen, "wgpu_gpu", &out_gpu, 0.025, 0.035, 0.20);
    }

    Ok(())
}

#[test]
fn variance_reduction_unbiasedness_forced_crystal_and_linear_theta() -> TestResult {
    let db = PhysicsDatabase::embedded()?;
    let gpu = GpuEngine::new().ok();

    // 1. Thin 0.45 cm NaI crystal at 364.5 keV: forced_interaction = true vs false,
    //    BOTH with backscatter enabled and with backscatter disabled!
    for sim_bs in [true, false] {
        let mk_toml = |forced: bool| -> String {
            format!(
                r#"
[simulation]
max_scatter_orders = 3
[source]
kind = "point"
energy_kev = 364.5
photons_per_decay = 0.879
[phantom]
kind = "horizontal_cylinder"
material = "h2o"
half_dims_cm = [8.0, 10.0, 10.0]
[collimator]
preset = "ge-hegp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.45
half_length_x_cm = 25.0
distance_cm = 25.0
forced_interaction = {forced}
simulate_backscatter = {sim_bs}
[scoring]
num_energy_channels = 1024
energy_window_low_kev = 328.0
energy_window_high_kev = 401.0
"#
            )
        };

        let ctx_analog = Arc::new(build_ctx(&db, &mk_toml(false))?);
        let ctx_forced = Arc::new(build_ctx(&db, &mk_toml(true))?);

        let out_analog_cpu = run_simulation(&ctx_analog, &opts(5101, 450_000));
        let out_forced_cpu = run_simulation(&ctx_forced, &opts(5202, 400_000));
        assert_outputs_close(
            &format!("cpu_analog_bs={sim_bs}"),
            &out_analog_cpu,
            &format!("cpu_forced_bs={sim_bs}"),
            &out_forced_cpu,
            0.03,
            0.045,
            0.25,
        );

        // Also force General f64 crystal.transport() path vs Analytical crystal.transport_fast()
        let mut ctx_forced_gen_inner = build_ctx(&db, &mk_toml(true))?;
        ctx_forced_gen_inner.extra_scoring.luke_num_bins = 4;
        let out_forced_gen = run_simulation(&Arc::new(ctx_forced_gen_inner), &opts(5303, 400_000));
        assert_outputs_close(
            &format!("cpu_forced_fast_bs={sim_bs}"),
            &out_forced_cpu,
            &format!("cpu_forced_general_bs={sim_bs}"),
            &out_forced_gen,
            0.03,
            0.045,
            0.25,
        );

        if let Some(gpu_eng) = &gpu {
            let out_forced_gpu = gpu_eng.run_simulation(&ctx_forced, &opts(5404, 600_000))?;
            assert_outputs_close(
                &format!("cpu_analog_bs={sim_bs}"),
                &out_analog_cpu,
                &format!("gpu_forced_bs={sim_bs}"),
                &out_forced_gpu,
                0.03,
                0.045,
                0.25,
            );
        }
    }

    // 2. Anisotropic VerticalCylinder [6.0, 11.0, 7.5] + off-axis Ellipsoid source:
    //    linear_theta_sampling = true vs false across CPU and GPU
    let mk_vcyl = |lin_theta: bool| -> String {
        format!(
            r#"
[simulation]
linear_theta_sampling = {lin_theta}
[source]
kind = "ellipsoid"
energy_kev = 180.0
half_dims_cm = [2.0, 4.5, 2.0]
position_cm = [1.2, -2.0, 1.0]
[phantom]
kind = "vertical_cylinder"
material = "h2o"
half_dims_cm = [6.0, 11.0, 7.5]
[collimator]
preset = "ge-megp"
mode = "analytical"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 24.0
[scoring]
energy_window_low_kev = 162.0
energy_window_high_kev = 198.0
"#
        )
    };
    let ctx_lin = Arc::new(build_ctx(&db, &mk_vcyl(true))?);
    let ctx_cos = Arc::new(build_ctx(&db, &mk_vcyl(false))?);
    let out_lin = run_simulation(&ctx_lin, &opts(6101, 250_000));
    let out_cos = run_simulation(&ctx_cos, &opts(6202, 250_000));
    assert_outputs_close("vcyl_linear_theta", &out_lin, "vcyl_cos_theta", &out_cos, 0.025, 0.04, 0.20);
    if let Some(gpu_eng) = &gpu {
        let out_gpu_cos = gpu_eng.run_simulation(&ctx_cos, &opts(6303, 600_000))?;
        assert_outputs_close("vcyl_linear_theta", &out_lin, "vcyl_gpu_cos", &out_gpu_cos, 0.025, 0.04, 0.20);
    }

    Ok(())
}

#[test]
fn dual_vs_mc_collimator_dithering_and_cutoff_scoping_invariants() -> TestResult {
    let db = PhysicsDatabase::embedded()?;
    let gpu = GpuEngine::new().ok();

    // 1. At 92 keV (just above the 88 keV Pb K-edge, below GE-MEGP's 180 keV dual cutoff):
    //    - Dual collimator must match Analytical collimator across all metrics.
    //    - Lattice-dithered MonteCarlo collimator decomposes into pure geometric transmission
    //      (`penetrate_geom`, flag 0) + Anger lip penetration (`penetrate_pen`, flag 1) +
    //      Pb bore-wall Rayleigh/Compton scatter (`penetrate_scat`, flag 2): its pure geometric
    //      component must match Analytical collimator within < 2.5% with unshifted (15.5, 15.5)
    //      / (31.5, 31.5) centroid on both CPU and GPU!
    let mk_col = |mode: &str, pen_score: bool| -> String {
        format!(
            r#"
[source]
kind = "point"
energy_kev = 92.0
cone_angle_deg = 8.0
[phantom]
kind = "ellipsoid"
material = "h2o"
half_dims_cm = [8.0, 8.0, 8.0]
[collimator]
preset = "ge-megp"
mode = "{mode}"
material = "pb_sb2"
[detector]
crystal = "nai"
thickness_cm = 0.953
half_length_x_cm = 25.0
distance_cm = 25.0
[scoring]
penetrate = {pen_score}
energy_window_low_kev = 82.0
energy_window_high_kev = 102.0
"#
        )
    };
    let ctx_ana = Arc::new(build_ctx(&db, &mk_col("analytical", false))?);
    let ctx_dual = Arc::new(build_ctx(&db, &mk_col("dual", false))?);
    let ctx_mc = Arc::new(build_ctx(&db, &mk_col("monte_carlo", true))?);

    let out_ana = run_simulation(&ctx_ana, &opts(7101, 250_000));
    let out_dual = run_simulation(&ctx_dual, &opts(7202, 250_000));
    let out_mc = run_simulation(&ctx_mc, &opts(7303, 400_000));

    assert_outputs_close("megp_analytical", &out_ana, "megp_dual", &out_dual, 0.025, 0.04, 0.20);

    let (ana_tot, ana_cx, ana_cy) = projection_centroid(&out_ana.projections, 0);
    let check_mc_decomp = |label: &str, mc_out: &SimulationOutput| -> TestResult {
        let geom = mc_out
            .penetrate_geom
            .as_ref()
            .ok_or("missing penetrate_geom on MC run")?;
        let pen = mc_out
            .penetrate_pen
            .as_ref()
            .ok_or("missing penetrate_pen on MC run")?;
        let scat = mc_out
            .penetrate_scat
            .as_ref()
            .ok_or("missing penetrate_scat on MC run")?;
        let (g_tot, g_cx, g_cy) = projection_centroid(geom, 0);
        let p_tot: f64 = pen.iter().map(|&v| f64::from(v)).sum();
        let s_tot: f64 = scat.iter().map(|&v| f64::from(v)).sum();
        let (m_tot, m_cx, m_cy) = projection_centroid(&mc_out.projections, 0);

        // Exact 3-way partition conservation
        assert!(
            ((g_tot + p_tot + s_tot) - m_tot).abs() <= 1.0e-4 * m_tot.max(1.0),
            "{label} penetrate partition sum ({}) != total ({m_tot})",
            g_tot + p_tot + s_tot
        );
        assert!(p_tot > 0.0 && s_tot > 0.0, "{label} expected non-zero lip pen ({p_tot}) & wall scatter ({s_tot})");

        // Pure geometric open-bore transmission matches Analytical GTF within < 2.5%!
        let rel_geom = (g_tot - ana_tot).abs() / ana_tot;
        let dpix_geom = (g_cx - ana_cx).hypot(g_cy - ana_cy);
        let dpix_tot = (m_cx - 31.5).hypot(m_cy - 31.5);
        assert!(
            rel_geom <= 0.025 && dpix_geom <= 0.25 && dpix_tot <= 0.25,
            "{label} pure geometric ({g_tot:.3}, {g_cx:.2}, {g_cy:.2}) vs analytical ({ana_tot:.3}, {ana_cx:.2}, {ana_cy:.2}): rel={rel_geom:.4}, dpix={dpix_geom:.3}, center_err={dpix_tot:.3}"
        );
        Ok(())
    };
    check_mc_decomp("mc_cpu", &out_mc)?;

    if let Some(gpu_eng) = &gpu {
        let out_mc_gpu = gpu_eng.run_simulation(&ctx_mc, &opts(7404, 800_000))?;
        check_mc_decomp("mc_gpu", &out_mc_gpu)?;
        assert_outputs_close("megp_mc_cpu", &out_mc, "megp_mc_gpu", &out_mc_gpu, 0.025, 0.045, 0.25);
    }

    // 2. Negative cutoff_kev = -20.0 (=> 126 - 20 = 106 keV) matches positive cutoff_kev = 106.0,
    //    and cutoff_kev = 45.0 NEVER suppresses 28.5 keV Iodine K-X-ray escape in a 60 keV thin crystal!
    let mk_cut = |cut: f64| -> String {
        format!(
            r#"
[simulation]
cutoff_kev = {cut}
[source]
kind = "point"
energy_kev = 140.0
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
"#
        )
    };
    let out_neg_cut = run_simulation(&Arc::new(build_ctx(&db, &mk_cut(-20.0))?), &opts(7505, 150_000));
    let out_pos_cut = run_simulation(&Arc::new(build_ctx(&db, &mk_cut(106.0))?), &opts(7505, 150_000));
    assert_outputs_close("cutoff_neg20", &out_neg_cut, "cutoff_pos106", &out_pos_cut, 1.0e-9, 1.0e-9, 1.0e-9);

    let mk_kxray = |cut: f64| -> String {
        format!(
            r#"
[simulation]
cutoff_kev = {cut}
simulate_phantom_scatter = false
[source]
kind = "point"
energy_kev = 60.0
[phantom]
kind = "horizontal_cylinder"
material = "air"
half_dims_cm = [5.0, 5.0, 5.0]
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
"#
        )
    };
    let out_kx_0 = run_simulation(&Arc::new(build_ctx(&db, &mk_kxray(0.0))?), &opts(7606, 150_000));
    let out_kx_45 = run_simulation(&Arc::new(build_ctx(&db, &mk_kxray(45.0))?), &opts(7606, 150_000));
    assert_outputs_close("kxray_cut0", &out_kx_0, "kxray_cut45", &out_kx_45, 1.0e-9, 1.0e-9, 1.0e-9);

    Ok(())
}

#[test]
fn voxel_dda_matches_analytical_box_across_multi_angle_spect_cpu_and_gpu() -> TestResult {
    let db = PhysicsDatabase::embedded()?;
    let gpu = GpuEngine::new().ok();

    let box_toml = r#"
[source]
kind = "box"
energy_kev = 140.5
half_dims_cm = [2.0, 2.0, 2.0]
position_cm = [1.0, -2.0, 1.0]
[phantom]
kind = "box"
material = "h2o"
half_dims_cm = [8.0, 10.0, 6.0]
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
rotation_mode = 3
start_angle_deg = 20.0
[scoring]
energy_window_low_kev = 126.0
energy_window_high_kev = 154.0
"#;

    let ctx_box = Arc::new(build_ctx(&db, box_toml)?);

    // Build exact uniform 1.0 g/cm^3 NIfTI-convention [X, Z, Y] voxel volume filling [-8, 8] x [-10, 10] x [-6, 6] cm:
    // spacing = [0.5, 0.5, 0.5] cm => dims [nk(X)=32, nj(Z)=24, ni(Y)=40] -> half_dims = [8.0, 10.0, 6.0] cm!
    let spacing = [0.5_f64, 0.5_f64, 0.5_f64];
    let dens_vol = Array3::<f32>::from_elem((32, 24, 40), 1.0_f32);
    let mut act_vol = Array3::<f32>::zeros((32, 24, 40));
    // Active box [-2, 2]^3 shifted by [1.0, -2.0, 1.0] => X in [-1, 3], Y in [-4, 0], Z in [-1, 3]
    // X: k in 14..22 (14*0.5 - 8 = -1 .. 22*0.5 - 8 = +3)
    // Z: j in 10..18 (10*0.5 - 6 = -1 .. 18*0.5 - 6 = +3)
    // Y: i in 12..20 (12*0.5 - 10 = -4 .. 20*0.5 - 10 = 0)
    for k in 14..22 {
        for j in 10..18 {
            for i in 12..20 {
                act_vol[[k, j, i]] = 1.0;
            }
        }
    }

    let mut ctx_vox_inner = build_ctx(&db, box_toml)?;
    ctx_vox_inner.phantom = PhantomModel::Voxel(VoxelPhantom::from_nifti(dens_vol, spacing, 1.17, 0.25));
    ctx_vox_inner.source = SourceModel::Voxel(VoxelSource::from_nifti(&act_vol, spacing, DVec3::ZERO));
    let ctx_vox = Arc::new(ctx_vox_inner);

    let out_box_cpu = run_simulation(&ctx_box, &opts(8101, 100_000));
    let out_vox_cpu = run_simulation(&ctx_vox, &opts(8202, 100_000));
    assert_outputs_close("anal_box_cpu", &out_box_cpu, "voxel_dda_cpu", &out_vox_cpu, 0.03, 0.05, 0.25);

    if let Some(gpu_eng) = &gpu {
        let out_vox_gpu = gpu_eng.run_simulation(&ctx_vox, &opts(8303, 300_000))?;
        assert_outputs_close("anal_box_cpu", &out_box_cpu, "voxel_dda_gpu", &out_vox_gpu, 0.03, 0.05, 0.25);
    }

    Ok(())
}
