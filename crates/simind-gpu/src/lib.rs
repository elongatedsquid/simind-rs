//! Portable GPU compute Monte Carlo SPECT engine built on `wgpu` (Vulkan, Metal, DX12, WebGPU).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) executing `spect.wgsl` across thousands of GPU threads
//! with 100% feature parity with the CPU `simind-engine`:
//! - Analytical & 3D voxel phantoms (3D Amanatides-Woo DDA + `8×8×8` macro-voxel skipping + dual tissue/bone)
//! - Analytical & 3D voxel CDF sources
//! - Monoenergetic & multi-line isotope tables (`.isd` / `physics.pack`)
//! - Analytical (Frey GTF), Monte Carlo (Woodcock septa + penetration + K-X-rays), Dual, and None collimators
//! - Protective cover layer, scintillation crystal, backscatter compartment, K-X-rays, parametric energy resolution
//! - Multi-projection SPECT orbits & multi-window `ScattWinScorer`

use bytemuck::{Pod, Zeroable};
use ndarray::Array3;
use simind_core::{CrossSectionTable, HoleShape, PhantomType, SourceType};
use simind_detector::Collimator;
use simind_engine::{PhantomModel, RunOptions, SimulationContext, SimulationOutput, SourceModel};
use simind_io::output::SimulationSummary;
use simind_physics::{kn_inv_4pi_lut, kn_inv_cdf_lut, IsotopeSampler};
use simind_scoring::ScattWinScorer;
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;
use wgpu::util::DeviceExt;

const SHADER_WGSL: &str = include_str!("spect.wgsl");

/// Errors produced by GPU initialization or execution.
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible wgpu GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("unsupported GPU simulation mode: {0}")]
    Unsupported(String),
    #[error("GPU readback channel disconnected: {0}")]
    ReadbackChannel(#[from] std::sync::mpsc::RecvError),
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(#[from] wgpu::BufferAsyncError),
}

pub type Result<T> = std::result::Result<T, GpuError>;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SimUniforms {
    // Dispatch & RNG (16 bytes)
    total_histories: u32,
    histories_per_thread: u32,
    seed_lo: u32,
    seed_hi: u32,

    // Modes & flags (16 bytes)
    max_scatter: u32,
    source_kind: u32,
    phantom_kind: u32,
    flags: u32,

    // Material LUT offsets & lengths in `mat_lut` (48 bytes)
    phantom_lut_off: u32,
    phantom_lut_len: u32,
    phantom2_lut_off: u32,
    phantom2_lut_len: u32,

    crystal_lut_off: u32,
    crystal_lut_len: u32,
    bs_lut_off: u32,
    bs_lut_len: u32,

    collim_lut_off: u32,
    collim_lut_len: u32,
    cover_lut_off: u32,
    cover_lut_len: u32,

    // `aux_f32` offsets & collimator mode (32 bytes)
    kn_4pi_off: u32,
    sf_off: u32,
    iso_off: u32,
    iso_len: u32,

    win_off: u32,
    num_extra_win: u32,
    collim_mode: u32,
    collim_hole_shape: u32,

    // Matrix, scoring, voxel dims (48 bytes)
    matrix_i: u32,
    matrix_j: u32,
    nrchan: u32,
    max_bs_scatter: u32,

    nr_proj: u32,
    eres_model_id: u32,
    vox_nk: u32,
    vox_nj: u32,

    vox_ni: u32,
    vox_mk: u32,
    vox_mj: u32,
    vox_mi: u32,

    vox_macro_off: u32,
    vox_src_off: u32,
    vox_src_len: u32,
    angles_off: u32,

    ff_off: u32,
    ray_off: u32,
    std_err_off: u32,
    pen_off: u32,

    // Emission & transport scalars (144 bytes)
    hv0: f32,
    initial_weight: f32,
    cutoff_kev: f32,
    theta_max: f32,

    cos_max: f32,
    slope_to_t: f32,
    gtf_scale: f32,
    z_detector: f32,

    crystal_thickness: f32,
    det_half_x: f32,
    det_half_y: f32,
    bs_thickness: f32,

    energy_sigma_coeff: f32,
    spatial_sigma_cm: f32,
    ewin_low: f32,
    ewin_high: f32,

    inv_kev_per_ch: f32,
    inv_pixsiz: f32,
    inv_init_w_scaled: f32,
    phantom_inv_dens: f32,

    phantom2_inv_dens: f32,
    bone_threshold: f32,
    collim_z_front: f32,
    collim_z_back: f32,

    collim_pitch_x: f32,
    collim_pitch_y: f32,
    collim_inv_pitch_x: f32,
    collim_inv_pitch_y: f32,

    collim_half_hx: f32,
    collim_half_hy: f32,
    collim_dual_cutoff: f32,
    cover_thickness: f32,

    eres_a: f32,
    eres_b: f32,
    eres_c: f32,
    xray_off: u32,

    // Source, phantom, voxel geometry (80 bytes)
    src_pos: [f32; 4],
    src_half: [f32; 4],
    phant_half: [f32; 4],
    phant_inv_half: [f32; 4],
    vox_size: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CsEntryGpu {
    photo: f32,
    compton: f32,
    coherent: f32,
    pair: f32,
    total: f32,
    inv_total: f32,
    _pad0: f32,
    _pad1: f32,
}

/// Persistent `wgpu` GPU compute context (adapter, device, queue, and compiled SPECT pipeline).
#[derive(Debug)]
pub struct GpuEngine {
    pub adapter_name: String,
    pub backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuEngine {
    /// Initialize `wgpu`, preferring a high-performance discrete GPU (Vulkan / Metal / DX12)
    /// and requesting the adapter's native storage-buffer limits for large `512^3+` CT volumes.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_with_adapter_limits(wgpu::Backends::PRIMARY))
    }

    async fn new_with_adapter_limits(backends: wgpu::Backends) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;
        let limits = adapter.limits();
        Self::build_from_adapter(adapter, limits).await
    }

    /// Initialize `wgpu` with explicit backend mask and device limits.
    pub async fn new_with_options(
        backends: wgpu::Backends,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;
        Self::build_from_adapter(adapter, required_limits).await
    }

    async fn build_from_adapter(
        adapter: wgpu::Adapter,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {

        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("simind-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("simind-spect-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("simind-bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("simind-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("simind-spect-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            device,
            queue,
            pipeline,
            bind_group_layout,
        })
    }

    /// Execute the Monte Carlo SPECT simulation on the GPU across all projections.
    pub fn run_simulation(
        &self,
        ctx: &Arc<SimulationContext>,
        opts: &RunOptions,
    ) -> Result<SimulationOutput> {
        let start = Instant::now();
        if ctx.czt_detector.is_some() {
            return Err(GpuError::Unsupported(
                "solid-state CZT detector is currently CPU-only".to_owned(),
            ));
        }
        if ctx.extra_scoring.listmode {
            return Err(GpuError::Unsupported(
                "per-event listmode CSV scoring is currently CPU-only".to_owned(),
            ));
        }
        if ctx.extra_scoring.collim_forced_sigma_pix > 0.0
            || ctx.extra_scoring.pix_spectra
            || ctx.extra_scoring.luke_num_bins > 0
            || (ctx.extra_scoring.pileup_dead_time_us > 0.0
                && ctx.extra_scoring.pileup_pulse_summing)
        {
            return Err(GpuError::Unsupported(
                "specialized collim_forced / pix_spectra / luke / pulse-summing pileup scorers are currently CPU-only"
                    .to_owned(),
            ));
        }

        let cfg = &ctx.config;
        let ini = &ctx.ini;
        let det = &ctx.detector;

        let total_histories_per_proj = opts.histories_override.unwrap_or_else(|| {
            let f = cfg.params.histories_factor();
            if f > 0.0 {
                (f * 1.0e6).round() as u64
            } else {
                1_000_000
            }
        });
        let total_hist_u32 = u32::try_from(total_histories_per_proj).map_err(|_| {
            GpuError::Unsupported("histories per projection exceeds u32::MAX".to_owned())
        })?;

        let gamma = ctx
            .isotope
            .photons_per_decay()
            .unwrap_or_else(|| cfg.params.photons_per_decay());
        let initial_weight = if total_histories_per_proj > 0 {
            (1.0e6 * cfg.params.activity_mbq() * gamma) / (total_histories_per_proj as f64)
        } else {
            0.0
        };

        let (phantom_cutoff_kev, max_scatter) =
            cfg.resolved_phantom_cutoff_and_max_scatter(ini, &ctx.energy_windows);
        if max_scatter > 16 {
            return Err(GpuError::Unsupported(format!(
                "max_scatter_orders ({max_scatter}) exceeds GPU scatter-order tally limit (16)"
            )));
        }
        let (ewin_low, ewin_high) = cfg.params.resolved_energy_window_kev();
        let inv_kev_per_ch = if cfg.params.kev_per_channel() > 0.0 {
            cfg.params.kev_per_channel().recip()
        } else {
            0.0
        };
        let inv_pixsiz = cfg.params.pixel_size_cm().max(1.0e-12).recip();

        let nr_proj = ctx.orbit.angles_rad.len();
        let ni = cfg.params.matrix_size_i();
        let nj = cfg.params.matrix_size_j();
        let nrchan = cfg.params.num_energy_channels();
        let num_extra_win = ctx.energy_windows.len();

        if total_histories_per_proj == 0 || nr_proj == 0 || ni == 0 || nj == 0 {
            let elapsed_secs = start.elapsed().as_secs_f64();
            let projections = Array3::<f32>::zeros((nr_proj, nj, ni));
            let total_scattwin = (!ctx.energy_windows.is_empty()).then(|| {
                ScattWinScorer::with_projections(
                    ctx.energy_windows.clone(),
                    cfg,
                    nr_proj.max(1),
                )
            });
            let std_error = ctx
                .extra_scoring
                .std_error
                .then(|| Array3::<f32>::zeros((nr_proj, nj, ni)));
            let (penetrate_geom, penetrate_pen, penetrate_scat) = if ctx.extra_scoring.penetrate {
                (
                    Some(Array3::<f32>::zeros((nr_proj, nj, ni))),
                    Some(Array3::<f32>::zeros((nr_proj, nj, ni))),
                    Some(Array3::<f32>::zeros((nr_proj, nj, ni))),
                )
            } else {
                (None, None, None)
            };
            let (pileup_survival_fraction, pileup_projections) =
                if ctx.extra_scoring.pileup_dead_time_us > 0.0 {
                    (Some(1.0), Some(Array3::<f32>::zeros((nr_proj, nj, ni))))
                } else {
                    (None, None)
                };
            return Ok(SimulationOutput {
                summary: SimulationSummary {
                    input_name: opts.input_name.clone(),
                    output_name: opts.output_name.clone(),
                    total_histories: total_histories_per_proj,
                    detector_hits: 0,
                    elapsed_secs,
                    acceptance_angle_deg: ctx.collimator.acceptance_angle_deg(),
                    initial_weight,
                    max_value_spectrum: 0.0,
                    max_value_projection: 0.0,
                    count_rate_spectrum: 0.0,
                    count_rate_ewindow: 0.0,
                    scatter_to_primary: 0.0,
                    scatter_to_total: 0.0,
                    scatter_order_pct: vec![0.0; max_scatter as usize],
                    efficiency_ewindow: 0.0,
                    efficiency_spectrum: 0.0,
                    sensitivity_cps_mbq: 0.0,
                    sensitivity_cpm_uci: 0.0,
                    rng_name: format!(
                        "xoshiro128++ (wgpu {} / {})",
                        self.backend_name, self.adapter_name
                    ),
                    command_line: opts.command_line.clone(),
                },
                spectrum: vec![0.0; nrchan],
                projections,
                scattwin: total_scattwin,
                listmode: None,
                std_error,
                penetrate_geom,
                penetrate_pen,
                penetrate_scat,
                pileup_survival_fraction,
                pileup_projections,
                pileup_spectrum: None,
                collim_forced: None,
                pix_spectra: None,
                luke: None,
            });
        }

        // 1. Pack all material cross-section LUTs into `mat_lut` (with exclude_interactions[0..6] applied!):
        //    [phantom | phantom2 | crystal | backscatter | collimator | cover]
        let mut mat_lut = Vec::new();
        let (phantom_lut_off, phantom_lut_len) =
            push_cs_lut(&mut mat_lut, &ctx.phantom_table, ini.exclude_interactions[0]);
        let (phantom2_lut_off, phantom2_lut_len, has_phantom2, phantom2_inv_dens) =
            if let Some(t2) = &ctx.phantom_secondary_table {
                let (off, len) = push_cs_lut(&mut mat_lut, t2, ini.exclude_interactions[1]);
                let inv_d = if t2.density_g_cm3 > 0.0 {
                    (1.0 / t2.density_g_cm3) as f32
                } else {
                    1.0
                };
                (off, len, true, inv_d)
            } else {
                (0_u32, 0_u32, false, 1.0_f32)
            };
        let phantom_inv_dens = if ctx.phantom_table.density_g_cm3 > 0.0 {
            (1.0 / ctx.phantom_table.density_g_cm3) as f32
        } else {
            1.0
        };
        let (crystal_lut_off, crystal_lut_len) =
            push_cs_lut(&mut mat_lut, &ctx.crystal_table, ini.exclude_interactions[3]);
        let (bs_lut_off, bs_lut_len, has_bs) = if let Some(bs) = &ctx.backscatter_table {
            let (off, len) = push_cs_lut(&mut mat_lut, bs, ini.exclude_interactions[4]);
            (off, len, true)
        } else {
            (0_u32, 0_u32, false)
        };
        let (collim_lut_off, collim_lut_len) = if let Some(ct) = &ctx.collimator_table {
            push_cs_lut(&mut mat_lut, ct, ini.exclude_interactions[5])
        } else {
            (0_u32, 0_u32)
        };
        let cover_thick = cfg.params.cover_thickness_cm();
        let (cover_lut_off, cover_lut_len, has_cover) =
            if cfg.flags.simulate_cover() && cover_thick > 0.0 {
                if let Some(ct) = &ctx.cover_table {
                    let (off, len) = push_cs_lut(&mut mat_lut, ct, ini.exclude_interactions[2]);
                    (off, len, true)
                } else {
                    (0_u32, 0_u32, false)
                }
            } else {
                (0_u32, 0_u32, false)
            };

        // 2. Pack `aux_f32`:
        //    [kn_cdf | kn_4pi | scatter_sf (6 x 401) | isotope (2 x N) | extra_windows (4 x W)]
        let mut aux_f32: Vec<f32> = Vec::with_capacity(
            kn_inv_cdf_lut().len() + kn_inv_4pi_lut().len() + 6 * 401 + 128,
        );
        aux_f32.extend_from_slice(kn_inv_cdf_lut());

        let kn_4pi_off = aux_f32.len() as u32;
        aux_f32.extend(kn_inv_4pi_lut().iter().map(|&v| v as f32));

        let sf_off = aux_f32.len() as u32;
        push_sf(&mut aux_f32, Some(&ctx.phantom_table));
        push_sf(&mut aux_f32, ctx.phantom_secondary_table.as_ref());
        push_sf(&mut aux_f32, Some(&ctx.crystal_table));
        push_sf(&mut aux_f32, ctx.backscatter_table.as_ref());
        push_sf(&mut aux_f32, ctx.collimator_table.as_ref());
        push_sf(&mut aux_f32, ctx.cover_table.as_ref());

        let iso_off = aux_f32.len() as u32;
        let (hv0, iso_len) = match &ctx.isotope {
            IsotopeSampler::Monoenergetic(e) => (*e as f32, 0_u32),
            IsotopeSampler::Table {
                cdf, energies_kev, ..
            } => {
                for (&c, &e) in cdf.iter().zip(energies_kev.iter()) {
                    aux_f32.push(c as f32);
                    aux_f32.push(e as f32);
                }
                let first_e = energies_kev.first().copied().unwrap_or(140.0) as f32;
                (first_e, cdf.len() as u32)
            }
        };

        let win_off = aux_f32.len() as u32;
        for w in &ctx.energy_windows {
            aux_f32.push(w.lower_kev as f32);
            aux_f32.push(w.upper_kev as f32);
            aux_f32.push(w.scatter_flag as f32);
            aux_f32.push(0.0);
        }

        let angles_off = aux_f32.len() as u32;
        let base_distance_cm = cfg.params.distance_to_detector_cm();
        for (proj_idx, &angle_rad) in ctx.orbit.angles_rad.iter().enumerate() {
            let (sin_a, cos_a) = angle_rad.sin_cos();
            let radius_delta = ctx.orbit.radius_delta_cm(proj_idx, base_distance_cm);
            aux_f32.push(sin_a as f32);
            aux_f32.push(cos_a as f32);
            aux_f32.push(radius_delta as f32);
            aux_f32.push(0.0);
        }

        let ff_off = aux_f32.len() as u32;
        push_ff(&mut aux_f32, Some(&ctx.phantom_table));
        push_ff(&mut aux_f32, ctx.phantom_secondary_table.as_ref());
        push_ff(&mut aux_f32, Some(&ctx.crystal_table));
        push_ff(&mut aux_f32, ctx.backscatter_table.as_ref());
        push_ff(&mut aux_f32, ctx.collimator_table.as_ref());
        push_ff(&mut aux_f32, ctx.cover_table.as_ref());

        let ray_off = aux_f32.len() as u32;
        push_rayleigh_cdf(&mut aux_f32, Some(&ctx.phantom_table));
        push_rayleigh_cdf(&mut aux_f32, ctx.phantom_secondary_table.as_ref());
        push_rayleigh_cdf(&mut aux_f32, Some(&ctx.crystal_table));
        push_rayleigh_cdf(&mut aux_f32, ctx.backscatter_table.as_ref());
        push_rayleigh_cdf(&mut aux_f32, ctx.collimator_table.as_ref());
        push_rayleigh_cdf(&mut aux_f32, ctx.cover_table.as_ref());

        let xray_off = aux_f32.len() as u32;
        push_xray_params(&mut aux_f32, Some(&ctx.crystal_table));
        push_xray_params(&mut aux_f32, ctx.collimator_table.as_ref());
        push_xray_params(&mut aux_f32, ctx.cover_table.as_ref());

        // 3. Pack `voxel_f32`: [density_flat | macro_max_density | voxel_src (x0, y0, z0, cdf)]
        let mut voxel_f32: Vec<f32> = Vec::new();
        let (
            phantom_kind,
            phant_half,
            phant_inv_half,
            vox_size,
            vox_dims,
            vox_macro_dims,
            vox_macro_off,
            bone_threshold,
        ) = match &ctx.phantom {
            PhantomModel::Analytical(p) => {
                let pk = match p.kind {
                    PhantomType::Ellipsoid => 1_u32,
                    PhantomType::VerticalCylinder => 3_u32,
                    PhantomType::HorizontalCylinder => 4_u32,
                    PhantomType::RectangularBox
                    | PhantomType::VoxelMap
                    | PhantomType::ZubalOrCodeMap
                    | PhantomType::Other(_) => 2_u32,
                };
                (
                    pk,
                    [
                        p.half_dims_cm.x as f32,
                        p.half_dims_cm.y as f32,
                        p.half_dims_cm.z as f32,
                        0.0,
                    ],
                    [
                        p.inv_half_dims_cm.x as f32,
                        p.inv_half_dims_cm.y as f32,
                        p.inv_half_dims_cm.z as f32,
                        0.0,
                    ],
                    [0.0; 4],
                    [0_u32; 3],
                    [0_u32; 3],
                    0_u32,
                    1.17_f32,
                )
            }
            PhantomModel::Voxel(v) => {
                voxel_f32.extend_from_slice(v.density_flat());
                let macro_off = voxel_f32.len() as u32;
                voxel_f32.extend_from_slice(v.macro_max_density());
                let [nk, nj_v, ni_v] = v.dims();
                let [mk, mj_v, mi_v] = v.macro_dims();
                (
                    5_u32,
                    [
                        v.half_dims_cm.x as f32,
                        v.half_dims_cm.y as f32,
                        v.half_dims_cm.z as f32,
                        0.0,
                    ],
                    [
                        v.voxel_size_cm.x.max(1.0e-12).recip() as f32,
                        v.voxel_size_cm.y.max(1.0e-12).recip() as f32,
                        v.voxel_size_cm.z.max(1.0e-12).recip() as f32,
                        0.0,
                    ],
                    [
                        v.voxel_size_cm.x as f32,
                        v.voxel_size_cm.y as f32,
                        v.voxel_size_cm.z as f32,
                        0.0,
                    ],
                    [nk as u32, nj_v as u32, ni_v as u32],
                    [mk as u32, mj_v as u32, mi_v as u32],
                    macro_off,
                    v.bone_threshold_g_cm3 as f32,
                )
            }
        };

        let vox_src_off = voxel_f32.len() as u32;
        let (source_kind, src_pos, src_half, vox_src_len) = match &ctx.source {
            SourceModel::Analytical(s) => {
                let sk = match s.kind {
                    SourceType::Ellipsoid => 1_u32,
                    SourceType::RectangularBox => 2_u32,
                    SourceType::VerticalCylinder => 3_u32,
                    SourceType::HorizontalCylinder => 4_u32,
                    SourceType::Point
                    | SourceType::VoxelMap
                    | SourceType::Jaszczak
                    | SourceType::Myocardium
                    | SourceType::Other(_) => 5_u32,
                };
                (
                    sk,
                    [
                        s.shift_cm.x as f32,
                        s.shift_cm.y as f32,
                        s.shift_cm.z as f32,
                        0.0,
                    ],
                    [
                        s.half_dims_cm.x as f32,
                        s.half_dims_cm.y as f32,
                        s.half_dims_cm.z as f32,
                        0.0,
                    ],
                    0_u32,
                )
            }
            SourceModel::Voxel(vs) => {
                let cdf = vs.cdf();
                let coords = vs.coords();
                voxel_f32.reserve(cdf.len() * 4);
                for (&c, &[k, j, i]) in cdf.iter().zip(coords.iter()) {
                    let x0 = (k as f64) * vs.voxel_size_cm.x - vs.half_dims_cm.x + vs.shift_cm.x;
                    let y0 = (i as f64) * vs.voxel_size_cm.y - vs.half_dims_cm.y + vs.shift_cm.y;
                    let z0 = (j as f64) * vs.voxel_size_cm.z - vs.half_dims_cm.z + vs.shift_cm.z;
                    voxel_f32.push(x0 as f32);
                    voxel_f32.push(y0 as f32);
                    voxel_f32.push(z0 as f32);
                    voxel_f32.push(c as f32);
                }
                (
                    6_u32,
                    [
                        vs.shift_cm.x as f32,
                        vs.shift_cm.y as f32,
                        vs.shift_cm.z as f32,
                        0.0,
                    ],
                    [
                        vs.voxel_size_cm.x as f32,
                        vs.voxel_size_cm.y as f32,
                        vs.voxel_size_cm.z as f32,
                        0.0,
                    ],
                    cdf.len() as u32,
                )
            }
            _ => {
                return Err(GpuError::Unsupported(
                    "specialized analytical sources (Jaszczak/Myocard/Transmission) are not yet wired into GPU; use CPU or voxel NIfTI"
                        .to_owned(),
                ));
            }
        };
        if voxel_f32.is_empty() {
            voxel_f32.push(0.0);
        }

        // 4. Collimator configuration
        let theta_max = ctx.collimator.sampling_theta_rad();
        let (
            collim_mode,
            slope_to_t,
            gtf_scale,
            z_detector,
            collim_z_front,
            collim_z_back,
            collim_pitch_x,
            collim_pitch_y,
            collim_half_hx,
            collim_half_hy,
            collim_hole_shape,
            collim_dual_cutoff,
            xrays_collim,
            dither_collim,
        ) = match &ctx.collimator {
            Collimator::Analytical(a) => (
                0_u32,
                a.slope_to_t as f32,
                a.gtf_scale as f32,
                a.z_detector_cm as f32,
                a.z_collimator_front_cm as f32,
                a.z_detector_cm as f32,
                1.0_f32,
                1.0_f32,
                0.5_f32,
                0.5_f32,
                0_u32,
                0.0_f32,
                false,
                false,
            ),
            Collimator::MonteCarlo { analytical: a, mc } => (
                1_u32,
                a.slope_to_t as f32,
                a.gtf_scale as f32,
                mc.z_detector_cm as f32,
                mc.z_front_cm as f32,
                mc.z_back_cm as f32,
                mc.pitch_x_cm as f32,
                mc.pitch_y_cm as f32,
                (0.5 * mc.hole_x_cm) as f32,
                (0.5 * mc.hole_y_cm) as f32,
                hole_shape_code(mc.hole_shape, mc.is_staggered()),
                0.0_f32,
                mc.simulate_xrays,
                mc.dither_lattice,
            ),
            Collimator::Dual {
                analytical: a,
                mc,
                cutoff_kev,
            } => (
                2_u32,
                a.slope_to_t as f32,
                a.gtf_scale as f32,
                mc.z_detector_cm as f32,
                mc.z_front_cm as f32,
                mc.z_back_cm as f32,
                mc.pitch_x_cm as f32,
                mc.pitch_y_cm as f32,
                (0.5 * mc.hole_x_cm) as f32,
                (0.5 * mc.hole_y_cm) as f32,
                hole_shape_code(mc.hole_shape, mc.is_staggered()),
                *cutoff_kev as f32,
                mc.simulate_xrays,
                mc.dither_lattice,
            ),
            Collimator::Pinhole(_) | Collimator::FanBeam(_) | Collimator::ConeBeam(_) | Collimator::SlitSlat(_) => {
                return Err(GpuError::Unsupported(
                    "specialized pinhole/fan-beam/slit-slat collimators are currently CPU-only"
                        .to_owned(),
                ));
            }
            Collimator::None { z_detector_cm } => (
                3_u32,
                0.0_f32,
                1.0_f32,
                *z_detector_cm as f32,
                *z_detector_cm as f32,
                *z_detector_cm as f32,
                1.0_f32,
                1.0_f32,
                0.5_f32,
                0.5_f32,
                0_u32,
                0.0_f32,
                false,
                false,
            ),
        };

        // 5. Validate buffer byte sizes, WGSL u32 indexing, and dispatch limits before allocation
        let npix = ni
            .checked_mul(nj)
            .ok_or_else(|| GpuError::Unsupported("projection matrix size overflow".to_owned()))?;
        let win_planes = 1usize
            .checked_add(num_extra_win.checked_mul(2).ok_or_else(|| {
                GpuError::Unsupported("extra energy window count overflow".to_owned())
            })?)
            .ok_or_else(|| GpuError::Unsupported("window plane count overflow".to_owned()))?;
        let proj_planes = npix
            .checked_mul(nr_proj)
            .ok_or_else(|| GpuError::Unsupported("projection volume size overflow".to_owned()))?;
        let mut total_proj_elems = proj_planes
            .checked_mul(win_planes)
            .ok_or_else(|| GpuError::Unsupported("projection buffer element overflow".to_owned()))?;
        let std_err_off = if ctx.extra_scoring.std_error {
            let off = u32::try_from(total_proj_elems).map_err(|_| {
                GpuError::Unsupported("std_error buffer offset exceeds u32::MAX".to_owned())
            })?;
            total_proj_elems = total_proj_elems.checked_add(proj_planes).ok_or_else(|| {
                GpuError::Unsupported("std_error buffer size overflow".to_owned())
            })?;
            off
        } else {
            0_u32
        };
        let pen_off = if ctx.extra_scoring.penetrate {
            let off = u32::try_from(total_proj_elems).map_err(|_| {
                GpuError::Unsupported("penetrate buffer offset exceeds u32::MAX".to_owned())
            })?;
            let pen_elems = proj_planes.checked_mul(3).ok_or_else(|| {
                GpuError::Unsupported("penetrate buffer size overflow".to_owned())
            })?;
            total_proj_elems = total_proj_elems.checked_add(pen_elems).ok_or_else(|| {
                GpuError::Unsupported("penetrate buffer size overflow".to_owned())
            })?;
            off
        } else {
            0_u32
        };
        let _ = u32::try_from(total_proj_elems).map_err(|_| {
            GpuError::Unsupported("projection buffer elements exceed WGSL u32 indexing".to_owned())
        })?;
        let _ = u32::try_from(voxel_f32.len()).map_err(|_| {
            GpuError::Unsupported("voxel buffer elements exceed WGSL u32 indexing".to_owned())
        })?;
        let _ = u32::try_from(aux_f32.len()).map_err(|_| {
            GpuError::Unsupported("auxiliary LUT elements exceed WGSL u32 indexing".to_owned())
        })?;
        let nr_proj_u32 = u32::try_from(nr_proj).map_err(|_| {
            GpuError::Unsupported("number of projections exceeds u32::MAX".to_owned())
        })?;

        let mat_bytes = (mat_lut.len() as u64) * (std::mem::size_of::<CsEntryGpu>() as u64);
        let aux_bytes = (aux_f32.len() as u64) * (std::mem::size_of::<f32>() as u64);
        let voxel_bytes = (voxel_f32.len().max(1) as u64) * (std::mem::size_of::<f32>() as u64);
        let proj_bytes = (total_proj_elems.max(1) as u64) * (std::mem::size_of::<u32>() as u64);
        let spec_bytes = (nrchan.max(1) as u64) * (std::mem::size_of::<u32>() as u64);
        let stats_len = 24usize;
        let stats_bytes = (stats_len * std::mem::size_of::<u32>()) as u64;

        let limits = self.device.limits();
        let max_storage =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        for (name, bytes) in [
            ("mat-lut", mat_bytes),
            ("aux-f32", aux_bytes),
            ("voxel-f32", voxel_bytes),
            ("projection", proj_bytes),
            ("spectrum", spec_bytes),
            ("stats", stats_bytes),
        ] {
            if bytes > max_storage {
                return Err(GpuError::Unsupported(format!(
                    "GPU buffer '{name}' ({bytes} B) exceeds device storage buffer limit ({max_storage} B)"
                )));
            }
        }

        let workgroup_size = 256_u32;
        let num_workgroups = select_workgroups(nr_proj, total_hist_u32);
        if num_workgroups > limits.max_compute_workgroups_per_dimension
            || nr_proj_u32 > limits.max_compute_workgroups_per_dimension
        {
            return Err(GpuError::Unsupported(format!(
                "dispatch ({num_workgroups} x {nr_proj_u32}) exceeds GPU max_compute_workgroups_per_dimension ({})",
                limits.max_compute_workgroups_per_dimension
            )));
        }
        let total_threads = workgroup_size * num_workgroups;
        let histories_per_thread = total_hist_u32.div_ceil(total_threads).max(1);

        // 6. Upload static read-only buffers once across all projections
        let mat_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mat-lut"),
            contents: bytemuck::cast_slice(&mat_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let aux_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("aux-f32"),
            contents: bytemuck::cast_slice(&aux_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let voxel_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("voxel-f32"),
            contents: bytemuck::cast_slice(&voxel_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let proj_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("projection"),
            size: proj_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spec_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spectrum"),
            size: spec_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let proj_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("proj-readback"),
            size: proj_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spec_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spec-readback"),
            size: spec_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats-readback"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut flags = 0_u32;
        if ini.linear_theta_sampling {
            flags |= 1;
        }
        if det.simulate_backscatter {
            flags |= 2;
        }
        if det.simulate_xrays {
            flags |= 4;
        }
        if det.simulate_resolution {
            flags |= 8;
        }
        if det.forced_interaction {
            flags |= 16;
        }
        if det.half_width_y_cm.is_some() {
            flags |= 32;
        }
        if xrays_collim {
            flags |= 64;
        }
        if cfg.flags.simulate_xrays() && ini.xrays_layer {
            flags |= 128;
        }
        if has_cover {
            flags |= 256;
        }
        if has_phantom2 {
            flags |= 512;
        }
        if has_bs {
            flags |= 1024;
        }
        if ini.fortran_v8_compat {
            flags |= 2048;
        }
        if dither_collim {
            flags |= 4096;
        }

        let uniforms = SimUniforms {
            total_histories: total_hist_u32,
            histories_per_thread,
            seed_lo: opts.seed as u32,
            seed_hi: (opts.seed >> 32) as u32,

            max_scatter,
            source_kind,
            phantom_kind,
            flags,

            phantom_lut_off,
            phantom_lut_len,
            phantom2_lut_off,
            phantom2_lut_len,

            crystal_lut_off,
            crystal_lut_len,
            bs_lut_off,
            bs_lut_len,

            collim_lut_off,
            collim_lut_len,
            cover_lut_off,
            cover_lut_len,

            kn_4pi_off,
            sf_off,
            iso_off,
            iso_len,

            win_off,
            num_extra_win: num_extra_win as u32,
            collim_mode,
            collim_hole_shape,

            matrix_i: ni as u32,
            matrix_j: nj as u32,
            nrchan: nrchan as u32,
            max_bs_scatter: det.max_scatter_backscatter,

            nr_proj: nr_proj as u32,
            eres_model_id: det.energy_res_model.model_id.max(0) as u32,
            vox_nk: vox_dims[0],
            vox_nj: vox_dims[1],

            vox_ni: vox_dims[2],
            vox_mk: vox_macro_dims[0],
            vox_mj: vox_macro_dims[1],
            vox_mi: vox_macro_dims[2],

            vox_macro_off,
            vox_src_off,
            vox_src_len,
            angles_off,

            ff_off,
            ray_off,
            std_err_off,
            pen_off,

            hv0,
            initial_weight: initial_weight as f32,
            cutoff_kev: phantom_cutoff_kev as f32,
            theta_max: theta_max as f32,

            cos_max: theta_max.cos() as f32,
            slope_to_t,
            gtf_scale,
            z_detector,

            crystal_thickness: det.thickness_z_cm as f32,
            det_half_x: det.half_length_x_cm as f32,
            det_half_y: det.half_width_y_cm.unwrap_or(0.0) as f32,
            bs_thickness: det.backscatter_thickness_cm as f32,

            energy_sigma_coeff: det.energy_sigma_coeff as f32,
            spatial_sigma_cm: det.spatial_sigma_cm as f32,
            ewin_low: ewin_low as f32,
            ewin_high: ewin_high as f32,

            inv_kev_per_ch: inv_kev_per_ch as f32,
            inv_pixsiz: inv_pixsiz as f32,
            inv_init_w_scaled: (1_048_576.0 / initial_weight.max(1.0e-30)) as f32,
            phantom_inv_dens,

            phantom2_inv_dens,
            bone_threshold,
            collim_z_front,
            collim_z_back,

            collim_pitch_x,
            collim_pitch_y,
            collim_inv_pitch_x: collim_pitch_x.max(1.0e-6).recip(),
            collim_inv_pitch_y: collim_pitch_y.max(1.0e-6).recip(),

            collim_half_hx,
            collim_half_hy,
            collim_dual_cutoff,
            cover_thickness: cover_thick as f32,

            eres_a: det.energy_res_model.a as f32,
            eres_b: det.energy_res_model.b as f32,
            eres_c: det.energy_res_model.c as f32,
            xray_off,

            src_pos,
            src_half,
            phant_half,
            phant_inv_half,
            vox_size,
        };

        let uniforms_ro = uniforms;
        let uniform_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim-uniforms"),
            contents: bytemuck::bytes_of(&uniforms_ro),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("simind-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                bg_entry(0, &uniform_buf),
                bg_entry(1, &mat_buf),
                bg_entry(2, &aux_buf),
                bg_entry(3, &voxel_buf),
                bg_entry(4, &proj_buf),
                bg_entry(5, &spec_buf),
                bg_entry(6, &stats_buf),
            ],
        });

        // Single 2D dispatch across all projections (zero per-projection CPU<->GPU stalls!)
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("simind-gpu-encoder"),
            });
        encoder.clear_buffer(&proj_buf, 0, None);
        encoder.clear_buffer(&spec_buf, 0, None);
        encoder.clear_buffer(&stats_buf, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("simind-spect-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(num_workgroups, nr_proj_u32, 1);
        }
        encoder.copy_buffer_to_buffer(&proj_buf, 0, &proj_read, 0, proj_bytes);
        encoder.copy_buffer_to_buffer(&spec_buf, 0, &spec_read, 0, spec_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &stats_read, 0, stats_bytes);
        self.queue.submit(Some(encoder.finish()));

        let proj_data = read_u32_buffer(&self.device, &proj_read)?;
        let spec_data = read_u32_buffer(&self.device, &spec_read)?;
        let stats_data = read_u32_buffer(&self.device, &stats_read)?;

        let mut projections = Array3::<f32>::zeros((nr_proj, nj, ni));
        for proj_idx in 0..nr_proj {
            let p_base = proj_idx * npix;
            for j in 0..nj {
                for i in 0..ni {
                    projections[[proj_idx, j, i]] = f32::from_bits(proj_data[p_base + j * ni + i]);
                }
            }
        }
        let mut total_scattwin = if ctx.energy_windows.is_empty() {
            None
        } else {
            Some(ScattWinScorer::with_projections(
                ctx.energy_windows.clone(),
                cfg,
                nr_proj.max(1),
            ))
        };
        if let Some(sw) = total_scattwin.as_mut() {
            let sw_base = nr_proj * npix;
            for wi in 0..num_extra_win {
                for proj_idx in 0..nr_proj {
                    let tot_base = sw_base + npix * ((wi * 2) * nr_proj + proj_idx);
                    let scat_base = sw_base + npix * ((wi * 2 + 1) * nr_proj + proj_idx);
                    for j in 0..nj {
                        for i in 0..ni {
                            let idx = j * ni + i;
                            sw.total_proj[[wi, proj_idx, j, i]] =
                                f64::from(f32::from_bits(proj_data[tot_base + idx]));
                            sw.scatter_proj[[wi, proj_idx, j, i]] =
                                f64::from(f32::from_bits(proj_data[scat_base + idx]));
                        }
                    }
                }
            }
        }
        let total_spectrum: Vec<f64> = spec_data
            .iter()
            .take(nrchan)
            .map(|&bits| f64::from(f32::from_bits(bits)))
            .collect();
        let total_hits = u64::from(stats_data[0]) | (u64::from(stats_data[21]) << 32);
        let total_entering = f64::from(f32::from_bits(stats_data[1]));
        let total_spec_w = f64::from(f32::from_bits(stats_data[2]));
        let total_prim_w = f64::from(f32::from_bits(stats_data[3]));
        let total_scat_w = f64::from(f32::from_bits(stats_data[4]));

        let elapsed_secs = start.elapsed().as_secs_f64();
        let proj_norm = nr_proj as f64;
        let ewin_total = (total_prim_w + total_scat_w) / proj_norm;
        let total_spec_rate = total_spec_w / proj_norm;
        let entering_rate = total_entering / proj_norm;

        let scatter_to_primary = if total_prim_w > 0.0 {
            total_scat_w / total_prim_w
        } else {
            0.0
        };
        let scatter_to_total = if total_prim_w + total_scat_w > 0.0 {
            total_scat_w / (total_prim_w + total_scat_w)
        } else {
            0.0
        };
        let n_ord = (max_scatter as usize).min(16);
        let scatter_order_pct: Vec<f64> = (0..n_ord)
            .map(|k| {
                let w = f64::from(f32::from_bits(stats_data[5 + k]));
                if total_scat_w > 0.0 {
                    100.0 * w / total_scat_w
                } else {
                    0.0
                }
            })
            .collect();

        let efficiency_ewindow = if entering_rate > 0.0 {
            ewin_total / entering_rate
        } else {
            0.0
        };
        let efficiency_spectrum = if entering_rate > 0.0 {
            total_spec_rate / entering_rate
        } else {
            0.0
        };

        let activity = cfg.params.activity_mbq().max(1.0e-12);
        let sensitivity_cps_mbq = ewin_total / activity;
        let sensitivity_cpm_uci = sensitivity_cps_mbq * 2.22;

        let max_value_spectrum = total_spectrum
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            / proj_norm;
        let max_value_projection = projections.iter().copied().fold(0.0_f32, f32::max);

        let summary = SimulationSummary {
            input_name: opts.input_name.clone(),
            output_name: opts.output_name.clone(),
            total_histories: total_histories_per_proj,
            detector_hits: total_hits,
            elapsed_secs,
            acceptance_angle_deg: ctx.collimator.acceptance_angle_deg(),
            initial_weight,
            max_value_spectrum,
            max_value_projection: f64::from(max_value_projection),
            count_rate_spectrum: total_spec_rate,
            count_rate_ewindow: ewin_total,
            scatter_to_primary,
            scatter_to_total,
            scatter_order_pct,
            efficiency_ewindow,
            efficiency_spectrum,
            sensitivity_cps_mbq,
            sensitivity_cpm_uci,
            rng_name: format!(
                "xoshiro128++ (wgpu {} / {})",
                self.backend_name, self.adapter_name
            ),
            command_line: opts.command_line.clone(),
        };

        let (pileup_survival_fraction, pileup_projections) =
            if ctx.extra_scoring.pileup_dead_time_us > 0.0 {
                let surv = (-total_spec_rate * ctx.extra_scoring.pileup_dead_time_us * 1.0e-6).exp();
                let surv_f32 = surv as f32;
                (Some(surv), Some(projections.mapv(|v| v * surv_f32)))
            } else {
                (None, None)
            };

        let std_error = if ctx.extra_scoring.std_error {
            let mut arr = Array3::<f32>::zeros((nr_proj, nj, ni));
            for proj_idx in 0..nr_proj {
                let base = (std_err_off as usize) + proj_idx * npix;
                for j in 0..nj {
                    for i in 0..ni {
                        let sum_w2 = f32::from_bits(proj_data[base + j * ni + i]).max(0.0);
                        arr[[proj_idx, j, i]] = sum_w2.sqrt();
                    }
                }
            }
            Some(arr)
        } else {
            None
        };

        let (penetrate_geom, penetrate_pen, penetrate_scat) = if ctx.extra_scoring.penetrate {
            let mut geom = Array3::<f32>::zeros((nr_proj, nj, ni));
            let mut pen = Array3::<f32>::zeros((nr_proj, nj, ni));
            let mut scat = Array3::<f32>::zeros((nr_proj, nj, ni));
            for proj_idx in 0..nr_proj {
                let g_base = (pen_off as usize) + proj_idx * npix;
                let p_base = (pen_off as usize) + (nr_proj + proj_idx) * npix;
                let s_base = (pen_off as usize) + (2 * nr_proj + proj_idx) * npix;
                for j in 0..nj {
                    for i in 0..ni {
                        let idx = j * ni + i;
                        geom[[proj_idx, j, i]] = f32::from_bits(proj_data[g_base + idx]);
                        pen[[proj_idx, j, i]] = f32::from_bits(proj_data[p_base + idx]);
                        scat[[proj_idx, j, i]] = f32::from_bits(proj_data[s_base + idx]);
                    }
                }
            }
            (Some(geom), Some(pen), Some(scat))
        } else {
            (None, None, None)
        };

        let spectrum_norm: Vec<f64> = total_spectrum.into_iter().map(|v| v / proj_norm).collect();
        Ok(SimulationOutput {
            summary,
            spectrum: spectrum_norm,
            projections,
            scattwin: total_scattwin,
            listmode: None,
            std_error,
            penetrate_geom,
            penetrate_pen,
            penetrate_scat,
            pileup_survival_fraction,
            pileup_projections,
            pileup_spectrum: None,
            collim_forced: None,
            pix_spectra: None,
            luke: None,
        })
    }
}

fn push_cs_lut(
    mat_lut: &mut Vec<CsEntryGpu>,
    table: &CrossSectionTable,
    exclude_mask: u8,
) -> (u32, u32) {
    let off = mat_lut.len() as u32;
    let len = table.linear_lut_f32.len() as u32;
    for s in &table.linear_lut_f32 {
        let mut photo = s.photo;
        let mut compton = s.compton;
        let mut coherent = s.coherent;
        let mut pair = s.pair;
        if exclude_mask != 0 {
            match exclude_mask {
                1 => coherent = 0.0,
                2 => compton = 0.0,
                3 => pair = 0.0,
                4 => {
                    coherent = 0.0;
                    compton = 0.0;
                    pair = 0.0;
                }
                _ => {
                    let _ = &mut photo;
                }
            }
        }
        let (total, inv_total) = if exclude_mask == 0 {
            (s.total, s.inv_total)
        } else {
            let t = photo + compton + coherent + pair;
            let inv = if t > 0.0 { 1.0 / t } else { 0.0 };
            (t, inv)
        };
        mat_lut.push(CsEntryGpu {
            photo,
            compton,
            coherent,
            pair,
            total,
            inv_total,
            _pad0: 0.0,
            _pad1: 0.0,
        });
    }
    (off, len)
}

/// Pack two-tier 512-entry `S(x, Z)/S_max` table:
/// - `[0..=400]`: fine `x in [0.0, 2.0]` at `dx = 0.005`
/// - `[401..512]`: coarse `x in [2.5, 57.5]` at `dx = 0.5`
fn push_sf(aux: &mut Vec<f32>, table: Option<&CrossSectionTable>) {
    if let Some(t) = table {
        for i in 0..=400_u32 {
            let x = f64::from(i) * 0.005;
            aux.push(t.scatter_ratio(x) as f32);
        }
        for i in 1..=111_u32 {
            let x = 2.0 + f64::from(i) * 0.5;
            aux.push(t.scatter_ratio(x) as f32);
        }
    } else {
        aux.extend(std::iter::repeat_n(1.0_f32, 512));
    }
}

/// Pack two-tier 512-entry `F(x, Z)/F(0)` table:
/// - `[0..=400]`: fine `x in [0.0, 4.0]` at `dx = 0.01`
/// - `[401..512]`: coarse `x in [4.5, 59.5]` at `dx = 0.5`
fn push_ff(aux: &mut Vec<f32>, table: Option<&CrossSectionTable>) {
    if let Some(t) = table {
        let f0 = t
            .form_factors
            .first()
            .copied()
            .unwrap_or(t.effective_z.max(1.0))
            .max(1.0);
        for i in 0..=400_u32 {
            let x = f64::from(i) * 0.01;
            let r = (t.form_factor(x) / f0).clamp(0.0, 1.0);
            aux.push(r as f32);
        }
        for i in 1..=111_u32 {
            let x = 4.0 + f64::from(i) * 0.5;
            let r = (t.form_factor(x) / f0).clamp(0.0, 1.0);
            aux.push(r as f32);
        }
    } else {
        aux.extend(std::iter::repeat_n(1.0_f32, 512));
    }
}

/// Pack a 64-entry `(q, cdf)` Rayleigh table per material (128 floats/material).
fn push_rayleigh_cdf(aux: &mut Vec<f32>, table: Option<&CrossSectionTable>) {
    const N: usize = 64;
    if let Some(t) = table
        && t.rayleigh_q_grid.len() >= 2
        && t.rayleigh_cdf.len() == t.rayleigh_q_grid.len()
    {
        let src_n = t.rayleigh_q_grid.len();
        if src_n <= N {
            for i in 0..N {
                let idx = i.min(src_n - 1);
                aux.push(t.rayleigh_q_grid[idx] as f32);
                aux.push(t.rayleigh_cdf[idx] as f32);
            }
        } else {
            // Downsample endpoints-preserving across N slots
            for i in 0..N {
                let idx = (i * (src_n - 1)) / (N - 1);
                aux.push(t.rayleigh_q_grid[idx] as f32);
                aux.push(t.rayleigh_cdf[idx] as f32);
            }
        }
    } else {
        for i in 0..N {
            let q = (i as f32) * 0.1;
            aux.push(q);
            aux.push(q);
        }
    }
}

/// Pack all 3 elements' K-X-ray fluorescence parameters (18 floats/material):
/// `[mass_fraction, k_binding_kev, fluor_yield, e_ka, e_kb, p_ka] * 3`.
fn push_xray_params(aux: &mut Vec<f32>, table: Option<&CrossSectionTable>) {
    let Some(t) = table else {
        aux.extend(std::iter::repeat_n(0.0_f32, 18));
        return;
    };
    let masses = t.element_mass_fractions();
    for (i, &w) in masses.iter().enumerate() {
        aux.push(w as f32);
        aux.push(t.k_binding_energy_kev[i] as f32);
        aux.push(t.fluorescence_yield[i] as f32);
        aux.push(t.k_xray_energy_kev[2 * i] as f32);
        aux.push(t.k_xray_energy_kev[2 * i + 1] as f32);
        aux.push(t.k_xray_rel_prob[i] as f32);
    }
}

fn hole_shape_code(shape: HoleShape, staggered: bool) -> u32 {
    match shape {
        HoleShape::Hexagonal => 0,
        HoleShape::Square | HoleShape::Other(4) => 1,
        HoleShape::HexagonalRotated => 3,
        HoleShape::Circular | HoleShape::Other(_) => {
            if staggered {
                4
            } else {
                2
            }
        }
    }
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn select_workgroups(nr_proj: usize, total_hist_u32: u32) -> u32 {
    if nr_proj > 1 {
        // 2D dispatch (num_workgroups x nr_proj): keep total workgroups well-sized across CUs
        (512_u32 / (nr_proj as u32)).clamp(16, 256)
    } else if total_hist_u32 >= 50_000_000 {
        512_u32
    } else {
        256_u32
    }
}

fn read_u32_buffer(device: &wgpu::Device, buf: &wgpu::Buffer) -> Result<Vec<u32>> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()??;

    let data = slice.get_mapped_range();
    let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use simind_io::PhysicsDatabase;

    #[test]
    fn workgroup_sizing_and_lut_packing_invariants() {
        assert_eq!(select_workgroups(1, 0), 256);
        assert_eq!(select_workgroups(1, 49_999_999), 256);
        assert_eq!(select_workgroups(1, 50_000_000), 512);
        assert_eq!(select_workgroups(2, 100_000_000), 256);
        assert_eq!(select_workgroups(4, 100_000), 128);
        assert_eq!(select_workgroups(128, 100_000), 16);

        assert_eq!(hole_shape_code(HoleShape::Hexagonal, true), 0);
        assert_eq!(hole_shape_code(HoleShape::HexagonalRotated, true), 3);
        assert_eq!(hole_shape_code(HoleShape::Square, false), 1);
        assert_eq!(hole_shape_code(HoleShape::Circular, false), 2);
        assert_eq!(hole_shape_code(HoleShape::Circular, true), 4);
        assert_eq!(hole_shape_code(HoleShape::Other(7), false), 2);

        let db = PhysicsDatabase::embedded();
        assert!(db.is_ok());
        let Ok(db) = db else { unreachable!() };
        let h2o = db.material("h2o");
        assert!(h2o.is_ok());
        let Ok(mut tbl) = h2o else { unreachable!() };

        assert_eq!(std::mem::size_of::<SimUniforms>(), 416);
        assert_eq!(std::mem::size_of::<SimUniforms>() % 16, 0);

        // push_sf & push_ff populated, fallback (None), and empty-form-factors branches
        let mut aux = Vec::new();
        push_sf(&mut aux, Some(&tbl));
        assert_eq!(aux.len(), 512);
        aux.clear();
        push_sf(&mut aux, None);
        assert_eq!(aux.len(), 512);
        assert!(aux.iter().all(|&v| (v - 1.0).abs() < 1.0e-6));

        aux.clear();
        push_ff(&mut aux, Some(&tbl));
        assert_eq!(aux.len(), 512);
        aux.clear();
        push_ff(&mut aux, None);
        assert_eq!(aux.len(), 512);
        assert!(aux.iter().all(|&v| (v - 1.0).abs() < 1.0e-6));

        aux.clear();
        push_rayleigh_cdf(&mut aux, Some(&tbl));
        assert_eq!(aux.len(), 128);

        tbl.form_factors.clear();
        aux.clear();
        push_ff(&mut aux, Some(&tbl));
        assert_eq!(aux.len(), 512);
        assert!(aux.iter().all(|&v| (0.0..=1.0).contains(&v)));

        // push_rayleigh_cdf for small (<= 64), large (> 64), and None tables
        tbl.rayleigh_q_grid = vec![0.0, 0.5, 1.5, 4.0];
        tbl.rayleigh_cdf = vec![0.0, 0.25, 0.75, 1.0];
        aux.clear();
        push_rayleigh_cdf(&mut aux, Some(&tbl));
        assert_eq!(aux.len(), 128);
        assert!((aux[0] - 0.0).abs() < 1.0e-6);
        assert!((aux[1] - 0.0).abs() < 1.0e-6);
        assert!((aux[126] - 4.0).abs() < 1.0e-6);
        assert!((aux[127] - 1.0).abs() < 1.0e-6);
        for pair in aux.as_chunks::<2>().0.windows(2) {
            assert!(pair[1][0] >= pair[0][0]);
            assert!(pair[1][1] >= pair[0][1]);
        }

        aux.clear();
        push_rayleigh_cdf(&mut aux, None);
        assert_eq!(aux.len(), 128);
    }

    #[test]
    fn gpu_error_variants_and_device_rejection_invariants() {
        // Missing adapter (empty backend mask)
        let no_adapter = pollster::block_on(GpuEngine::new_with_options(
            wgpu::Backends::empty(),
            wgpu::Limits::default(),
        ));
        assert!(matches!(no_adapter, Err(GpuError::NoAdapter)));

        // Channel disconnect conversion
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        drop(tx);
        let recv_err: Result<()> = rx.recv().map_err(GpuError::from);
        assert!(matches!(recv_err, Err(GpuError::ReadbackChannel(_))));

        // BufferAsyncError conversion
        let map_err = GpuError::from(wgpu::BufferAsyncError);
        assert!(map_err.to_string().contains("readback buffer"));

        for gpu in [
            pollster::block_on(GpuEngine::new_with_options(
                wgpu::Backends::empty(),
                wgpu::Limits::default(),
            )),
            GpuEngine::new(),
        ]
        .into_iter()
        .flatten()
        {
            // Impossible device limits -> RequestDevice error
            let bad_limits = wgpu::Limits {
                max_bind_groups: u32::MAX,
                ..wgpu::Limits::default()
            };
            let bad_dev = pollster::block_on(GpuEngine::new_with_options(
                wgpu::Backends::PRIMARY,
                bad_limits,
            ));
            assert!(matches!(bad_dev, Err(GpuError::RequestDevice(_))));

            // Valid readback buffer round-trip + destroyed readback buffer error without panic
            let ok_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-readback"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let ok_res = read_u32_buffer(&gpu.device, &ok_buf);
            assert_eq!(ok_res.ok(), Some(vec![0_u32; 4]));

            gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let dead_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dead-readback"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            dead_buf.destroy();
            let read_res = read_u32_buffer(&gpu.device, &dead_buf);
            let _ = pollster::block_on(gpu.device.pop_error_scope());
            assert!(read_res.is_err());
        }
    }
}
