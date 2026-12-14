//! Portable GPU compute Monte Carlo SPECT engine built on `wgpu` (Vulkan, Metal, DX12, WebGPU).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) executing `spect.wgsl` across thousands of GPU threads
//! and returning the exact same `SimulationOutput` as the CPU `simind-engine`.

use bytemuck::{Pod, Zeroable};
use ndarray::Array3;
use simind_core::{PhantomType, SourceType};
use simind_detector::Collimator;
use simind_engine::{PhantomModel, RunOptions, SimulationContext, SimulationOutput, SourceModel};
use simind_io::output::SimulationSummary;
use simind_physics::{kn_inv_4pi_lut, kn_inv_cdf_lut, IsotopeSampler};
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
    RequestDevice(String),
    #[error("unsupported GPU simulation mode: {0}")]
    Unsupported(String),
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(String),
}

pub type Result<T> = std::result::Result<T, GpuError>;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SimUniforms {
    total_histories: u32,
    histories_per_thread: u32,
    seed_lo: u32,
    seed_hi: u32,

    max_scatter: u32,
    source_kind: u32,
    phantom_kind: u32,
    flags: u32,

    phantom_lut_off: u32,
    phantom_lut_len: u32,
    crystal_lut_off: u32,
    crystal_lut_len: u32,

    bs_lut_off: u32,
    bs_lut_len: u32,
    matrix_i: u32,
    matrix_j: u32,

    nrchan: u32,
    max_bs_scatter: u32,
    has_bs: u32,
    proj_idx: u32,

    hv0: f32,
    initial_weight: f32,
    cutoff_kev: f32,
    theta_max: f32,

    cos_max: f32,
    sin_angle: f32,
    cos_angle: f32,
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

    src_pos: [f32; 4],
    src_half: [f32; 4],

    phant_half: [f32; 4],
    phant_inv_half: [f32; 4],

    xray_yield0: f32,
    xray_k_edge0: f32,
    xray_e_ka: f32,
    xray_e_kb: f32,

    xray_p_ka: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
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
    /// Initialize `wgpu`, preferring a high-performance discrete GPU (Vulkan / Metal / DX12).
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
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

        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("simind-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| GpuError::RequestDevice(e.to_string()))?;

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
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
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

        let PhantomModel::Analytical(phantom) = &ctx.phantom else {
            return Err(GpuError::Unsupported(
                "voxel phantoms are not yet wired into the wgpu shader (use CPU path)".to_owned(),
            ));
        };
        let SourceModel::Analytical(source) = &ctx.source else {
            return Err(GpuError::Unsupported(
                "non-analytical sources are not yet wired into the wgpu shader (use CPU path)"
                    .to_owned(),
            ));
        };
        let Collimator::Analytical(col) = &ctx.collimator else {
            return Err(GpuError::Unsupported(
                "only analytical collimators are currently supported on GPU (use CPU path)"
                    .to_owned(),
            ));
        };
        let IsotopeSampler::Monoenergetic(hv0) = ctx.isotope else {
            return Err(GpuError::Unsupported(
                "multi-line isotope tables are not yet wired into the wgpu shader".to_owned(),
            ));
        };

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

        let gamma = cfg.params.photons_per_decay();
        let initial_weight =
            (1.0e6 * cfg.params.activity_mbq() * gamma) / (total_histories_per_proj as f64);

        let max_scatter = if cfg.flags.simulate_phantom_scatter() {
            ini.max_scatter_phantom
        } else {
            0
        };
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

        // Pack material cross-section LUTs: [phantom | crystal | backscatter]
        let mut mat_lut = Vec::new();
        let phantom_lut_off = 0_u32;
        let phantom_lut_len = ctx.phantom_table.linear_lut_f32.len() as u32;
        for s in &ctx.phantom_table.linear_lut_f32 {
            mat_lut.push(CsEntryGpu {
                photo: s.photo,
                compton: s.compton,
                coherent: s.coherent,
                pair: s.pair,
                total: s.total,
                inv_total: s.inv_total,
                _pad0: 0.0,
                _pad1: 0.0,
            });
        }
        let crystal_lut_off = mat_lut.len() as u32;
        let crystal_lut_len = ctx.crystal_table.linear_lut_f32.len() as u32;
        for s in &ctx.crystal_table.linear_lut_f32 {
            mat_lut.push(CsEntryGpu {
                photo: s.photo,
                compton: s.compton,
                coherent: s.coherent,
                pair: s.pair,
                total: s.total,
                inv_total: s.inv_total,
                _pad0: 0.0,
                _pad1: 0.0,
            });
        }
        let bs_lut_off = mat_lut.len() as u32;
        let (bs_lut_len, has_bs) = if let Some(bs) = &ctx.backscatter_table {
            for s in &bs.linear_lut_f32 {
                mat_lut.push(CsEntryGpu {
                    photo: s.photo,
                    compton: s.compton,
                    coherent: s.coherent,
                    pair: s.pair,
                    total: s.total,
                    inv_total: s.inv_total,
                    _pad0: 0.0,
                    _pad1: 0.0,
                });
            }
            (bs.linear_lut_f32.len() as u32, 1_u32)
        } else {
            (0_u32, 0_u32)
        };

        // Pack incoherent scatter functions [phantom (401) | crystal (401) | bs (401)]
        let mut scatter_sf = Vec::with_capacity(401 * 3);
        for &v in &ctx.phantom_table.scatter_ratio_fast {
            scatter_sf.push(v as f32);
        }
        for &v in &ctx.crystal_table.scatter_ratio_fast {
            scatter_sf.push(v as f32);
        }
        if let Some(bs) = &ctx.backscatter_table {
            for &v in &bs.scatter_ratio_fast {
                scatter_sf.push(v as f32);
            }
        } else {
            scatter_sf.resize(401 * 3, 1.0_f32);
        }

        let kn_4pi_f32: Vec<f32> = kn_inv_4pi_lut().iter().map(|&v| v as f32).collect();

        // Upload static read-only LUT buffers once across all projections
        let mat_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mat-lut"),
            contents: bytemuck::cast_slice(&mat_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let kn_cdf_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kn-cdf"),
            contents: bytemuck::cast_slice(kn_inv_cdf_lut()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let kn_4pi_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kn-4pi"),
            contents: bytemuck::cast_slice(&kn_4pi_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let sf_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter-sf"),
            contents: bytemuck::cast_slice(&scatter_sf),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let proj_bytes = (ni * nj * std::mem::size_of::<u32>()) as u64;
        let spec_bytes = (nrchan * std::mem::size_of::<u32>()) as u64;
        let stats_len = 16usize;
        let stats_bytes = (stats_len * std::mem::size_of::<u32>()) as u64;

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

        let proj_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("proj-readback"),
            size: proj_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spec_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spec-readback"),
            size: spec_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats-readback"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut flags_bits = 0_u32;
        if ini.linear_theta_sampling {
            flags_bits |= 1;
        }
        if det.simulate_backscatter {
            flags_bits |= 2;
        }
        if det.simulate_xrays {
            flags_bits |= 4;
        }
        if det.simulate_resolution {
            flags_bits |= 8;
        }
        if det.forced_interaction {
            flags_bits |= 16;
        }
        if det.half_width_y_cm.is_some() {
            flags_bits |= 32;
        }

        let source_kind = match source.kind {
            SourceType::Ellipsoid => 1,
            SourceType::RectangularBox => 2,
            SourceType::VerticalCylinder => 3,
            SourceType::HorizontalCylinder => 4,
            _ => 5,
        };
        let phantom_kind = match phantom.kind {
            PhantomType::Ellipsoid => 1,
            PhantomType::VerticalCylinder => 3,
            PhantomType::HorizontalCylinder => 4,
            _ => 2,
        };

        // Choose ~65,536 active GPU threads (256 workgroups × 256 threads) for high occupancy
        let target_threads = 65_536_u32;
        let histories_per_thread = total_hist_u32.div_ceil(target_threads).max(1);
        let num_threads = total_hist_u32.div_ceil(histories_per_thread);
        let workgroups = num_threads.div_ceil(256);

        let theta_max = ctx.collimator.sampling_theta_rad();
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<SimUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("simind-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kn_cdf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: kn_4pi_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: sf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: proj_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: spec_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });

        let mut projections = Array3::<f32>::zeros((nr_proj, nj, ni));
        let mut total_spectrum = vec![0.0_f64; nrchan];
        let mut total_hits = 0_u64;
        let mut total_entering = 0.0_f64;
        let mut total_spec_w = 0.0_f64;
        let mut total_prim_w = 0.0_f64;
        let mut total_scat_w = 0.0_f64;
        let mut total_orders = vec![0.0_f64; max_scatter as usize];

        let zero_proj = vec![0_u8; proj_bytes as usize];
        let zero_spec = vec![0_u8; spec_bytes as usize];
        let zero_stats = vec![0_u8; stats_bytes as usize];

        for (proj_idx, &angle_rad) in ctx.orbit.angles_rad.iter().enumerate() {
            let (sin_a, cos_a) = angle_rad.sin_cos();
            let uniforms = SimUniforms {
                total_histories: total_hist_u32,
                histories_per_thread,
                seed_lo: opts.seed as u32,
                seed_hi: (opts.seed >> 32) as u32,
                max_scatter,
                source_kind,
                phantom_kind,
                flags: flags_bits,
                phantom_lut_off,
                phantom_lut_len,
                crystal_lut_off,
                crystal_lut_len,
                bs_lut_off,
                bs_lut_len,
                matrix_i: ni as u32,
                matrix_j: nj as u32,
                nrchan: nrchan as u32,
                max_bs_scatter: det.max_scatter_backscatter,
                has_bs,
                proj_idx: proj_idx as u32,
                hv0: hv0 as f32,
                initial_weight: initial_weight as f32,
                cutoff_kev: cfg.params.cutoff_energy_kev() as f32,
                theta_max: theta_max as f32,
                cos_max: theta_max.cos() as f32,
                sin_angle: sin_a as f32,
                cos_angle: cos_a as f32,
                slope_to_t: col.slope_to_t as f32,
                gtf_scale: col.gtf_scale as f32,
                z_detector: col.z_detector_cm as f32,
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
                src_pos: [
                    source.shift_cm.x as f32,
                    source.shift_cm.y as f32,
                    source.shift_cm.z as f32,
                    0.0,
                ],
                src_half: [
                    source.half_dims_cm.x as f32,
                    source.half_dims_cm.y as f32,
                    source.half_dims_cm.z as f32,
                    0.0,
                ],
                phant_half: [
                    phantom.half_dims_cm.x as f32,
                    phantom.half_dims_cm.y as f32,
                    phantom.half_dims_cm.z as f32,
                    0.0,
                ],
                phant_inv_half: [
                    phantom.inv_half_dims_cm.x as f32,
                    phantom.inv_half_dims_cm.y as f32,
                    phantom.inv_half_dims_cm.z as f32,
                    0.0,
                ],
                xray_yield0: ctx.crystal_table.fluorescence_yield[0] as f32,
                xray_k_edge0: ctx.crystal_table.k_binding_energy_kev[0] as f32,
                xray_e_ka: ctx.crystal_table.k_xray_energy_kev[0] as f32,
                xray_e_kb: ctx.crystal_table.k_xray_energy_kev[1] as f32,
                xray_p_ka: ctx.crystal_table.k_xray_rel_prob[0] as f32,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };

            self.queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            self.queue.write_buffer(&proj_buf, 0, &zero_proj);
            self.queue.write_buffer(&spec_buf, 0, &zero_spec);
            self.queue.write_buffer(&stats_buf, 0, &zero_stats);

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("simind-encoder"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("simind-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&proj_buf, 0, &proj_readback, 0, proj_bytes);
            encoder.copy_buffer_to_buffer(&spec_buf, 0, &spec_readback, 0, spec_bytes);
            encoder.copy_buffer_to_buffer(&stats_buf, 0, &stats_readback, 0, stats_bytes);
            self.queue.submit(Some(encoder.finish()));

            let proj_raw: Vec<u32> = self.readback_u32(&proj_readback)?;
            let spec_raw: Vec<u32> = self.readback_u32(&spec_readback)?;
            let stats_raw: Vec<u32> = self.readback_u32(&stats_readback)?;

            for j in 0..nj {
                for i in 0..ni {
                    projections[[proj_idx, j, i]] = f32::from_bits(proj_raw[j * ni + i]);
                }
            }
            for (slot, &bits) in total_spectrum.iter_mut().zip(&spec_raw) {
                *slot += f64::from(f32::from_bits(bits));
            }

            total_hits += u64::from(stats_raw[0]);
            total_entering += f64::from(f32::from_bits(stats_raw[1]));
            total_spec_w += f64::from(f32::from_bits(stats_raw[2]));
            total_prim_w += f64::from(f32::from_bits(stats_raw[3]));
            total_scat_w += f64::from(f32::from_bits(stats_raw[4]));
            for (k, slot) in total_orders.iter_mut().enumerate().take(4) {
                *slot += f64::from(f32::from_bits(stats_raw[5 + k]));
            }
        }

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
        let scatter_to_total = if (total_prim_w + total_scat_w) > 0.0 {
            total_scat_w / (total_prim_w + total_scat_w)
        } else {
            0.0
        };
        let scatter_order_pct: Vec<f64> = total_orders
            .iter()
            .map(|&w| {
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

        let spectrum: Vec<f64> = total_spectrum.iter().map(|&v| v / proj_norm).collect();
        let max_value_spectrum = spectrum.iter().copied().fold(0.0_f64, f64::max);
        let max_value_projection = projections
            .iter()
            .copied()
            .map(f64::from)
            .fold(0.0_f64, f64::max);

        let summary = SimulationSummary {
            input_name: opts.input_name.clone(),
            output_name: opts.output_name.clone(),
            total_histories: total_histories_per_proj,
            detector_hits: total_hits,
            elapsed_secs,
            acceptance_angle_deg: ctx.collimator.acceptance_angle_deg(),
            initial_weight,
            max_value_spectrum,
            max_value_projection,
            count_rate_spectrum: total_spec_rate,
            count_rate_ewindow: ewin_total,
            scatter_to_primary,
            scatter_to_total,
            scatter_order_pct,
            efficiency_ewindow,
            efficiency_spectrum,
            sensitivity_cps_mbq,
            sensitivity_cpm_uci,
            rng_name: format!("xoshiro128++ (wgpu {} / {})", self.backend_name, self.adapter_name),
            command_line: opts.command_line.clone(),
        };

        Ok(SimulationOutput {
            summary,
            spectrum,
            projections,
            scattwin: None,
        })
    }

    fn readback_u32(&self, buf: &wgpu::Buffer) -> Result<Vec<u32>> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::BufferMap(e.to_string()))?
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        let mapped = slice.get_mapped_range();
        let out: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buf.unmap();
        Ok(out)
    }
}

const fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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
