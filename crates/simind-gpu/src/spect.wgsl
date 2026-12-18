// Portable WGSL Monte Carlo SPECT transport compute shader for `simind-gpu`.
// Compatible with Vulkan, Metal, DX12, and WebGPU via `wgpu`.
// Full CPU parity: analytical & 3D voxel phantoms (3D Amanatides-Woo DDA + 8x8x8 macro-voxel
// skipping + dual tissue/bone), analytical & voxel CDF sources, monoenergetic & multi-line
// isotopes, analytical / Monte Carlo / Dual / None collimators, cover layer, backscatter,
// K-X-rays, parametric energy resolution, multi-projection SPECT orbits, and multi-window scoring.

struct SimUniforms {
    // Dispatch & RNG (16 bytes)
    total_histories: u32,
    histories_per_thread: u32,
    seed_lo: u32,
    seed_hi: u32,

    // Modes & flags (16 bytes)
    max_scatter: u32,
    source_kind: u32,       // 1=ellipsoid, 2=box, 3=vert_cyl, 4=horiz_cyl, 5=point, 6=voxel
    phantom_kind: u32,      // 1=ellipsoid, 2=box, 3=vert_cyl, 4=horiz_cyl, 5=voxel
    flags: u32,             // b0=linear_theta, b1=backscatter, b2=xrays_cryst, b3=resolution,
                            // b4=forced_crystal, b5=rect_det, b6=xrays_collim, b7=xrays_cover,
                            // b8=has_cover, b9=has_phantom2, b10=has_bs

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
    collim_mode: u32,       // 0=analytical, 1=mc, 2=dual, 3=none
    collim_hole_shape: u32, // 0=hex, 1=square, 2=circular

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
    src_pos: vec4<f32>,
    src_half: vec4<f32>,       // analytical half-dims OR voxel source voxel_size_cm
    phant_half: vec4<f32>,     // analytical half-dims OR voxel phantom half_dims_cm
    phant_inv_half: vec4<f32>, // analytical inv-half-dims OR voxel phantom inv_voxel_size_cm
    vox_size: vec4<f32>,       // voxel phantom voxel_size_cm
};

struct CsEntry {
    photo: f32,
    compton: f32,
    rayleigh: f32,
    pair: f32,
    total: f32,
    inv_total: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> cfg: SimUniforms;
@group(0) @binding(1) var<storage, read> mat_lut: array<CsEntry>;
@group(0) @binding(2) var<storage, read> aux_f32: array<f32>;
@group(0) @binding(3) var<storage, read> voxel_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> projection: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> spectrum: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

// On-chip workgroup shared memory (LDS: 16 KB proj + 2 KB spec = 18 KB)
var<workgroup> wg_proj: array<atomic<u32>, 4096>;
var<workgroup> wg_spec: array<atomic<u32>, 512>;

const FIXED_SCALE: f32 = 1048576.0;
const INV_FIXED_SCALE: f32 = 1.0 / 1048576.0;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const HALF_SQRT3: f32 = 0.86602540378;
const FWHM_TO_SIGMA: f32 = 0.42466090014;
const ELECTRON_REST_MASS_KEV: f32 = 510.99895;
const INV_ME_C2: f32 = 1.0 / 510.99895;
const INV_HC_ANGSTROM: f32 = 1.0 / 12.39842;

const KN_CDF_NE: u32 = 128u;
const KN_CDF_NU: u32 = 256u;
const KN_CDF_STRIDE: u32 = 257u;
const KN_CDF_INV_SQRT_EMAX_SCALE: f32 = 128.0 / 56.56854249;

// --- Atomic f32 add via CAS ---
fn atomic_add_proj(idx: u32, val: f32) {
    if val == 0.0 { return; }
    var old = atomicLoad(&projection[idx]);
    loop {
        let next = bitcast<u32>(bitcast<f32>(old) + val);
        let res = atomicCompareExchangeWeak(&projection[idx], old, next);
        if res.exchanged { break; }
        old = res.old_value;
    }
}

fn atomic_add_spec(idx: u32, val: f32) {
    if val == 0.0 { return; }
    var old = atomicLoad(&spectrum[idx]);
    loop {
        let next = bitcast<u32>(bitcast<f32>(old) + val);
        let res = atomicCompareExchangeWeak(&spectrum[idx], old, next);
        if res.exchanged { break; }
        old = res.old_value;
    }
}

fn atomic_add_stat(idx: u32, val: f32) {
    if val == 0.0 { return; }
    var old = atomicLoad(&stats[idx]);
    loop {
        let next = bitcast<u32>(bitcast<f32>(old) + val);
        let res = atomicCompareExchangeWeak(&stats[idx], old, next);
        if res.exchanged { break; }
        old = res.old_value;
    }
}

// --- Per-thread xoshiro128++ PRNG ---
fn rotl32(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

fn splitmix32(x_in: u32) -> u32 {
    var z = x_in + 0x9e3779b9u;
    z = (z ^ (z >> 16u)) * 0x85ebca6bu;
    z = (z ^ (z >> 13u)) * 0xc2b2ae35u;
    return z ^ (z >> 16u);
}

fn rng_init(seed_lo: u32, seed_hi: u32, tid: u32, proj_idx: u32) -> vec4<u32> {
    let base = seed_lo ^ (tid * 0x9e3779b1u) ^ (proj_idx * 0x517cc1b7u);
    let s0 = splitmix32(base);
    let s1 = splitmix32(s0 ^ seed_hi ^ 0x6c62272eu);
    let s2 = splitmix32(s1 ^ (tid + 1u));
    let s3 = splitmix32(s2 ^ 0x7f4a7c15u);
    return vec4<u32>(s0 | 1u, s1, s2, s3);
}

fn rng_u32(s: ptr<function, vec4<u32>>) -> u32 {
    let st = *s;
    let result = rotl32(st.x + st.w, 7u) + st.x;
    let t = st.y << 9u;
    var s2 = st.z ^ st.x;
    var s3 = st.w ^ st.y;
    var s1 = st.y ^ s2;
    let s0 = st.x ^ s3;
    s2 = s2 ^ t;
    s3 = rotl32(s3, 11u);
    *s = vec4<u32>(s0, s1, s2, s3);
    return result;
}

fn rng_f32(s: ptr<function, vec4<u32>>) -> f32 {
    return f32(rng_u32(s) >> 8u) * (1.0 / 16777216.0);
}

fn rng_normal_pair(s: ptr<function, vec4<u32>>) -> vec2<f32> {
    let u1 = max(rng_f32(s), 1.0e-30);
    let u2 = rng_f32(s);
    let r = sqrt(-2.0 * log(u1));
    let phi = TAU * u2;
    return vec2<f32>(r * cos(phi), r * sin(phi));
}

// --- Physics LUT helpers ---
fn lookup_cs(energy_kev: f32, off: u32, len: u32) -> CsEntry {
    let max_i = len - 1u;
    let pos = clamp(energy_kev * 2.0, 0.0, f32(max_i));
    let i0 = u32(pos);
    let i1 = min(i0 + 1u, max_i);
    let frac = pos - f32(i0);
    let a = mat_lut[off + i0];
    let b = mat_lut[off + i1];
    let total = a.total + frac * (b.total - a.total);
    let inv_total = select(0.0, 1.0 / total, total > 0.0);
    return CsEntry(
        a.photo + frac * (b.photo - a.photo),
        a.compton + frac * (b.compton - a.compton),
        a.rayleigh + frac * (b.rayleigh - a.rayleigh),
        a.pair + frac * (b.pair - a.pair),
        total,
        inv_total,
        0.0,
        0.0,
    );
}

fn sample_isotope_energy(rng: ptr<function, vec4<u32>>) -> f32 {
    if cfg.iso_len == 0u {
        return cfg.hv0;
    }
    let r = rng_f32(rng);
    var lo = 0u;
    var hi = cfg.iso_len - 1u;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if aux_f32[cfg.iso_off + mid * 2u] < r {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return aux_f32[cfg.iso_off + lo * 2u + 1u];
}

fn lookup_scatter_sf(x_mom: f32, mat_idx: u32) -> f32 {
    let base = cfg.sf_off + mat_idx * 512u;
    if x_mom <= 2.0 {
        let pos = max(x_mom * 200.0, 0.0);
        let i0 = min(u32(pos), 400u);
        let i1 = min(i0 + 1u, 400u);
        let frac = pos - f32(i0);
        return aux_f32[base + i0] + frac * (aux_f32[base + i1] - aux_f32[base + i0]);
    }
    let pos = 400.0 + min((x_mom - 2.0) * 2.0, 111.0);
    let i0 = min(u32(pos), 511u);
    let i1 = min(i0 + 1u, 511u);
    let frac = pos - f32(i0);
    return aux_f32[base + i0] + frac * (aux_f32[base + i1] - aux_f32[base + i0]);
}

fn lookup_form_factor_ratio(x_mom: f32, mat_idx: u32) -> f32 {
    let base = cfg.ff_off + mat_idx * 512u;
    if x_mom <= 4.0 {
        let pos = max(x_mom * 100.0, 0.0);
        let i0 = min(u32(pos), 400u);
        let i1 = min(i0 + 1u, 400u);
        let frac = pos - f32(i0);
        return aux_f32[base + i0] + frac * (aux_f32[base + i1] - aux_f32[base + i0]);
    }
    let pos = 400.0 + min((x_mom - 4.0) * 2.0, 111.0);
    let i0 = min(u32(pos), 511u);
    let i1 = min(i0 + 1u, 511u);
    let frac = pos - f32(i0);
    return aux_f32[base + i0] + frac * (aux_f32[base + i1] - aux_f32[base + i0]);
}

fn forced_rayleigh_pdf(energy_kev: f32, cos_theta: f32, mat_idx: u32) -> f32 {
    let cos_t = clamp(cos_theta, -1.0, 1.0);
    if energy_kev <= 0.0 {
        return 0.75 * (1.0 + cos_t * cos_t);
    }
    let e_over_hc = energy_kev * INV_HC_ANGSTROM;
    if (cfg.flags & 2048u) != 0u {
        let dtheta = PI / 30.0;
        var sum_cw = 0.0;
        var bin_cw = 0.0;
        for (var i = 0u; i <= 30u; i = i + 1u) {
            let theta = f32(i) * dtheta;
            let sin_th = sin(theta);
            let cos_th = cos(theta);
            let x_mom = e_over_hc * sin(0.5 * theta);
            let f_r = lookup_form_factor_ratio(x_mom, mat_idx);
            let cw = (1.0 + cos_th * cos_th) * sin_th * f_r * f_r;
            if cos_th > cos_t {
                bin_cw = cw;
            }
            sum_cw += cw;
        }
        if sum_cw > 0.0 {
            return 31.0 * bin_cw / sum_cw;
        }
        return 0.0;
    }

    // Continuous unit-normalized Rayleigh phase function (fortran_v8_compat == false)
    let x_max = e_over_hc;
    if x_max <= 1.0e-6 {
        return 0.75 * (1.0 + cos_t * cos_t);
    }
    let x_eval = x_max * sqrt(max(0.5 * (1.0 - cos_t), 0.0));
    let f_eval = lookup_form_factor_ratio(x_eval, mat_idx);
    if f_eval <= 0.0 {
        return 0.0;
    }
    let inv_xmax2 = 1.0 / (x_max * x_max);
    var sum = 0.0;
    let x1 = min(x_max, 4.0);
    let dx1 = x1 * (1.0 / 32.0);
    for (var i = 0u; i < 32u; i = i + 1u) {
        let x = (f32(i) + 0.5) * dx1;
        let mu = 1.0 - 2.0 * x * x * inv_xmax2;
        let fr = lookup_form_factor_ratio(x, mat_idx);
        sum += x * (1.0 + mu * mu) * fr * fr * dx1;
    }
    if x_max > 4.0 {
        let x2 = min(x_max, 60.0);
        let dx2 = (x2 - 4.0) * (1.0 / 24.0);
        for (var i = 0u; i < 24u; i = i + 1u) {
            let x = 4.0 + (f32(i) + 0.5) * dx2;
            let mu = 1.0 - 2.0 * x * x * inv_xmax2;
            let fr = lookup_form_factor_ratio(x, mat_idx);
            sum += x * (1.0 + mu * mu) * fr * fr * dx2;
        }
    }
    if x_max > 60.0 {
        let dx3 = (x_max - 60.0) * (1.0 / 8.0);
        let fr_tail = lookup_form_factor_ratio(60.0, mat_idx);
        let fr2 = fr_tail * fr_tail;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let x = 60.0 + (f32(i) + 0.5) * dx3;
            let mu = 1.0 - 2.0 * x * x * inv_xmax2;
            sum += x * (1.0 + mu * mu) * fr2 * dx3;
        }
    }
    let norm = 2.0 * inv_xmax2 * sum;
    if norm > 1.0e-12 {
        return (1.0 + cos_t * cos_t) * f_eval * f_eval / norm;
    }
    return 0.75 * (1.0 + cos_t * cos_t);
}

// Exact q = x^2 CDF inversion of [F(x, Z)/F(0)]^2 + Thomson (1 + cos^2)/2 rejection
fn rayleigh_scatter(energy_kev: f32, mat_idx: u32, rng: ptr<function, vec4<u32>>) -> f32 {
    if energy_kev <= 0.0 {
        return 1.0;
    }
    let base = cfg.ray_off + mat_idx * 128u;
    let e_over_hc = energy_kev * INV_HC_ANGSTROM;
    let q_max = e_over_hc * e_over_hc;
    let q_last = aux_f32[base + 63u * 2u];
    var a_max = aux_f32[base + 63u * 2u + 1u];
    if q_max < q_last {
        var lo = 0u;
        var hi = 63u;
        while lo < hi {
            let mid = (lo + hi) >> 1u;
            if aux_f32[base + mid * 2u] < q_max {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if lo == 0u {
            a_max = 0.0;
        } else {
            let i0 = lo - 1u;
            let q0 = aux_f32[base + i0 * 2u];
            let q1 = aux_f32[base + lo * 2u];
            let a0 = aux_f32[base + i0 * 2u + 1u];
            let a1 = aux_f32[base + lo * 2u + 1u];
            let frac = (q_max - q0) / max(q1 - q0, 1.0e-30);
            a_max = a0 + frac * (a1 - a0);
        }
    }
    if a_max <= 0.0 {
        return 1.0;
    }
    let inv_q_max = 1.0 / q_max;
    for (var iter = 0u; iter < 64u; iter = iter + 1u) {
        let a_tgt = rng_f32(rng) * a_max;
        var lo = 0u;
        var hi = 63u;
        while lo < hi {
            let mid = (lo + hi) >> 1u;
            if aux_f32[base + mid * 2u + 1u] < a_tgt {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        var q = aux_f32[base];
        if lo > 0u {
            let i0 = lo - 1u;
            let a0 = aux_f32[base + i0 * 2u + 1u];
            let a1 = aux_f32[base + lo * 2u + 1u];
            let q0 = aux_f32[base + i0 * 2u];
            let q1 = aux_f32[base + lo * 2u];
            let frac = (a_tgt - a0) / max(a1 - a0, 1.0e-30);
            q = q0 + frac * (q1 - q0);
        }
        let cos_t = clamp(1.0 - 2.0 * q * inv_q_max, -1.0, 1.0);
        if rng_f32(rng) <= 0.5 * (1.0 + cos_t * cos_t) {
            return cos_t;
        }
    }
    return 1.0;
}

fn sample_kn_cos(energy_kev: f32, u: f32) -> f32 {
    let e_pos = clamp(sqrt(max(energy_kev, 0.0)) * KN_CDF_INV_SQRT_EMAX_SCALE, 0.0, f32(KN_CDF_NE));
    let ie0 = min(u32(e_pos), KN_CDF_NE - 1u);
    let fe = e_pos - f32(ie0);
    let u_pos = clamp(u, 0.0, 1.0) * f32(KN_CDF_NU);
    let iu0 = min(u32(u_pos), KN_CDF_NU - 1u);
    let fu = u_pos - f32(iu0);

    let r0 = ie0 * KN_CDF_STRIDE;
    let r1 = (ie0 + 1u) * KN_CDF_STRIDE;
    let c00 = aux_f32[r0 + iu0];
    let c01 = aux_f32[r0 + iu0 + 1u];
    let c10 = aux_f32[r1 + iu0];
    let c11 = aux_f32[r1 + iu0 + 1u];
    let c0 = c00 + fu * (c01 - c00);
    let c1 = c10 + fu * (c11 - c10);
    return clamp(c0 + fe * (c1 - c0), -1.0, 1.0);
}

fn sample_kn_kahn(alpha: f32, rng: ptr<function, vec4<u32>>) -> f32 {
    let a2 = 2.0 * alpha;
    let p_branch = (1.0 + a2) / (9.0 + a2);
    for (var k = 0u; k < 64u; k = k + 1u) {
        let r1 = rng_f32(rng);
        let r2 = rng_f32(rng);
        let r3 = rng_f32(rng);
        if r1 <= p_branch {
            let x = 1.0 + a2 * r2;
            let inv_x = 1.0 / x;
            let sin2 = 1.0 - (1.0 - (x - 1.0) / alpha) * (1.0 - (x - 1.0) / alpha);
            if r3 <= 4.0 * (inv_x - inv_x * inv_x) && sin2 >= -1.0e-5 {
                return clamp(1.0 - (x - 1.0) / alpha, -1.0, 1.0);
            }
        } else {
            let x = (1.0 + a2) / (1.0 + a2 * r2);
            let cos_t = 1.0 - (x - 1.0) / alpha;
            if r3 <= 0.5 * (cos_t * cos_t + 1.0 / x) {
                return clamp(cos_t, -1.0, 1.0);
            }
        }
    }
    return 1.0;
}

fn compton_scatter(energy_kev: f32, mat_idx: u32, rng: ptr<function, vec4<u32>>) -> vec2<f32> {
    let alpha = energy_kev * INV_ME_C2;
    for (var iter = 0u; iter < 64u; iter = iter + 1u) {
        var cos_t = 1.0;
        if energy_kev > 3200.0 {
            cos_t = sample_kn_kahn(alpha, rng);
        } else {
            cos_t = sample_kn_cos(energy_kev, rng_f32(rng));
        }
        let omc = max(1.0 - cos_t, 0.0);
        let x_mom = energy_kev * sqrt(0.5 * omc) * INV_HC_ANGSTROM;
        let sf = lookup_scatter_sf(x_mom, mat_idx);
        if sf >= 1.0 || rng_f32(rng) <= sf {
            let eps = 1.0 / (1.0 + alpha * omc);
            return vec2<f32>(cos_t, energy_kev * eps);
        }
    }
    return vec2<f32>(1.0, energy_kev);
}

fn forced_compton(energy_kev: f32, cos_theta: f32) -> vec2<f32> {
    let cos_t = clamp(cos_theta, -1.0, 1.0);
    let alpha = energy_kev * INV_ME_C2;
    let inv_eps = 1.0 + alpha * (1.0 - cos_t);
    let eps = 1.0 / inv_eps;
    let new_e = energy_kev * eps;
    let sin2 = max(1.0 - cos_t * cos_t, 0.0);
    let dsig = eps * eps * (eps + inv_eps - sin2);

    var inv_4pi = 0.0;
    if energy_kev <= 3023.5 {
        let pos = clamp(energy_kev * 2.0, 0.0, 6047.0);
        let i0 = u32(pos);
        let i1 = min(i0 + 1u, 6047u);
        let frac = pos - f32(i0);
        let l0 = aux_f32[cfg.kn_4pi_off + i0];
        let l1 = aux_f32[cfg.kn_4pi_off + i1];
        inv_4pi = l0 + frac * (l1 - l0);
    } else {
        // Exact total Klein-Nishina reduced integral (sigma_tot / r_e^2) above 3023.5 keV
        let a2 = 2.0 * alpha;
        let ln_1_2a = log(1.0 + a2);
        let t1 = ((1.0 + alpha) / (alpha * alpha)) * (2.0 * (1.0 + alpha) / (1.0 + a2) - ln_1_2a / alpha);
        let t2 = ln_1_2a / a2;
        let t3 = (1.0 + 3.0 * alpha) / ((1.0 + a2) * (1.0 + a2));
        let sigma_red = 2.0 * PI * max(t1 + t2 - t3, 1.0e-12);
        inv_4pi = (2.0 * PI) / sigma_red;
    }
    return vec2<f32>(new_e, dsig * inv_4pi);
}

// Multi-element K-X-ray fluorescence (`slot`: 0=crystal, 1=collimator, 2=cover)
fn sample_k_xray_mat(energy: f32, slot: u32, rng: ptr<function, vec4<u32>>) -> f32 {
    let mbase = cfg.xray_off + slot * 18u;
    let m0 = aux_f32[mbase];
    let m1 = aux_f32[mbase + 6u];
    let m2 = aux_f32[mbase + 12u];
    let r_el = rng_f32(rng);
    var chosen = 3u;
    if r_el < m0 {
        chosen = 0u;
    } else if r_el < m0 + m1 {
        chosen = 1u;
    } else if r_el < m0 + m1 + m2 {
        chosen = 2u;
    } else {
        return 0.0;
    }
    let cbase = mbase + chosen * 6u;
    let k_bind = aux_f32[cbase + 1u];
    let yld = aux_f32[cbase + 2u];
    if yld <= 0.0 || k_bind <= 0.0 || energy < k_bind {
        return 0.0;
    }
    let rx = rng_f32(rng);
    if rx > yld {
        return 0.0;
    }
    let e_ka = aux_f32[cbase + 3u];
    let e_kb = aux_f32[cbase + 4u];
    let p_ka = aux_f32[cbase + 5u];
    let ex = select(e_kb, e_ka, rx <= yld * p_ka || e_kb <= 0.0);
    return select(0.0, ex, ex > 0.0 && ex < energy);
}

// --- Direction helpers ---
fn sample_isotropic(rng: ptr<function, vec4<u32>>) -> vec3<f32> {
    let cos_t = 2.0 * rng_f32(rng) - 1.0;
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = TAU * rng_f32(rng);
    return vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
}

fn rotate_dir(dir: vec3<f32>, cos_t: f32, phi: f32) -> vec3<f32> {
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let c_phi = cos(phi);
    let s_phi = sin(phi);
    let perp_sq = dir.x * dir.x + dir.y * dir.y;
    if perp_sq > 1.0e-20 {
        let perp = sqrt(perp_sq);
        let sp = sin_t / perp;
        return vec3<f32>(
            sp * (dir.x * dir.z * c_phi - dir.y * s_phi) + dir.x * cos_t,
            sp * (dir.y * dir.z * c_phi + dir.x * s_phi) + dir.y * cos_t,
            -sin_t * c_phi * perp + dir.z * cos_t,
        );
    }
    let sgn = select(-1.0, 1.0, dir.z >= 0.0);
    return vec3<f32>(sin_t * c_phi, sin_t * s_phi, sgn * cos_t);
}

fn rotate_x(v: vec3<f32>, sin_a: f32, cos_a: f32) -> vec3<f32> {
    return vec3<f32>(v.x, v.y * cos_a - v.z * sin_a, v.y * sin_a + v.z * cos_a);
}

// --- Analytical & Voxel Source sampling ---
fn sample_source_pos(rng: ptr<function, vec4<u32>>) -> vec3<f32> {
    if cfg.source_kind == 5u {
        return cfg.src_pos.xyz;
    }
    if cfg.source_kind == 6u {
        if cfg.vox_src_len == 0u {
            return cfg.src_pos.xyz;
        }
        let r = rng_f32(rng);
        var lo = 0u;
        var hi = cfg.vox_src_len - 1u;
        while lo < hi {
            let mid = (lo + hi) >> 1u;
            if voxel_f32[cfg.vox_src_off + mid * 4u + 3u] < r {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        let base = cfg.vox_src_off + lo * 4u;
        let p0 = vec3<f32>(voxel_f32[base], voxel_f32[base + 1u], voxel_f32[base + 2u]);
        return p0 + vec3<f32>(rng_f32(rng), rng_f32(rng), rng_f32(rng)) * cfg.src_half.xyz;
    }
    if cfg.source_kind == 2u {
        let local = vec3<f32>(
            (2.0 * rng_f32(rng) - 1.0) * cfg.src_half.x,
            (2.0 * rng_f32(rng) - 1.0) * cfg.src_half.y,
            (2.0 * rng_f32(rng) - 1.0) * cfg.src_half.z,
        );
        return local + cfg.src_pos.xyz;
    }
    if cfg.source_kind == 1u {
        for (var i = 0u; i < 64u; i = i + 1u) {
            let rx = 2.0 * rng_f32(rng) - 1.0;
            let ry = 2.0 * rng_f32(rng) - 1.0;
            let rz = 2.0 * rng_f32(rng) - 1.0;
            if rx * rx + ry * ry + rz * rz <= 1.0 {
                return vec3<f32>(rx, ry, rz) * cfg.src_half.xyz + cfg.src_pos.xyz;
            }
        }
        return cfg.src_pos.xyz;
    }
    // Cylinder (3=vert_cyl along Z, 4=horiz_cyl along X)
    let r = sqrt(rng_f32(rng));
    let phi = TAU * rng_f32(rng);
    let u = r * cos(phi);
    let v = r * sin(phi);
    let a = 2.0 * rng_f32(rng) - 1.0;
    if cfg.source_kind == 3u {
        return vec3<f32>(u * cfg.src_half.x, v * cfg.src_half.y, a * cfg.src_half.z) + cfg.src_pos.xyz;
    }
    return vec3<f32>(a * cfg.src_half.x, u * cfg.src_half.y, v * cfg.src_half.z) + cfg.src_pos.xyz;
}

// --- Analytical & Voxel Phantom geometry ---
fn phantom_contains(pos: vec3<f32>) -> bool {
    let h = cfg.phant_half.xyz;
    if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 {
        return false;
    }
    if cfg.phantom_kind == 5u {
        return abs(pos.x) < h.x && abs(pos.y) < h.y && abs(pos.z) < h.z;
    }
    if cfg.phantom_kind == 4u {
        let py = pos.y * cfg.phant_inv_half.y;
        let pz = pos.z * cfg.phant_inv_half.z;
        return abs(pos.x) <= h.x && (py * py + pz * pz) <= 1.0;
    }
    if cfg.phantom_kind == 1u {
        let q = pos * cfg.phant_inv_half.xyz;
        return dot(q, q) <= 1.0;
    }
    if cfg.phantom_kind == 2u {
        return abs(pos.x) <= h.x && abs(pos.y) <= h.y && abs(pos.z) <= h.z;
    }
    let px = pos.x * cfg.phant_inv_half.x;
    let py = pos.y * cfg.phant_inv_half.y;
    return abs(pos.z) <= h.z && (px * px + py * py) <= 1.0;
}

// Entry distance and interior chord length `vec2(t_enter, chord)` for arbitrary (interior or exterior) rays.
fn ray_entry_and_chord_analytical(pos: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
    let h = cfg.phant_half.xyz;
    if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 {
        return vec2<f32>(0.0, 0.0);
    }
    if cfg.phantom_kind == 2u {
        var t0 = -1.0e30;
        var t1 = 1.0e30;
        for (var axis = 0u; axis < 3u; axis = axis + 1u) {
            let p_a = pos[axis];
            let d_a = dir[axis];
            let h_a = h[axis];
            if abs(d_a) < 1.0e-7 {
                if abs(p_a) > h_a { return vec2<f32>(0.0, 0.0); }
            } else {
                let inv_d = 1.0 / d_a;
                let ta = (-h_a - p_a) * inv_d;
                let tb = (h_a - p_a) * inv_d;
                t0 = max(t0, min(ta, tb));
                t1 = min(t1, max(ta, tb));
            }
        }
        let t_start = max(t0, 0.0);
        return select(vec2<f32>(0.0, 0.0), vec2<f32>(t_start, t1 - t_start), t1 > t_start);
    }
    if cfg.phantom_kind == 1u {
        let p = pos * cfg.phant_inv_half.xyz;
        let d = dir * cfg.phant_inv_half.xyz;
        let a = dot(d, d);
        if a <= 1.0e-12 { return vec2<f32>(0.0, 0.0); }
        let b = dot(p, d);
        let c = dot(p, p) - 1.0;
        let disc = b * b - a * c;
        if disc <= 0.0 { return vec2<f32>(0.0, 0.0); }
        let s = sqrt(disc);
        let t_start = max((-b - s) / a, 0.0);
        let t1 = (-b + s) / a;
        return select(vec2<f32>(0.0, 0.0), vec2<f32>(t_start, t1 - t_start), t1 > t_start);
    }
    // Cylinders (4=horizontal along X, 3=vertical along Z)
    let is_horiz = cfg.phantom_kind == 4u;
    let p_ax = select(pos.z, pos.x, is_horiz);
    let d_ax = select(dir.z, dir.x, is_horiz);
    let h_ax = select(h.z, h.x, is_horiz);
    var ta0 = -1.0e30;
    var ta1 = 1.0e30;
    if abs(d_ax) < 1.0e-7 {
        if abs(p_ax) > h_ax { return vec2<f32>(0.0, 0.0); }
    } else {
        let inv_d = 1.0 / d_ax;
        let s0 = (-h_ax - p_ax) * inv_d;
        let s1 = (h_ax - p_ax) * inv_d;
        ta0 = min(s0, s1);
        ta1 = max(s0, s1);
    }
    let u0 = select(pos.x * cfg.phant_inv_half.x, pos.y * cfg.phant_inv_half.y, is_horiz);
    let du = select(dir.x * cfg.phant_inv_half.x, dir.y * cfg.phant_inv_half.y, is_horiz);
    let v0 = select(pos.y * cfg.phant_inv_half.y, pos.z * cfg.phant_inv_half.z, is_horiz);
    let dv = select(dir.y * cfg.phant_inv_half.y, dir.z * cfg.phant_inv_half.z, is_horiz);
    let a = du * du + dv * dv;
    let b = u0 * du + v0 * dv;
    let c = u0 * u0 + v0 * v0 - 1.0;
    var tr0 = -1.0e30;
    var tr1 = 1.0e30;
    if a <= 1.0e-12 {
        if c > 0.0 { return vec2<f32>(0.0, 0.0); }
    } else {
        let disc = b * b - a * c;
        if disc <= 0.0 { return vec2<f32>(0.0, 0.0); }
        let s = sqrt(disc);
        tr0 = (-b - s) / a;
        tr1 = (-b + s) / a;
    }
    let t_start = max(max(ta0, tr0), 0.0);
    let t1 = min(ta1, tr1);
    return select(vec2<f32>(0.0, 0.0), vec2<f32>(t_start, t1 - t_start), t1 > t_start);
}

fn path_to_exit_analytical(pos: vec3<f32>, dir: vec3<f32>) -> f32 {
    if cfg.phant_half.x <= 0.0 || cfg.phant_half.y <= 0.0 || cfg.phant_half.z <= 0.0 {
        return 0.0;
    }
    if cfg.phantom_kind == 4u {
        let py = pos.y * cfg.phant_inv_half.y;
        let pz = pos.z * cfg.phant_inv_half.z;
        let dy = dir.y * cfg.phant_inv_half.y;
        let dz = dir.z * cfg.phant_inv_half.z;
        let a = dy * dy + dz * dz;
        var t = 1.0e30;
        if a > 1.0e-12 {
            let b = py * dy + pz * dz;
            let c = py * py + pz * pz - 1.0;
            let disc = max(b * b - a * c, 0.0);
            t = max((-b + sqrt(disc)) / a, 0.0);
        }
        if abs(dir.x) > 1.0e-7 {
            let x_hit = pos.x + dir.x * t;
            if t >= 1.0e29 || abs(x_hit) > cfg.phant_half.x {
                let cap = select(-cfg.phant_half.x, cfg.phant_half.x, dir.x > 0.0);
                t = max((cap - pos.x) / dir.x, 0.0);
            }
        }
        return select(0.0, t, t < 1.0e29);
    }
    if cfg.phantom_kind == 1u {
        let p = pos * cfg.phant_inv_half.xyz;
        let d = dir * cfg.phant_inv_half.xyz;
        let a = dot(d, d);
        if a <= 0.0 { return 0.0; }
        let b = dot(p, d);
        let c = dot(p, p) - 1.0;
        return max((-b + sqrt(max(b * b - a * c, 0.0))) / a, 0.0);
    }
    if cfg.phantom_kind == 2u {
        var t_min = 1.0e30;
        if abs(dir.x) > 1.0e-7 {
            let b = select(-cfg.phant_half.x, cfg.phant_half.x, dir.x > 0.0);
            let tx = (b - pos.x) / dir.x;
            if tx >= 0.0 && tx < t_min { t_min = tx; }
        }
        if abs(dir.y) > 1.0e-7 {
            let b = select(-cfg.phant_half.y, cfg.phant_half.y, dir.y > 0.0);
            let ty = (b - pos.y) / dir.y;
            if ty >= 0.0 && ty < t_min { t_min = ty; }
        }
        if abs(dir.z) > 1.0e-7 {
            let b = select(-cfg.phant_half.z, cfg.phant_half.z, dir.z > 0.0);
            let tz = (b - pos.z) / dir.z;
            if tz >= 0.0 && tz < t_min { t_min = tz; }
        }
        return select(0.0, t_min, t_min < 1.0e29);
    }
    // Vertical cylinder along Z
    let px = pos.x * cfg.phant_inv_half.x;
    let py = pos.y * cfg.phant_inv_half.y;
    let dx = dir.x * cfg.phant_inv_half.x;
    let dy = dir.y * cfg.phant_inv_half.y;
    let a = dx * dx + dy * dy;
    var t = 1.0e30;
    if a > 1.0e-12 {
        let b = px * dx + py * dy;
        let c = px * px + py * py - 1.0;
        t = max((-b + sqrt(max(b * b - a * c, 0.0))) / a, 0.0);
    }
    if abs(dir.z) > 1.0e-7 {
        let z_hit = pos.z + dir.z * t;
        if t >= 1.0e29 || abs(z_hit) > cfg.phant_half.z {
            let cap = select(-cfg.phant_half.z, cfg.phant_half.z, dir.z > 0.0);
            t = max((cap - pos.z) / dir.z, 0.0);
        }
    }
    return select(0.0, t, t < 1.0e29);
}

// --- 3D Voxel Phantom exact Amanatides-Woo DDA + 8x8x8 empty macro-voxel skipping ---
fn voxel_mass_atten_pair(energy_kev: f32) -> vec2<f32> {
    let cs1 = lookup_cs(energy_kev, cfg.phantom_lut_off, cfg.phantom_lut_len);
    let mu1 = cs1.total * cfg.phantom_inv_dens;
    if (cfg.flags & 512u) != 0u && cfg.phantom2_lut_len > 0u {
        let cs2 = lookup_cs(energy_kev, cfg.phantom2_lut_off, cfg.phantom2_lut_len);
        return vec2<f32>(mu1, cs2.total * cfg.phantom2_inv_dens);
    }
    return vec2<f32>(mu1, mu1);
}

fn voxel_dist_to_macro_exit(p: vec3<f32>, dir: vec3<f32>, bk: u32, bj: u32, bi: u32) -> f32 {
    let mv = cfg.vox_size.xyz * 8.0;
    let h = cfg.phant_half.xyz;
    var tx = 1.0e30;
    if dir.x > 1.0e-7 {
        tx = (f32(bk + 1u) * mv.x - h.x - p.x) / dir.x;
    } else if dir.x < -1.0e-7 {
        tx = (f32(bk) * mv.x - h.x - p.x) / dir.x;
    }
    var ty = 1.0e30;
    if dir.y > 1.0e-7 {
        ty = (f32(bi + 1u) * mv.y - h.y - p.y) / dir.y;
    } else if dir.y < -1.0e-7 {
        ty = (f32(bi) * mv.y - h.y - p.y) / dir.y;
    }
    var tz = 1.0e30;
    if dir.z > 1.0e-7 {
        tz = (f32(bj + 1u) * mv.z - h.z - p.z) / dir.z;
    } else if dir.z < -1.0e-7 {
        tz = (f32(bj) * mv.z - h.z - p.z) / dir.z;
    }
    return max(min(tx, min(ty, tz)), 0.0);
}

fn voxel_optical_depth_to_exit(pos: vec3<f32>, dir: vec3<f32>, energy_kev: f32) -> f32 {
    let mu_pair = voxel_mass_atten_pair(energy_kev);
    let mu1 = mu_pair.x;
    let mu2 = mu_pair.y;
    if mu1 <= 0.0 && mu2 <= 0.0 {
        return 0.0;
    }

    let h = cfg.phant_half.xyz;
    let inv_v = cfg.phant_inv_half.xyz;
    let v = cfg.vox_size.xyz;
    let nk = i32(cfg.vox_nk);
    let nj = i32(cfg.vox_nj);
    let ni = i32(cfg.vox_ni);

    // Clip ray to bounding box
    var t_enter = 0.0;
    var t_exit = 1.0e30;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let p_a = pos[axis];
        let d_a = dir[axis];
        let h_a = h[axis];
        if abs(d_a) < 1.0e-7 {
            if abs(p_a) > h_a { return 0.0; }
        } else {
            let inv_d = 1.0 / d_a;
            let t0 = (-h_a - p_a) * inv_d;
            let t1 = (h_a - p_a) * inv_d;
            t_enter = max(t_enter, min(t0, t1));
            t_exit = min(t_exit, max(t0, t1));
        }
    }
    if t_exit <= t_enter { return 0.0; }

    var t_cur = t_enter;
    let p_start = pos + dir * (t_cur + 1.0e-5);
    var k = clamp(i32(floor((p_start.x + h.x) * inv_v.x)), 0, nk - 1);
    var i = clamp(i32(floor((p_start.y + h.y) * inv_v.y)), 0, ni - 1);
    var j = clamp(i32(floor((p_start.z + h.z) * inv_v.z)), 0, nj - 1);

    let step_k = select(-1, 1, dir.x >= 0.0);
    let step_i = select(-1, 1, dir.y >= 0.0);
    let step_j = select(-1, 1, dir.z >= 0.0);

    let t_delta_k = select(1.0e30, v.x / abs(dir.x), abs(dir.x) > 1.0e-7);
    let t_delta_i = select(1.0e30, v.y / abs(dir.y), abs(dir.y) > 1.0e-7);
    let t_delta_j = select(1.0e30, v.z / abs(dir.z), abs(dir.z) > 1.0e-7);

    var t_max_k = 1.0e30;
    if dir.x > 1.0e-7 {
        t_max_k = t_cur + (f32(k + 1) * v.x - h.x - (pos.x + dir.x * t_cur)) / dir.x;
    } else if dir.x < -1.0e-7 {
        t_max_k = t_cur + (f32(k) * v.x - h.x - (pos.x + dir.x * t_cur)) / dir.x;
    }
    var t_max_i = 1.0e30;
    if dir.y > 1.0e-7 {
        t_max_i = t_cur + (f32(i + 1) * v.y - h.y - (pos.y + dir.y * t_cur)) / dir.y;
    } else if dir.y < -1.0e-7 {
        t_max_i = t_cur + (f32(i) * v.y - h.y - (pos.y + dir.y * t_cur)) / dir.y;
    }
    var t_max_j = 1.0e30;
    if dir.z > 1.0e-7 {
        t_max_j = t_cur + (f32(j + 1) * v.z - h.z - (pos.z + dir.z * t_cur)) / dir.z;
    } else if dir.z < -1.0e-7 {
        t_max_j = t_cur + (f32(j) * v.z - h.z - (pos.z + dir.z * t_cur)) / dir.z;
    }

    var tau = 0.0;
    let max_dda = (cfg.vox_nk + cfg.vox_nj + cfg.vox_ni) * 2u + 16u;
    for (var iter = 0u; iter < max_dda; iter = iter + 1u) {
        if k < 0 || k >= nk || j < 0 || j >= nj || i < 0 || i >= ni || t_cur >= t_exit {
            break;
        }
        let bk = u32(k) >> 3u;
        let bj = u32(j) >> 3u;
        let bi = u32(i) >> 3u;
        let m_idx = cfg.vox_macro_off + (bk * cfg.vox_mj + bj) * cfg.vox_mi + bi;
        if voxel_f32[m_idx] <= 0.0 {
            let dt_m = voxel_dist_to_macro_exit(pos + dir * t_cur, dir, bk, bj, bi);
            let eps_m = max(1.0e-4, 1.6e-5 * (abs(t_cur) + dt_m + max(h.x, max(h.y, h.z))));
            let t_jump = min(t_cur + dt_m + eps_m, t_exit);
            if t_jump >= t_exit { break; }
            let p_new = pos + dir * t_jump;
            let nk_new = clamp(i32(floor((p_new.x + h.x) * inv_v.x)), 0, nk - 1);
            let ni_new = clamp(i32(floor((p_new.y + h.y) * inv_v.y)), 0, ni - 1);
            let nj_new = clamp(i32(floor((p_new.z + h.z) * inv_v.z)), 0, nj - 1);
            if (u32(nk_new) >> 3u) != bk || (u32(nj_new) >> 3u) != bj || (u32(ni_new) >> 3u) != bi {
                t_cur = t_jump;
                k = nk_new;
                i = ni_new;
                j = nj_new;
                if dir.x > 1.0e-7 {
                    t_max_k = t_cur + (f32(k + 1) * v.x - h.x - p_new.x) / dir.x;
                } else if dir.x < -1.0e-7 {
                    t_max_k = t_cur + (f32(k) * v.x - h.x - p_new.x) / dir.x;
                }
                if dir.y > 1.0e-7 {
                    t_max_i = t_cur + (f32(i + 1) * v.y - h.y - p_new.y) / dir.y;
                } else if dir.y < -1.0e-7 {
                    t_max_i = t_cur + (f32(i) * v.y - h.y - p_new.y) / dir.y;
                }
                if dir.z > 1.0e-7 {
                    t_max_j = t_cur + (f32(j + 1) * v.z - h.z - p_new.z) / dir.z;
                } else if dir.z < -1.0e-7 {
                    t_max_j = t_cur + (f32(j) * v.z - h.z - p_new.z) / dir.z;
                }
                continue;
            }
        }

        let rho = voxel_f32[(u32(k) * cfg.vox_nj + u32(j)) * cfg.vox_ni + u32(i)];
        let t_next = min(t_exit, min(t_max_k, min(t_max_i, t_max_j)));
        let seg = max(t_next - t_cur, 0.0);
        if rho > 0.0 && seg > 0.0 {
            let mu_m = select(mu1, mu2, rho > cfg.bone_threshold);
            tau += rho * mu_m * seg;
        }
        t_cur = t_next;
        if t_max_k <= t_max_i && t_max_k <= t_max_j {
            k += step_k;
            t_max_k += t_delta_k;
        } else if t_max_i <= t_max_j {
            i += step_i;
            t_max_i += t_delta_i;
        } else {
            j += step_j;
            t_max_j += t_delta_j;
        }
    }
    return tau;
}

// Step along ray inside voxel phantom until cumulative optical depth reaches `target_tau`.
// Returns vec4(hit_pos.xyz, flag): flag = -1.0 if escaped, 0.0 if primary material, 1.0 if bone.
fn voxel_step_by_optical_depth(pos: vec3<f32>, dir: vec3<f32>, target_tau: f32, energy_kev: f32) -> vec4<f32> {
    let mu_pair = voxel_mass_atten_pair(energy_kev);
    let mu1 = mu_pair.x;
    let mu2 = mu_pair.y;
    if mu1 <= 0.0 && mu2 <= 0.0 {
        return vec4<f32>(pos, -1.0);
    }

    let h = cfg.phant_half.xyz;
    let inv_v = cfg.phant_inv_half.xyz;
    let v = cfg.vox_size.xyz;
    let nk = i32(cfg.vox_nk);
    let nj = i32(cfg.vox_nj);
    let ni = i32(cfg.vox_ni);

    var t_enter = 0.0;
    var t_exit = 1.0e30;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let p_a = pos[axis];
        let d_a = dir[axis];
        let h_a = h[axis];
        if abs(d_a) < 1.0e-7 {
            if abs(p_a) > h_a { return vec4<f32>(pos, -1.0); }
        } else {
            let inv_d = 1.0 / d_a;
            let t0 = (-h_a - p_a) * inv_d;
            let t1 = (h_a - p_a) * inv_d;
            t_enter = max(t_enter, min(t0, t1));
            t_exit = min(t_exit, max(t0, t1));
        }
    }
    if t_exit <= t_enter { return vec4<f32>(pos, -1.0); }

    var t_cur = t_enter;
    let p_start = pos + dir * (t_cur + 1.0e-5);
    var k = clamp(i32(floor((p_start.x + h.x) * inv_v.x)), 0, nk - 1);
    var i = clamp(i32(floor((p_start.y + h.y) * inv_v.y)), 0, ni - 1);
    var j = clamp(i32(floor((p_start.z + h.z) * inv_v.z)), 0, nj - 1);

    let step_k = select(-1, 1, dir.x >= 0.0);
    let step_i = select(-1, 1, dir.y >= 0.0);
    let step_j = select(-1, 1, dir.z >= 0.0);

    let t_delta_k = select(1.0e30, v.x / abs(dir.x), abs(dir.x) > 1.0e-7);
    let t_delta_i = select(1.0e30, v.y / abs(dir.y), abs(dir.y) > 1.0e-7);
    let t_delta_j = select(1.0e30, v.z / abs(dir.z), abs(dir.z) > 1.0e-7);

    var t_max_k = 1.0e30;
    if dir.x > 1.0e-7 {
        t_max_k = t_cur + (f32(k + 1) * v.x - h.x - (pos.x + dir.x * t_cur)) / dir.x;
    } else if dir.x < -1.0e-7 {
        t_max_k = t_cur + (f32(k) * v.x - h.x - (pos.x + dir.x * t_cur)) / dir.x;
    }
    var t_max_i = 1.0e30;
    if dir.y > 1.0e-7 {
        t_max_i = t_cur + (f32(i + 1) * v.y - h.y - (pos.y + dir.y * t_cur)) / dir.y;
    } else if dir.y < -1.0e-7 {
        t_max_i = t_cur + (f32(i) * v.y - h.y - (pos.y + dir.y * t_cur)) / dir.y;
    }
    var t_max_j = 1.0e30;
    if dir.z > 1.0e-7 {
        t_max_j = t_cur + (f32(j + 1) * v.z - h.z - (pos.z + dir.z * t_cur)) / dir.z;
    } else if dir.z < -1.0e-7 {
        t_max_j = t_cur + (f32(j) * v.z - h.z - (pos.z + dir.z * t_cur)) / dir.z;
    }

    var acc_tau = 0.0;
    let max_dda = (cfg.vox_nk + cfg.vox_nj + cfg.vox_ni) * 2u + 16u;
    for (var iter = 0u; iter < max_dda; iter = iter + 1u) {
        if k < 0 || k >= nk || j < 0 || j >= nj || i < 0 || i >= ni || t_cur >= t_exit {
            break;
        }
        let bk = u32(k) >> 3u;
        let bj = u32(j) >> 3u;
        let bi = u32(i) >> 3u;
        let m_idx = cfg.vox_macro_off + (bk * cfg.vox_mj + bj) * cfg.vox_mi + bi;
        if voxel_f32[m_idx] <= 0.0 {
            let dt_m = voxel_dist_to_macro_exit(pos + dir * t_cur, dir, bk, bj, bi);
            let eps_m = max(1.0e-4, 1.6e-5 * (abs(t_cur) + dt_m + max(h.x, max(h.y, h.z))));
            let t_jump = min(t_cur + dt_m + eps_m, t_exit);
            if t_jump >= t_exit { break; }
            let p_new = pos + dir * t_jump;
            let nk_new = clamp(i32(floor((p_new.x + h.x) * inv_v.x)), 0, nk - 1);
            let ni_new = clamp(i32(floor((p_new.y + h.y) * inv_v.y)), 0, ni - 1);
            let nj_new = clamp(i32(floor((p_new.z + h.z) * inv_v.z)), 0, nj - 1);
            if (u32(nk_new) >> 3u) != bk || (u32(nj_new) >> 3u) != bj || (u32(ni_new) >> 3u) != bi {
                t_cur = t_jump;
                k = nk_new;
                i = ni_new;
                j = nj_new;
                if dir.x > 1.0e-7 {
                    t_max_k = t_cur + (f32(k + 1) * v.x - h.x - p_new.x) / dir.x;
                } else if dir.x < -1.0e-7 {
                    t_max_k = t_cur + (f32(k) * v.x - h.x - p_new.x) / dir.x;
                }
                if dir.y > 1.0e-7 {
                    t_max_i = t_cur + (f32(i + 1) * v.y - h.y - p_new.y) / dir.y;
                } else if dir.y < -1.0e-7 {
                    t_max_i = t_cur + (f32(i) * v.y - h.y - p_new.y) / dir.y;
                }
                if dir.z > 1.0e-7 {
                    t_max_j = t_cur + (f32(j + 1) * v.z - h.z - p_new.z) / dir.z;
                } else if dir.z < -1.0e-7 {
                    t_max_j = t_cur + (f32(j) * v.z - h.z - p_new.z) / dir.z;
                }
                continue;
            }
        }

        let rho = voxel_f32[(u32(k) * cfg.vox_nj + u32(j)) * cfg.vox_ni + u32(i)];
        let t_next = min(t_exit, min(t_max_k, min(t_max_i, t_max_j)));
        let seg = max(t_next - t_cur, 0.0);
        if rho > 0.0 && seg > 0.0 {
            let is_bone = rho > cfg.bone_threshold;
            let mu_lin = rho * select(mu1, mu2, is_bone);
            let seg_tau = mu_lin * seg;
            if acc_tau + seg_tau >= target_tau {
                let rem_s = (target_tau - acc_tau) / mu_lin;
                let hit_p = pos + dir * (t_cur + rem_s);
                return vec4<f32>(hit_p, select(0.0, 1.0, is_bone));
            }
            acc_tau += seg_tau;
        }
        t_cur = t_next;
        if t_max_k <= t_max_i && t_max_k <= t_max_j {
            k += step_k;
            t_max_k += t_delta_k;
        } else if t_max_i <= t_max_j {
            i += step_i;
            t_max_i += t_delta_i;
        } else {
            j += step_j;
            t_max_j += t_delta_j;
        }
    }
    return vec4<f32>(pos, -1.0);
}

// --- Collimator: Analytical GTF, Monte Carlo Woodcock, Dual, None ---
fn eval_gtf(t: f32) -> f32 {
    let tc = clamp(t, 0.0, 1.0);
    let sqrt_1mt = sqrt(max(1.0 - tc, 0.0));
    let acos_t = sqrt_1mt * (1.5707963 + tc * (-0.2145988 + tc * (0.08897899 + tc * (-0.050174305 + tc * (0.03089188 + tc * (-0.017088126 + tc * (0.00667009 + tc * -0.0012624911)))))));
    return max(cfg.gtf_scale * (acos_t - tc * sqrt(max(1.0 - tc * tc, 0.0))), 0.0);
}

fn inside_aperture(x: f32, y: f32) -> bool {
    if (cfg.flags & 32u) != 0u {
        return abs(x) <= cfg.det_half_x && abs(y) <= cfg.det_half_y;
    }
    return x * x + y * y <= cfg.det_half_x * cfg.det_half_x;
}

fn hole_id(x: f32, y: f32) -> vec3<i32> {
    let fx = floor(x * cfg.collim_inv_pitch_x);
    let fy = floor(y * cfg.collim_inv_pitch_y);
    let ix = i32(fx);
    let iy = i32(fy);
    let lx = (x - fx * cfg.collim_pitch_x) - 0.5 * cfg.collim_pitch_x;
    let ly = (y - fy * cfg.collim_pitch_y) - 0.5 * cfg.collim_pitch_y;
    if cfg.collim_hole_shape == 0u {
        let r_in = cfg.collim_half_hx;
        let ax1 = abs(lx);
        let ay1 = abs(ly);
        if ax1 <= r_in && (0.5 * ax1 + HALF_SQRT3 * ay1) <= r_in {
            return vec3<i32>(2 * ix + 1, 2 * iy + 1, 1);
        }
        let c2x = select(lx + 0.5 * cfg.collim_pitch_x, lx - 0.5 * cfg.collim_pitch_x, lx >= 0.0);
        let hx = select(2 * ix, 2 * (ix + 1), lx >= 0.0);
        let c2y = select(ly + 0.5 * cfg.collim_pitch_y, ly - 0.5 * cfg.collim_pitch_y, ly >= 0.0);
        let hy = select(2 * iy, 2 * (iy + 1), ly >= 0.0);
        let ax2 = abs(c2x);
        let ay2 = abs(c2y);
        if ax2 <= r_in && (0.5 * ax2 + HALF_SQRT3 * ay2) <= r_in {
            return vec3<i32>(hx, hy, 1);
        }
        return vec3<i32>(0, 0, 0);
    }
    if cfg.collim_hole_shape == 1u {
        if abs(lx) <= cfg.collim_half_hx && abs(ly) <= cfg.collim_half_hy {
            return vec3<i32>(ix, iy, 1);
        }
        return vec3<i32>(0, 0, 0);
    }
    if cfg.collim_hole_shape == 3u {
        let r_in = min(cfg.collim_half_hx, cfg.collim_half_hy);
        let ax1 = abs(lx);
        let ay1 = abs(ly);
        if ay1 <= r_in && (HALF_SQRT3 * ax1 + 0.5 * ay1) <= r_in {
            return vec3<i32>(2 * ix + 1, 2 * iy + 1, 1);
        }
        let c2x = select(lx + 0.5 * cfg.collim_pitch_x, lx - 0.5 * cfg.collim_pitch_x, lx >= 0.0);
        let hx = select(2 * ix, 2 * (ix + 1), lx >= 0.0);
        let c2y = select(ly + 0.5 * cfg.collim_pitch_y, ly - 0.5 * cfg.collim_pitch_y, ly >= 0.0);
        let hy = select(2 * iy, 2 * (iy + 1), ly >= 0.0);
        let ax2 = abs(c2x);
        let ay2 = abs(c2y);
        if ay2 <= r_in && (HALF_SQRT3 * ax2 + 0.5 * ay2) <= r_in {
            return vec3<i32>(hx, hy, 1);
        }
        return vec3<i32>(0, 0, 0);
    }
    let r2 = cfg.collim_half_hx * cfg.collim_half_hx;
    if cfg.collim_hole_shape == 4u {
        if (lx * lx + ly * ly) <= r2 {
            return vec3<i32>(2 * ix + 1, 2 * iy + 1, 1);
        }
        let c2x = select(lx + 0.5 * cfg.collim_pitch_x, lx - 0.5 * cfg.collim_pitch_x, lx >= 0.0);
        let hx = select(2 * ix, 2 * (ix + 1), lx >= 0.0);
        let c2y = select(ly + 0.5 * cfg.collim_pitch_y, ly - 0.5 * cfg.collim_pitch_y, ly >= 0.0);
        let hy = select(2 * iy, 2 * (iy + 1), ly >= 0.0);
        if (c2x * c2x + c2y * c2y) <= r2 {
            return vec3<i32>(hx, hy, 1);
        }
        return vec3<i32>(0, 0, 0);
    }
    if (lx * lx + ly * ly) <= r2 {
        return vec3<i32>(ix, iy, 1);
    }
    return vec3<i32>(0, 0, 0);
}

fn in_septa(x: f32, y: f32) -> bool {
    return hole_id(x, y).z == 0;
}

fn transport_mc_collimator(
    pos: ptr<function, vec3<f32>>,
    dir: ptr<function, vec3<f32>>,
    energy: ptr<function, f32>,
    col_flag: ptr<function, u32>,
    rng: ptr<function, vec4<u32>>,
) -> bool {
    var p = *pos;
    var d = *dir;
    var e = *energy;
    if d.z <= 1.0e-7 || cfg.collim_lut_len == 0u {
        return false;
    }
    let dz_in = cfg.collim_z_front - p.z;
    if dz_in < -1.0e-4 {
        return false;
    }
    if dz_in > 0.0 {
        p = p + d * (dz_in / d.z);
    }
    let dither = (cfg.flags & 4096u) != 0u;
    let dx_phase = select(0.0, rng_f32(rng) * cfg.collim_pitch_x, dither);
    let dy_phase = select(0.0, rng_f32(rng) * cfg.collim_pitch_y, dither);
    let entry_h = hole_id(p.x + dx_phase, p.y + dy_phase);
    var scattered = false;
    let use_xrays = (cfg.flags & 64u) != 0u;

    var real_hits = 0u;
    for (var step_i = 0u; step_i < 65536u; step_i = step_i + 1u) {
        if e <= 0.0 || real_hits >= 64u {
            return false;
        }
        let cs = lookup_cs(e, cfg.collim_lut_off, cfg.collim_lut_len);
        if cs.total <= 0.0 {
            if d.z <= 1.0e-7 {
                return false;
            }
            let p_back = p + d * ((cfg.collim_z_back - p.z) / d.z);
            if scattered {
                *col_flag = 2u;
            } else {
                let exit_h = hole_id(p_back.x + dx_phase, p_back.y + dy_phase);
                let same_hole = entry_h.z == 1 && exit_h.z == 1 && entry_h.x == exit_h.x && entry_h.y == exit_h.y;
                *col_flag = select(1u, 0u, same_hole);
            }
            p = p + d * ((cfg.z_detector - p.z) / d.z);
            *pos = p;
            *dir = d;
            *energy = e;
            return true;
        }
        let step = -log(max(rng_f32(rng), 1.0e-30)) * cs.inv_total;
        let next_z = p.z + d.z * step;
        if next_z >= cfg.collim_z_back && d.z > 0.0 {
            let p_back = p + d * ((cfg.collim_z_back - p.z) / d.z);
            if scattered {
                *col_flag = 2u;
            } else {
                let exit_h = hole_id(p_back.x + dx_phase, p_back.y + dy_phase);
                let same_hole = entry_h.z == 1 && exit_h.z == 1 && entry_h.x == exit_h.x && entry_h.y == exit_h.y;
                *col_flag = select(1u, 0u, same_hole);
            }
            p = p + d * ((cfg.z_detector - p.z) / d.z);
            *pos = p;
            *dir = d;
            *energy = e;
            return true;
        }
        if next_z <= cfg.collim_z_front && d.z < 0.0 {
            return false;
        }
        p = p + d * step;
        if !in_septa(p.x + dx_phase, p.y + dy_phase) {
            continue;
        }
        real_hits += 1u;
        let r = rng_f32(rng) * cs.total;
        if r < cs.photo {
            if use_xrays {
                let ex = sample_k_xray_mat(e, 1u, rng);
                if ex > 0.0 {
                    e = ex;
                    d = sample_isotropic(rng);
                    scattered = true;
                    continue;
                }
            }
            return false;
        } else if r < cs.photo + cs.compton {
            let ce = compton_scatter(e, 4u, rng);
            e = ce.y;
            d = rotate_dir(d, ce.x, TAU * rng_f32(rng));
            scattered = true;
        } else if r < cs.photo + cs.compton + cs.rayleigh {
            let cos_t = rayleigh_scatter(e, 4u, rng);
            d = rotate_dir(d, cos_t, TAU * rng_f32(rng));
            scattered = true;
        } else {
            return false;
        }
    }
    return false;
}

// --- Protective Cover Layer ---
fn transport_cover(
    pos: ptr<function, vec3<f32>>,
    dir: ptr<function, vec3<f32>>,
    energy: ptr<function, f32>,
    rng: ptr<function, vec4<u32>>,
) -> bool {
    if cfg.cover_thickness <= 0.0 || cfg.cover_lut_len == 0u {
        return true;
    }
    var p = *pos;
    var d = *dir;
    var e = *energy;
    let z_front = p.z;
    let z_back = z_front + cfg.cover_thickness;
    let use_xrays = (cfg.flags & 128u) != 0u;

    for (var step_i = 0u; step_i < 32u; step_i = step_i + 1u) {
        if e <= 0.0 {
            return false;
        }
        let cs = lookup_cs(e, cfg.cover_lut_off, cfg.cover_lut_len);
        if cs.total <= 0.0 {
            if d.z > 1.0e-7 {
                p = p + d * ((z_back - p.z) / d.z);
                *pos = p;
                *dir = d;
                *energy = e;
                return true;
            }
            return false;
        }
        let step = -log(max(rng_f32(rng), 1.0e-30)) * cs.inv_total;
        let next_z = p.z + d.z * step;
        if next_z >= z_back && d.z > 0.0 {
            p = p + d * ((z_back - p.z) / d.z);
            *pos = p;
            *dir = d;
            *energy = e;
            return true;
        }
        if next_z <= z_front && d.z < 0.0 {
            return false;
        }
        p = p + d * step;
        let r = rng_f32(rng) * cs.total;
        if r < cs.photo {
            if use_xrays {
                let ex = sample_k_xray_mat(e, 2u, rng);
                if ex > 0.0 {
                    e = ex;
                    d = sample_isotropic(rng);
                    continue;
                }
            }
            return false;
        } else if r < cs.photo + cs.compton {
            let ce = compton_scatter(e, 5u, rng);
            e = ce.y;
            d = rotate_dir(d, ce.x, TAU * rng_f32(rng));
        } else if r < cs.photo + cs.compton + cs.rayleigh {
            let cos_t = rayleigh_scatter(e, 5u, rng);
            d = rotate_dir(d, cos_t, TAU * rng_f32(rng));
        } else {
            return false;
        }
    }
    return false;
}

// --- Backscatter compartment ---
fn transport_backscatter(
    pos: ptr<function, vec3<f32>>,
    dir: ptr<function, vec3<f32>>,
    energy: ptr<function, f32>,
    z_front: f32,
    rng: ptr<function, vec4<u32>>,
) -> bool {
    if cfg.bs_thickness <= 0.0 || cfg.max_bs_scatter == 0u {
        return false;
    }
    let z_back = z_front + cfg.bs_thickness;
    let bs_scat_mat = select(3u, 2u, (cfg.flags & 2048u) != 0u);
    var p = *pos;
    var d = *dir;
    var e = *energy;
    var scatters = 0u;
    for (var step_i = 0u; step_i < 64u; step_i = step_i + 1u) {
        if e <= 0.0 {
            return false;
        }
        let cs = lookup_cs(e, cfg.bs_lut_off, cfg.bs_lut_len);
        if cs.total <= 0.0 {
            return false;
        }
        let step = -log(max(rng_f32(rng), 1.0e-30)) * cs.inv_total;
        let next_z = p.z + d.z * step;
        if next_z <= z_front && d.z < 0.0 {
            let dz = z_front - p.z;
            p = p + d * (dz / d.z);
            if !inside_aperture(p.x, p.y) {
                return false;
            }
            *pos = p;
            *dir = d;
            *energy = e;
            return true;
        }
        if next_z >= z_back && d.z > 0.0 {
            return false;
        }
        if scatters >= cfg.max_bs_scatter {
            return false;
        }
        p = p + d * step;
        if !inside_aperture(p.x, p.y) {
            return false;
        }
        let r = rng_f32(rng) * cs.total;
        if r < cs.photo {
            return false;
        } else if r < cs.photo + cs.compton {
            let ce = compton_scatter(e, bs_scat_mat, rng);
            e = ce.y;
            d = rotate_dir(d, ce.x, TAU * rng_f32(rng));
            scatters += 1u;
        } else if r < cs.photo + cs.compton + cs.rayleigh {
            let cos_t = rayleigh_scatter(e, bs_scat_mat, rng);
            d = rotate_dir(d, cos_t, TAU * rng_f32(rng));
            scatters += 1u;
        } else {
            return false;
        }
    }
    return false;
}

// --- Parametric Energy Resolution ---
fn sigma_energy_kev(deposited: f32) -> f32 {
    if cfg.eres_model_id == 0u {
        return sqrt(max(deposited, 0.0)) * cfg.energy_sigma_coeff;
    }
    let e = max(deposited, 0.0);
    var fwhm = 0.0;
    if cfg.eres_model_id == 1u {
        fwhm = cfg.eres_a + cfg.eres_b * sqrt(max(e + cfg.eres_c, 0.0));
    } else if cfg.eres_model_id == 2u {
        fwhm = cfg.eres_a + cfg.eres_b * sqrt(max(e + cfg.eres_c * e * e, 0.0));
    } else if cfg.eres_model_id == 3u {
        fwhm = cfg.eres_a + cfg.eres_b * exp(cfg.eres_c * e);
    } else if cfg.eres_model_id == 4u {
        fwhm = cfg.eres_a + cfg.eres_b * e;
    } else {
        fwhm = cfg.eres_a + cfg.eres_b * e + cfg.eres_c * e * e;
    }
    return max(fwhm, 0.0) * FWHM_TO_SIGMA;
}

// --- Crystal transport & tallying ---
struct LocalStats {
    hits: u32,
    entering: f32,
    spec_w: f32,
    prim_w: f32,
    scat_w: f32,
    ord: array<f32, 16>,
    spare_norm: f32,
    has_spare: u32,
};

fn next_normal(rng: ptr<function, vec4<u32>>, ls: ptr<function, LocalStats>) -> f32 {
    if (*ls).has_spare != 0u {
        (*ls).has_spare = 0u;
        return (*ls).spare_norm;
    }
    let pair = rng_normal_pair(rng);
    (*ls).spare_norm = pair.y;
    (*ls).has_spare = 1u;
    return pair.x;
}

fn transport_crystal(
    pos_in: vec3<f32>,
    dir_in: vec3<f32>,
    inv_w: f32,
    e_in: f32,
    w_in: f32,
    scatter_order: u32,
    col_flag: u32,
    proj_idx: u32,
    rng: ptr<function, vec4<u32>>,
    ls: ptr<function, LocalStats>,
) {
    (*ls).entering += w_in;
    var pos = pos_in;
    var dir = dir_in;
    var energy = e_in;
    var weight = w_in;
    if energy <= 0.0 || weight <= 0.0 {
        return;
    }
    let cover_off = select(0.0, max(cfg.cover_thickness, 0.0), (cfg.flags & 256u) != 0u && cfg.cover_lut_len > 0u);
    let z_front = cfg.z_detector + cover_off;
    let z_back = z_front + cfg.crystal_thickness;
    var forced_first = (cfg.flags & 16u) != 0u;
    let use_bs = (cfg.flags & 2u) != 0u && (cfg.flags & 1024u) != 0u;
    let use_xrays = (cfg.flags & 4u) != 0u;

    var deposited = 0.0;
    var centroid_sum = vec3<f32>(0.0, 0.0, 0.0);
    var has_pending = false;
    var pend_pos = vec3<f32>(0.0, 0.0, 0.0);
    var pend_dir = vec3<f32>(0.0, 0.0, 1.0);

    for (var step_i = 0u; step_i < 64u; step_i = step_i + 1u) {
        if weight <= 0.0 {
            break;
        }
        if energy <= 0.0 {
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        }
        let cs = lookup_cs(energy, cfg.crystal_lut_off, cfg.crystal_lut_len);
        if cs.total <= 0.0 {
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        }
        var step = 0.0;
        var force_to_backscatter = false;
        if forced_first {
            forced_first = false;
            let max_path = (z_back - pos.z) * inv_w;
            if max_path <= 0.0 {
                break;
            }
            let p_int = 1.0 - exp(-cs.total * max_path);
            if p_int <= 0.0 {
                break;
            }
            if use_bs && p_int < 1.0 - 1.0e-6 {
                let q = clamp(p_int, 0.5, 0.9);
                if rng_f32(rng) < q {
                    weight *= p_int / q;
                    step = -log(max(1.0 - rng_f32(rng) * p_int, 1.0e-30)) * cs.inv_total;
                } else {
                    weight *= (1.0 - p_int) / (1.0 - q);
                    step = max_path;
                    force_to_backscatter = true;
                }
            } else {
                weight *= p_int;
                step = -log(max(1.0 - rng_f32(rng) * p_int, 1.0e-30)) * cs.inv_total;
            }
        } else {
            step = -log(max(rng_f32(rng), 1.0e-30)) * cs.inv_total;
        }

        let next_pos = pos + dir * step;
        if !force_to_backscatter && next_pos.z < z_front {
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        }
        if force_to_backscatter || next_pos.z > z_back {
            if use_bs && dir.z > 0.0 {
                var bp = pos + dir * ((z_back - pos.z) / dir.z);
                var bd = dir;
                var be = energy;
                if inside_aperture(bp.x, bp.y)
                    && transport_backscatter(&bp, &bd, &be, z_back, rng)
                    && inside_aperture(bp.x, bp.y)
                {
                    pos = bp;
                    dir = bd;
                    energy = be;
                    continue;
                }
            }
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        }
        if !inside_aperture(next_pos.x, next_pos.y) {
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        }
        pos = next_pos;

        let r = rng_f32(rng) * cs.total;
        if r < cs.photo {
            if use_xrays {
                let ex = sample_k_xray_mat(energy, 0u, rng);
                if ex > 0.0 {
                    let dep = energy - ex;
                    deposited += dep;
                    centroid_sum += pos * dep;
                    energy = ex;
                    dir = sample_isotropic(rng);
                    continue;
                }
            }
            deposited += energy;
            centroid_sum += pos * energy;
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        } else if r < cs.photo + cs.compton {
            let ce = compton_scatter(energy, 2u, rng);
            let dep = energy - ce.y;
            deposited += dep;
            centroid_sum += pos * dep;
            energy = ce.y;
            dir = rotate_dir(dir, ce.x, TAU * rng_f32(rng));
        } else if r < cs.photo + cs.compton + cs.rayleigh {
            let cos_t = rayleigh_scatter(energy, 2u, rng);
            dir = rotate_dir(dir, cos_t, TAU * rng_f32(rng));
        } else if energy >= 2.0 * ELECTRON_REST_MASS_KEV {
            let dep = energy - 2.0 * ELECTRON_REST_MASS_KEV;
            deposited += dep;
            centroid_sum += pos * dep;
            let d1 = sample_isotropic(rng);
            has_pending = true;
            pend_pos = pos;
            pend_dir = -d1;
            energy = ELECTRON_REST_MASS_KEV;
            dir = d1;
        } else {
            deposited += energy;
            centroid_sum += pos * energy;
            if has_pending {
                has_pending = false;
                pos = pend_pos;
                dir = pend_dir;
                energy = ELECTRON_REST_MASS_KEV;
                continue;
            }
            break;
        }
    }

    if deposited <= 0.0 {
        return;
    }

    let centroid = centroid_sum / deposited;
    var det_e = deposited;
    var det_x = centroid.x;
    var det_y = centroid.y;
    let always_blur_xy = cfg.num_extra_win > 0u || cfg.std_err_off > 0u || cfg.pen_off > 0u;

    if (cfg.flags & 8u) != 0u {
        let sigma_e = sigma_energy_kev(deposited);
        let n_e = next_normal(rng, ls);
        det_e = max(deposited + n_e * sigma_e, 0.0);
        if always_blur_xy || (det_e >= cfg.ewin_low && det_e <= cfg.ewin_high) {
            let n_xy = rng_normal_pair(rng);
            det_x += n_xy.x * cfg.spatial_sigma_cm;
            det_y += n_xy.y * cfg.spatial_sigma_cm;
        }
    }

    (*ls).hits += 1u;
    (*ls).spec_w += weight;

    let w_scaled = weight * cfg.inv_init_w_scaled;
    let use_fast_lds = w_scaled >= 32.0 && w_scaled <= 4194304.0;
    var w_rel_u32 = 0u;
    if use_fast_lds {
        w_rel_u32 = u32(w_scaled + rng_f32(rng));
    }
    let drain_val = 2147483648.0 * INV_FIXED_SCALE * cfg.initial_weight;

    if cfg.inv_kev_per_ch > 0.0 && det_e >= 0.0 {
        let bin = u32(det_e * cfg.inv_kev_per_ch);
        if use_fast_lds && bin < 512u && bin < cfg.nrchan {
            let prev = atomicAdd(&wg_spec[bin], w_rel_u32);
            if prev < 0x80000000u && prev + w_rel_u32 >= 0x80000000u {
                atomicSub(&wg_spec[bin], 0x80000000u);
                atomic_add_spec(bin, drain_val);
            }
        } else if bin < cfg.nrchan {
            atomic_add_spec(bin, weight);
        }
    }

    let npix = cfg.matrix_i * cfg.matrix_j;
    let fx = det_x * cfg.inv_pixsiz + f32(cfg.matrix_i) * 0.5;
    let fy = det_y * cfg.inv_pixsiz + f32(cfg.matrix_j) * 0.5;
    let valid_pix = fx >= 0.0 && fy >= 0.0 && u32(fx) < cfg.matrix_i && u32(fy) < cfg.matrix_j;
    let pidx = select(0u, u32(fy) * cfg.matrix_i + u32(fx), valid_pix);
    let proj_base = proj_idx * npix;

    if det_e >= cfg.ewin_low && det_e <= cfg.ewin_high {
        if scatter_order == 0u {
            (*ls).prim_w += weight;
        } else {
            (*ls).scat_w += weight;
            let ord_idx = scatter_order - 1u;
            if ord_idx < 16u {
                (*ls).ord[ord_idx] += weight;
            }
        }
        if valid_pix {
            if use_fast_lds && npix <= 4096u {
                let prev = atomicAdd(&wg_proj[pidx], w_rel_u32);
                if prev < 0x80000000u && prev + w_rel_u32 >= 0x80000000u {
                    atomicSub(&wg_proj[pidx], 0x80000000u);
                    atomic_add_proj(proj_base + pidx, drain_val);
                }
            } else {
                atomic_add_proj(proj_base + pidx, weight);
            }
            if cfg.std_err_off > 0u {
                atomic_add_proj(cfg.std_err_off + proj_base + pidx, weight * weight);
            }
            if cfg.pen_off > 0u {
                let c_clamped = min(col_flag, 2u);
                atomic_add_proj(cfg.pen_off + (c_clamped * cfg.nr_proj + proj_idx) * npix + pidx, weight);
            }
        }
    }

    // Extra multi-window scoring (4D ScattWinScorer: [win, proj_idx, j, i])
    if cfg.num_extra_win > 0u && valid_pix {
        let sw_base = cfg.nr_proj * npix;
        for (var wi = 0u; wi < cfg.num_extra_win; wi = wi + 1u) {
            let wbase = cfg.win_off + wi * 4u;
            let lo_e = aux_f32[wbase];
            let hi_e = aux_f32[wbase + 1u];
            if det_e >= lo_e && det_e <= hi_e {
                let total_off = sw_base + npix * ((wi * 2u) * cfg.nr_proj + proj_idx) + pidx;
                atomic_add_proj(total_off, weight);
                if scatter_order > 0u {
                    let scat_off = sw_base + npix * ((wi * 2u + 1u) * cfg.nr_proj + proj_idx) + pidx;
                    atomic_add_proj(scat_off, weight);
                }
            }
        }
    }
}

// Unified trace from phantom exit through collimator + cover + crystal
fn trace_to_detector(
    pos_cam_in: vec3<f32>,
    dir_cam_in: vec3<f32>,
    inv_w_in: f32,
    e_in: f32,
    w_in: f32,
    scatter_order: u32,
    proj_idx: u32,
    rng: ptr<function, vec4<u32>>,
    ls: ptr<function, LocalStats>,
) {
    var pos = pos_cam_in;
    var dir = dir_cam_in;
    var energy = e_in;
    var weight = w_in;
    var inv_w = inv_w_in;
    var col_flag = 0u;

    // 1. Collimator
    if cfg.collim_mode == 0u || (cfg.collim_mode == 2u && energy <= cfg.collim_dual_cutoff) {
        if dir.z <= 1.0e-7 { return; }
        let dz = cfg.z_detector - pos.z;
        if pos.z > cfg.collim_z_front + 1.0e-4 || dz < 0.0 { return; }
        let sin_t = sqrt(max(1.0 - dir.z * dir.z, 0.0));
        let t = cfg.slope_to_t * sin_t * inv_w;
        if t >= 1.0 { return; }
        weight *= eval_gtf(t);
        if weight <= 0.0 { return; }
        pos = vec3<f32>(pos.x + dir.x * inv_w * dz, pos.y + dir.y * inv_w * dz, cfg.z_detector);
    } else if cfg.collim_mode == 1u || cfg.collim_mode == 2u {
        if !transport_mc_collimator(&pos, &dir, &energy, &col_flag, rng) {
            return;
        }
        if dir.z <= 1.0e-7 { return; }
        inv_w = 1.0 / dir.z;
    } else {
        // Collimator::None
        if dir.z <= 1.0e-7 { return; }
        let dz = cfg.z_detector - pos.z;
        if dz < -1.0e-4 { return; }
        pos = vec3<f32>(pos.x + dir.x * inv_w * dz, pos.y + dir.y * inv_w * dz, cfg.z_detector);
    }

    if !inside_aperture(pos.x, pos.y) {
        return;
    }

    // 2. Optional protective cover layer
    if (cfg.flags & 256u) != 0u {
        if !transport_cover(&pos, &dir, &energy, rng) {
            return;
        }
        if dir.z <= 1.0e-7 || !inside_aperture(pos.x, pos.y) {
            return;
        }
        inv_w = 1.0 / dir.z;
    }

    // 3. Crystal detector
    transport_crystal(pos, dir, inv_w, energy, weight, scatter_order, col_flag, proj_idx, rng, ls);
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid_vec: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let npix = cfg.matrix_i * cfg.matrix_j;
    let use_lds_proj = npix <= 4096u;
    if use_lds_proj {
        for (var k = lid; k < npix; k = k + 256u) {
            atomicStore(&wg_proj[k], 0u);
        }
    }
    let spec_lim = min(cfg.nrchan, 512u);
    for (var k = lid; k < spec_lim; k = k + 256u) {
        atomicStore(&wg_spec[k], 0u);
    }
    workgroupBarrier();

    let gid = gid_vec.x;
    let proj_idx = gid_vec.y;
    let sin_angle = aux_f32[cfg.angles_off + proj_idx * 4u];
    let cos_angle = aux_f32[cfg.angles_off + proj_idx * 4u + 1u];
    let radius_delta = aux_f32[cfg.angles_off + proj_idx * 4u + 2u];
    let start_h = gid * cfg.histories_per_thread;
    let n_h = select(0u, min(cfg.histories_per_thread, cfg.total_histories - start_h), start_h < cfg.total_histories);
    var rng = rng_init(cfg.seed_lo, cfg.seed_hi, gid, proj_idx);
    var ls = LocalStats(0u, 0.0, 0.0, 0.0, 0.0, array<f32, 16>(), 0.0, 0u);

    let linear_theta = (cfg.flags & 1u) != 0u;
    let v8_compat = (cfg.flags & 2048u) != 0u;
    let small_theta = linear_theta && (cfg.theta_max <= 0.25);
    let is_voxel_phant = cfg.phantom_kind == 5u;
    let is_zero_angle = abs(sin_angle) < 1.0e-7 && cos_angle > 0.0;
    let is_point_src = cfg.source_kind == 5u;
    let is_mono = cfg.iso_len == 0u;
    let fast_analytical_col = cfg.collim_mode == 0u && (cfg.flags & 256u) == 0u;
    let cs_hv0 = lookup_cs(cfg.hv0, cfg.phantom_lut_off, cfg.phantom_lut_len);
    let fixed_origin = cfg.src_pos.xyz;
    let fixed_in_phant = phantom_contains(fixed_origin);

    for (var h = 0u; h < n_h; h = h + 1u) {
        let origin = select(sample_source_pos(&rng), fixed_origin, is_point_src);
        let in_phant = select(phantom_contains(origin), fixed_in_phant, is_point_src);
        let hv0 = select(sample_isotope_energy(&rng), cfg.hv0, is_mono);
        var cs0 = cs_hv0;
        if !is_mono {
            cs0 = lookup_cs(hv0, cfg.phantom_lut_off, cfg.phantom_lut_len);
        }

        // 1. Primary forced-detection branch
        {
            let u = rng_f32(&rng);
            let phi = TAU * rng_f32(&rng);
            var sin_t = 0.0;
            var cos_t = 1.0;
            var inv_w = 1.0;
            var w_cone = 0.0;
            if small_theta {
                let theta = cfg.theta_max * u;
                let t2 = theta * theta;
                sin_t = theta * (1.0 - t2 * (0.16666667 - t2 * 0.008333333));
                cos_t = 1.0 - t2 * (0.5 - t2 * 0.041666668);
                inv_w = 1.0 + t2 * (0.5 + t2 * 0.20833333);
                w_cone = 0.5 * cfg.theta_max * sin_t;
            } else if linear_theta {
                let theta = cfg.theta_max * u;
                sin_t = sin(theta);
                cos_t = cos(theta);
                inv_w = 1.0 / max(cos_t, 1.0e-7);
                w_cone = 0.5 * cfg.theta_max * sin_t;
            } else {
                cos_t = 1.0 - u * (1.0 - cfg.cos_max);
                sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
                inv_w = 1.0 / max(cos_t, 1.0e-7);
                w_cone = 0.5 * (1.0 - cfg.cos_max);
            }

            if fast_analytical_col {
                let t = cfg.slope_to_t * sin_t * inv_w;
                if t < 1.0 {
                    let dir_cam = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
                    var pos_cam = select(rotate_x(origin, sin_angle, cos_angle), origin, is_zero_angle); pos_cam.z -= radius_delta;
                    let dz = cfg.z_detector - pos_cam.z;
                    let det_x = pos_cam.x + dir_cam.x * inv_w * dz;
                    let det_y = pos_cam.y + dir_cam.y * inv_w * dz;
                    if pos_cam.z <= cfg.collim_z_front + 1.0e-4 && dz >= 0.0 && inside_aperture(det_x, det_y) {
                        let dir_phant = select(rotate_x(dir_cam, -sin_angle, cos_angle), dir_cam, is_zero_angle);
                        var tau = 0.0;
                        if is_voxel_phant {
                            tau = voxel_optical_depth_to_exit(origin, dir_phant, hv0);
                        } else if in_phant {
                            tau = cs0.total * path_to_exit_analytical(origin, dir_phant);
                        } else {
                            tau = cs0.total * ray_entry_and_chord_analytical(origin, dir_phant).y;
                        }
                        let w_enter = cfg.initial_weight * w_cone * eval_gtf(t) * exp(-tau);
                        if w_enter > 0.0 {
                            transport_crystal(
                                vec3<f32>(det_x, det_y, cfg.z_detector),
                                dir_cam,
                                inv_w,
                                hv0,
                                w_enter,
                                0u,
                                0u,
                                proj_idx,
                                &rng,
                                &ls,
                            );
                        }
                    }
                }
            } else {
                let dir_cam = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
                var pos_cam = select(rotate_x(origin, sin_angle, cos_angle), origin, is_zero_angle); pos_cam.z -= radius_delta;
                let dir_phant = select(rotate_x(dir_cam, -sin_angle, cos_angle), dir_cam, is_zero_angle);
                var tau = 0.0;
                if is_voxel_phant {
                    tau = voxel_optical_depth_to_exit(origin, dir_phant, hv0);
                } else if in_phant {
                    tau = cs0.total * path_to_exit_analytical(origin, dir_phant);
                } else {
                    tau = cs0.total * ray_entry_and_chord_analytical(origin, dir_phant).y;
                }
                let w_exit = cfg.initial_weight * w_cone * exp(-tau);
                if w_exit > 0.0 {
                    trace_to_detector(pos_cam, dir_cam, inv_w, hv0, w_exit, 0u, proj_idx, &rng, &ls);
                }
            }
        }

        // 2. Phantom scatter orders 1..=max_scatter (supports exterior rays intersecting phantom)
        if cfg.max_scatter == 0u {
            continue;
        }
        var a_dir = sample_isotropic(&rng);
        var a_pos = origin;
        if !is_voxel_phant && !in_phant {
            let ec = ray_entry_and_chord_analytical(origin, a_dir);
            if ec.y <= 1.0e-6 {
                continue;
            }
            a_pos = origin + a_dir * (ec.x + 1.0e-5);
        }
        var a_e = hv0;
        var a_w = cfg.initial_weight;
        var cs = cs0;

        for (var order = 1u; order <= cfg.max_scatter; order = order + 1u) {
            if a_e <= 0.0 || (!v8_compat && a_e <= cfg.cutoff_kev) || a_w <= 0.0 {
                break;
            }

            var tau_exit = 0.0;
            var d_exit_anal = 0.0;
            if is_voxel_phant {
                tau_exit = voxel_optical_depth_to_exit(a_pos, a_dir, a_e);
            } else {
                if order > 1u {
                    cs = lookup_cs(a_e, cfg.phantom_lut_off, cfg.phantom_lut_len);
                }
                if cs.total <= 0.0 { break; }
                d_exit_anal = path_to_exit_analytical(a_pos, a_dir);
                tau_exit = cs.total * d_exit_anal;
            }
            if tau_exit <= 1.0e-12 {
                break;
            }
            let p_int = 1.0 - exp(-tau_exit);
            if p_int <= 0.0 {
                break;
            }
            let target_tau = clamp(-log(max(1.0 - rng_f32(&rng) * p_int, 1.0e-30)), 1.0e-7, tau_exit * 0.9999);

            var is_bone = false;
            if is_voxel_phant {
                let hit = voxel_step_by_optical_depth(a_pos, a_dir, target_tau, a_e);
                if hit.w < 0.0 {
                    break;
                }
                a_pos = hit.xyz;
                is_bone = hit.w > 0.5 && (cfg.flags & 512u) != 0u && cfg.phantom2_lut_len > 0u;
                if is_bone {
                    cs = lookup_cs(a_e, cfg.phantom2_lut_off, cfg.phantom2_lut_len);
                } else {
                    cs = lookup_cs(a_e, cfg.phantom_lut_off, cfg.phantom_lut_len);
                }
            } else {
                let step = min(target_tau * cs.inv_total, d_exit_anal * 0.9999);
                a_pos = a_pos + a_dir * step;
            }

            let mu_scat = cs.compton + cs.rayleigh;
            if cs.total <= 0.0 || mu_scat <= 0.0 {
                break;
            }
            a_w *= p_int * (mu_scat * cs.inv_total);
            let is_compton = rng_f32(&rng) * mu_scat < cs.compton;

            // 2a. Forced-detection branch
            {
                let u = rng_f32(&rng);
                let phi = TAU * rng_f32(&rng);
                var sin_t = 0.0;
                var cos_t_c = 1.0;
                var inv_w = 1.0;
                var w_cone = 0.0;
                if small_theta {
                    let theta = cfg.theta_max * u;
                    let t2 = theta * theta;
                    sin_t = theta * (1.0 - t2 * (0.16666667 - t2 * 0.008333333));
                    cos_t_c = 1.0 - t2 * (0.5 - t2 * 0.041666668);
                    inv_w = 1.0 + t2 * (0.5 + t2 * 0.20833333);
                    w_cone = 0.5 * cfg.theta_max * sin_t;
                } else if linear_theta {
                    let theta = cfg.theta_max * u;
                    sin_t = sin(theta);
                    cos_t_c = cos(theta);
                    inv_w = 1.0 / max(cos_t_c, 1.0e-7);
                    w_cone = 0.5 * cfg.theta_max * sin_t;
                } else {
                    cos_t_c = 1.0 - u * (1.0 - cfg.cos_max);
                    sin_t = sqrt(max(1.0 - cos_t_c * cos_t_c, 0.0));
                    inv_w = 1.0 / max(cos_t_c, 1.0e-7);
                    w_cone = 0.5 * (1.0 - cfg.cos_max);
                }

                if fast_analytical_col {
                    let t = cfg.slope_to_t * sin_t * inv_w;
                    if t < 1.0 {
                        let dir_cam = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t_c);
                        var pos_cam = select(rotate_x(a_pos, sin_angle, cos_angle), a_pos, is_zero_angle); pos_cam.z -= radius_delta;
                        let dz = cfg.z_detector - pos_cam.z;
                        let det_x = pos_cam.x + dir_cam.x * inv_w * dz;
                        let det_y = pos_cam.y + dir_cam.y * inv_w * dz;
                        if pos_cam.z <= cfg.collim_z_front + 1.0e-4 && dz >= 0.0 && inside_aperture(det_x, det_y) {
                            let dir_phant = select(rotate_x(dir_cam, -sin_angle, cos_angle), dir_cam, is_zero_angle);
                            let cos_sc = dot(a_dir, dir_phant);
                            var forced_e = a_e;
                            var pdf_4pi = 0.0;
                            if is_compton {
                                let fc = forced_compton(a_e, cos_sc);
                                forced_e = fc.x;
                                pdf_4pi = fc.y;
                            } else {
                                let mat_sf = select(0u, 1u, is_bone);
                                pdf_4pi = forced_rayleigh_pdf(a_e, cos_sc, mat_sf);
                            }
                            let forced_w = a_w * w_cone * eval_gtf(t) * pdf_4pi;
                            if forced_e > 0.0 && forced_w > 0.0 {
                                var tau_out = 0.0;
                                if is_voxel_phant {
                                    tau_out = voxel_optical_depth_to_exit(a_pos, dir_phant, forced_e);
                                } else {
                                    let cs_out = lookup_cs(forced_e, cfg.phantom_lut_off, cfg.phantom_lut_len);
                                    tau_out = cs_out.total * path_to_exit_analytical(a_pos, dir_phant);
                                }
                                let w_enter = forced_w * exp(-tau_out);
                                if w_enter > 0.0 {
                                    transport_crystal(
                                        vec3<f32>(det_x, det_y, cfg.z_detector),
                                        dir_cam,
                                        inv_w,
                                        forced_e,
                                        w_enter,
                                        order,
                                        0u,
                                        proj_idx,
                                        &rng,
                                        &ls,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    let dir_cam = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t_c);
                    var pos_cam = select(rotate_x(a_pos, sin_angle, cos_angle), a_pos, is_zero_angle); pos_cam.z -= radius_delta;
                    let dir_phant = select(rotate_x(dir_cam, -sin_angle, cos_angle), dir_cam, is_zero_angle);
                    let cos_sc = dot(a_dir, dir_phant);
                    var forced_e = a_e;
                    var pdf_4pi = 0.0;
                    if is_compton {
                        let fc = forced_compton(a_e, cos_sc);
                        forced_e = fc.x;
                        pdf_4pi = fc.y;
                    } else {
                        let mat_sf = select(0u, 1u, is_bone);
                        pdf_4pi = forced_rayleigh_pdf(a_e, cos_sc, mat_sf);
                    }
                    let forced_w = a_w * w_cone * pdf_4pi;
                    if forced_e > 0.0 && forced_w > 0.0 {
                        var tau_out = 0.0;
                        if is_voxel_phant {
                            tau_out = voxel_optical_depth_to_exit(a_pos, dir_phant, forced_e);
                        } else {
                            let cs_out = lookup_cs(forced_e, cfg.phantom_lut_off, cfg.phantom_lut_len);
                            tau_out = cs_out.total * path_to_exit_analytical(a_pos, dir_phant);
                        }
                        let w_exit = forced_w * exp(-tau_out);
                        if w_exit > 0.0 {
                            trace_to_detector(pos_cam, dir_cam, inv_w, forced_e, w_exit, order, proj_idx, &rng, &ls);
                        }
                    }
                }
            }

            // 2b. Continue analog photon
            if v8_compat && a_e <= cfg.cutoff_kev {
                break;
            }
            if order < cfg.max_scatter {
                let mat_sf = select(select(0u, 1u, is_bone), 2u, v8_compat);
                if is_compton {
                    let ce = compton_scatter(a_e, mat_sf, &rng);
                    a_e = ce.y;
                    a_dir = rotate_dir(a_dir, ce.x, TAU * rng_f32(&rng));
                } else {
                    let cos_t_r = rayleigh_scatter(a_e, mat_sf, &rng);
                    a_dir = rotate_dir(a_dir, cos_t_r, TAU * rng_f32(&rng));
                }
            }
        }
    }

    // Single flush of per-thread scalar stats (64-bit carry on detector_hits in stats[0], stats[21])
    if ls.hits > 0u || ls.entering > 0.0 {
        let old_hits = atomicAdd(&stats[0], ls.hits);
        if old_hits + ls.hits < old_hits {
            atomicAdd(&stats[21], 1u);
        }
        atomic_add_stat(1u, ls.entering);
        atomic_add_stat(2u, ls.spec_w);
        atomic_add_stat(3u, ls.prim_w);
        atomic_add_stat(4u, ls.scat_w);
        let max_ord = min(cfg.max_scatter, 16u);
        for (var k = 0u; k < max_ord; k = k + 1u) {
            atomic_add_stat(5u + k, ls.ord[k]);
        }
    }

    // Cooperatively flush workgroup LDS histograms to global VRAM
    workgroupBarrier();
    let flush_scale = INV_FIXED_SCALE * cfg.initial_weight;
    let proj_base = proj_idx * npix;
    if use_lds_proj {
        for (var k = lid; k < npix; k = k + 256u) {
            let v = atomicLoad(&wg_proj[k]);
            if v != 0u {
                atomic_add_proj(proj_base + k, f32(v) * flush_scale);
            }
        }
    }
    for (var k = lid; k < spec_lim; k = k + 256u) {
        let v = atomicLoad(&wg_spec[k]);
        if v != 0u {
            atomic_add_spec(k, f32(v) * flush_scale);
        }
    }
}
