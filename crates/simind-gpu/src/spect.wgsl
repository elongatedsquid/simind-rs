// Portable WGSL Monte Carlo SPECT transport compute shader for `simind-gpu`.
// Compatible with Vulkan, Metal, DX12, and WebGPU via `wgpu`.

struct SimUniforms {
    // Dispatch & RNG
    total_histories: u32,
    histories_per_thread: u32,
    seed_lo: u32,
    seed_hi: u32,

    // Orbit & physics toggles
    max_scatter: u32,
    source_kind: u32,       // 1=ellipsoid, 2=box, 3=vert_cyl, 4=horiz_cyl, 5=point
    phantom_kind: u32,      // 1=ellipsoid, 2=box, 3=vert_cyl, 4=horiz_cyl
    flags: u32,             // bit0=linear_theta, bit1=backscatter, bit2=xrays, bit3=resolution, bit4=forced_crystal, bit5=rect_det

    // LUT offsets & lengths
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

    // Emission & weights
    hv0: f32,
    initial_weight: f32,
    cutoff_kev: f32,
    theta_max: f32,

    cos_max: f32,
    sin_angle: f32,
    cos_angle: f32,
    slope_to_t: f32,

    // Collimator & detector geometry
    gtf_scale: f32,
    z_detector: f32,
    crystal_thickness: f32,
    det_half_x: f32,

    det_half_y: f32,
    bs_thickness: f32,
    energy_sigma_coeff: f32,
    spatial_sigma_cm: f32,

    // Scoring windows & pixel scales
    ewin_low: f32,
    ewin_high: f32,
    inv_kev_per_ch: f32,
    inv_pixsiz: f32,

    // Source geometry
    src_pos: vec4<f32>,
    src_half: vec4<f32>,

    // Phantom geometry
    phant_half: vec4<f32>,
    phant_inv_half: vec4<f32>,

    // Crystal K-X-ray parameters (element 0)
    xray_yield0: f32,
    xray_k_edge0: f32,
    xray_e_ka: f32,
    xray_e_kb: f32,

    xray_p_ka: f32,
    inv_init_w_scaled: f32,
    _pad1: f32,
    _pad2: f32,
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
@group(0) @binding(2) var<storage, read> kn_cdf: array<f32>;
@group(0) @binding(3) var<storage, read> kn_4pi: array<f32>;
@group(0) @binding(4) var<storage, read> scatter_sf: array<f32>;
@group(0) @binding(5) var<storage, read_write> projection: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> spectrum: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;

// On-chip workgroup shared memory (LDS: 16 KB proj + 2 KB spec = 18 KB << 64 KB RDNA2 LDS)
// Eliminates global VRAM CAS-loop contention on point-source center pixels & photopeak bins!
var<workgroup> wg_proj: array<atomic<u32>, 4096>;
var<workgroup> wg_spec: array<atomic<u32>, 512>;

const FIXED_SCALE: f32 = 1048576.0; // 2^20 fixed-point scale for dimensionless weight/initial_weight
const INV_FIXED_SCALE: f32 = 1.0 / 1048576.0;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const ELECTRON_REST_MASS_KEV: f32 = 510.99895;
const INV_ME_C2: f32 = 1.0 / 510.99895;
const INV_HC_ANGSTROM: f32 = 1.0 / 12.39842;

const KN_CDF_NE: u32 = 128u;
const KN_CDF_NU: u32 = 256u;
const KN_CDF_STRIDE: u32 = 257u;
const KN_CDF_INV_SQRT_EMAX_SCALE: f32 = 128.0 / 56.56854249;

// --- Atomic f32 add via CAS (portable across all Vulkan/Metal/DX12/WebGPU targets) ---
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

// --- Xoshiro128++ 32-bit GPU PRNG (period 2^128 - 1, passes BigCrush) ---
fn splitmix32(x_in: u32) -> u32 {
    var z = x_in + 0x9E3779B9u;
    z = (z ^ (z >> 16u)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13u)) * 0xC2B2AE35u;
    return z ^ (z >> 16u);
}

fn rotl32(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

fn rng_init(seed_lo: u32, seed_hi: u32, gid: u32, proj: u32) -> vec4<u32> {
    var s = seed_lo ^ (gid * 0x9E3779B9u) ^ (proj * 0x85EBCA6Bu);
    let a = splitmix32(s);
    s = a ^ seed_hi;
    let b = splitmix32(s);
    let c = splitmix32(b ^ 0x243F6A88u);
    let d = splitmix32(c ^ 0x85A308D3u);
    return vec4<u32>(a, b, c, d | 1u);
}

fn rng_u32(s: ptr<function, vec4<u32>>) -> u32 {
    let st = *s;
    let res = rotl32(st.x + st.w, 7u) + st.x;
    let t = st.y << 9u;
    var n = st;
    n.z ^= n.x;
    n.w ^= n.y;
    n.y ^= n.z;
    n.x ^= n.w;
    n.z ^= t;
    n.w = rotl32(n.w, 11u);
    *s = n;
    return res;
}

fn rng_f32(s: ptr<function, vec4<u32>>) -> f32 {
    return f32(rng_u32(s) >> 8u) * (1.0 / 16777216.0);
}

fn rng_normal_pair(s: ptr<function, vec4<u32>>) -> vec2<f32> {
    let u = max(rng_f32(s), 1.0e-30);
    let phi = TAU * rng_f32(s);
    let r = sqrt(-2.0 * log(u));
    return vec2<f32>(r * cos(phi), r * sin(phi));
}

// --- Cross-section & scatter-function lookup helpers ---
fn lookup_cs(energy: f32, off: u32, len: u32) -> CsEntry {
    let idx = min(u32(max(energy * 2.0 + 0.5, 0.0)), len - 1u);
    return mat_lut[off + idx];
}

fn lookup_sf(x_mom: f32, slot: u32) -> f32 {
    if x_mom >= 2.0 {
        return 1.0;
    }
    let idx = min(u32(max(x_mom * 200.0, 0.0)), 400u);
    return scatter_sf[slot * 401u + idx];
}

// --- Geometry helpers ---
fn rotate_x(v: vec3<f32>, s: f32, c: f32) -> vec3<f32> {
    return vec3<f32>(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}

fn sample_isotropic(rng: ptr<function, vec4<u32>>) -> vec3<f32> {
    let cos_t = 2.0 * rng_f32(rng) - 1.0;
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = TAU * rng_f32(rng);
    return vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
}

fn rotate_dir(dir: vec3<f32>, cos_t: f32, phi: f32) -> vec3<f32> {
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let cp = cos(phi);
    let sp = sin(phi);
    let perp_sq = 1.0 - dir.z * dir.z;
    if perp_sq > 1.0e-12 {
        let perp = sqrt(perp_sq);
        let s_over_p = sin_t / perp;
        return vec3<f32>(
            s_over_p * (dir.x * dir.z * cp - dir.y * sp) + dir.x * cos_t,
            s_over_p * (dir.y * dir.z * cp + dir.x * sp) + dir.y * cos_t,
            -sin_t * cp * perp + dir.z * cos_t,
        );
    }
    let sign_w = select(-1.0, 1.0, dir.z >= 0.0);
    return vec3<f32>(sin_t * cp, sin_t * sp, sign_w * cos_t);
}

fn phantom_contains(p: vec3<f32>) -> bool {
    let h = cfg.phant_half.xyz;
    let inv = cfg.phant_inv_half.xyz;
    if cfg.phantom_kind == 4u {
        let ny = p.y * inv.y;
        let nz = p.z * inv.z;
        return abs(p.x) <= h.x && (ny * ny + nz * nz) <= 1.0;
    } else if cfg.phantom_kind == 1u {
        let n = p * inv;
        return dot(n, n) <= 1.0;
    } else if cfg.phantom_kind == 3u {
        let nx = p.x * inv.x;
        let nz = p.z * inv.z;
        return abs(p.y) <= h.y && (nx * nx + nz * nz) <= 1.0;
    }
    return abs(p.x) <= h.x && abs(p.y) <= h.y && abs(p.z) <= h.z;
}

fn path_to_exit_interior(p: vec3<f32>, d: vec3<f32>) -> f32 {
    let h = cfg.phant_half.xyz;
    let inv = cfg.phant_inv_half.xyz;
    if cfg.phantom_kind == 4u {
        // Horizontal cylinder (axis along X)
        let py = p.y * inv.y;
        let pz = p.z * inv.z;
        let dy = d.y * inv.y;
        let dz = d.z * inv.z;
        let a = dy * dy + dz * dz;
        var t = 1.0e30;
        if a > 1.0e-20 {
            let b = py * dy + pz * dz;
            let c = py * py + pz * pz - 1.0;
            let disc = max(b * b - a * c, 0.0);
            t = max((-b + sqrt(disc)) / a, 0.0);
        }
        if abs(d.x) > 1.0e-12 {
            let x_hit = p.x + d.x * t;
            if t > 1.0e20 || abs(x_hit) > h.x {
                let cap = select(-h.x, h.x, d.x > 0.0);
                t = max((cap - p.x) / d.x, 0.0);
            }
        }
        return select(0.0, t, t < 1.0e20);
    } else if cfg.phantom_kind == 1u {
        // Ellipsoid
        let pn = p * inv;
        let dn = d * inv;
        let a = dot(dn, dn);
        if a <= 1.0e-20 {
            return 0.0;
        }
        let b = dot(pn, dn);
        let c = dot(pn, pn) - 1.0;
        return max((-b + sqrt(max(b * b - a * c, 0.0))) / a, 0.0);
    }
    // Box fallback
    var t_min = 1.0e30;
    if abs(d.x) > 1.0e-12 {
        let t = (select(-h.x, h.x, d.x > 0.0) - p.x) / d.x;
        if t >= 0.0 { t_min = min(t_min, t); }
    }
    if abs(d.y) > 1.0e-12 {
        let t = (select(-h.y, h.y, d.y > 0.0) - p.y) / d.y;
        if t >= 0.0 { t_min = min(t_min, t); }
    }
    if abs(d.z) > 1.0e-12 {
        let t = (select(-h.z, h.z, d.z > 0.0) - p.z) / d.z;
        if t >= 0.0 { t_min = min(t_min, t); }
    }
    return select(0.0, t_min, t_min < 1.0e20);
}

fn sample_source_pos(rng: ptr<function, vec4<u32>>) -> vec3<f32> {
    if cfg.source_kind == 5u {
        return cfg.src_pos.xyz;
    }
    let h = cfg.src_half.xyz;
    if cfg.source_kind == 2u {
        return cfg.src_pos.xyz + vec3<f32>(
            (2.0 * rng_f32(rng) - 1.0) * h.x,
            (2.0 * rng_f32(rng) - 1.0) * h.y,
            (2.0 * rng_f32(rng) - 1.0) * h.z,
        );
    }
    // Ellipsoid / cylinder rejection
    for (var iter = 0u; iter < 64u; iter = iter + 1u) {
        let x = 2.0 * rng_f32(rng) - 1.0;
        let y = 2.0 * rng_f32(rng) - 1.0;
        let z = 2.0 * rng_f32(rng) - 1.0;
        if cfg.source_kind == 1u && (x * x + y * y + z * z) <= 1.0 {
            return cfg.src_pos.xyz + vec3<f32>(x * h.x, y * h.y, z * h.z);
        }
        if cfg.source_kind == 4u && (y * y + z * z) <= 1.0 {
            return cfg.src_pos.xyz + vec3<f32>(x * h.x, y * h.y, z * h.z);
        }
        if cfg.source_kind == 3u && (x * x + z * z) <= 1.0 {
            return cfg.src_pos.xyz + vec3<f32>(x * h.x, y * h.y, z * h.z);
        }
    }
    return cfg.src_pos.xyz;
}

fn inside_aperture(x: f32, y: f32) -> bool {
    if (cfg.flags & 32u) != 0u {
        return abs(x) <= cfg.det_half_x && abs(y) <= cfg.det_half_y;
    }
    return (x * x + y * y) <= (cfg.det_half_x * cfg.det_half_x);
}

fn eval_gtf(t: f32) -> f32 {
    let tc = clamp(t, 0.0, 1.0);
    let sqrt_1mt = sqrt(max(1.0 - tc, 0.0));
    let acos_t = sqrt_1mt * (1.5707963 + tc * (-0.2145988 + tc * (0.08897899 + tc * (-0.050174305 + tc * 0.03089188))));
    return max(cfg.gtf_scale * (acos_t - tc * sqrt(max(1.0 - tc * tc, 0.0))), 0.0);
}

// --- Physics interactions ---
fn compton_scatter(energy: f32, sf_slot: u32, rng: ptr<function, vec4<u32>>) -> vec2<f32> {
    let alpha = energy * INV_ME_C2;
    for (var tries = 0u; tries < 64u; tries = tries + 1u) {
        let u = rng_f32(rng);
        let se = min(sqrt(max(energy, 0.0)) * KN_CDF_INV_SQRT_EMAX_SCALE, f32(KN_CDF_NE));
        let ie = min(u32(se), KN_CDF_NE - 1u);
        let fe = se - f32(ie);
        let su = clamp(u, 0.0, 1.0) * f32(KN_CDF_NU);
        let iu = min(u32(su), KN_CDF_NU - 1u);
        let fu = su - f32(iu);
        let r0 = ie * KN_CDF_STRIDE + iu;
        let r1 = r0 + KN_CDF_STRIDE;
        let c0 = mix(kn_cdf[r0], kn_cdf[r0 + 1u], fu);
        let c1 = mix(kn_cdf[r1], kn_cdf[r1 + 1u], fu);
        let cos_t = clamp(mix(c0, c1, fe), -1.0, 1.0);
        let omc = max(1.0 - cos_t, 0.0);
        if energy * energy * omc >= 1230.0 {
            let eps = 1.0 / (1.0 + alpha * omc);
            return vec2<f32>(cos_t, energy * eps);
        }
        let x_mom = energy * sqrt(0.5 * omc) * INV_HC_ANGSTROM;
        let sf = lookup_sf(x_mom, sf_slot);
        if sf >= 1.0 || rng_f32(rng) <= sf {
            let eps = 1.0 / (1.0 + alpha * omc);
            return vec2<f32>(cos_t, energy * eps);
        }
    }
    return vec2<f32>(1.0, energy);
}

fn forced_compton(energy: f32, cos_t_in: f32) -> vec2<f32> {
    let cos_t = clamp(cos_t_in, -1.0, 1.0);
    let alpha = energy * INV_ME_C2;
    let inv_eps = 1.0 + alpha * (1.0 - cos_t);
    let eps = 1.0 / inv_eps;
    let new_e = energy * eps;
    let sin2 = max(1.0 - cos_t * cos_t, 0.0);
    let dsig = eps * eps * (eps + inv_eps - sin2);

    let max_i = 6047u;
    let pos = clamp(energy * 2.0, 0.0, f32(max_i));
    let i0 = u32(pos);
    let i1 = min(i0 + 1u, max_i);
    let frac = pos - f32(i0);
    let inv_4pi = mix(kn_4pi[i0], kn_4pi[i1], frac);
    return vec2<f32>(new_e, dsig * inv_4pi);
}

// --- Backscatter compartment transport ---
fn transport_backscatter(
    pos_ptr: ptr<function, vec3<f32>>,
    dir_ptr: ptr<function, vec3<f32>>,
    e_ptr: ptr<function, f32>,
    z_back: f32,
    rng: ptr<function, vec4<u32>>,
) -> bool {
    if cfg.has_bs == 0u || cfg.bs_thickness <= 0.0 || cfg.max_bs_scatter == 0u {
        return false;
    }
    let z_rear = z_back + cfg.bs_thickness;
    var p = *pos_ptr;
    var d = *dir_ptr;
    var e = *e_ptr;
    for (var s_ord = 0u; s_ord < cfg.max_bs_scatter; s_ord = s_ord + 1u) {
        if e <= cfg.cutoff_kev {
            return false;
        }
        let cs = lookup_cs(e, cfg.bs_lut_off, cfg.bs_lut_len);
        if cs.total <= 0.0 {
            return false;
        }
        let step = -log(max(rng_f32(rng), 1.0e-30)) * cs.inv_total;
        let next_z = p.z + d.z * step;
        if next_z <= z_back && d.z < 0.0 {
            p = p + d * ((z_back - p.z) / d.z);
            *pos_ptr = p;
            *dir_ptr = d;
            *e_ptr = e;
            return true;
        }
        if next_z >= z_rear && d.z > 0.0 {
            return false;
        }
        p = p + d * step;
        let r = rng_f32(rng) * cs.total;
        if r < cs.photo {
            return false;
        } else if r < cs.photo + cs.compton {
            let ce = compton_scatter(e, 2u, rng);
            e = ce.y;
            d = rotate_dir(d, ce.x, TAU * rng_f32(rng));
        } else if r < cs.photo + cs.compton + cs.rayleigh {
            // Forward-peaked rayleigh scatter
            let cos_t = 1.0 - 0.04 * rng_f32(rng);
            d = rotate_dir(d, cos_t, TAU * rng_f32(rng));
        } else {
            return false;
        }
    }
    return false;
}

// --- Crystal transport & tallying ---
struct LocalStats {
    hits: u32,
    entering: f32,
    spec_w: f32,
    prim_w: f32,
    scat_w: f32,
    ord0: f32,
    ord1: f32,
    ord2: f32,
    ord3: f32,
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
    rng: ptr<function, vec4<u32>>,
    ls: ptr<function, LocalStats>,
) {
    (*ls).entering += w_in;
    var pos = pos_in;
    var dir = dir_in;
    var energy = e_in;
    var weight = w_in;
    let z_front = cfg.z_detector;
    let z_back = z_front + cfg.crystal_thickness;
    var forced_first = (cfg.flags & 16u) != 0u;
    let use_bs = (cfg.flags & 2u) != 0u && cfg.has_bs != 0u;
    let use_xrays = (cfg.flags & 4u) != 0u;

    var deposited = 0.0;
    var centroid_sum = vec3<f32>(0.0, 0.0, 0.0);
    var interactions = 0u;

    for (var step_i = 0u; step_i < 64u; step_i = step_i + 1u) {
        if energy <= cfg.cutoff_kev || weight <= 0.0 {
            break;
        }
        let cs = lookup_cs(energy, cfg.crystal_lut_off, cfg.crystal_lut_len);
        if cs.total <= 0.0 {
            break;
        }
        var step = 0.0;
        if forced_first {
            forced_first = false;
            let max_path = cfg.crystal_thickness * inv_w;
            let p_int = 1.0 - exp(-cs.total * max_path);
            if p_int <= 0.0 {
                break;
            }
            weight *= p_int;
            step = -log(max(1.0 - rng_f32(rng) * p_int, 1.0e-30)) * cs.inv_total;
        } else {
            step = -log(max(rng_f32(rng), 1.0e-30)) * cs.inv_total;
        }

        let next_pos = pos + dir * step;
        if next_pos.z < z_front {
            break;
        }
        if next_pos.z > z_back {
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
            break;
        }
        if !inside_aperture(next_pos.x, next_pos.y) {
            break;
        }
        pos = next_pos;

        let r = rng_f32(rng) * cs.total;
        if r < cs.photo {
            if use_xrays && cfg.xray_yield0 > 0.0 && energy >= cfg.xray_k_edge0 {
                let rx = rng_f32(rng);
                if rx <= cfg.xray_yield0 {
                    let ex = select(cfg.xray_e_kb, cfg.xray_e_ka, rx <= cfg.xray_yield0 * cfg.xray_p_ka || cfg.xray_e_kb <= 0.0);
                    if ex > 0.0 && ex < energy {
                        let dep = energy - ex;
                        deposited += dep;
                        centroid_sum += pos * dep;
                        interactions += 1u;
                        energy = ex;
                        dir = sample_isotropic(rng);
                        continue;
                    }
                }
            }
            deposited += energy;
            centroid_sum += pos * energy;
            interactions += 1u;
            break;
        } else if r < cs.photo + cs.compton {
            let ce = compton_scatter(energy, 1u, rng);
            let dep = energy - ce.y;
            deposited += dep;
            centroid_sum += pos * dep;
            interactions += 1u;
            energy = ce.y;
            dir = rotate_dir(dir, ce.x, TAU * rng_f32(rng));
        } else if r < cs.photo + cs.compton + cs.rayleigh {
            let cos_t = 1.0 - 0.04 * rng_f32(rng);
            dir = rotate_dir(dir, cos_t, TAU * rng_f32(rng));
        } else {
            let dep = max(energy - 2.0 * ELECTRON_REST_MASS_KEV, 0.0);
            deposited += dep;
            centroid_sum += pos * dep;
            interactions += 1u;
            energy = ELECTRON_REST_MASS_KEV;
            dir = sample_isotropic(rng);
        }
    }

    if deposited <= 0.0 {
        return;
    }

    let centroid = select(centroid_sum / deposited, pos, interactions <= 1u);
    var det_e = deposited;
    var det_x = centroid.x;
    var det_y = centroid.y;

    if (cfg.flags & 8u) != 0u {
        let sigma_e = sqrt(max(deposited, 0.0)) * cfg.energy_sigma_coeff;
        let n_e = next_normal(rng, ls);
        det_e = max(deposited + n_e * sigma_e, 0.0);
        if det_e >= cfg.ewin_low && det_e <= cfg.ewin_high {
            let n_xy = rng_normal_pair(rng);
            det_x += n_xy.x * cfg.spatial_sigma_cm;
            det_y += n_xy.y * cfg.spatial_sigma_cm;
        }
    }

    (*ls).hits += 1u;
    (*ls).spec_w += weight;

    let w_rel_u32 = u32(max(weight * cfg.inv_init_w_scaled + 0.5, 0.0));

    if cfg.inv_kev_per_ch > 0.0 && det_e >= 0.0 {
        let bin = u32(det_e * cfg.inv_kev_per_ch);
        if bin < 512u && bin < cfg.nrchan {
            atomicAdd(&wg_spec[bin], w_rel_u32);
        } else if bin < cfg.nrchan {
            atomic_add_spec(bin, weight);
        }
    }

    if det_e >= cfg.ewin_low && det_e <= cfg.ewin_high {
        if scatter_order == 0u {
            (*ls).prim_w += weight;
        } else {
            (*ls).scat_w += weight;
            if scatter_order == 1u { (*ls).ord0 += weight; }
            else if scatter_order == 2u { (*ls).ord1 += weight; }
            else if scatter_order == 3u { (*ls).ord2 += weight; }
            else if scatter_order == 4u { (*ls).ord3 += weight; }
        }

        let fx = det_x * cfg.inv_pixsiz + f32(cfg.matrix_i) * 0.5;
        let fy = det_y * cfg.inv_pixsiz + f32(cfg.matrix_j) * 0.5;
        if fx >= 0.0 && fy >= 0.0 {
            let i = u32(fx);
            let j = u32(fy);
            if i < cfg.matrix_i && j < cfg.matrix_j {
                let pidx = j * cfg.matrix_i + i;
                if pidx < 4096u {
                    atomicAdd(&wg_proj[pidx], w_rel_u32);
                } else {
                    atomic_add_proj(pidx, weight);
                }
            }
        }
    }
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid_vec: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    // Cooperatively zero workgroup LDS accumulators
    for (var k = lid; k < 4096u; k = k + 256u) {
        atomicStore(&wg_proj[k], 0u);
    }
    for (var k = lid; k < 512u; k = k + 256u) {
        atomicStore(&wg_spec[k], 0u);
    }
    workgroupBarrier();

    let gid = gid_vec.x;
    let start_h = gid * cfg.histories_per_thread;
    let n_h = select(0u, min(cfg.histories_per_thread, cfg.total_histories - start_h), start_h < cfg.total_histories);
    var rng = rng_init(cfg.seed_lo, cfg.seed_hi, gid, cfg.proj_idx);
    var ls = LocalStats(0u, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0u);

    let linear_theta = (cfg.flags & 1u) != 0u;
    let small_theta = linear_theta && (cfg.theta_max <= 0.25);
    let cs_hv0 = lookup_cs(cfg.hv0, cfg.phantom_lut_off, cfg.phantom_lut_len);
    let is_zero_angle = abs(cfg.sin_angle) < 1.0e-7;
    let is_point_src = cfg.source_kind == 5u;
    let fixed_origin = cfg.src_pos.xyz;
    let fixed_in_phant = phantom_contains(fixed_origin);

    for (var h = 0u; h < n_h; h = h + 1u) {
        let origin = select(sample_source_pos(&rng), fixed_origin, is_point_src);
        let in_phant = select(phantom_contains(origin), fixed_in_phant, is_point_src);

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
                inv_w = 1.0 / cos_t;
                w_cone = 0.5 * cfg.theta_max * sin_t;
            } else {
                cos_t = 1.0 - u * (1.0 - cfg.cos_max);
                sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
                inv_w = 1.0 / cos_t;
                w_cone = 0.5 * (1.0 - cfg.cos_max);
            }
            let t = cfg.slope_to_t * sin_t * inv_w;
            if t < 1.0 {
                let dir_cam = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
                let pos_cam = select(rotate_x(origin, cfg.sin_angle, cfg.cos_angle), origin, is_zero_angle);
                let dz = cfg.z_detector - pos_cam.z;
                let det_x = pos_cam.x + dir_cam.x * inv_w * dz;
                let det_y = pos_cam.y + dir_cam.y * inv_w * dz;
                if inside_aperture(det_x, det_y) {
                    let dir_phant = select(rotate_x(dir_cam, -cfg.sin_angle, cfg.cos_angle), dir_cam, is_zero_angle);
                    var tau = 0.0;
                    if in_phant {
                        tau = cs_hv0.total * path_to_exit_interior(origin, dir_phant);
                    }
                    let w_enter = cfg.initial_weight * w_cone * eval_gtf(t) * exp(-tau);
                    if w_enter > 0.0 {
                        transport_crystal(
                            vec3<f32>(det_x, det_y, cfg.z_detector),
                            dir_cam,
                            inv_w,
                            cfg.hv0,
                            w_enter,
                            0u,
                            &rng,
                            &ls,
                        );
                    }
                }
            }
        }

        // 2. Phantom scatter orders 1..=max_scatter
        if cfg.max_scatter == 0u || !in_phant {
            continue;
        }
        var a_pos = origin;
        var a_dir = sample_isotropic(&rng);
        var a_e = cfg.hv0;
        var a_w = cfg.initial_weight;
        var cs = cs_hv0;

        for (var order = 1u; order <= cfg.max_scatter; order = order + 1u) {
            if order > 1u {
                if a_e <= cfg.cutoff_kev || a_w <= 0.0 {
                    break;
                }
                cs = lookup_cs(a_e, cfg.phantom_lut_off, cfg.phantom_lut_len);
            }
            if cs.total <= 0.0 {
                break;
            }
            let d_exit = path_to_exit_interior(a_pos, a_dir);
            let tau_exit = cs.total * d_exit;
            if tau_exit <= 1.0e-12 {
                break;
            }
            let p_int = 1.0 - exp(-tau_exit);
            if p_int <= 0.0 {
                break;
            }
            let step = -log(max(1.0 - rng_f32(&rng) * p_int, 1.0e-30)) * cs.inv_total;
            a_pos = a_pos + a_dir * step;

            let mu_scat = cs.compton + cs.rayleigh;
            if mu_scat <= 0.0 {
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
                    inv_w = 1.0 / cos_t_c;
                    w_cone = 0.5 * cfg.theta_max * sin_t;
                } else {
                    cos_t_c = 1.0 - u * (1.0 - cfg.cos_max);
                    sin_t = sqrt(max(1.0 - cos_t_c * cos_t_c, 0.0));
                    inv_w = 1.0 / cos_t_c;
                    w_cone = 0.5 * (1.0 - cfg.cos_max);
                }
                let t = cfg.slope_to_t * sin_t * inv_w;
                if t < 1.0 {
                    let dir_cam = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t_c);
                    let pos_cam = select(rotate_x(a_pos, cfg.sin_angle, cfg.cos_angle), a_pos, is_zero_angle);
                    let dz = cfg.z_detector - pos_cam.z;
                    let det_x = pos_cam.x + dir_cam.x * inv_w * dz;
                    let det_y = pos_cam.y + dir_cam.y * inv_w * dz;
                    if inside_aperture(det_x, det_y) {
                        let dir_phant = select(rotate_x(dir_cam, -cfg.sin_angle, cfg.cos_angle), dir_cam, is_zero_angle);
                        let cos_sc = dot(a_dir, dir_phant);
                        var forced_e = a_e;
                        var pdf_4pi = 0.0;
                        if is_compton {
                            let fc = forced_compton(a_e, cos_sc);
                            forced_e = fc.x;
                            pdf_4pi = fc.y;
                        } else {
                            let omc = max(1.0 - cos_sc, 0.0);
                            let x_mom = a_e * sqrt(0.5 * omc) * INV_HC_ANGSTROM;
                            let f_approx = exp(-1.6 * x_mom);
                            pdf_4pi = 0.75 * (1.0 + cos_sc * cos_sc) * f_approx * f_approx;
                        }
                        let forced_w = a_w * w_cone * eval_gtf(t) * pdf_4pi;
                        if forced_e > cfg.cutoff_kev && forced_w > 0.0 {
                            let d_out = path_to_exit_interior(a_pos, dir_phant);
                            let cs_out = lookup_cs(forced_e, cfg.phantom_lut_off, cfg.phantom_lut_len);
                            let w_enter = forced_w * exp(-cs_out.total * d_out);
                            if w_enter > 0.0 {
                                transport_crystal(
                                    vec3<f32>(det_x, det_y, cfg.z_detector),
                                    dir_cam,
                                    inv_w,
                                    forced_e,
                                    w_enter,
                                    order,
                                    &rng,
                                    &ls,
                                );
                            }
                        }
                    }
                }
            }

            // 2b. Continue analog photon
            if order < cfg.max_scatter {
                if is_compton {
                    let ce = compton_scatter(a_e, 0u, &rng);
                    a_e = ce.y;
                    a_dir = rotate_dir(a_dir, ce.x, TAU * rng_f32(&rng));
                } else {
                    let cos_t_r = 1.0 - 0.04 * rng_f32(&rng);
                    a_dir = rotate_dir(a_dir, cos_t_r, TAU * rng_f32(&rng));
                }
            }
        }
    }

    // Single flush of per-thread scalar stats to global memory
    if ls.hits > 0u {
        atomicAdd(&stats[0], ls.hits);
        atomic_add_stat(1u, ls.entering);
        atomic_add_stat(2u, ls.spec_w);
        atomic_add_stat(3u, ls.prim_w);
        atomic_add_stat(4u, ls.scat_w);
        atomic_add_stat(5u, ls.ord0);
        atomic_add_stat(6u, ls.ord1);
        atomic_add_stat(7u, ls.ord2);
        atomic_add_stat(8u, ls.ord3);
    }

    // Cooperatively flush workgroup LDS histograms to global VRAM (once per 256 threads!)
    workgroupBarrier();
    let flush_scale = INV_FIXED_SCALE * cfg.initial_weight;
    let proj_lim = min(cfg.matrix_i * cfg.matrix_j, 4096u);
    for (var k = lid; k < proj_lim; k = k + 256u) {
        let v = atomicLoad(&wg_proj[k]);
        if v != 0u {
            atomic_add_proj(k, f32(v) * flush_scale);
        }
    }
    let spec_lim = min(cfg.nrchan, 512u);
    for (var k = lid; k < spec_lim; k = k + 256u) {
        let v = atomicLoad(&wg_spec[k]);
        if v != 0u {
            atomic_add_spec(k, f32(v) * flush_scale);
        }
    }
}
