// Map shader. Game space: metres, z up. Texture slots (MECHANICS.md "Materialien"):
// 0 colour, 1 normal (BC5, red/green), 2 surface values (r metal, g gloss, b occlusion),
// 5 detail normal, 6 height of layer A, 7 colour mask, 10/11/12 layer B of two-layer materials.

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    shadow_mat: mat4x4<f32>,
    cover_mat: mat4x4<f32>, // straight down: top-most surface per place
    eye: vec4<f32>,      // xyz camera, w time
    sun_dir: vec4<f32>,  // xyz towards the sun, w shadows on
    sun_col: vec4<f32>,  // rgb, w exposure
    sky_top: vec4<f32>,  // rgb, w camera light strength
    sky_hor: vec4<f32>,  // rgb, w ambient strength
    ground: vec4<f32>,   // rgb, w fog density
    opts: vec4<f32>,     // x view mode, y normal strength, z show helpers, w shadow texel
    indoor: vec4<f32>,   // rgb light under roofs, w strength
};

struct Mat {
    base: vec4<f32>,     // rgb base colour, a opacity
    flags: vec4<u32>,    // x slot bits, y kind bits
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_smp: sampler_comparison;
@group(0) @binding(3) var cover_map: texture_depth_2d;

@group(1) @binding(0) var<uniform> m: Mat;
@group(1) @binding(1) var t_col: texture_2d<f32>;
@group(1) @binding(2) var t_nrm: texture_2d<f32>;
@group(1) @binding(3) var t_srf: texture_2d<f32>;
@group(1) @binding(4) var t_det: texture_2d<f32>;
@group(1) @binding(5) var t_hgt: texture_2d<f32>;
@group(1) @binding(6) var t_msk: texture_2d<f32>;
@group(1) @binding(7) var t_col2: texture_2d<f32>;
@group(1) @binding(8) var t_nrm2: texture_2d<f32>;
@group(1) @binding(9) var t_srf2: texture_2d<f32>;
@group(1) @binding(10) var smp: sampler;

const S_COL: u32 = 1u;
const S_NRM: u32 = 2u;
const S_SRF: u32 = 4u;
const S_DET: u32 = 8u;
const S_HGT: u32 = 16u;
const S_MSK: u32 = 32u;
const S_COL2: u32 = 64u;
const S_NRM2: u32 = 128u;
const S_SRF2: u32 = 256u;
const K_CUT: u32 = 1u;
const K_GLASS: u32 = 2u;
const K_SOFT: u32 = 4u;
const K_TWO: u32 = 8u;
const K_WATER: u32 = 16u;
const K_EMISSIVE: u32 = 32u;
// strength of self-lit panels (estimated)
const EMISSIVE_STRENGTH: f32 = 2.5;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec4<f32>,
    @location(2) tan: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) col: vec4<f32>,
    @location(5) r0: vec4<f32>,
    @location(6) r1: vec4<f32>,
    @location(7) r2: vec4<f32>,
    @location(8) tint: vec4<f32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) t: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) col: vec4<f32>,
    @location(5) tint: vec4<f32>,
};

fn world_of(v: VIn) -> vec3<f32> {
    let p = vec4<f32>(v.pos, 1.0);
    return vec3<f32>(dot(v.r0, p), dot(v.r1, p), dot(v.r2, p));
}

@vertex
fn vs_main(v: VIn) -> VOut {
    var o: VOut;
    let w = world_of(v);
    o.wpos = w;
    o.clip = g.view_proj * vec4<f32>(w, 1.0);
    // columns of the placement matrix (images of the x, y, z axes)
    let c0 = vec3<f32>(v.r0.x, v.r1.x, v.r2.x);
    let c1 = vec3<f32>(v.r0.y, v.r1.y, v.r2.y);
    let c2 = vec3<f32>(v.r0.z, v.r1.z, v.r2.z);
    let det = dot(c0, cross(c1, c2));
    let sgn = select(1.0, -1.0, det < 0.0);
    // normals with the cofactor matrix, so stretched objects keep correct shading
    let n = v.nrm.x * cross(c1, c2) + v.nrm.y * cross(c2, c0) + v.nrm.z * cross(c0, c1);
    o.n = normalize(n * sgn + vec3<f32>(0.0, 0.0, 1e-7));
    let t = v.tan.x * c0 + v.tan.y * c1 + v.tan.z * c2;
    o.t = vec4<f32>(normalize(t + vec3<f32>(1e-7, 0.0, 0.0)), select(1.0, -1.0, v.tan.w < 0.0) * sgn);
    o.uv = v.uv;
    o.col = v.col;
    o.tint = v.tint;
    return o;
}

fn has(bit: u32) -> bool { return (m.flags.x & bit) != 0u; }
fn kind(bit: u32) -> bool { return (m.flags.y & bit) != 0u; }

fn nrm_ts(rg: vec2<f32>) -> vec3<f32> {
    let c = rg * 2.0 - 1.0;
    return vec3<f32>(c, sqrt(max(0.0, 1.0 - dot(c, c))));
}

struct Surf {
    albedo: vec3<f32>,
    alpha: f32,
    n: vec3<f32>,
    metal: f32,
    rough: f32,
    ao: f32,
};

fn surface(i: VOut, front: bool) -> Surf {
    var s: Surf;
    var uv = i.uv;
    if (kind(K_WATER)) { uv = uv + vec2<f32>(g.eye.w * 0.012, g.eye.w * 0.007); }
    // two-layer materials: layer B shows where the painted vertex weight (colour alpha, 1 = only
    // layer A) drops below the height of layer A; blend width 0.12 (estimated)
    var lb = 0.0;
    if (kind(K_TWO) && has(S_COL2)) {
        var h = 0.5;
        if (has(S_HGT)) { h = textureSample(t_hgt, smp, uv).r; }
        lb = smoothstep(h - 0.12, h + 0.12, 1.0 - i.col.a);
    }
    var col = vec4<f32>(0.62, 0.62, 0.64, 1.0);
    if (has(S_COL)) {
        col = textureSample(t_col, smp, uv);
        if (has(S_COL2)) { col = vec4<f32>(mix(col.rgb, textureSample(t_col2, smp, uv).rgb, lb), col.a); }
    }
    var a = col.rgb * m.base.rgb;
    if (has(S_MSK)) {
        let mk = textureSample(t_msk, smp, uv);
        var tn = mix(vec3<f32>(1.0), m.c0.rgb, mk.r);
        tn = mix(tn, m.c1.rgb, mk.g);
        tn = mix(tn, m.c2.rgb, mk.b);
        a = a * tn;
    }
    if (i.tint.w > 0.5) { a = a * i.tint.rgb; }
    s.albedo = a;
    s.alpha = col.a;
    // tangent frame; back faces see the flipped normal
    var nn = normalize(i.n);
    // a tangent parallel to the normal (some ceiling and floor meshes) would give a zero vector
    // and NaN shading (black); then any direction across the normal is used
    var tproj = i.t.xyz - nn * dot(nn, i.t.xyz);
    if (dot(tproj, tproj) < 1e-8) {
        tproj = select(cross(nn, vec3<f32>(0.0, 0.0, 1.0)), cross(nn, vec3<f32>(1.0, 0.0, 0.0)), abs(nn.z) > 0.9);
    }
    var tt = normalize(tproj);
    var bb = cross(nn, tt) * i.t.w;
    if (!front) { nn = -nn; }
    var ts = vec3<f32>(0.0, 0.0, 1.0);
    if (has(S_NRM)) {
        var rg = textureSample(t_nrm, smp, uv).rg;
        if (has(S_NRM2)) { rg = mix(rg, textureSample(t_nrm2, smp, uv).rg, lb); }
        ts = nrm_ts(rg);
        if (has(S_DET)) {
            let d = nrm_ts(textureSample(t_det, smp, uv * 4.0).rg);
            ts = normalize(vec3<f32>(ts.xy + d.xy * 0.5, ts.z));
        }
        ts = normalize(vec3<f32>(ts.xy * g.opts.y, ts.z));
    }
    if (!front) { ts = vec3<f32>(ts.xy, -ts.z); }
    s.n = normalize(tt * ts.x + bb * ts.y + nn * ts.z);
    if (kind(K_WATER)) {
        // water: dark, smooth, the sky shows in it (estimated look)
        let ts2 = nrm_ts(textureSample(t_nrm, smp, i.uv * 0.37 - vec2<f32>(g.eye.w * 0.009, 0.0)).rg);
        s.n = normalize(tt * (ts.x + ts2.x) * 0.5 + bb * (ts.y + ts2.y) * 0.5 + nn * 2.0);
        s.albedo = vec3<f32>(0.02, 0.05, 0.06) * m.base.rgb * 2.0;
        s.metal = 0.0;
        s.rough = 0.04;
        s.ao = 1.0;
        return s;
    }
    if (has(S_SRF)) {
        var p = textureSample(t_srf, smp, uv);
        if (has(S_SRF2)) { p = mix(p, textureSample(t_srf2, smp, uv), lb); }
        s.metal = clamp(p.r, 0.0, 1.0);
        s.rough = clamp(1.0 - p.g, 0.05, 1.0);
        s.ao = mix(1.0, p.b, 0.85);
    } else {
        // no surface map (terrain, plain props): matte (estimated)
        s.metal = 0.0;
        s.rough = 0.85;
        s.ao = 1.0;
    }
    return s;
}

fn sky_color(d: vec3<f32>) -> vec3<f32> {
    let up = clamp(d.z, -1.0, 1.0);
    var c = mix(g.sky_hor.rgb, g.sky_top.rgb, pow(clamp(up, 0.0, 1.0), 0.6));
    c = mix(c, g.ground.rgb, smoothstep(0.0, -0.25, up));
    let sd = max(dot(d, g.sun_dir.xyz), 0.0);
    c = c + g.sun_col.rgb * (pow(sd, 900.0) * 6.0 + pow(sd, 12.0) * 0.08);
    return c;
}

fn shadow(wpos: vec3<f32>, n: vec3<f32>) -> f32 {
    if (g.sun_dir.w < 0.5) { return 1.0; }
    let p = g.shadow_mat * vec4<f32>(wpos + n * 0.04, 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || p.z <= 0.0 || p.z >= 1.0) { return 1.0; }
    let ts = g.opts.w;
    var sum = 0.0;
    // 4×4 filtered taps (soft edges)
    for (var y = -1.5; y <= 1.5; y = y + 1.0) {
        for (var x = -1.5; x <= 1.5; x = x + 1.0) {
            sum = sum + textureSampleCompareLevel(shadow_map, shadow_smp, uv + vec2<f32>(x, y) * ts, p.z - 0.0006);
        }
    }
    return sum / 16.0;
}

// 1 = open sky above, 0 = under a roof (top-down height map, soft 5×5 taps ≈ ±0.35 m)
fn sky_open(wpos: vec3<f32>, n: vec3<f32>) -> f32 {
    let p = g.cover_mat * vec4<f32>(wpos + n * 0.08 + vec3<f32>(0.0, 0.0, 0.25), 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) { return 1.0; }
    let ts = 1.0 / 2048.0;
    var sum = 0.0;
    for (var y = -2.0; y <= 2.0; y = y + 1.0) {
        for (var x = -2.0; x <= 2.0; x = x + 1.0) {
            sum = sum + textureSampleCompareLevel(cover_map, shadow_smp, uv + vec2<f32>(x, y) * ts * 2.0, p.z);
        }
    }
    return sum / 25.0;
}

fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: vec3<f32>) -> vec3<f32> {
    let h = normalize(v + l);
    let nh = max(dot(n, h), 0.0);
    let nv = max(dot(n, v), 0.1);
    let nl = max(dot(n, l), 0.0);
    let a = rough * rough;
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let D = a2 / (3.14159 * dd * dd);
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let G = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    return D * G * F / (4.0 * nv * nl + 1e-4);
}

fn shade(s: Surf, wpos: vec3<f32>) -> vec3<f32> {
    let v = normalize(g.eye.xyz - wpos);
    let n = s.n;
    let l = normalize(g.sun_dir.xyz);
    let f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
    let diff = s.albedo * (1.0 - s.metal);
    let nl = max(dot(n, l), 0.0);
    let sh = shadow(wpos, n);
    var c = (diff / 3.14159 + ggx(n, v, l, s.rough, f0)) * g.sun_col.rgb * nl * sh * 3.14159;
    // sky and ground light from above / below
    let hemi_sky = mix(g.ground.rgb * 0.9, mix(g.sky_hor.rgb, g.sky_top.rgb, 0.5), n.z * 0.5 + 0.5);
    // under roofs the sky is not seen: warm bounce light instead (estimated)
    let open = sky_open(wpos, n);
    let indoor = g.indoor.rgb * g.indoor.w * (0.75 + 0.25 * n.z);
    let hemi = mix(indoor, hemi_sky, open);
    let amb = g.sky_hor.w;
    c = c + diff * hemi * s.ao * amb;
    // sky reflection: analytic split-sum fit (Lazarov); rough surfaces see a blurred sky
    let r = reflect(-v, n);
    let nv = max(dot(n, v), 1e-3);
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let rr = s.rough * c0 + c1;
    let a004 = min(rr.x * rr.x, exp2(-9.28 * nv)) * rr.x + rr.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + rr.zw;
    let env_f = f0 * ab.x + ab.y;
    let blurred = mix(g.ground.rgb * 0.9, mix(g.sky_hor.rgb, g.sky_top.rgb, 0.5), clamp(r.z * 0.5 + 0.5, 0.0, 1.0));
    let env = mix(g.indoor.rgb * g.indoor.w, mix(sky_color(r), blurred, smoothstep(0.1, 0.6, s.rough)), open);
    c = c + env * env_f * s.ao * amb;
    // camera light (helps inside rooms that the game lights with its baked lighting)
    if (g.sky_top.w > 0.0) {
        let d = g.eye.xyz - wpos;
        let dist2 = dot(d, d);
        let lc = normalize(d);
        let k = g.sky_top.w / (1.0 + dist2 * 0.04);
        c = c + (diff / 3.14159 + ggx(n, v, lc, s.rough, f0)) * max(dot(n, lc), 0.0) * k * 3.14159;
    }
    // distance haze
    let dist = length(g.eye.xyz - wpos);
    let fog = 1.0 - exp(-dist * g.ground.w);
    return mix(c, g.sky_hor.rgb * 0.9, clamp(fog, 0.0, 0.85));
}

fn debug_view(s: Surf, i: VOut) -> vec3<f32> {
    let mode = u32(g.opts.x + 0.5);
    if (mode == 1u) { return s.albedo; }
    if (mode == 2u) { return s.n * 0.5 + 0.5; }
    if (mode == 3u) { return vec3<f32>(s.metal, 1.0 - s.rough, s.ao); }
    return vec3<f32>(fract(i.uv), 0.0);
}

@fragment
fn fs_opaque(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = surface(i, front);
    if (g.opts.x > 0.5) { return vec4<f32>(debug_view(s, i), 1.0); }
    if (kind(K_EMISSIVE)) { return vec4<f32>(s.albedo * EMISSIVE_STRENGTH, 1.0); }
    return vec4<f32>(shade(s, i.wpos), 1.0);
}

// cut-outs (leaves, fences, wire): alpha to coverage gives smooth edges with MSAA
@fragment
fn fs_cutout(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = surface(i, front);
    // edges sharpened to the pixel, soft alpha (stickers, dirt) keeps a short ramp
    let a = clamp((s.alpha - 0.5) / max(fwidth(s.alpha), 0.2) + 0.5, 0.0, 1.0);
    if (a <= 0.0) { discard; }
    if (g.opts.x > 0.5) { return vec4<f32>(debug_view(s, i), a); }
    if (kind(K_EMISSIVE)) { return vec4<f32>(s.albedo * EMISSIVE_STRENGTH, a); }
    return vec4<f32>(shade(s, i.wpos), a);
}

// glass and soft overlays, blended over the scene
@fragment
fn fs_blend(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var s = surface(i, front);
    var a = s.alpha;
    if (kind(K_EMISSIVE)) {
        // glow laid over what is behind: dark parts of the picture fade out (light coves)
        let c = s.albedo * EMISSIVE_STRENGTH;
        let lum = max(max(s.albedo.r, s.albedo.g), s.albedo.b);
        return vec4<f32>(c, clamp(lum * 1.5, 0.0, 1.0));
    }
    if (kind(K_WATER)) {
        // shore water over the open water: same look, half see-through
        return vec4<f32>(shade(s, i.wpos), clamp(m.base.a, 0.3, 1.0));
    }
    if (kind(K_GLASS)) {
        // glass (estimated look, the game's glass shader is not readable): the tint (colour
        // texture × base colour) darkens what lies behind in proportion to its darkness and the
        // material's opacity value; the sky is reflected with Fresnel, also under roofs and
        // overhangs (façade windows reflect the street). Light glass (picture frames, light blue
        // 0.90/0.96/0.98) stays almost clear, dark tinted windows look dark but reflect.
        let tint = s.albedo;
        let lum = dot(tint, vec3<f32>(0.3, 0.59, 0.11));
        let v = normalize(g.eye.xyz - i.wpos);
        let n = s.n;
        let nv = clamp(abs(dot(n, v)), 0.0, 1.0);
        let f = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
        let r = reflect(-v, n);
        let refl = sky_color(r) * g.sky_hor.w;
        let op = clamp(m.base.a, 0.05, 1.0);
        var cover = clamp(op * (1.0 - lum) * 0.8, 0.0, 0.85);
        if (kind(K_CUT)) { cover = cover * s.alpha; }
        a = clamp(cover + f * 0.9 + 0.04, 0.0, 0.97);
        // the colour that is laid over: reflection where Fresnel says so, the lit tint elsewhere
        s.rough = 0.6;
        s.metal = 0.0;
        let body = shade(s, i.wpos);
        let w_refl = (f * 0.9 + 0.04) / max(a, 1e-3);
        let c = mix(body, refl, clamp(w_refl, 0.0, 1.0));
        return vec4<f32>(c, a);
    }
    let c = shade(s, i.wpos);
    return vec4<f32>(c, a);
}

// helper surfaces without texture (blockers, volumes): only drawn on request, see-through
@fragment
fn fs_helper(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let n = normalize(i.n);
    return vec4<f32>(vec3<f32>(0.9, 0.35, 0.8) * (0.5 + 0.5 * abs(n.z)), 0.25);
}

// ---------- shadow map ----------
struct SOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs_shadow(v: VIn) -> SOut {
    var o: SOut;
    o.clip = g.shadow_mat * vec4<f32>(world_of(v), 1.0);
    o.uv = v.uv;
    return o;
}

@fragment
fn fs_shadow_cut(i: SOut) {
    if (has(S_COL) && textureSample(t_col, smp, i.uv).a < 0.5) { discard; }
}

// ---------- sky ----------
struct SkyOut { @builtin(position) clip: vec4<f32>, @location(0) ndc: vec2<f32> };

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    var o: SkyOut;
    o.clip = vec4<f32>(x, y, 0.0, 1.0);
    o.ndc = vec2<f32>(x, y);
    return o;
}

@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4<f32> {
    let far = g.inv_view_proj * vec4<f32>(i.ndc, 0.0001, 1.0);
    let d = normalize(far.xyz / far.w - g.eye.xyz);
    return vec4<f32>(sky_color(d), 1.0);
}
