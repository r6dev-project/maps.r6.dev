// Final picture: exposure, filmic tone curve (ACES fit), optional sRGB encoding for the window.
struct Post { exposure: f32, encode_srgb: f32, vignette: f32, pad: f32 };
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> p: Post;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var o: VOut;
    o.clip = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    var c = textureSampleLevel(hdr, smp, i.uv, 0.0).rgb * p.exposure;
    c = aces(c);
    let d = i.uv - 0.5;
    c = c * (1.0 - dot(d, d) * p.vignette);
    if (p.encode_srgb > 0.5) { c = to_srgb(c); }
    return vec4<f32>(c, 1.0);
}
