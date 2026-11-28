//! 3D view of a map with wgpu on a browser canvas (WebGPU), ported from the desktop R6 Map Viewer. The scene is drawn into an own
//! HDR picture (4× MSAA, reverse depth), then tone-mapped into the window in egui's pass.
use crate::package::*;

use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub const MSAA: u32 = 4;
pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const SHADOW_SIZE: u32 = 4096;
/// top-down height map that tells covered (indoor) from open places
pub const COVER_SIZE: u32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub shadow_mat: [[f32; 4]; 4],
    pub cover_mat: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_col: [f32; 4],
    pub sky_top: [f32; 4],
    pub sky_hor: [f32; 4],
    pub ground: [f32; 4],
    pub opts: [f32; 4],
    pub indoor: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatU { base: [f32; 4], flags: [u32; 4], c0: [f32; 4], c1: [f32; 4], c2: [f32; 4] }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Inst { r0: [f32; 4], r1: [f32; 4], r2: [f32; 4], tint: [f32; 4] }

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Kind { Opaque = 0, Cutout = 1, Blend = 2, Helper = 3 }

pub struct DrawItem {
    arena: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    inst_first: u32,
    inst_count: u32,
    mat: u32,
    pub kind: Kind,
    min: Vec3,
    max: Vec3,
    mesh: u32,
    surf: u32,
    cover: bool,
}

/// what a click hit: the object and its parts (Objekt-Info)
#[derive(Clone, Debug)]
pub struct Hit { pub dist: f32, pub point: Vec3, pub mesh: u32, pub surf: u32, pub mat: u32, pub inst: u32 }

pub struct GpuScene {
    arenas: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    inst: wgpu::Buffer,
    mats: Vec<wgpu::BindGroup>,
    pub items: Vec<DrawItem>,
    pub bounds: (Vec3, Vec3),
    pub gpu_bytes: u64,
    /// positions and triangles of every surface, kept for picking
    cpu: Vec<Vec<(Vec<Vec3>, Vec<u16>)>>,
    cpu_inst: Vec<Inst>,
    pub info: Scene,
}

impl GpuScene {
    /// nearest surface along a ray (all visible kinds; helpers only when shown)
    pub fn pick(&self, o: Vec3, d: Vec3, helpers: bool) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let inv = Vec3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        for it in &self.items {
            if it.kind == Kind::Helper && !helpers { continue; }
            // ray against the item box
            let t1 = (it.min - o) * inv;
            let t2 = (it.max - o) * inv;
            let tmin = t1.min(t2).max_element();
            let tmax = t1.max(t2).min_element();
            if tmax < tmin.max(0.0) || best.as_ref().map_or(false, |b| tmin > b.dist) { continue; }
            let Some((pos, idx)) = self.cpu.get(it.mesh as usize).and_then(|m| m.get(it.surf as usize)) else { continue };
            for k in it.inst_first..it.inst_first + it.inst_count {
                let x = &self.cpu_inst[k as usize];
                let m = Mat4::from_cols(Vec4::new(x.r0[0], x.r1[0], x.r2[0], 0.0), Vec4::new(x.r0[1], x.r1[1], x.r2[1], 0.0), Vec4::new(x.r0[2], x.r1[2], x.r2[2], 0.0), Vec4::new(x.r0[3], x.r1[3], x.r2[3], 1.0));
                let mi = m.inverse();
                let lo = mi.transform_point3(o);
                let ld = mi.transform_vector3(d);
                for t in idx.chunks_exact(3) {
                    let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                    let (e1, e2) = (b - a, c - a);
                    let p = ld.cross(e2);
                    let det = e1.dot(p);
                    if det.abs() < 1e-12 { continue; }
                    let id = 1.0 / det;
                    let s = lo - a;
                    let u = s.dot(p) * id;
                    if !(0.0..=1.0).contains(&u) { continue; }
                    let q = s.cross(e1);
                    let v = ld.dot(q) * id;
                    if v < 0.0 || u + v > 1.0 { continue; }
                    let tt = e2.dot(q) * id;
                    if tt <= 0.0 { continue; }
                    let wp = m.transform_point3(lo + ld * tt);
                    let dist = (wp - o).length();
                    if best.as_ref().map_or(true, |b| dist < b.dist) { best = Some(Hit { dist, point: wp, mesh: it.mesh, surf: it.surf, mat: it.mat, inst: k }); }
                }
            }
        }
        best
    }
}

/// what the view needs each frame (made by the UI)
#[derive(Clone)]
pub struct Frame {
    pub size: [u32; 2],
    pub view: Mat4,
    pub proj: Mat4,
    pub eye: Vec3,
    pub sun_dir: Vec3,
    pub shadows: bool,
    pub sun_strength: f32,
    pub ambient: f32,
    pub exposure: f32,
    pub cam_light: f32,
    pub fog: f32,
    pub view_mode: u32,
    pub normal_strength: f32,
    pub show_helpers: bool,
    pub show_glass: bool,
    pub indoor: f32,
    pub detail_cull: f32,
    pub time: f32,
}

#[derive(Default, Clone, Copy)]
pub struct Stats { pub drawn: u32, pub items: u32, pub tris: u64 }

pub struct Layouts {
    pub globals: wgpu::BindGroupLayout,
    pub mat: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
    pub dummy_white: wgpu::TextureView,
    pub dummy_normal: wgpu::TextureView,
    pub dummy_black: wgpu::TextureView,
}

struct Targets { size: [u32; 2], msaa: wgpu::TextureView, depth: wgpu::TextureView, resolved: wgpu::TextureView, post_bg: wgpu::BindGroup }

pub struct Viewer3D {
    pub layouts: Arc<Layouts>,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    shadow_globals_buf: wgpu::Buffer,
    shadow_globals_bg: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,
    cover_view: wgpu::TextureView,
    cover_globals_buf: wgpu::Buffer,
    cover_globals_bg: wgpu::BindGroup,
    pub cover_done: bool,
    p_opaque: wgpu::RenderPipeline,
    p_cutout: wgpu::RenderPipeline,
    p_blend: wgpu::RenderPipeline,
    p_helper: wgpu::RenderPipeline,
    p_sky: wgpu::RenderPipeline,
    p_shadow: wgpu::RenderPipeline,
    p_shadow_cut: wgpu::RenderPipeline,
    p_post: wgpu::RenderPipeline,
    post_layout: wgpu::BindGroupLayout,
    post_buf: wgpu::Buffer,
    post_sampler: wgpu::Sampler,
    targets: Option<Targets>,
    pub scene: Option<GpuScene>,
    pub shadow_key: Option<[i32; 3]>,
    pub stats: Stats,
    encode_srgb: bool,
}

fn tex_entry(b: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: b,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }
}

fn uniform_entry(b: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding: b, visibility: vis, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

fn one_pixel(device: &wgpu::Device, queue: &wgpu::Queue, rgba: [u8; 4], srgb: bool) -> wgpu::TextureView {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pixel"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &rgba, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    t.create_view(&Default::default())
}

fn vertex_layouts() -> [wgpu::VertexBufferLayout<'static>; 2] {
    const V: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Snorm8x4, 3 => Float16x2, 4 => Unorm8x4];
    const I: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4];
    [
        wgpu::VertexBufferLayout { array_stride: crate::package::VERTEX_BYTES as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &V },
        wgpu::VertexBufferLayout { array_stride: 64, step_mode: wgpu::VertexStepMode::Instance, attributes: &I },
    ]
}

impl Viewer3D {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat) -> Viewer3D {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("scene"), source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()) });
        let post = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()) });
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let globals = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[
                uniform_entry(0, vf),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let mut me = vec![uniform_entry(0, vf)];
        for b in 1..=9 { me.push(tex_entry(b)); }
        me.push(wgpu::BindGroupLayoutEntry { binding: 10, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None });
        let mat = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("material"), entries: &me });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tex"), address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat, address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, anisotropy_clamp: 16, ..Default::default()
        });
        let layouts = Arc::new(Layouts {
            dummy_white: one_pixel(device, queue, [255, 255, 255, 255], true),
            dummy_normal: one_pixel(device, queue, [128, 128, 255, 255], false),
            dummy_black: one_pixel(device, queue, [0, 0, 0, 0], false),
            globals, mat, sampler,
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"), size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let cover_view = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cover"), size: wgpu::Extent3d { width: COVER_SIZE, height: COVER_SIZE, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        }).create_view(&Default::default());
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy depth"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        }).create_view(&Default::default());
        let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow cmp"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default()
        });
        let gsize = std::mem::size_of::<Globals>() as u64;
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("globals"), size: gsize, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let shadow_globals_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("shadow globals"), size: gsize, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let cover_globals_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("cover globals"), size: gsize, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mk_bg = |buf: &wgpu::Buffer, view: &wgpu::TextureView, cview: &wgpu::TextureView| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"), layout: &layouts.globals,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&cmp) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(cview) },
            ],
        });
        let globals_bg = mk_bg(&globals_buf, &shadow_view, &cover_view);
        let shadow_globals_bg = mk_bg(&shadow_globals_buf, &dummy_depth, &dummy_depth);
        let cover_globals_bg = mk_bg(&cover_globals_buf, &dummy_depth, &dummy_depth);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("scene"), bind_group_layouts: &[Some(&layouts.globals), Some(&layouts.mat)], immediate_size: 0 });
        let vl = vertex_layouts();
        let depth_state = |write: bool| Some(wgpu::DepthStencilState {
            format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default(),
        });
        let prim = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let pipe = |fs: &str, blend: Option<wgpu::BlendState>, write: bool, a2c: bool| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fs), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &vl },
            primitive: prim, depth_stencil: depth_state(write),
            multisample: wgpu::MultisampleState { count: MSAA, mask: !0, alpha_to_coverage_enabled: a2c },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(fs), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: HDR, blend, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None, cache: None,
        });
        let p_opaque = pipe("fs_opaque", None, true, false);
        let p_cutout = pipe("fs_cutout", None, true, true);
        let p_blend = pipe("fs_blend", Some(wgpu::BlendState::ALPHA_BLENDING), false, false);
        let p_helper = pipe("fs_helper", Some(wgpu::BlendState::ALPHA_BLENDING), false, false);
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sky"), bind_group_layouts: &[Some(&layouts.globals)], immediate_size: 0 });
        let p_sky = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"), layout: Some(&sky_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_sky"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: MSAA, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_sky"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None, cache: None,
        });
        let shadow_pipe = |fs: Option<&str>| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_shadow"), compilation_options: Default::default(), buffers: &vl },
            primitive: prim,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::LessEqual), stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: Default::default(),
            fragment: fs.map(|f| wgpu::FragmentState { module: &shader, entry_point: Some(f), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None, cache: None,
        });
        let p_shadow = shadow_pipe(None);
        let p_shadow_cut = shadow_pipe(Some("fs_shadow_cut"));
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[tex_entry(0), wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }, uniform_entry(2, wgpu::ShaderStages::FRAGMENT)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("post"), bind_group_layouts: &[Some(&post_layout)], immediate_size: 0 });
        let p_post = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post"), layout: Some(&pl),
            vertex: wgpu::VertexState { module: &post, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &post, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: target, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None, cache: None,
        });
        let post_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("post"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Viewer3D {
            layouts, globals_buf, globals_bg, shadow_globals_buf, shadow_globals_bg, shadow_view, cover_view, cover_globals_buf, cover_globals_bg, cover_done: false,
            p_opaque, p_cutout, p_blend, p_helper, p_sky, p_shadow, p_shadow_cut, p_post, post_layout, post_buf, post_sampler,
            targets: None, scene: None, shadow_key: None, stats: Stats::default(), encode_srgb: !target.is_srgb(),
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if self.targets.as_ref().map(|t| t.size) == Some(size) { return; }
        let ext = wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 };
        let mk = |fmt, samples, usage| device.create_texture(&wgpu::TextureDescriptor { label: Some("target"), size: ext, mip_level_count: 1, sample_count: samples, dimension: wgpu::TextureDimension::D2, format: fmt, usage, view_formats: &[] }).create_view(&Default::default());
        let msaa = mk(HDR, MSAA, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let depth = mk(DEPTH, MSAA, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let resolved = mk(HDR, 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let post_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"), layout: &self.post_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolved) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.post_sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: self.post_buf.as_entire_binding() },
            ],
        });
        self.targets = Some(Targets { size, msaa, depth, resolved, post_bg });
    }

    fn shadow_matrix(&self, sun: Vec3) -> Mat4 {
        let (mn, mx) = self.scene.as_ref().map(|s| s.bounds).unwrap_or((Vec3::splat(-50.0), Vec3::splat(50.0)));
        let c = (mn + mx) * 0.5;
        let r = ((mx - mn).length() * 0.5).max(10.0) + 5.0;
        let up = if sun.z.abs() > 0.95 { Vec3::Y } else { Vec3::Z };
        let view = Mat4::look_at_rh(c + sun * (r * 2.0), c, up);
        let proj = Mat4::orthographic_rh(-r, r, -r, r, 0.1, r * 4.0);
        proj * view
    }

    /// straight down over the whole map: depth = height of the top-most surface
    fn cover_matrix(&self) -> Mat4 {
        let (mn, mx) = self.scene.as_ref().map(|s| s.bounds).unwrap_or((Vec3::splat(-50.0), Vec3::splat(50.0)));
        let c = (mn + mx) * 0.5;
        let r = ((mx.x - mn.x).max(mx.y - mn.y) * 0.5).max(10.0) + 2.0;
        let top = mx.z + 30.0;
        let view = Mat4::look_at_rh(Vec3::new(c.x, c.y, top), Vec3::new(c.x, c.y, mn.z), Vec3::Y);
        let proj = Mat4::orthographic_rh(-r, r, -r, r, 0.1, top - mn.z + 60.0);
        proj * view
    }

    /// records the shadow and scene passes; returns the command buffer
    pub fn record(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, f: &Frame) -> wgpu::CommandBuffer {
        self.ensure_targets(device, f.size);
        let sun = f.sun_dir.normalize();
        let shadow_mat = self.shadow_matrix(sun);
        let vp = f.proj * f.view;
        let elev = sun.z.clamp(-1.0, 1.0);
        let day = elev.max(0.0).powf(0.4);
        let sun_col = Vec3::new(1.0, 0.93, 0.82).lerp(Vec3::new(1.0, 0.62, 0.38), (1.0 - elev * 3.0).clamp(0.0, 1.0)) * f.sun_strength * day.max(0.05);
        let sky_top = Vec3::new(0.11, 0.27, 0.66) * (0.25 + 0.75 * day);
        let sky_hor = Vec3::new(0.52, 0.64, 0.80) * (0.25 + 0.75 * day);
        let g = Globals {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            shadow_mat: shadow_mat.to_cols_array_2d(),
            cover_mat: self.cover_matrix().to_cols_array_2d(),
            eye: [f.eye.x, f.eye.y, f.eye.z, f.time],
            sun_dir: [sun.x, sun.y, sun.z, if f.shadows { 1.0 } else { 0.0 }],
            sun_col: [sun_col.x, sun_col.y, sun_col.z, f.exposure],
            sky_top: [sky_top.x, sky_top.y, sky_top.z, f.cam_light],
            sky_hor: [sky_hor.x, sky_hor.y, sky_hor.z, f.ambient],
            ground: [0.32, 0.30, 0.27, f.fog],
            opts: [f.view_mode as f32, f.normal_strength, if f.show_helpers { 1.0 } else { 0.0 }, 1.0 / SHADOW_SIZE as f32],
            indoor: [0.58, 0.53, 0.47, f.indoor],
        };
        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&g));
        let mut gs = g;
        gs.shadow_mat = shadow_mat.to_cols_array_2d();
        queue.write_buffer(&self.shadow_globals_buf, 0, bytemuck::bytes_of(&gs));
        let mut gc = g;
        gc.shadow_mat = gc.cover_mat;
        queue.write_buffer(&self.cover_globals_buf, 0, bytemuck::bytes_of(&gc));
        let post = [f.exposure, if self.encode_srgb { 1.0 } else { 0.0 }, 0.35, 0.0f32];
        queue.write_buffer(&self.post_buf, 0, bytemuck::cast_slice(&post));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("map") });

        // shadow map: only when the sun moved or a new map came in (the map does not change)
        let key = [(sun.x * 2000.0) as i32, (sun.y * 2000.0) as i32, (sun.z * 2000.0) as i32];
        if f.shadows && self.scene.is_some() && self.shadow_key != Some(key) {
            self.shadow_key = Some(key);
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"), color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &self.shadow_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            let sc = self.scene.as_ref().unwrap();
            rp.set_bind_group(0, &self.shadow_globals_bg, &[]);
            rp.set_vertex_buffer(1, sc.inst.slice(..));
            let mut cur_arena = u32::MAX;
            let mut cur_pipe = 9u8;
            for it in &sc.items {
                if it.kind == Kind::Helper || it.kind == Kind::Blend { continue; }
                let pk = if it.kind == Kind::Cutout { 1 } else { 0 };
                if pk != cur_pipe { rp.set_pipeline(if pk == 1 { &self.p_shadow_cut } else { &self.p_shadow }); cur_pipe = pk; }
                if it.arena != cur_arena {
                    cur_arena = it.arena;
                    let (vb, ib) = &sc.arenas[it.arena as usize];
                    rp.set_vertex_buffer(0, vb.slice(..));
                    rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint16);
                }
                rp.set_bind_group(1, &sc.mats[it.mat as usize], &[]);
                rp.draw_indexed(it.first_index..it.first_index + it.index_count, it.base_vertex, it.inst_first..it.inst_first + it.inst_count);
            }
        }
        // cover map: once per map
        if self.scene.is_some() && !self.cover_done {
            self.cover_done = true;
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cover"), color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &self.cover_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            let sc = self.scene.as_ref().unwrap();
            rp.set_bind_group(0, &self.cover_globals_bg, &[]);
            rp.set_vertex_buffer(1, sc.inst.slice(..));
            rp.set_pipeline(&self.p_shadow);
            let mut cur_arena = u32::MAX;
            for it in &sc.items {
                if !it.cover { continue; }
                if it.arena != cur_arena {
                    cur_arena = it.arena;
                    let (vb, ib) = &sc.arenas[it.arena as usize];
                    rp.set_vertex_buffer(0, vb.slice(..));
                    rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint16);
                }
                rp.set_bind_group(1, &sc.mats[it.mat as usize], &[]);
                rp.draw_indexed(it.first_index..it.first_index + it.index_count, it.base_vertex, it.inst_first..it.inst_first + it.inst_count);
            }
        }
        if self.scene.is_none() { self.shadow_key = None; self.cover_done = false; }

        let t = self.targets.as_ref().unwrap();
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.msaa, depth_slice: None, resolve_target: Some(&t.resolved),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_pipeline(&self.p_sky);
            rp.draw(0..3, 0..1);
            let mut stats = Stats::default();
            if let Some(sc) = &self.scene {
                stats.items = sc.items.len() as u32;
                let planes = frustum(&vp);
                let visible = |it: &DrawItem| -> bool {
                    if !aabb_in(&planes, it.min, it.max) { return false; }
                    // very small things far away are left out (detail slider)
                    if f.detail_cull > 0.0 {
                        let r = (it.max - it.min).length() * 0.5;
                        let c = (it.min + it.max) * 0.5;
                        let d = (c - f.eye).length();
                        if d > 1.0 && r / d < f.detail_cull { return false; }
                    }
                    true
                };
                rp.set_vertex_buffer(1, sc.inst.slice(..));
                let mut blend: Vec<(f32, usize)> = vec![];
                let mut cur_arena = u32::MAX;
                let mut cur_mat = u32::MAX;
                let mut cur_kind = None;
                for (ii, it) in sc.items.iter().enumerate() {
                    match it.kind {
                        Kind::Blend => {
                            if f.show_glass && visible(it) { blend.push(((((it.min + it.max) * 0.5) - f.eye).length_squared(), ii)); }
                            continue;
                        }
                        Kind::Helper => {
                            if f.show_helpers && visible(it) { blend.push((f32::MAX, ii)); }
                            continue;
                        }
                        _ => {}
                    }
                    if !visible(it) { continue; }
                    if cur_kind != Some(it.kind) {
                        rp.set_pipeline(if it.kind == Kind::Cutout { &self.p_cutout } else { &self.p_opaque });
                        cur_kind = Some(it.kind);
                    }
                    if it.arena != cur_arena {
                        cur_arena = it.arena;
                        let (vb, ib) = &sc.arenas[it.arena as usize];
                        rp.set_vertex_buffer(0, vb.slice(..));
                        rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint16);
                    }
                    if it.mat != cur_mat { rp.set_bind_group(1, &sc.mats[it.mat as usize], &[]); cur_mat = it.mat; }
                    rp.draw_indexed(it.first_index..it.first_index + it.index_count, it.base_vertex, it.inst_first..it.inst_first + it.inst_count);
                    stats.drawn += 1;
                    stats.tris += it.index_count as u64 / 3 * it.inst_count as u64;
                }
                // see-through things last, far to near
                blend.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut cur_kind = None;
                for (_, ii) in blend {
                    let it = &sc.items[ii];
                    if cur_kind != Some(it.kind) { rp.set_pipeline(if it.kind == Kind::Helper { &self.p_helper } else { &self.p_blend }); cur_kind = Some(it.kind); }
                    if it.arena != cur_arena {
                        cur_arena = it.arena;
                        let (vb, ib) = &sc.arenas[it.arena as usize];
                        rp.set_vertex_buffer(0, vb.slice(..));
                        rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint16);
                    }
                    rp.set_bind_group(1, &sc.mats[it.mat as usize], &[]);
                    rp.draw_indexed(it.first_index..it.first_index + it.index_count, it.base_vertex, it.inst_first..it.inst_first + it.inst_count);
                    stats.drawn += 1;
                    stats.tris += it.index_count as u64 / 3 * it.inst_count as u64;
                }
            }
            self.stats = stats;
        }
        enc.finish()
    }

    pub fn paint(&self, rp: &mut wgpu::RenderPass<'_>) {
        if let Some(t) = &self.targets {
            rp.set_pipeline(&self.p_post);
            rp.set_bind_group(0, &t.post_bg, &[]);
            rp.draw(0..3, 0..1);
        }
    }
}

fn frustum(vp: &Mat4) -> [Vec4; 5] {
    let r = |i: usize| vp.row(i);
    // reverse depth with infinite far plane: near is z = w, far plane left out
    [r(3) + r(0), r(3) - r(0), r(3) + r(1), r(3) - r(1), r(3) - r(2)]
}
fn aabb_in(pl: &[Vec4; 5], mn: Vec3, mx: Vec3) -> bool {
    for p in pl {
        let v = Vec3::new(if p.x >= 0.0 { mx.x } else { mn.x }, if p.y >= 0.0 { mx.y } else { mn.y }, if p.z >= 0.0 { mx.z } else { mn.z });
        if p.x * v.x + p.y * v.y + p.z * v.z + p.w < 0.0 { return false; }
    }
    true
}

// ---------- building a scene from a package (runs on a loader thread) ----------

pub fn wgpu_format(pf: u32, srgb: bool) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as F;
    match pf {
        0 => if srgb { F::Rgba8UnormSrgb } else { F::Rgba8Unorm },
        2 | 3 => if srgb { F::Bc1RgbaUnormSrgb } else { F::Bc1RgbaUnorm },
        6 => F::Bc5RgUnorm,
        7 => F::R8Unorm,
        14 => F::Bc4RUnorm,
        15 => F::Bc6hRgbUfloat,
        16 => if srgb { F::Bc7RgbaUnormSrgb } else { F::Bc7RgbaUnorm },
        _ => if srgb { F::Bc3RgbaUnormSrgb } else { F::Bc3RgbaUnorm },
    }
}

struct MeshSurf { slot: u32, verts: u32, idx: Vec<u16>, vbytes: Vec<u8>, min: Vec3, max: Vec3 }

fn decode_mesh(b: &[u8]) -> Vec<MeshSurf> {
    let rd = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let rf = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let mut out = vec![];
    if b.len() < 4 { return out; }
    let n = rd(0) as usize;
    let mut p = 4;
    for _ in 0..n {
        if p + 36 > b.len() { break; }
        let (slot, nv, ni) = (rd(p), rd(p + 4) as usize, rd(p + 8) as usize);
        let min = Vec3::new(rf(p + 12), rf(p + 16), rf(p + 20));
        let max = Vec3::new(rf(p + 24), rf(p + 28), rf(p + 32));
        p += 36;
        let vl = nv * crate::package::VERTEX_BYTES;
        if p + vl + ni * 2 > b.len() { break; }
        let vbytes = b[p..p + vl].to_vec();
        p += vl;
        let idx: Vec<u16> = b[p..p + ni * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        p += ni * 2;
        if ni % 2 == 1 { p += 2; }
        out.push(MeshSurf { slot, verts: nv as u32, idx, vbytes, min, max });
    }
    out
}

pub struct LoadResult { pub scene: GpuScene, pub manifest: Manifest, pub missing_textures: usize }

/// Builds a scene part by part as the browser hands the files over. Textures go to the GPU as
/// soon as their part arrives, so only geometry is held until `finish` (keeps wasm memory low).
pub struct Loader {
    scene: Option<Scene>,
    meshes: Vec<(u64, Vec<u8>)>,
    xf: Vec<(u64, Vec<u8>)>,
    early_tex: Vec<(u64, Vec<u8>)>,
    views: Vec<Option<wgpu::TextureView>>,
    gpu_bytes: u64,
    missing: usize,
}

impl Default for Loader { fn default() -> Self { Loader::new() } }

impl Loader {
    pub fn new() -> Loader {
        Loader { scene: None, meshes: vec![], xf: vec![], early_tex: vec![], views: vec![], gpu_bytes: 0, missing: 0 }
    }

    /// one `.r6p` part file
    pub fn add_part(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> Result<(), String> {
        let mut err: Option<String> = None;
        for_each_entry(bytes, |kind, id, d| {
            if err.is_some() { return; }
            match kind {
                E_SCENE => match serde_json::from_slice::<Scene>(&d) {
                    Ok(s) => {
                        self.views = (0..s.textures.len()).map(|_| None).collect();
                        self.scene = Some(s);
                        for (id, d) in std::mem::take(&mut self.early_tex) { self.upload_tex(device, queue, id, &d); }
                    }
                    Err(e) => err = Some(format!("scene: {e}")),
                },
                E_MESH => self.meshes.push((id, d)),
                E_TEX => if self.scene.is_some() { self.upload_tex(device, queue, id, &d) } else { self.early_tex.push((id, d)) },
                E_XFORM => self.xf.push((id, d)),
                _ => {}
            }
        })?;
        match err { Some(e) => Err(e), None => Ok(()) }
    }

    fn upload_tex(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, id: u64, d: &[u8]) {
        let Some(ti) = self.scene.as_ref().and_then(|s| s.textures.get(id as usize)) else { return };
        if d.len() < 16 { return; }
        let rd = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        let (pf, w, h, mips) = (rd(0), rd(4), rd(8), rd(12));
        let fmt = wgpu_format(pf, ti.srgb);
        let (bw, bh) = fmt.block_dimensions();
        if w % bw != 0 || h % bh != 0 { self.missing += 1; return; }
        // block-compressed formats need the BC feature; without it the texture is left out
        if fmt.is_compressed() && !device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) { self.missing += 1; return; }
        let t = device.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: mips, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: fmt, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
        });
        let mut off = 16usize;
        for lv in 0..mips {
            let (lw, lh) = ((w >> lv).max(1), (h >> lv).max(1));
            let sz = crate::package::mip_bytes(lw, lh, pf);
            if off + sz > d.len() { break; }
            let (bx, by) = (lw.div_ceil(bw), lh.div_ceil(bh));
            let bpr = (sz as u32) / by;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: lv, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &d[off..off + sz], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(by) },
                wgpu::Extent3d { width: bx * bw, height: by * bh, depth_or_array_layers: 1 },
            );
            off += sz;
        }
        self.gpu_bytes += d.len() as u64;
        self.views[id as usize] = Some(t.create_view(&Default::default()));
    }

    /// materials, geometry arenas and draw items, once every part was added
    pub fn finish(self, device: &wgpu::Device, lay: &Layouts, mut man: Manifest) -> Result<LoadResult, String> {
        man.name = crate::names::map_name(&man.key);
        if man.version.is_empty() { man.version = "Y11S3".into(); }
        let Loader { scene, meshes, mut xf, views, mut gpu_bytes, missing, .. } = self;
        let scene = scene.ok_or("scene part missing (scene_00.r6p)")?;
        xf.sort_by_key(|x| x.0);
        let xfb: Vec<u8> = xf.into_iter().flat_map(|x| x.1).collect();
        let xfs: Vec<f32> = xfb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        drop(xfb);
    
        // materials
        // wave textures of water materials (normal map only); other materials with the same normal map
        // are water too (shore water with a foam layer)
        let has_slot = |mi: &MatInfo, s: u32| mi.slots.iter().any(|x| x.0 == s && views[x.1 as usize].is_some());
        let wave: std::collections::HashSet<u32> = scene.materials.iter().filter(|mi| has_slot(mi, 1) && !has_slot(mi, 0) && !mi.two_layer)
            .filter_map(|mi| mi.slots.iter().find(|x| x.0 == 1).map(|x| x.1)).collect();
        let mats: Vec<(wgpu::BindGroup, Kind, bool)> = scene.materials.iter().map(|mi| {
            let slot = |s: u32| mi.slots.iter().find(|x| x.0 == s).and_then(|x| views[x.1 as usize].as_ref());
            let order: [(u32, u32, &wgpu::TextureView); 9] = [
                (0, 1, &lay.dummy_white), (1, 2, &lay.dummy_normal), (2, 4, &lay.dummy_white), (5, 8, &lay.dummy_normal), (6, 16, &lay.dummy_white),
                (7, 32, &lay.dummy_black), (10, 64, &lay.dummy_white), (11, 128, &lay.dummy_normal), (12, 256, &lay.dummy_white),
            ];
            let mut bits = 0u32;
            let mut tv: Vec<&wgpu::TextureView> = vec![];
            for (s, bit, dummy) in order.iter() {
                match slot(*s) { Some(v) => { bits |= bit; tv.push(v); } None => tv.push(dummy) }
            }
            // early versions keep readable material names: they decide glass and helper surfaces
            // (MECHANICS.md "Materialnamen der alten Versionen")
            let lname = mi.name.to_ascii_lowercase();
            let named = !lname.is_empty();
            let helper_name = named && ["block", "nodraw", "collision", "volume", "occlu", "portal", "trigger", "invisible", "editor", "shadow", "proxy", "lightcone", "lightshaft", "fog", "vfx", "godray", "castercam", "obsolete"].iter().any(|k| lname.contains(k));
            let fake_glass = lname.contains("glass_fake");
            let glass = if named { (["glass", "water", "lake", "ocean"].iter().any(|k| lname.contains(k)) && !fake_glass && !mi.two_layer && mi.opacity < 0.98) || (mi.glass && !lname.contains("marble")) } else { mi.glass };
            let mut base = mi.base;
            // base colour 0/0/0 with a colour texture: light panels and signs, whose picture is the
            // light itself (Bank ceiling light coves 5378c54b3/5378e11b8, 32×256 RGBA gradient)
            let emissive = base.iter().all(|v| *v < 0.01) && mi.slots.iter().any(|x| x.0 == 0);
            if emissive { base = [1.0; 3]; }
            // opaque "fake" window glass: dark mirror (texture × 0.12, estimated)
            if fake_glass { base = [base[0] * 0.12, base[1] * 0.13, base[2] * 0.14]; }
            let mut kb = 0u32;
            if mi.cutout { kb |= 1; }
            if glass { kb |= 2; }
            if mi.soft { kb |= 4; }
            if mi.two_layer { kb |= 8; }
            if emissive { kb |= 32; }
            // only normal maps, no colour: water surfaces (the game colours them in its water shader)
            let water = (bits & 2 != 0 && bits & 1 == 0 && !mi.two_layer) || (mi.glass && mi.slots.iter().any(|x| x.0 == 1 && wave.contains(&x.1)));
            if water { kb |= 16; }
            let c = |i: usize| { let v = mi.colors.get(i).copied().unwrap_or([1.0; 3]); [v[0], v[1], v[2], 1.0] };
            let u = MatU { base: [base[0], base[1], base[2], mi.opacity], flags: [bits, kb, 0, 0], c0: c(0), c1: c(1), c2: c(2) };
            let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&u), usage: wgpu::BufferUsages::UNIFORM });
            let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }];
            for (i, v) in tv.iter().enumerate() { entries.push(wgpu::BindGroupEntry { binding: 1 + i as u32, resource: wgpu::BindingResource::TextureView(v) }); }
            entries.push(wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(&lay.sampler) });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &lay.mat, entries: &entries });
            // no texture at all: helper volumes and blockers (hidden unless asked for)
            // named surfaces without texture (lamps, signs, plain props of the early versions) are drawn
            // in their colour; nameless or helper-named ones stay hidden
            let kind = if helper_name { Kind::Helper } else if emissive { Kind::Blend }
                else if water && !glass { Kind::Opaque } else if water { Kind::Blend }
                else if bits & 1 == 0 && bits & 2 == 0 { if named && !glass { Kind::Opaque } else if glass { Kind::Blend } else { Kind::Helper } }
                else if glass || mi.soft { Kind::Blend } else if mi.cutout { Kind::Cutout } else { Kind::Opaque };
            (bg, kind, water)
        }).collect();
    
        // geometry into large shared buffers (arenas of up to 192 MB)
        let mut mesh_surfs: Vec<Vec<MeshSurf>> = (0..scene.mesh_uids.len()).map(|_| vec![]).collect();
        let decoded: Vec<(u64, Vec<MeshSurf>)> = meshes.iter().map(|(id, d)| (*id, decode_mesh(d))).collect();
        drop(meshes);
        for (id, s) in decoded { if let Some(x) = mesh_surfs.get_mut(id as usize) { *x = s; } }
        // where each surface lies: (arena, first index, base vertex)
        let mut place: Vec<Vec<(u32, u32, i32)>> = vec![];
        let mut arenas = vec![];
        let (mut vb, mut ib): (Vec<u8>, Vec<u16>) = (vec![], vec![]);
        let flush = |vb: &mut Vec<u8>, ib: &mut Vec<u16>, arenas: &mut Vec<(wgpu::Buffer, wgpu::Buffer)>| {
            if ib.len() % 2 == 1 { ib.push(0); }
            let v = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("vertices"), contents: vb, usage: wgpu::BufferUsages::VERTEX });
            let i = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("indices"), contents: bytemuck::cast_slice(ib), usage: wgpu::BufferUsages::INDEX });
            arenas.push((v, i));
            vb.clear();
            ib.clear();
        };
        for ms in &mesh_surfs {
            let mut pl = vec![];
            for s in ms {
                if vb.len() + s.vbytes.len() > 192 << 20 { gpu_bytes += vb.len() as u64 + ib.len() as u64 * 2; flush(&mut vb, &mut ib, &mut arenas); }
                pl.push((arenas.len() as u32, ib.len() as u32, (vb.len() / crate::package::VERTEX_BYTES) as i32));
                vb.extend_from_slice(&s.vbytes);
                ib.extend_from_slice(&s.idx);
            }
            place.push(pl);
        }
        if !vb.is_empty() { gpu_bytes += vb.len() as u64 + ib.len() as u64 * 2; flush(&mut vb, &mut ib, &mut arenas); }
    
        // draw items: every surface of every group, instances split into 32 m cells so the view can
        // leave out what is off screen
        let mut insts: Vec<Inst> = vec![];
        let mut items: Vec<DrawItem> = vec![];
        let mut bmin = Vec3::splat(f32::MAX);
        let mut bmax = Vec3::splat(f32::MIN);
        for gr in &scene.groups {
            let Some(ms) = mesh_surfs.get(gr.mesh as usize) else { continue };
            let mut cells: std::collections::BTreeMap<(i32, i32, i32), Vec<usize>> = Default::default();
            for k in 0..gr.count as usize {
                let o = (gr.first as usize + k) * 12;
                if o + 12 > xfs.len() { break; }
                let p = Vec3::new(xfs[o + 9], xfs[o + 10], xfs[o + 11]);
                cells.entry(((p.x / 32.0).floor() as i32, (p.y / 32.0).floor() as i32, (p.z / 32.0).floor() as i32)).or_default().push(o);
            }
            for (si, s) in ms.iter().enumerate() {
                let mi = gr.mats.get(s.slot as usize).copied().unwrap_or(u32::MAX);
                if mi == u32::MAX || mi as usize >= mats.len() { continue; }
                let tint = gr.tints.get(s.slot as usize).copied().flatten();
                let (arena, first_index, base_vertex) = place[gr.mesh as usize][si];
                let corners: Vec<Vec3> = (0..8).map(|c| Vec3::new(if c & 1 == 0 { s.min.x } else { s.max.x }, if c & 2 == 0 { s.min.y } else { s.max.y }, if c & 4 == 0 { s.min.z } else { s.max.z })).collect();
                for offs in cells.values() {
                    let inst_first = insts.len() as u32;
                    let mut mn = Vec3::splat(f32::MAX);
                    let mut mx = Vec3::splat(f32::MIN);
                    for &o in offs {
                        let x = &xfs[o..o + 12];
                        // rows: x axis, y axis, z axis, position (game row-major) -> shader rows
                        let r0 = [x[0], x[3], x[6], x[9]];
                        let r1 = [x[1], x[4], x[7], x[10]];
                        let r2 = [x[2], x[5], x[8], x[11]];
                        for c in &corners {
                            let w = Vec3::new(r0[0] * c.x + r0[1] * c.y + r0[2] * c.z + r0[3], r1[0] * c.x + r1[1] * c.y + r1[2] * c.z + r1[3], r2[0] * c.x + r2[1] * c.y + r2[2] * c.z + r2[3]);
                            mn = mn.min(w);
                            mx = mx.max(w);
                        }
                        let t = match tint { Some(c) => [c[0], c[1], c[2], 1.0], None => [1.0, 1.0, 1.0, 0.0] };
                        insts.push(Inst { r0, r1, r2, tint: t });
                    }
                    let kind = mats[mi as usize].1;
                    if kind != Kind::Helper { bmin = bmin.min(mn); bmax = bmax.max(mx); }
                    items.push(DrawItem { arena, first_index, index_count: s.idx.len() as u32, base_vertex, inst_first, inst_count: offs.len() as u32, mat: mi, kind, min: mn, max: mx, mesh: gr.mesh, surf: si as u32, cover: kind == Kind::Opaque && !mats[mi as usize].2 });
                }
            }
        }
        items.sort_by_key(|it| (it.kind, it.mat, it.arena));
        let cpu: Vec<Vec<(Vec<Vec3>, Vec<u16>)>> = mesh_surfs.iter().map(|ms| ms.iter().map(|s| {
            let p: Vec<Vec3> = s.vbytes.chunks_exact(crate::package::VERTEX_BYTES).map(|v| Vec3::new(f32::from_le_bytes(v[0..4].try_into().unwrap()), f32::from_le_bytes(v[4..8].try_into().unwrap()), f32::from_le_bytes(v[8..12].try_into().unwrap()))).collect();
            (p, s.idx.clone())
        }).collect()).collect();
        let inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("instances"), contents: bytemuck::cast_slice(&insts), usage: wgpu::BufferUsages::VERTEX });
        gpu_bytes += insts.len() as u64 * 64;
        // the map's own extent for the shadow map: manifest bounds (1 %..99 % of the objects) widened
        let mb = (Vec3::from(man.bounds[0]), Vec3::from(man.bounds[1]));
        let bounds = (mb.0.max(bmin) - Vec3::splat(15.0), mb.1.min(bmax) + Vec3::splat(15.0));
        Ok(LoadResult { scene: GpuScene { arenas, inst, mats: mats.into_iter().map(|m| m.0).collect(), items, bounds, gpu_bytes, cpu, cpu_inst: insts, info: scene }, manifest: man, missing_textures: missing })
    }
}
