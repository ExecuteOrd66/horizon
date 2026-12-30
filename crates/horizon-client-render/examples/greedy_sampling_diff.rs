//! Real `terrain.wgsl` Lavapipe Vulkan visual-diff harness for adaptive greedy meshing (#29828).
//!
//! Run on Lavapipe Vulkan:
//! `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan \
//!  cargo run --release -p horizon-client-render --example greedy_sampling_diff`

use glam::{DVec3, Mat4, Vec3};
use horizon_client_render::mesher::greedy_policy::{
    DirYield, GreedyView, commit_dir, net_benefit_px, section_view,
};
use serde_json::json;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{self as w, BufferUsages as BU, ShaderStages as SS, TextureUsages as TU};

const COLS_X: i32 = 8;
const COLS_Z: i32 = 14;
const TOTAL_SECTIONS: usize = (COLS_X * COLS_Z) as usize;
const DIR_UP: usize = 3; // axis = 1 (+Y), dir = 1 -> dir6 = 3
const FLOOR_YIELD: DirYield = DirYield {
    merged: 256,
    rects: 1,
    edge: 54,
};
const MIN_Y: i32 = -8; // centres section sy=0 ([-8, +8]) on the Y=0 platform
const SPRITE_SIZE: u32 = 16;
const MIP_LEVELS: u32 = 5;
const MAX_ANISO: u8 = 8;
const DEFAULT_OUT: &str = "target/greedy_sampling_diff";

const WGSL_PRELUDE: &str = "
struct Globals { view_proj: mat4x4<f32>, filtering: vec4<f32>, hdr_light: vec4<f32> }
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var sprites: texture_2d_array<f32>;
@group(0) @binding(2) var sprite_sampler: sampler;
@group(0) @binding(5) var sprites_1: texture_2d_array<f32>;
@group(0) @binding(6) var sprites_2: texture_2d_array<f32>;
@group(0) @binding(7) var sprites_3: texture_2d_array<f32>;
@group(0) @binding(8) var sprites_4: texture_2d_array<f32>;
@group(0) @binding(9) var sprites_5: texture_2d_array<f32>;
@group(0) @binding(10) var sprites_6: texture_2d_array<f32>;
@group(0) @binding(11) var sprites_7: texture_2d_array<f32>;
const SPRITE_ARRAYS: u32 = 1u;
const SPRITE_SPLIT: u32 = 2048u;
";

// Exact terrain.wgsl::sample_nearest tap-count heatmap.
// Alpha encodes path + magnification:
// 0=sky, 1=HW 1-tap mag, 2=HW 1-tap min, 3=SW 1-tap mag, 4=SW 1-tap iso/mip, 5..11=2..8 SW taps.
const WGSL_ENTRYPOINTS: &str = "
struct VsIn { @location(0) pos: vec3<f32>, @location(1) uv: vec2<f32> }
struct VsOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs_main(v: VsIn) -> VsOut { return VsOut(globals.view_proj * vec4(v.pos, 1.0), v.uv); }
@fragment fn fs_color(in: VsOut) -> @location(0) vec4<f32> { return vec4(sprite(in.uv, 0u).rgb, 1.0); }
@fragment fn fs_taps(in: VsOut) -> @location(0) vec4<f32> {
    let du = dpdx(in.uv); let dv = dpdy(in.uv); let uv = tile_uv(in.uv);
    let du_sq = dot(du, du); let dv_sq = dot(dv, dv);
    let max_sq = max(du_sq, dv_sq); let min_sq = min(du_sq, dv_sq);
    let iso_lod = max(0.0, 0.5 * log2(max(max_sq, 1e-36)) + globals.filtering.w);
    if !any(in.uv - uv >= vec2(0.5)) {
        let hw_code = select(2.0, 1.0, iso_lod <= 0.0) / 255.0;
        return vec4(0.14, 0.42, 0.90, hw_code);
    }
    let max_aniso = min(globals.hdr_light.x, 8.0);
    if iso_lod <= 0.0 { return vec4(0.10, 0.78, 0.86, 3.0 / 255.0); }
    if max_aniso <= 1.0 || max_sq <= min_sq * 1.5625 { return vec4(0.10, 0.78, 0.86, 4.0 / 255.0); }
    let ratio = sqrt(max_sq / max(min_sq, 1e-36));
    let eff_min_sq = max(min_sq, max_sq / (max_aniso * max_aniso));
    let lod = max(0.0, 0.5 * log2(max(eff_min_sq, 1e-36)) + globals.filtering.w);
    if globals.filtering.z > 0.0 && floor(lod) >= globals.filtering.z { return vec4(0.10, 0.78, 0.86, 4.0 / 255.0); }
    let taps = u32(clamp(round(ratio), 2.0, max_aniso));
    let code = f32(taps + 3u) / 255.0;
    if taps <= 4u { return vec4(0.95, 0.82, 0.14, code); }
    if taps <= 6u { return vec4(0.96, 0.48, 0.10, code); }
    return vec4(0.92, 0.12, 0.14, code);
}
";

fn build_wgsl() -> String {
    let src = include_str!("../src/terrain.wgsl");
    let a = src
        .find("// A sprite sampled with the given gradients")
        .unwrap();
    let b = a + src[a..].find("// The terrain stages' values").unwrap();
    let body: Vec<_> = src[a..b]
        .lines()
        .filter(|l| !l.trim_start().starts_with("override "))
        .collect();
    format!("{WGSL_PRELUDE}\n{}\n{WGSL_ENTRYPOINTS}", body.join("\n"))
}

/// High-contrast procedural 16×16 oak-plank sprite + 5-level box-filtered mip chain.
fn oak_plank_mips() -> Vec<(u32, Vec<u8>)> {
    let mut base = vec![255u8; (SPRITE_SIZE * SPRITE_SIZE * 4) as usize];
    for y in 0..SPRITE_SIZE {
        let (plank, row) = (y / 4, y % 4);
        let joint = if plank.is_multiple_of(2) { 0 } else { 8 };
        for x in 0..SPRITE_SIZE {
            let h = ((x.wrapping_mul(37) ^ y.wrapping_mul(17) ^ (plank * 53)) & 7) as i32;
            let g = if (x + plank * 5).is_multiple_of(4) {
                16
            } else {
                -12
            } + (h - 3) * 5;
            let rgb = match (row == 0 || x == joint, row) {
                (true, _) => [76, 50, 24],
                (_, 1) => [218 + g / 2, 178 + g / 2, 114 + g / 3],
                (_, 2) => [176 + g, 136 + g * 3 / 4, 78 + g / 2],
                _ => [144 + g, 106 + g * 3 / 4, 58 + g / 2],
            };
            let i = ((y * SPRITE_SIZE + x) * 4) as usize;
            for c in 0..3 {
                base[i + c] = rgb[c].clamp(0, 255) as u8;
            }
        }
    }
    let mut mips = vec![(SPRITE_SIZE, base)];
    for _ in 1..MIP_LEVELS {
        let (pw, prev) = mips.last().unwrap();
        let w = (*pw / 2).max(1);
        let mut next = vec![255u8; (w * w * 4) as usize];
        for y in 0..w {
            for x in 0..w {
                let mut sum = [0u32; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let i = (((y * 2 + dy) * pw + (x * 2 + dx)) * 4) as usize;
                        for c in 0..3 {
                            sum[c] += u32::from(prev[i + c]);
                        }
                    }
                }
                let o = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    next[o + c] = ((sum[c] + 2) / 4) as u8;
                }
            }
        }
        mips.push((w, next));
    }
    mips
}

fn build_mesh(mode: u8, gv: &GreedyView) -> (Vec<[f32; 5]>, usize, usize, f32) {
    let (mut v, mut quads, mut committed, mut net) = (Vec::new(), 0, 0, 0.0f32);
    let mut quad = |x0: f32, z0: f32, s: f32| {
        for (dx, dz) in [(0., 0.), (s, 0.), (s, s), (0., 0.), (s, s), (0., s)] {
            v.push([x0 + dx, 0.0, z0 + dz, dx, dz]);
        }
        quads += 1;
    };
    for cz in 0..COLS_Z {
        for cx in 0..COLS_X {
            let sv = section_view(gv, (cx, 0, cz), MIN_Y);
            if mode == 1 || (mode == 2 && commit_dir(&sv, DIR_UP, &FLOOR_YIELD, false)) {
                committed += 1;
                net += net_benefit_px(&sv, DIR_UP, &FLOOR_YIELD);
                quad((cx * 16) as f32, (cz * 16) as f32, 16.0);
            } else {
                for bz in 0..16 {
                    for bx in 0..16 {
                        quad((cx * 16 + bx) as f32, (cz * 16 + bz) as f32, 1.0);
                    }
                }
            }
        }
    }
    (v, quads, committed, net)
}

fn tex_desc(
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    usage: TU,
    dim: Option<w::TextureViewDimension>,
) -> w::TextureDescriptor<'static> {
    w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8Unorm,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: dim,
    }
}

struct GpuCtx {
    adapter: String,
    backend: String,
    device: w::Device,
    queue: w::Queue,
    globals_buf: w::Buffer,
    bind_group: w::BindGroup,
    pipes: [w::RenderPipeline; 2],
}

impl GpuCtx {
    fn new() -> Self {
        let inst = w::Instance::new(w::InstanceDescriptor::new_without_display_handle().with_env());
        let adapter =
            pollster::block_on(inst.request_adapter(&Default::default())).expect("adapter");
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let tex = device.create_texture(&tex_desc(
            SPRITE_SIZE,
            SPRITE_SIZE,
            2,
            MIP_LEVELS,
            TU::TEXTURE_BINDING | TU::COPY_DST,
            Some(w::TextureViewDimension::D2Array),
        ));
        for (mip, (side, data)) in oak_plank_mips().into_iter().enumerate() {
            for z in 0..2 {
                let mut dst = tex.as_image_copy();
                (dst.mip_level, dst.origin.z) = (mip as u32, z);
                let lay = w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * 4),
                    rows_per_image: Some(side),
                };
                queue.write_texture(
                    dst,
                    &data,
                    lay,
                    w::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        let tv = tex.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        // Mirrors gfx.rs::sprite_sampler_descriptor(8).
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            address_mode_u: w::AddressMode::ClampToEdge,
            address_mode_v: w::AddressMode::ClampToEdge,
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            anisotropy_clamp: u16::from(MAX_ANISO),
            ..Default::default()
        });
        let globals_buf = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: 96,
            usage: BU::UNIFORM | BU::COPY_DST,
            mapped_at_creation: false,
        });
        let mk_e = |binding, visibility, ty| w::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let mut bgl_e = vec![
            mk_e(
                0,
                SS::VERTEX_FRAGMENT,
                w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            mk_e(
                2,
                SS::FRAGMENT,
                w::BindingType::Sampler(w::SamplerBindingType::Filtering),
            ),
        ];
        let mut bg_e = vec![
            w::BindGroupEntry {
                binding: 0,
                resource: globals_buf.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::Sampler(&sampler),
            },
        ];
        let tex_ty = w::BindingType::Texture {
            sample_type: w::TextureSampleType::Float { filterable: true },
            view_dimension: w::TextureViewDimension::D2Array,
            multisampled: false,
        };
        for b in [1, 5, 6, 7, 8, 9, 10, 11] {
            bgl_e.push(mk_e(b, SS::FRAGMENT, tex_ty));
            bg_e.push(w::BindGroupEntry {
                binding: b,
                resource: w::BindingResource::TextureView(&tv),
            });
        }
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: None,
            entries: &bgl_e,
        });
        let bind_group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &bg_e,
        });
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("terrain.wgsl diff"),
            source: w::ShaderSource::Wgsl(build_wgsl().into()),
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let vbuf = w::VertexBufferLayout {
            array_stride: 20,
            step_mode: w::VertexStepMode::Vertex,
            attributes: &w::vertex_attr_array![0 => Float32x3, 1 => Float32x2],
        };
        let pipes = ["fs_color", "fs_taps"].map(|ep| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(ep),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vbuf.clone())],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    targets: &[Some(w::TextureFormat::Rgba8Unorm.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        Self {
            adapter: info.name,
            backend: format!("{:?}", info.backend),
            device,
            queue,
            globals_buf,
            bind_group,
            pipes,
        }
    }

    fn render(
        &self,
        width: u32,
        height: u32,
        globals: &[[f32; 4]; 6],
        verts: &[[f32; 5]],
        taps: bool,
    ) -> Vec<u8> {
        self.queue
            .write_buffer(&self.globals_buf, 0, bytemuck::cast_slice(globals));
        let vb = self.device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(verts),
            usage: BU::VERTEX,
        });
        let target = self.device.create_texture(&tex_desc(
            width,
            height,
            1,
            1,
            TU::RENDER_ATTACHMENT | TU::COPY_SRC,
            None,
        ));
        let view = target.create_view(&Default::default());
        let bpr = (width * 4).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: u64::from(bpr) * u64::from(height),
            usage: BU::MAP_READ | BU::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color {
                            r: 0.08,
                            g: 0.11,
                            b: 0.16,
                            a: 0.0,
                        }),
                        store: w::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipes[usize::from(taps)]);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..verts.len() as u32, 0..1);
        }
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &readback,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(height),
                },
            },
            w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([enc.finish()]);
        readback
            .slice(..)
            .map_async(w::MapMode::Read, |r| r.expect("readback"));
        self.device
            .poll(w::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = readback.get_mapped_range(..).expect("mapped");
        let row = (width * 4) as usize;
        let mut out = vec![0u8; row * height as usize];
        for y in 0..height as usize {
            out[y * row..(y + 1) * row]
                .copy_from_slice(&mapped[y * bpr as usize..y * bpr as usize + row]);
        }
        drop(mapped);
        readback.unmap();
        out
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8], opaque: bool) {
    let mut enc = png::Encoder::new(
        BufWriter::new(File::create(path).expect("png")),
        width,
        height,
    );
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().expect("header");
    if opaque {
        let mut buf = rgba.to_vec();
        for px in buf.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        writer.write_image_data(&buf).expect("data");
    } else {
        writer.write_image_data(rgba).expect("data");
    }
    writer.finish().expect("finish");
}

fn analyze(
    ref_px: &[u8],
    test_px: &[u8],
    taps_px: &[u8],
) -> (Vec<u8>, usize, usize, u8, usize, f64, f64, f64) {
    let mut out = vec![0u8; ref_px.len()];
    let (mut over8, mut over8_mag, mut max_d) = (0usize, 0usize, 0u8);
    let (mut floor, mut tiled, mut sw_af, mut tap_sum) = (0usize, 0usize, 0usize, 0u64);
    for i in (0..ref_px.len()).step_by(4) {
        let code = taps_px[i + 3];
        if code > 0 {
            floor += 1;
            if code >= 3 {
                tiled += 1;
            }
            if code >= 5 {
                sw_af += 1;
                tap_sum += u64::from(code - 3);
            } else {
                tap_sum += 1;
            }
        }
        if ref_px[i + 3] == 0 && test_px[i + 3] == 0 {
            out[i..i + 4].copy_from_slice(&[16, 20, 28, 255]);
            continue;
        }
        let d = ref_px[i]
            .abs_diff(test_px[i])
            .max(ref_px[i + 1].abs_diff(test_px[i + 1]))
            .max(ref_px[i + 2].abs_diff(test_px[i + 2]));
        max_d = max_d.max(d);
        if d > 8 {
            over8 += 1;
            if code == 1 || code == 3 {
                over8_mag += 1;
            }
            out[i..i + 4].copy_from_slice(&[255, 32, 32, 255]);
        } else {
            let v = d.saturating_mul(8);
            out[i..i + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let denom = floor.max(1) as f64;
    (
        out,
        over8,
        over8_mag,
        max_d,
        floor,
        100.0 * sw_af as f64 / denom,
        100.0 * tiled as f64 / denom,
        tap_sum as f64 / denom,
    )
}

/// 2×2 composite (≤1920×1080): TL=Legacy Merged, TR=Adaptive, BL=Legacy Diff+Taps, BR=Adaptive Diff+Taps.
fn compose_compare(w_px: u32, h_px: u32, imgs: [&[u8]; 6]) -> (u32, u32, Vec<u8>) {
    let (cw, ch) = (w_px.min(1920), h_px.min(1080));
    let (qw, qh) = (cw / 2, ch / 2);
    let (dh, th) = ((qh * 3) / 4, qh - (qh * 3) / 4 - 3);
    let mut out = vec![255u8; (cw * ch * 4) as usize];
    let rects = [
        [0, 0, qw - 1, qh - 1],
        [qw + 1, 0, qw - 1, qh - 1],
        [0, qh + 1, qw - 1, dh],
        [qw + 1, qh + 1, qw - 1, dh],
        [0, qh + dh + 3, qw - 1, th],
        [qw + 1, qh + dh + 3, qw - 1, th],
    ];
    for (src, [ox, oy, rw, rh]) in imgs.into_iter().zip(rects) {
        for y in 0..rh {
            let sy = (u64::from(y) * u64::from(h_px) / u64::from(rh)) as u32;
            for x in 0..rw {
                let sx = (u64::from(x) * u64::from(w_px) / u64::from(rw)) as u32;
                let (si, di) = (
                    ((sy * w_px + sx) * 4) as usize,
                    (((oy + y) * cw + ox + x) * 4) as usize,
                );
                out[di..di + 3].copy_from_slice(&src[si..si + 3]);
            }
        }
    }
    (cw, ch, out)
}

fn main() {
    let (mut out_dir, mut scale) = (PathBuf::from(DEFAULT_OUT), 1.0f32);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().expect("--out path")),
            "--scale" => scale = args.next().expect("--scale float").parse().unwrap(),
            other => panic!("unknown arg: {other}"),
        }
    }
    fs::create_dir_all(&out_dir).expect("create output dir");
    let gpu = GpuCtx::new();
    println!("Adapter: {} ({})", gpu.adapter, gpu.backend);

    // Zoom views look across the 128-block depth so the 224-block width matches 16:9 at d=201.2, h=22.
    let cams = [
        (
            "zoom_12_2160p",
            3840u32,
            2160u32,
            12.0f32,
            [-136.0f32, 22.0, 112.0],
            [64.0f32, 0.0, 112.0],
        ),
        (
            "zoom_12_1080p",
            1920,
            1080,
            12.0,
            [-136.0, 22.0, 112.0],
            [64.0, 0.0, 112.0],
        ),
        (
            "grazing_70_2160p",
            3840,
            2160,
            70.0,
            [64.0, 22.0, 12.0],
            [64.0, 0.0, 30.6],
        ),
        (
            "overview_70_1080p",
            1920,
            1080,
            70.0,
            [64.0, 36.0, -24.0],
            [64.0, 0.0, 96.0],
        ),
    ];
    let mut views = Vec::new();
    for (name, cw0, ch0, fov_deg, eye, target) in cams {
        let width = ((cw0 as f32 * scale).round() as u32).max(64);
        let height = ((ch0 as f32 * scale).round() as u32).max(64);
        let fov = fov_deg.to_radians();
        let gv = GreedyView {
            eye: DVec3::new(f64::from(eye[0]), f64::from(eye[1]), f64::from(eye[2])),
            focal_px: height as f32 / (2.0 * (fov * 0.5).tan()),
            filtering: 2,
            max_aniso: MAX_ANISO,
            sprite_texels: SPRITE_SIZE as u16,
            msaa: false,
        };
        let vp = (Mat4::perspective_rh(fov, width as f32 / height as f32, 0.5, 2000.0)
            * Mat4::look_at_rh(Vec3::from(eye), Vec3::from(target), Vec3::Y))
        .to_cols_array_2d();
        let globals = [
            vp[0],
            vp[1],
            vp[2],
            vp[3],
            [
                2.0,
                SPRITE_SIZE as f32,
                (MIP_LEVELS - 1) as f32,
                (SPRITE_SIZE as f32).log2(),
            ],
            [f32::from(MAX_ANISO), 0.0, 0.0, 0.0],
        ];
        let (vu, quads_u, _, _) = build_mesh(0, &gv);
        let (vm, quads_m, _, net_m) = build_mesh(1, &gv);
        let (va, quads_a, committed, net_a) = build_mesh(2, &gv);
        let img_u = gpu.render(width, height, &globals, &vu, false);
        let img_m = gpu.render(width, height, &globals, &vm, false);
        let img_a = gpu.render(width, height, &globals, &va, false);
        let taps_m = gpu.render(width, height, &globals, &vm, true);
        let taps_a = gpu.render(width, height, &globals, &va, true);
        let (diff_m, over8_m, mag_m, max_m, floor_px, sw_m, tiled_m, mean_m) =
            analyze(&img_u, &img_m, &taps_m);
        let (diff_a, over8_a, mag_a, max_a, _, sw_a, tiled_a, mean_a) =
            analyze(&img_u, &img_a, &taps_a);

        for (tag, buf, op) in [
            ("unmerged", &img_u, true),
            ("merged", &img_m, true),
            ("adaptive", &img_a, true),
            ("diff_merged", &diff_m, false),
            ("diff_adaptive", &diff_a, false),
            ("taps_merged", &taps_m, true),
            ("taps_adaptive", &taps_a, true),
        ] {
            write_png(
                &out_dir.join(format!("{name}_{tag}.png")),
                width,
                height,
                buf,
                op,
            );
        }
        let (cw, ch, cmp) = compose_compare(
            width,
            height,
            [&img_m, &img_a, &diff_m, &diff_a, &taps_m, &taps_a],
        );
        write_png(
            &out_dir.join(format!("{name}_compare.png")),
            cw,
            ch,
            &cmp,
            false,
        );

        let ratio = if over8_m == 0 {
            0.0
        } else {
            over8_a as f64 / over8_m as f64
        };
        println!(
            "{name:18} {width}x{height}  committed={committed:3}/{TOTAL_SECTIONS}  quads={quads_m:5}->{quads_a:5}  >8px: merged={over8_m:7} adaptive={over8_a:7} ({:.2}%)  SW-AF: {sw_m:5.1}%->{sw_a:5.1}%  taps={mean_m:.2}->{mean_a:.2}",
            ratio * 100.0
        );
        views.push(json!({
            "name": name, "width": width, "height": height, "fov_deg": fov_deg,
            "quads_unmerged": quads_u, "quads_merged": quads_m, "quads_adaptive": quads_a,
            "committed_sections": committed, "total_sections": TOTAL_SECTIONS, "floor_pixels": floor_px,
            "merged_over8_pixels": over8_m, "adaptive_over8_pixels": over8_a,
            "adaptive_over8_ratio_vs_merged": ratio,
            "merged_over8_magnified": mag_m, "adaptive_over8_magnified": mag_a,
            "merged_max_delta": max_m, "adaptive_max_delta": max_a,
            "merged_sw_af_pct": sw_m, "adaptive_sw_af_pct": sw_a,
            "merged_tiled_pct": tiled_m, "adaptive_tiled_pct": tiled_a,
            "merged_mean_taps": mean_m, "adaptive_mean_taps": mean_a,
            "modeled_net_benefit_merged_px": net_m, "modeled_net_benefit_adaptive_px": net_a,
        }));
    }
    let summary =
        json!({ "adapter": gpu.adapter, "backend": gpu.backend, "scale": scale, "views": views });
    fs::write(
        out_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .unwrap();
}
