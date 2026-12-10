// Appended to terrain.wgsl (gfx/mesh_shader.rs): direct mesh-only (`task: None`) shader
// with 1-lane-per-quad packed decode and 2D indirect dispatch safety.

// Compact 16-byte slice descriptors emitted by terrain_mesh_cull.wgsl:
// - x: vertex_base (PACKED_BASE + 4 * slot or uncompressed vertex index)
// - y: slice_quad_count (1..=SLICE_QUADS)
// - z: cached origin_idx (`block_slots[arena_slot >> 6u]`)
// - w: flags (bits 0..7) | ((page & 0x3fu) << 8u)
@group(2) @binding(0) var<storage, read> active_slices: array<vec4<u32>>;
// x: pass_kind (1 = opaque, 2 = cutout), y: page_bits, z/w: reserved
@group(2) @binding(1) var<uniform> mesh_draw: vec4<u32>;
// Read-only view of pg.indirect:
// [3]: opaque total_slices, [7]: cutout total_slices,
// [8]: opaque wg_stride, [9]: cutout wg_stride, [10]: cutout slice_base
@group(2) @binding(2) var<storage, read> draw_meta: array<u32>;

struct MeshPrimitive {
    @builtin(triangle_indices) indices: vec3<u32>,
}

struct TerrainMeshOutput {
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
    @builtin(vertices) vertices: array<TerrainWire, $MAX_VERTICES>,
    @builtin(primitives) primitives: array<MeshPrimitive, $MAX_PRIMITIVES>,
}
var<workgroup> terrain_mesh_out: TerrainMeshOutput;

fn slice_meta(wg: vec3<u32>) -> vec3<u32> {
    let is_cutout = mesh_draw.x == 2u;
    let total_slices = select(draw_meta[3], draw_meta[7], is_cutout);
    let wg_stride = select(draw_meta[8], draw_meta[9], is_cutout);
    let slice_base = select(0u, draw_meta[10], is_cutout);
    let local_slice = wg.y * wg_stride + wg.x;
    return vec3<u32>(local_slice, total_slices, slice_base);
}

// Decodes all 4 corners of a packed non-FULL quad from a single 3-word arena_page load,
// sharing orientation, palette, UV table, layer, and origin across all 4 corners with
// bit-exact parity against `packed_corner` in terrain.wgsl.
fn emit_packed_terrain_quad(
    lo: vec3<u32>,
    hi: vec3<u32>,
    origin: vec4<f32>,
    v_out: u32,
) {
    let orient = (hi.z >> 12u) & 0x3ffffu;
    let block = vec3<u32>(orient & 15u, (orient >> 4u) & 15u, (orient >> 8u) & 15u);
    let axis = (orient >> 12u) & 3u;
    let side = (orient >> 14u) & 1u;
    let start = (orient >> 15u) & 3u;
    let dir = (orient >> 17u) & 1u;
    let a0 = axis == 0u;
    let a1 = axis == 1u;

    let sel = lo.z >> 24u;
    let u0 = lo.z & 63u;
    let u1 = (lo.z >> 6u) & 63u;
    let v0 = (lo.z >> 12u) & 63u;
    let v1 = (lo.z >> 18u) & 63u;

    let t = lo.x;
    let tr = (t >> 16u) & 255u;
    let tg = (t >> 8u) & 255u;
    let tb = t & 255u;
    let ta0 = t & 0xff000000u;
    let layer = hi.x & 0xffffu;
    let uv_step = instance_step(origin.w);

    for (var corner = 0u; corner < 4u; corner++) {
        let step = (start + select(corner, 4u - corner, dir == 1u)) & 3u;
        let dw = step >> 1u;
        let du = (step ^ dw) & 1u;
        let offset = vec3<u32>(
            select(select(du, dw, a1), side, a0),
            select(select(dw, side, a1), du, a0),
            select(select(side, du, a1), dw, a0),
        );
        let position = vec3<f32>(block + offset);

        let us = (sel >> (2u * corner)) & 1u;
        let vs = (sel >> (2u * corner + 1u)) & 1u;
        let u = select(u0, u1, us != 0u);
        let v = select(v0, v1, vs != 0u);
        let uv_packed = vec2<u32>(u << 10u, v << 10u);

        var light = hi.z;
        if corner == 0u {
            light = hi.x >> 16u;
        } else if corner == 1u {
            light = hi.y;
        } else if corner == 2u {
            light = hi.y >> 12u;
        }
        light &= 0xfffu;
        let light_vec = vec2<u32>((light & 63u) << 2u, ((light >> 6u) & 63u) << 2u);

        let g = (lo.y >> (8u * corner)) & 255u;
        var code = 0u;
        if corner == 1u {
            code = (hi.x >> 28u) & 7u;
        } else if corner == 2u {
            code = (hi.y >> 24u) & 7u;
        } else if corner == 3u {
            code = (hi.y >> 27u) & 7u;
        }
        let alpha = select((code * 51u) << 24u, ta0, code == 0u);
        let color_u32 = mul_div_255(g, tr)
            | (mul_div_255(g, tg) << 8u)
            | (mul_div_255(g, tb) << 16u)
            | alpha;

        terrain_mesh_out.vertices[v_out + corner] = to_wire(terrain_vertex(
            position,
            vec2<f32>(uv_packed) * uv_step,
            layer,
            unorm8x4(color_u32),
            light_vec,
            origin.xyz,
            origin.w,
        ));
    }
}

@mesh(terrain_mesh_out) @workgroup_size($MESH_WG_SIZE)
fn ms_terrain(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let sm = slice_meta(wg);
    if sm.x >= sm.y {
        if lane == 0u {
            terrain_mesh_out.vertex_count = 0u;
            terrain_mesh_out.primitive_count = 0u;
        }
        return;
    }

    let slice = active_slices[sm.z + sm.x];
    let base_vertex = slice.x;
    let quad_count = slice.y;
    if lane == 0u {
        terrain_mesh_out.vertex_count = quad_count * 4u;
        terrain_mesh_out.primitive_count = quad_count * 2u;
    }

    if lane < quad_count {
        let q_base = base_vertex + lane * 4u;
        let origin = slot_origins[slice.z];
        let v_out = lane * 4u;
        let p_out = lane * 2u;

        if q_base >= PACKED_BASE && q_base < FAR_BASE {
            let slot = (q_base - PACKED_BASE) >> 2u;
            let a = arena_page[slot * 3u];
            let b = arena_page[slot * 3u + 1u];
            let c = arena_page[slot * 3u + 2u];
            if (c.y & 0x80000000u) == 0u {
                emit_packed_terrain_quad(vec3<u32>(a.x, a.y, b.x), vec3<u32>(b.y, c.x, c.y), origin, v_out);
            } else {
                let spill_base = slot + a.x;
                for (var k = 0u; k < 4u; k++) {
                    terrain_mesh_out.vertices[v_out + k] = to_wire(corner_vertex(arena_vertex(spill_base + k), origin));
                }
            }
        } else {
            for (var k = 0u; k < 4u; k++) {
                let s = section_corner(q_base + k);
                terrain_mesh_out.vertices[v_out + k] = to_wire(corner_vertex(s.c, origin));
            }
        }

        terrain_mesh_out.primitives[p_out].indices = vec3<u32>(v_out, v_out + 1u, v_out + 2u);
        terrain_mesh_out.primitives[p_out + 1u].indices = vec3<u32>(v_out, v_out + 2u, v_out + 3u);
    }
}
