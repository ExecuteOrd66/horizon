//! CPU cost, layout size, churn simulation, and policy-map visualization for adaptive
//! near-terrain greedy meshing (#29828).
//!
//! `cargo run --release -p horizon-client-render --example greedy_policy_bench -- [--map OUT.png]`

use glam::DVec3;
use horizon_client_render::{
    chunk::Chunk,
    mesher::{
        OPAQUE_LAYER, SectionMesh, TerrainVertex,
        greedy_policy::{
            GreedyPlan, GreedyReport, GreedyView, commit_dir, net_benefit, net_benefit_px,
            section_view,
        },
        narrow, packed, set_greedy_meshing,
    },
    streaming::greedy_policy::GreedyGovernor,
    world::World,
};
use horizon_core::chunk_alias::LevelAlias;
use horizon_world::registry::BlockStateId;
use std::{
    fs::File,
    io::BufWriter,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

const GRASS: u32 = 0x91_BD59;
const CHURN_BUDGET: usize = 8;
const VIEWS: [(&str, f32, f32, [f64; 3]); 6] = [
    ("grazing_70_2160p", 2160.0, 70.0, [0.0, 23.0, -18.6]),
    ("zoom_12_2160p", 2160.0, 12.0, [0.0, 23.0, -200.0]),
    ("zoom_12_1080p", 1080.0, 12.0, [0.0, 23.0, -200.0]),
    ("grazing_70_1080p", 1080.0, 70.0, [0.0, 23.0, -18.6]),
    ("near_walk_1080p", 1080.0, 70.0, [0.0, 2.62, 0.0]),
    ("overview_70_1080p", 1080.0, 70.0, [0.0, 48.0, -256.0]),
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

fn tint_of(layer: u16) -> u32 {
    if matches!(layer & !OPAQUE_LAYER, 1 | 40) {
        GRASS
    } else {
        packed::WHITE
    }
}

fn face(lo: [f32; 3], hi: [f32; 3], dir: usize) -> [[f32; 3]; 4] {
    let ([x0, y0, z0], [x1, y1, z1]) = (lo, hi);
    match dir {
        0 => [[x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1]],
        1 => [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
        2 => [[x1, y1, z0], [x1, y0, z0], [x0, y0, z0], [x0, y1, z0]],
        3 => [[x0, y1, z1], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1]],
        4 => [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
        _ => [[x1, y1, z1], [x1, y0, z1], [x1, y0, z0], [x1, y1, z0]],
    }
}

fn push_quad(out: &mut Vec<TerrainVertex>, at: [[f32; 3]; 4], v_end: f32, layer: u16, gray: u32) {
    let t = tint_of(layer);
    let [r, g, b] = [t >> 16 & 255, t >> 8 & 255, t & 255].map(|c| gray * c / 255);
    let color = 0xFF00_0000 | b << 16 | g << 8 | r;
    for (p, uv) in at
        .into_iter()
        .zip([[0.0, 0.0], [0.0, v_end], [1.0, v_end], [1.0, 0.0]])
    {
        out.push(TerrainVertex::new(p, uv, layer, color, 0xF000));
    }
}

struct Scene {
    name: &'static str,
    cols: (i32, i32),
    sections: Vec<((i32, i32, i32), Vec<TerrainVertex>)>,
}

fn village_verts(with_walls: bool) -> Vec<TerrainVertex> {
    let mut out = Vec::with_capacity(if with_walls { 2800 } else { 1024 });
    let mut box_face = |lo: [f32; 3], d, layer, gray| {
        push_quad(
            &mut out,
            face(lo, lo.map(|v| v + 1.0), d),
            1.0,
            OPAQUE_LAYER | layer,
            gray,
        );
    };
    for z in 0..16 {
        for x in 0..16 {
            box_face([x as f32, 0.0, z as f32], 1, 10, 255);
        }
    }
    if with_walls {
        for y in 1..7 {
            let yf = y as f32;
            for i in 2..14 {
                let f = i as f32;
                box_face([f, yf, 2.0], 2, 11, 204);
                box_face([f, yf, 13.0], 3, 11, 204);
                box_face([2.0, yf, f], 4, 12, 160);
                box_face([13.0, yf, f], 5, 12, 160);
            }
        }
        for z in 2..14 {
            for x in 2..14 {
                box_face([x as f32, 6.0, z as f32], 1, 13, 255);
            }
        }
    }
    out
}

fn build_grid(name: &'static str, cols: (i32, i32), base: &[TerrainVertex]) -> Scene {
    let mut sections = Vec::with_capacity((cols.0 * cols.1) as usize);
    for cz in 0..cols.1 {
        for cx in 0..cols.0 {
            sections.push(((cx, 0, cz), base.to_vec()));
        }
    }
    Scene {
        name,
        cols,
        sections,
    }
}

fn build_seeded_hills() -> Scene {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut sections = Vec::with_capacity(64);
    for cz in 0..8 {
        for cx in 0..8 {
            let mut out = Vec::new();
            let mut h = [[0usize; 18]; 18];
            let slope = (rng.next() % 4) as usize;
            for (z, row) in h.iter_mut().enumerate() {
                for (x, cell) in row.iter_mut().enumerate() {
                    *cell = (4 + (x * slope) / 5 + z / 5 + (rng.next() % 2) as usize).min(14);
                }
            }
            for y in 0..16 {
                for z in 1..17 {
                    for x in 1..17 {
                        let lo = [(x - 1) as f32, y as f32, (z - 1) as f32];
                        let hi = lo.map(|v| v + 1.0);
                        if y >= h[z][x] {
                            if y == h[z][x] && rng.next().is_multiple_of(12) {
                                let top = [hi[0], lo[1] + 0.5, hi[2]];
                                for d in 1..6 {
                                    push_quad(
                                        &mut out,
                                        face(lo, top, d),
                                        0.5,
                                        OPAQUE_LAYER | 9,
                                        224,
                                    );
                                }
                            } else if y == h[z][x] && rng.next().is_multiple_of(14) {
                                let (a, b) = (lo.map(|v| v + 0.15), hi.map(|v| v - 0.15));
                                let q = [
                                    [a[0], hi[1], a[2]],
                                    [a[0], lo[1], a[2]],
                                    [b[0], lo[1], b[2]],
                                    [b[0], hi[1], b[2]],
                                ];
                                push_quad(&mut out, q, 1.0, 40, 224);
                                push_quad(&mut out, [q[3], q[2], q[1], q[0]], 1.0, 40, 224);
                            }
                            continue;
                        }
                        let top = y + 1 == h[z][x];
                        let open = [
                            false,
                            top,
                            y >= h[z - 1][x],
                            y >= h[z + 1][x],
                            y >= h[z][x - 1],
                            y >= h[z][x + 1],
                        ];
                        for d in (1..6).filter(|&d| open[d]) {
                            let l = if top && d == 1 {
                                1
                            } else if top {
                                2
                            } else {
                                3 + (y / 4) as u16 % 2
                            };
                            let gray = [128, 255, 204, 204, 160, 160][d];
                            push_quad(&mut out, face(lo, hi, d), 1.0, OPAQUE_LAYER | l, gray);
                        }
                    }
                }
            }
            sections.push(((cx, 0, cz), out));
        }
    }
    Scene {
        name: "seeded_hills",
        cols: (8, 8),
        sections,
    }
}

fn make_view(h: f32, fov_deg: f32, eye: DVec3) -> GreedyView {
    let focal_px = h / (2.0 * (fov_deg.to_radians() * 0.5).tan());
    GreedyView {
        eye,
        focal_px,
        filtering: 2,
        max_aniso: 8,
        sprite_texels: 16,
        msaa: false,
    }
}

fn quad_greedy_dims(solid: &[TerrainVertex]) -> Vec<[u8; 2]> {
    solid
        .as_chunks::<4>()
        .0
        .iter()
        .map(|q| {
            let Some(axis) = (0..3).find(|&a| q[1..].iter().all(|v| v.pos[a] == q[0].pos[a]))
            else {
                return [1, 1];
            };
            let span = |a: usize| {
                let lo = q.iter().fold(f32::INFINITY, |m, v| m.min(v.pos[a]));
                let hi = q.iter().fold(f32::NEG_INFINITY, |m, v| m.max(v.pos[a]));
                let d = (hi - lo).round();
                if (1.0..=16.0).contains(&d) && ((hi - lo) - d).abs() < 1e-4 {
                    d as u8
                } else {
                    1
                }
            };
            let (su, sw) = (span((axis + 1) % 3), span((axis + 2) % 3));
            if su > 1 || sw > 1 { [su, sw] } else { [1, 1] }
        })
        .collect()
}

fn bench_view(scene: &Scene, view: &GreedyView, mode: u8) -> (usize, usize, usize, f64, f64, f64) {
    set_greedy_meshing(mode != 0);
    let (mut mesh, mut recs, mut tints) = (SectionMesh::default(), Vec::new(), Vec::new());
    let (mut us, mut quads, mut wide, mut narrow_b) = ([0.0f64; 3], 0, 0, 0);
    let (mut y_dirs, mut c_dirs, mut delta_px) = (0usize, 0usize, 0.0f64);
    for (round, slot) in us.iter_mut().enumerate() {
        let mut sum_us = 0.0;
        for &(key, ref verts) in &scene.sections {
            mesh.clear();
            mesh.solid.extend_from_slice(verts);
            tints.clear();
            tints.extend(verts.iter().step_by(4).map(|v| tint_of(v.layer)));
            mesh.set_solid_tints(&tints);
            let sv = section_view(view, key, 0);
            mesh.set_greedy_plan(if mode == 2 {
                GreedyPlan::Adaptive { view: sv, prev: 0 }
            } else {
                GreedyPlan::Legacy
            });
            let t0 = Instant::now();
            mesh.sort_solid();
            sum_us += t0.elapsed().as_secs_f64() * 1e6;
            if round == 2 {
                let q = mesh.solid.len() / 4;
                quads += q;
                tints.clear();
                tints.extend(mesh.solid.iter().step_by(4).map(|v| tint_of(v.layer)));
                let dims = quad_greedy_dims(&mesh.solid);
                packed::layout_into_with_greedy(&mesh.solid, &tints, &dims, &mut recs);
                wide += if recs.is_empty() {
                    q * 96
                } else {
                    recs.len() * 24
                };
                narrow_b += if mesh.packed.is_empty() {
                    narrow::narrow(&mut recs, q, &[]);
                    if recs.is_empty() {
                        q * 96
                    } else {
                        recs.len() * 24
                    }
                } else {
                    mesh.packed.len() * 24
                };
                let rep = mesh.greedy_report();
                for d in 0..6 {
                    let committed = (rep.committed >> d) & 1 != 0;
                    y_dirs += usize::from(rep.dirs[d].merged >= 2 || committed);
                    if committed {
                        c_dirs += 1;
                        delta_px -= f64::from(net_benefit_px(&sv, d, &rep.dirs[d]));
                    }
                }
            }
        }
        *slot = sum_us / scene.sections.len() as f64;
    }
    us.sort_by(f64::total_cmp);
    let pct = if y_dirs > 0 {
        100.0 * c_dirs as f64 / y_dirs as f64
    } else {
        0.0
    };
    (quads, wide, narrow_b, us[1], pct, delta_px / 1000.0)
}

fn run_scene_benchmarks(scenes: &[Scene]) {
    println!("# Adaptive Greedy Meshing Benchmarks (#29828)\n");
    println!(
        "Note: `Modeled dCost (kpx-eq)` is the closed-form cost model's estimate relative to `off` (negative = estimated saving), not hardware GPU timing.\n"
    );
    for s in scenes {
        let (cx, cz) = (f64::from(s.cols.0) * 8.0, f64::from(s.cols.1) * 8.0);
        println!(
            "## Scene: `{}` ({}x{} = {} sections)\n",
            s.name,
            s.cols.0,
            s.cols.1,
            s.sections.len()
        );
        println!(
            "| View | Plan | Quads | Wide KiB | Narrow KiB | sort_solid us/sec | Commit % | Modeled dCost (kpx-eq) |"
        );
        println!("|---|---|---:|---:|---:|---:|---:|---:|");
        for (vname, h, fov, off) in VIEWS {
            let view = make_view(h, fov, DVec3::new(cx + off[0], off[1], cz + off[2]));
            let mut costs = [0.0; 3];
            for (i, pname) in ["off", "always", "adaptive"].into_iter().enumerate() {
                let (q, wb, nb, us, pct, dk) = bench_view(s, &view, i as u8);
                costs[i] = dk;
                let (wk, nk) = (wb as f64 / 1024.0, nb as f64 / 1024.0);
                println!(
                    "| {vname} | {pname} | {q} | {wk:.1} | {nk:.1} | {us:.2} | {pct:.1}% | {dk:+.1} |"
                );
            }
            let ok = if costs[2] <= costs[0].min(costs[1]) + 1e-3 {
                "modeled <= min"
            } else {
                "modeled < off; AF veto"
            };
            println!("| {vname} | modeled check | - | - | - | - | - | {ok} |");
        }
        println!();
    }
}

fn naive_predict(view: &GreedyView, key: (i32, i32, i32), rep: &GreedyReport) -> u8 {
    let sv = section_view(view, key, 0);
    (0..6).fold(0u8, |mask, d| {
        let (y, c, t) = (&rep.dirs[d], sv.cos(d / 2), sv.texels());
        let sm = sv.scale() * c;
        let veto = sv.af >= 2 && c < 0.8 && sm > t / 4.0 && sm < t;
        let on = y.merged.saturating_sub(y.rects) >= 4 && !veto && net_benefit(&sv, d, y) > 0;
        mask | (u8::from(on) << d)
    })
}

fn run_churn_simulation() {
    set_greedy_meshing(true);
    let (mut world, alias) = (World::new(BlockStateId(0), 0), LevelAlias::NONE);
    let mut keys = Vec::new();
    for cz in -8..=8 {
        for cx in -8..=24 {
            world
                .chunks
                .insert((cx, cz), Arc::new(Chunk::empty(cx, cz)));
            keys.push((cx, 0, cz));
        }
    }
    let mut sample = SectionMesh::default();
    sample.solid = village_verts(true);
    sample.set_greedy_plan(GreedyPlan::Legacy);
    sample.sort_solid();
    let tpl = *sample.greedy_report();

    let (t0, mut gov, mut eye) = (
        Instant::now(),
        GreedyGovernor::default(),
        DVec3::new(0.0, 23.0, 0.0),
    );
    let init = make_view(1080.0, 70.0, eye);
    gov.set_view(init, t0);
    let mut reports = Vec::with_capacity(keys.len());
    let mut naive = Vec::with_capacity(keys.len());
    for &k in &keys {
        let sv = section_view(&init, k, 0);
        let mut r = tpl;
        r.committed = (0..6).fold(0, |m, d| {
            m | (u8::from(commit_dir(&sv, d, &r.dirs[d], false)) << d)
        });
        gov.record(k, &r);
        naive.push(naive_predict(&init, k, &r));
        reports.push((k, r));
    }

    let phases = [
        "0-10s: 360-deg yaw rotation",
        "10-20s: DR +-5% oscillation",
        "20-30s: Walk 4.3 m/s + sprint +15%",
        "30-40s: Spyglass 10x tap (0.5s)",
        "40-50s: Spyglass 10x held (3.0s)",
        "50-60s: Combined walk+sprint+DR+yaw",
    ];
    let (mut g_tot, mut g_pk, mut n_tot, mut n_pk) = ([0; 6], [0; 6], [0; 6], [0; 6]);
    let (mut fov, dt) = (70.0f32, 1.0f64 / 60.0);
    for frame in 1..=3600u64 {
        let t = t0 + Duration::from_micros(frame * 16_667);
        let p = ((frame - 1) / 600) as usize;
        let ps = frame as f64 * dt - p as f64 * 10.0;
        let dr = if ((ps * 4.0) as u64).is_multiple_of(2) {
            1.05
        } else {
            0.95
        };
        let spr = if ((ps / 2.0) as u64).is_multiple_of(2) {
            80.5
        } else {
            70.0
        };
        let tap = (1.0..1.5).contains(&ps) || (4.0..4.5).contains(&ps) || (7.0..7.5).contains(&ps);
        let (h, speed) = match p {
            0 => (1080.0, 0.0),
            1 => (1080.0 * dr, 0.0),
            2 => {
                fov += (spr - fov) * 0.15;
                (1080.0, 4.3)
            }
            3 => {
                fov = if tap { 7.0 } else { 70.0 };
                (1080.0, 0.0)
            }
            4 => {
                fov = if (1.0..4.0).contains(&ps) { 7.0 } else { 70.0 };
                (1080.0, 0.0)
            }
            _ => {
                fov += (spr - fov) * 0.15;
                (1080.0 * dr, 4.3)
            }
        };
        eye.x += speed * dt;
        let view = make_view(h, fov, eye);
        gov.set_view(view, t);
        let d = gov.requeue(&mut world, 0, &alias, t, CHURN_BUDGET);
        g_tot[p] += d;
        g_pk[p] = g_pk[p].max(d);
        let dirty: Vec<(i32, i32)> = world.dirty_sections.columns().map(|(c, _)| c).collect();
        world.dirty_sections.clear();
        for (cx, cz) in dirty {
            let (key, idx) = ((cx, 0, cz), ((cz + 8) * 33 + (cx + 8)) as usize);
            if let GreedyPlan::Adaptive { view: sv, prev } = gov.plan(key, 0, &alias) {
                let r = &mut reports[idx].1;
                r.committed = (0..6).fold(0, |m, dir| {
                    let was = (prev >> dir) & 1 != 0;
                    m | (u8::from(commit_dir(&sv, dir, &r.dirs[dir], was)) << dir)
                });
                gov.record(key, r);
            }
        }
        let mut nf = 0;
        for (i, &(k, ref r)) in reports.iter().enumerate() {
            let w = naive_predict(&view, k, r);
            if w != naive[i] {
                naive[i] = w;
                nf += 1;
            }
        }
        n_tot[p] += nf;
        n_pk[p] = n_pk[p].max(nf);
    }

    println!(
        "## 60 s Churn Simulation (60 FPS = 3,600 frames, {} sections, budget = {CHURN_BUDGET}/frame)\n",
        keys.len()
    );
    println!(
        "| Phase | Gov remeshes | Gov /s | Gov peak/f | Naive remeshes | Naive /s | Naive peak/f |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for i in 0..6 {
        let (ph, gt, gp, nt, np) = (phases[i], g_tot[i], g_pk[i], n_tot[i], n_pk[i]);
        println!(
            "| {ph} | {gt} | {:.2} | {gp} | {nt} | {:.2} | {np} |",
            gt as f64 / 10.0,
            nt as f64 / 10.0
        );
    }
    let (gt, nt) = (g_tot.iter().sum::<usize>(), n_tot.iter().sum::<usize>());
    let (gp, np) = (
        g_pk.into_iter().max().unwrap_or(0),
        n_pk.into_iter().max().unwrap_or(0),
    );
    println!(
        "| **Total (60 s)** | **{gt}** | **{:.2}** | **{gp}** | **{nt}** | **{:.2}** | **{np}** |\n",
        gt as f64 / 60.0,
        nt as f64 / 60.0
    );
}

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        Self {
            w,
            h,
            rgb: bg.repeat(w * h),
        }
    }
    fn rect(&mut self, x: usize, y: usize, rw: usize, rh: usize, c: [u8; 3]) {
        for dy in 0..rh {
            for dx in 0..rw {
                if x + dx < self.w && y + dy < self.h {
                    let i = ((y + dy) * self.w + x + dx) * 3;
                    self.rgb[i..i + 3].copy_from_slice(&c);
                }
            }
        }
    }
    fn text(&mut self, x: usize, y: usize, s: &str, c: [u8; 3]) {
        for (i, ch) in s.bytes().enumerate() {
            let bits = glyph_5x7(ch.to_ascii_uppercase());
            for row in 0..7 {
                let b = (bits >> ((6 - row) * 5)) & 31;
                for col in 0..5 {
                    if (b >> (4 - col)) & 1 != 0 {
                        self.rect(x + i * 6 + col, y + row, 1, 1, c);
                    }
                }
            }
        }
    }
    fn save_png(&self, path: &Path) -> std::io::Result<()> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            std::fs::create_dir_all(p)?;
        }
        let mut enc = png::Encoder::new(
            BufWriter::new(File::create(path)?),
            self.w as u32,
            self.h as u32,
        );
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&self.rgb)?;
        Ok(())
    }
}

/// 5x7 bitmap glyphs packed MSB-first (35 bits in a `u64`).
fn glyph_5x7(ch: u8) -> u64 {
    const TABLE: &[(u8, [u8; 7])] = &[
        (b'A', [14, 17, 17, 31, 17, 17, 17]),
        (b'C', [14, 17, 16, 16, 16, 17, 14]),
        (b'D', [30, 17, 17, 17, 17, 17, 30]),
        (b'E', [31, 16, 16, 30, 16, 16, 31]),
        (b'F', [31, 16, 16, 30, 16, 16, 16]),
        (b'G', [14, 17, 16, 19, 17, 17, 15]),
        (b'I', [14, 4, 4, 4, 4, 4, 14]),
        (b'L', [16, 16, 16, 16, 16, 16, 31]),
        (b'M', [17, 27, 21, 17, 17, 17, 17]),
        (b'N', [17, 25, 21, 19, 17, 17, 17]),
        (b'O', [14, 17, 17, 17, 17, 17, 14]),
        (b'P', [30, 17, 17, 30, 16, 16, 16]),
        (b'Q', [14, 17, 17, 17, 21, 18, 13]),
        (b'R', [30, 17, 17, 30, 20, 18, 17]),
        (b'S', [15, 16, 16, 14, 1, 1, 30]),
        (b'T', [31, 4, 4, 4, 4, 4, 4]),
        (b'U', [17, 17, 17, 17, 17, 17, 14]),
        (b'V', [17, 17, 17, 17, 17, 10, 4]),
        (b'W', [17, 17, 17, 17, 21, 27, 17]),
        (b'Y', [17, 17, 10, 4, 4, 4, 4]),
        (b'Z', [31, 1, 2, 4, 8, 16, 31]),
        (b'0', [14, 17, 19, 21, 25, 17, 14]),
        (b'1', [4, 12, 4, 4, 4, 4, 14]),
        (b'2', [14, 17, 1, 6, 8, 16, 31]),
        (b'6', [14, 16, 30, 17, 17, 17, 14]),
        (b'7', [31, 1, 2, 4, 8, 8, 8]),
        (b'8', [14, 17, 17, 14, 17, 17, 14]),
        (b':', [0, 4, 4, 0, 4, 4, 0]),
    ];
    TABLE
        .iter()
        .find(|&&(k, _)| k == ch)
        .map_or(0, |&(_, rows)| {
            rows.iter().fold(0u64, |acc, &r| (acc << 5) | u64::from(r))
        })
}

fn heatmap_rgb(t: f32) -> [u8; 3] {
    let s = [
        (0.0, [20., 28., 72.]),
        (0.35, [24., 148., 156.]),
        (0.7, [242., 184., 48.]),
        (1.0, [252., 246., 210.]),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in s.windows(2) {
        if t <= w[1].0 {
            let u = (t - w[0].0) / (w[1].0 - w[0].0);
            return [0, 1, 2].map(|i| (w[0].1[i] + u * (w[1].1[i] - w[0].1[i])).round() as u8);
        }
    }
    [252, 246, 210]
}

fn render_policy_map(path: &Path) -> std::io::Result<()> {
    set_greedy_meshing(true);
    let panels = [
        ("ZOOM 12 1080P", VIEWS[2], false),
        ("ZOOM 12 2160P", VIEWS[1], false),
        ("GRAZING 70 2160P", VIEWS[0], false),
        ("OVERVIEW 70 1080P", VIEWS[5], true),
    ];
    let (panel_px, heat_px, col_w, gap, pad) = (256usize, 128usize, 264usize, 18usize, 18usize);
    let w = pad * 2 + 4 * col_w + 3 * gap;
    let h = pad + 20 + panel_px + 28 + heat_px + 40;
    let mut img = Canvas::new(w, h, [18, 20, 26]);

    let (v_vil, v_flat) = (village_verts(true), village_verts(false));
    let report_of = |verts: &[TerrainVertex]| {
        let mut m = SectionMesh::default();
        m.solid.extend_from_slice(verts);
        m.set_greedy_plan(GreedyPlan::Legacy);
        m.sort_solid();
        *m.greedy_report()
    };
    let (r_vil, r_flat, max_q) = (
        report_of(&v_vil),
        report_of(&v_flat),
        (v_vil.len() / 4) as f32,
    );

    for (col, &(label, (_, vh, fov, off), overview)) in panels.iter().enumerate() {
        let ox = pad + col * (col_w + gap);
        let (top_y, bot_y) = (pad + 16, pad + 16 + panel_px + 26);
        img.text(ox + 4, pad, label, [235, 240, 248]);
        img.text(ox, bot_y - 12, "OFF", [175, 185, 200]);
        img.text(ox + heat_px + 8, bot_y - 12, "ADAPTIVE", [175, 185, 200]);
        let grid: i32 = if overview { 32 } else { 16 };
        let (cp, ch, half) = (
            panel_px / grid as usize,
            heat_px / grid as usize,
            f64::from(grid) * 8.0,
        );
        let eye = if overview {
            DVec3::new(half, 48.0, half)
        } else {
            DVec3::new(half + off[0], off[1], half + off[2])
        };
        let view = make_view(vh, fov, eye);

        for cz in 0..grid {
            for cx in 0..grid {
                let border = cx == 0 || cz == 0 || cx == grid - 1 || cz == grid - 1;
                let (rep, base_q) = if border {
                    (None, 16)
                } else if (cx + cz) % 3 == 0 {
                    (Some(&r_flat), v_flat.len() / 4)
                } else {
                    (Some(&r_vil), v_vil.len() / 4)
                };
                let sv = section_view(&view, (cx, 0, cz), 0);
                let (pcol, aq) = rep.map_or(([58, 62, 70], base_q), |r| {
                    let (mut yc, mut cc, mut sq) = (0, 0, 0);
                    for d in 0..6 {
                        let s = usize::from(r.dirs[d].merged.saturating_sub(r.dirs[d].rects));
                        if s >= 4 {
                            yc += 1;
                            if commit_dir(&sv, d, &r.dirs[d], false) {
                                cc += 1;
                                sq += s;
                            }
                        }
                    }
                    let c = match (yc, cc) {
                        (0, _) => [58, 62, 70],
                        (y, c) if c == y => [46, 204, 113],
                        (_, 1..) => [241, 196, 15],
                        _ => [231, 76, 60],
                    };
                    (c, base_q.saturating_sub(sq))
                });
                img.rect(
                    ox + 4 + cx as usize * cp,
                    top_y + cz as usize * cp,
                    cp - 1,
                    cp - 1,
                    pcol,
                );
                let (hx, hy) = (ox + cx as usize * ch, bot_y + cz as usize * ch);
                img.rect(hx, hy, ch, ch, heatmap_rgb(base_q as f32 / max_q));
                img.rect(hx + heat_px + 8, hy, ch, ch, heatmap_rgb(aq as f32 / max_q));
            }
        }
        let (ccx, ccz) = ((eye.x / 16.0) as isize, (eye.z / 16.0) as isize);
        if (0..grid as isize).contains(&ccx) && (0..grid as isize).contains(&ccz) {
            let (mx, my) = (
                ox + 4 + ccx as usize * cp + cp / 2,
                top_y + ccz as usize * cp + cp / 2,
            );
            img.rect(
                mx.saturating_sub(5),
                my.saturating_sub(1),
                11,
                3,
                [255, 255, 255],
            );
            img.rect(
                mx.saturating_sub(1),
                my.saturating_sub(5),
                3,
                11,
                [255, 255, 255],
            );
        }
    }

    let (ly, mut lx) = (img.h - 24, pad);
    for (col, text) in [
        ([46, 204, 113], "ALL COMMITTED"),
        ([241, 196, 15], "PARTIAL"),
        ([231, 76, 60], "VETOED"),
        ([58, 62, 70], "NO YIELD"),
    ] {
        img.rect(lx, ly, 12, 10, col);
        img.text(lx + 16, ly + 2, text, [215, 222, 234]);
        lx += 42 + text.len() * 6;
    }
    img.text(lx, ly + 2, "QUAD DENSITY:", [215, 222, 234]);
    for i in 0..96 {
        img.rect(lx + 84 + i, ly, 1, 10, heatmap_rgb(i as f32 / 95.0));
    }
    img.save_png(path)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut map_out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--map" {
            map_out = Some(args.next().ok_or("--map requires a PNG path")?);
        } else {
            return Err(format!("unknown argument: {arg}").into());
        }
    }
    packed::pack_quads(true);
    packed::set_greedy_decodable(true);
    narrow::narrow_quads(true);

    let scenes = [
        build_grid("plank_platform", (8, 14), &village_verts(false)),
        build_seeded_hills(),
        build_grid("walled_village", (8, 8), &village_verts(true)),
    ];
    run_scene_benchmarks(&scenes);
    run_churn_simulation();
    if let Some(path) = map_out {
        render_policy_map(Path::new(&path))?;
        println!("Wrote policy map PNG to {path}");
    }
    Ok(())
}
