use std::sync::Arc;
use std::time::{Duration, Instant};

use horizon_core::biome::BiomeZoom;
use horizon_core::chunk_alias::LevelAlias;
use horizon_world::registry::BlockStateId;

use super::greedy_policy::{DWELL, FOCAL_HOLD, GreedyGovernor, assign_batch_plans};
use super::{IMAGE_REACH, Job, MeshSettings, Queued, Streaming};
use crate::chunk::Chunk;
use crate::fast_hash::FxHashMap;
use crate::graphics::LeafCullingMode;
use crate::mesher::greedy_policy::{
    DirYield, GreedyPlan, GreedyReport, GreedyView, predict, section_view_aliased,
};
use crate::world::World;

const UP_DIR: usize = 3;

fn view_at(eye: [f64; 3], focal_px: f32) -> GreedyView {
    GreedyView {
        eye: glam::DVec3::from_array(eye),
        focal_px,
        filtering: 2,
        max_aniso: 8,
        sprite_texels: 16,
        msaa: false,
    }
}

fn up_report(w: u16, h: u16, committed: bool) -> GreedyReport {
    let diag = ((f32::from(w) * f32::from(w) + f32::from(h) * f32::from(h)).sqrt()).round() as u16;
    let mut dirs = [DirYield::default(); 6];
    dirs[UP_DIR] = DirYield {
        merged: w * h,
        rects: 1,
        edge: w + h + diag,
    };
    GreedyReport {
        dirs,
        committed: if committed { 1 << UP_DIR } else { 0 },
    }
}

fn world_with_columns(columns: &[(i32, i32)]) -> World {
    let mut world = World::new(BlockStateId(0), 0);
    for &(x, z) in columns {
        world.chunks.insert((x, z), Arc::new(Chunk::empty(x, z)));
    }
    world
}

fn make_mesh_job(
    world: &World,
    key: (i32, i32, i32),
    distant: bool,
    flat_light: bool,
    merge_distant: bool,
) -> Queued {
    let region = Streaming::region(world, key.0, key.2).expect("3x3 region present");
    let settings = MeshSettings {
        nether: false,
        shader_pack_lighting: false,
        separate_ao: false,
        shader_pack: false,
        looks: false,
        ray_looks: false,
        zoom: BiomeZoom::new(0),
        blend_radius: 0,
        smooth_lighting: false,
        cutout_leaves: true,
        better_grass_mode: Default::default(),
        opaque_ice: false,
        translucent_layers: Arc::from([]),
        block_layers: Arc::default(),
        leaf_culling: LeafCullingMode::Off,
        greedy: GreedyPlan::Legacy,
        defer: false,
        distant,
        merge_distant,
        flat_light,
    };
    Queued {
        priority: 0,
        at: Some((key.0, key.2)),
        bias: 0,
        order: 0,
        job: Job::Mesh(key.0, key.1, key.2, region, Arc::from([]), 1, settings),
    }
}

/// A 0.5 s 10x spyglass tap produces 0 remeshes, and a held 10x zoom remeshes each
/// flipping section at most once per transition (no intermediate-scale churn).
#[test]
fn zooming_in_and_out_within_dwell_remeshes_nothing() {
    let cols = [(4, 0), (8, 0), (12, 0), (16, 0)];
    let keys: Vec<(i32, i32, i32)> = cols.iter().map(|&(x, z)| (x, 0, z)).collect();
    let mut world = world_with_columns(&cols);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();

    let base_eye = [0.0, f64::from(min_y) + 30.0, 0.0];
    let base_view = view_at(base_eye, 1542.0); // 2160p 70 deg
    let spyglass_view = view_at(base_eye, 15420.0); // 10x spyglass

    let mut gov = GreedyGovernor::default();
    gov.set_view(base_view, t0);
    for &key in &keys {
        let sv = section_view_aliased(&base_view, key, min_y, &alias, IMAGE_REACH);
        let mut report = up_report(16, 16, false);
        report.committed = predict(&sv, &report);
        gov.record_when(true, key, &report);
    }

    // Part A: 500 ms 10x spyglass tap at 60 Hz, followed by 2 s at base FOV -> 0 remeshes.
    let mut tap_dirtied = 0usize;
    for frame in 1..=150u64 {
        let t = t0 + Duration::from_micros(frame * 16_667);
        let view = if frame <= 30 {
            spyglass_view
        } else {
            base_view
        };
        gov.set_view(view, t);
        tap_dirtied += gov.requeue_when(true, &mut world, min_y, &alias, t, 8);
    }
    assert_eq!(
        tap_dirtied, 0,
        "500 ms 10x spyglass tap must remesh nothing"
    );
    assert!(world.dirty_sections.is_empty());

    // Part B: Held 3 s 10x zoom, simulating worker remeshes -> each section flips at most once
    // on zoom-in and at most once on zoom-out (never multiple intermediate scales).
    let t_hold_start = t0 + Duration::from_secs(3);
    let mut zoom_in_counts: FxHashMap<(i32, i32, i32), usize> = FxHashMap::default();
    for frame in 1..=180u64 {
        let t = t_hold_start + Duration::from_micros(frame * 16_667);
        gov.set_view(spyglass_view, t);
        gov.requeue_when(true, &mut world, min_y, &alias, t, 8);
        for &key in &keys {
            if world.dirty_sections.remove(key) {
                *zoom_in_counts.entry(key).or_default() += 1;
                let GreedyPlan::Adaptive { view: sv, prev } =
                    gov.plan_when(true, key, min_y, &alias)
                else {
                    panic!("expected Adaptive plan");
                };
                let mut report = up_report(16, 16, prev != 0);
                report.committed = predict(&sv, &report);
                gov.record_when(true, key, &report);
            }
        }
    }
    assert!(
        !zoom_in_counts.is_empty(),
        "held 10x zoom should flip at least one section"
    );
    for (&key, &count) in &zoom_in_counts {
        assert_eq!(
            count, 1,
            "section {key:?} remeshed {count} times during single zoom-in transition"
        );
    }

    let t_release = t_hold_start + Duration::from_secs(3);
    let mut zoom_out_counts: FxHashMap<(i32, i32, i32), usize> = FxHashMap::default();
    for frame in 1..=180u64 {
        let t = t_release + Duration::from_micros(frame * 16_667);
        gov.set_view(base_view, t);
        gov.requeue_when(true, &mut world, min_y, &alias, t, 8);
        for &key in &keys {
            if world.dirty_sections.remove(key) {
                *zoom_out_counts.entry(key).or_default() += 1;
                let GreedyPlan::Adaptive { view: sv, prev } =
                    gov.plan_when(true, key, min_y, &alias)
                else {
                    panic!("expected Adaptive plan");
                };
                let mut report = up_report(16, 16, prev != 0);
                report.committed = predict(&sv, &report);
                gov.record_when(true, key, &report);
            }
        }
    }
    for (&key, &count) in &zoom_out_counts {
        assert_eq!(
            count, 1,
            "section {key:?} remeshed {count} times during single zoom-out transition"
        );
    }
}

/// A held zoom remeshes at most `budget` sections per frame, ordered by largest
/// `|net_benefit|` flip first.
#[test]
fn a_held_zoom_remeshes_at_most_budget_per_frame_largest_gain_first() {
    let cols = [(12, 0), (12, -1), (-13, 0), (-13, -1), (0, 12), (-1, 12)];
    let keys: Vec<(i32, i32, i32)> = cols.iter().map(|&(x, z)| (x, 0, z)).collect();
    let dims: [(u16, u16); 6] = [(4, 4), (8, 4), (8, 8), (16, 8), (16, 12), (16, 16)];

    let mut world = world_with_columns(&cols);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();
    let eye = [0.0, f64::from(min_y) + 30.0, 0.0];

    let mut gov = GreedyGovernor::default();
    gov.set_view(view_at(eye, 771.0), t0);
    for (&key, &(w, h)) in keys.iter().zip(&dims) {
        gov.record_when(true, key, &up_report(w, h, true));
    }

    let zoom_view = view_at(eye, 10275.0);
    let t_zoom = t0 + Duration::from_millis(16);
    gov.set_view(zoom_view, t_zoom);
    assert_eq!(
        gov.requeue_when(true, &mut world, min_y, &alias, t_zoom, 2),
        0
    );

    let t_arm = t_zoom + FOCAL_HOLD;
    gov.set_view(zoom_view, t_arm);
    assert_eq!(
        gov.requeue_when(true, &mut world, min_y, &alias, t_arm, 2),
        0,
        "first frame after focal hold commits only arms dwell timer"
    );

    let t_before = t_arm + DWELL - Duration::from_millis(1);
    assert_eq!(
        gov.requeue_when(true, &mut world, min_y, &alias, t_before, 2),
        0
    );
    assert!(world.dirty_sections.is_empty());

    let t1 = t_arm + DWELL;
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t1, 2), 2);
    assert!(world.dirty_sections.contains(&keys[5]));
    assert!(world.dirty_sections.contains(&keys[4]));
    assert_eq!(world.dirty_sections.len(), 2);

    let t2 = t1 + Duration::from_millis(16);
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t2, 2), 2);
    assert!(world.dirty_sections.contains(&keys[3]));
    assert!(world.dirty_sections.contains(&keys[2]));
    assert_eq!(world.dirty_sections.len(), 4);

    let t3 = t2 + Duration::from_millis(16);
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t3, 2), 2);
    assert!(world.dirty_sections.contains(&keys[1]));
    assert!(world.dirty_sections.contains(&keys[0]));
    assert_eq!(world.dirty_sections.len(), 6);

    let t4 = t3 + Duration::from_millis(16);
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t4, 2), 0);
}

/// +-5% dynamic-resolution oscillation, +15% sprint FOV steps, and camera rotation (same
/// eye) for 10 s remesh nothing.
#[test]
fn dynamic_resolution_steps_and_rotation_remesh_nothing() {
    let cols = [(2, 0), (6, 0), (12, 0), (20, 0)];
    let mut world = world_with_columns(&cols);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();
    let eye = [0.0, f64::from(min_y) + 30.0, 0.0];
    let base_focal = 1542.0f32;

    let mut gov = GreedyGovernor::default();
    let base_view = view_at(eye, base_focal);
    gov.set_view(base_view, t0);

    for &(x, z) in &cols {
        let key = (x, 0, z);
        let sv = section_view_aliased(&base_view, key, min_y, &alias, IMAGE_REACH);
        let mut report = up_report(16, 16, false);
        report.committed = predict(&sv, &report);
        gov.record_when(true, key, &report);
    }

    let mut dirtied = 0usize;
    for frame in 1..=600u64 {
        let t = t0 + Duration::from_micros(frame * 16_667);
        let dr = if (frame / 15) % 2 == 0 { 1.05 } else { 0.95 };
        let sprint = if (frame / 90) % 2 == 0 { 1.0 } else { 1.12 };
        let jitter_view = view_at(eye, base_focal * dr * sprint);
        gov.set_view(jitter_view, t);
        dirtied += gov.requeue_when(true, &mut world, min_y, &alias, t, 8);
    }
    assert_eq!(dirtied, 0);
    assert!(world.dirty_sections.is_empty());
}

/// Sections belonging to unloaded columns are forgotten on requeue without dirtying them,
/// even when `budget == 0`.
#[test]
fn unloaded_columns_are_forgotten() {
    let mut world = world_with_columns(&[(12, 0), (12, -1), (12, 1)]);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();
    let eye = [0.0, f64::from(min_y) + 30.0, 0.0];

    let mut gov = GreedyGovernor::default();
    gov.set_view(view_at(eye, 10275.0), t0);
    gov.record_when(true, (12, 0, 0), &up_report(16, 16, true));
    gov.record_when(true, (12, 0, -1), &up_report(16, 16, true));
    gov.record_when(true, (12, 0, 1), &up_report(16, 16, true));
    assert_eq!(gov.entries.len(), 3);

    world.chunks.remove(&(12, -1));
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 0), 0);
    assert_eq!(gov.entries.len(), 2);
    assert!(!gov.entries.contains_key(&(12, 0, -1)));
    assert!(!world.dirty_sections.contains(&(12, 0, -1)));

    world.chunks.remove(&(12, 1));
    gov.requeue_when(true, &mut world, min_y, &alias, t0, 8);
    assert_eq!(gov.entries.len(), 1);
    assert!(gov.entries.contains_key(&(12, 0, 0)));
    assert!(!gov.entries.contains_key(&(12, 0, 1)));
    assert_eq!(gov.scan, vec![(12, 0, 0)]);
    assert!(!world.dirty_sections.contains(&(12, 0, 1)));
}

/// Once `requeue` dirties a section, it stays `awaiting` (never re-dirtied on subsequent
/// frames even after `dirty_sections` is drained) until `record` or `forget` completes.
#[test]
fn awaiting_entry_does_not_requeue_until_record_or_forget() {
    let key = (12, 0, 0);
    let mut world = world_with_columns(&[(12, 0)]);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();
    let eye = [0.0, f64::from(min_y) + 30.0, 0.0];

    let mut gov = GreedyGovernor::default();
    gov.set_view(view_at(eye, 10275.0), t0);
    gov.record_when(true, key, &up_report(16, 16, true));

    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 8), 0);
    let t1 = t0 + DWELL;
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t1, 8), 1);
    assert!(world.dirty_sections.remove(key));

    let t2 = t1 + Duration::from_secs(5);
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t2, 8), 0);
    let t3 = t2 + Duration::from_secs(5);
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t3, 8), 0);
    assert!(world.dirty_sections.is_empty());

    gov.forget(key);
    assert!(gov.entries.is_empty());
}

/// Without opt-in or without a view, the governor is inactive and returns `Legacy`;
/// empty `Legacy` reports before a view arrives are not stored (avoiding a second mesh pass
/// on join), and when opt-in is off it clears any tracked entries.
#[test]
fn inactive_without_opt_in_or_view_gives_legacy_and_keeps_no_entries() {
    let mut world = world_with_columns(&[(12, 0)]);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();
    let key = (12, 0, 0);
    let empty_report = GreedyReport::default();

    let mut gov = GreedyGovernor::default();
    assert!(!gov.has_view());
    assert!(!gov.active_when(true));
    assert_eq!(gov.plan_when(true, key, min_y, &alias), GreedyPlan::Legacy);
    gov.record_when(true, key, &empty_report);
    assert!(gov.entries.is_empty());
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 8), 0);

    gov.set_view(view_at([0.0, f64::from(min_y) + 30.0, 0.0], 1542.0), t0);
    assert!(gov.has_view());
    assert!(gov.active_when(true));
    assert!(matches!(
        gov.plan_when(true, key, min_y, &alias),
        GreedyPlan::Adaptive { prev: 0, .. }
    ));

    // Recording a real yield tracks the section; turning opt-in off clears entries and scan.
    let report = up_report(16, 16, true);
    gov.record_when(true, key, &report);
    assert_eq!(gov.entries.len(), 1);
    assert!(!gov.active_when(false));
    assert_eq!(gov.plan_when(false, key, min_y, &alias), GreedyPlan::Legacy);
    assert_eq!(gov.requeue_when(false, &mut world, min_y, &alias, t0, 8), 0);
    assert!(gov.entries.is_empty());
    assert!(gov.scan.is_empty());
    gov.record_when(false, key, &report);
    assert!(gov.entries.is_empty());
    assert!(gov.scan.is_empty());
}

/// Distant jobs (`distant` or `flat_light`) with `merge_distant` keep `GreedyPlan::Legacy`,
/// while near jobs receive `GreedyPlan::Adaptive`.
#[test]
fn distant_jobs_keep_legacy() {
    let mut cols = Vec::new();
    for z in -1..=1 {
        for x in -1..=1 {
            cols.push((x, z));
        }
    }
    let world = world_with_columns(&cols);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();

    let mut gov = GreedyGovernor::default();
    gov.set_view(view_at([0.0, f64::from(min_y) + 30.0, 0.0], 1542.0), t0);

    let mut batch = vec![
        make_mesh_job(&world, (0, 0, 0), false, false, true),
        make_mesh_job(&world, (0, 1, 0), true, false, true),
        make_mesh_job(&world, (0, 2, 0), false, true, true),
    ];
    assign_batch_plans(&gov, true, &alias, min_y, &mut batch);

    let Job::Mesh(.., ref near_settings) = batch[0].job else {
        panic!("expected near mesh job");
    };
    let Job::Mesh(.., ref distant_settings) = batch[1].job else {
        panic!("expected distant mesh job");
    };
    let Job::Mesh(.., ref flat_settings) = batch[2].job else {
        panic!("expected flat_light mesh job");
    };
    assert_eq!(
        near_settings.greedy,
        gov.plan_when(true, (0, 0, 0), min_y, &alias)
    );
    assert!(matches!(near_settings.greedy, GreedyPlan::Adaptive { .. }));
    assert_eq!(distant_settings.greedy, GreedyPlan::Legacy);
    assert_eq!(flat_settings.greedy, GreedyPlan::Legacy);

    assign_batch_plans(&gov, false, &alias, min_y, &mut batch);
    let Job::Mesh(.., ref near_disabled) = batch[0].job else {
        panic!("expected near mesh job");
    };
    let Job::Mesh(.., ref distant_disabled) = batch[1].job else {
        panic!("expected distant mesh job");
    };
    let Job::Mesh(.., ref flat_disabled) = batch[2].job else {
        panic!("expected flat_light mesh job");
    };
    assert_eq!(near_disabled.greedy, GreedyPlan::Legacy);
    assert_eq!(distant_disabled.greedy, GreedyPlan::Legacy);
    assert_eq!(flat_disabled.greedy, GreedyPlan::Legacy);
}

#[test]
fn requeue_budget_respects_room_backlog_and_worker_time() {
    let dt = Duration::from_micros(16_667);
    let mut gov = GreedyGovernor::default();
    assert_eq!(gov.requeue_budget_with(0, 0, 4, None, dt), 0);
    assert_eq!(gov.requeue_budget_with(64, 65, 4, None, dt), 0);
    assert_eq!(gov.requeue_budget_with(4, 64, 4, None, dt), 1);
    assert_eq!(gov.requeue_budget_with(128, 0, 4, Some(200_000), dt), 8);
    assert_eq!(gov.requeue_budget_with(128, 0, 2, Some(2_000_000), dt), 2);
    assert_eq!(gov.requeue_budget_with(16, 0, 4, Some(100_000), dt), 2);
}

#[test]
fn requeue_budget_carries_bounded_credit_above_frame_time_budget() {
    let dt = Duration::from_millis(16);
    let mut gov = GreedyGovernor::default();
    assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000), dt), 0);
    assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000), dt), 1);
    assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000), dt), 1);
    assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000), dt), 0);

    assert_eq!(gov.requeue_budget_with(0, 0, 1, Some(3_000_000), dt), 0);
    assert_eq!(gov.requeue_budget_with(64, 65, 1, Some(3_000_000), dt), 0);
    assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000), dt), 0);
    assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000), dt), 1);
}

/// 1 second at 60 fps and 1 second at 240 fps admit the same total remesh budget, both when
/// rate-limited (fast jobs) and when worker-time-limited (slower jobs).
#[test]
fn requeue_budget_is_invariant_across_60_and_240_fps() {
    let simulate = |fps: u64, workers: usize, ewma_ns: Option<u64>| -> usize {
        let mut gov = GreedyGovernor::default();
        let t0 = Instant::now();
        let mut total = 0usize;
        for frame in 1..=fps {
            let t = t0 + Duration::from_nanos(frame * 1_000_000_000 / fps);
            total += gov.requeue_budget_at(128, 0, workers, ewma_ns, t);
        }
        total
    };

    // Rate-limited (fast 200 us jobs): ~480 sections/sec at both 60 and 240 fps.
    let rate_60 = simulate(60, 4, Some(200_000));
    let rate_240 = simulate(240, 4, Some(200_000));
    assert!(
        rate_60.abs_diff(rate_240) <= 8,
        "rate-limited 60 fps ({rate_60}) vs 240 fps ({rate_240}) should match within 1 burst"
    );

    // Time-limited (2 ms jobs, 2 workers -> 250 ms/s budget -> ~125 jobs/s at both 60 and 240 fps).
    let time_60 = simulate(60, 2, Some(2_000_000));
    let time_240 = simulate(240, 2, Some(2_000_000));
    assert!(
        time_60.abs_diff(time_240) <= 4,
        "time-limited 60 fps ({time_60}) vs 240 fps ({time_240}) should match"
    );
}

#[test]
fn committed_only_pair_report_stays_tracked_for_re_evaluation() {
    let key = (2, 0, 0);
    let mut world = world_with_columns(&[(2, 0)]);
    let min_y = world.layout().min_y();
    let alias = LevelAlias::NONE;
    let t0 = Instant::now();
    let mut gov = GreedyGovernor::default();

    let pair_only = GreedyReport {
        dirs: [DirYield::default(); 6],
        committed: 1 << 3,
    };
    assert!(pair_only.has_yield());
    gov.record_when(true, key, &pair_only);
    assert!(gov.entries.contains_key(&key));

    gov.set_view(view_at([0.0, f64::from(min_y) + 30.0, 0.0], 1542.0), t0);
    assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 8), 0);
    assert_eq!(
        gov.requeue_when(true, &mut world, min_y, &alias, t0 + DWELL, 8),
        1
    );
    assert!(world.dirty_sections.contains(&key));
}
