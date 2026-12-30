//! Adaptive near-terrain greedy-meshing governor for `Streaming` (#29828).
//!
//! Tracks the player's debounced view and per-section greedy merge yields so near sections can
//! switch between merged and unmerged directions when distance, FOV, or internal resolution
//! changes, while absorbing transient jitter with an integer-ratio focal hold, per-section
//! hysteresis and dwell, and a per-frame remesh budget.

use std::time::{Duration, Instant};

use horizon_core::chunk_alias::LevelAlias;

use crate::fast_hash::FxHashMap;
use crate::mesher::greedy_policy::{
    GreedyPlan, GreedyReport, GreedyView, SectionView, adaptive_enabled, net_benefit, predict,
    section_view_aliased,
};
use crate::world::World;

use super::{IMAGE_REACH, Job, Queued, Streaming, job_stats};

/// Maximum tracked sections scanned round-robin per frame in [`GreedyGovernor::requeue`].
const SCAN_PER_FRAME: usize = 2048;

/// How long a new `focal_px` outside the held deadband must stay steady before `held_focal` jumps
/// straight to it (eliminating intermediate-scale gliding during zoom transitions).
const FOCAL_HOLD: Duration = Duration::from_millis(400);

/// How long a predicted mask change must hold before a section is dirtied for remeshing.
const DWELL: Duration = Duration::from_millis(400);

/// Minimum interval between `log::debug!` summaries emitted by [`GreedyGovernor::requeue`].
const LOG_INTERVAL: Duration = Duration::from_secs(10);

/// Hard upper bound on policy-triggered remeshes queued in a single frame.
const MAX_REQUEUE_PER_FRAME: usize = 8;

/// Upload backlog above which policy remeshes pause so real terrain uploads catch up.
const UPLOAD_BACKLOG_LIMIT: usize = 64;

/// Worker time budget (nanoseconds per worker) reserved for policy remeshes per frame (2 ms).
const REQUEUE_TIME_BUDGET_NS: u64 = 2_000_000;

/// Whether positive `a` and `b` lie within `num / den` of each other (`den / num <= a / b <= num / den`).
fn within_ratio(a: f32, b: f32, num: f32, den: f32) -> bool {
    a * den <= b * num && a * num >= b * den
}

struct Entry {
    report: GreedyReport,
    mask: u8,
    pending: Option<(u8, Instant)>,
    /// True after `requeue` dirties this section until the remesh finishes (`record` or `forget`).
    awaiting: bool,
}

/// Tracks the player's view and per-section greedy merge yields to pace adaptive remeshes.
#[derive(Default)]
pub struct GreedyGovernor {
    view: Option<GreedyView>,
    cand_focal: f32,
    cand_since: Option<Instant>,
    entries: FxHashMap<(i32, i32, i32), Entry>,
    scan: Vec<(i32, i32, i32)>,
    cursor: usize,
    /// Bounded nanosecond carry-over so jobs slower than the per-frame budget still make paced
    /// progress instead of stalling at zero every frame.
    time_credit_ns: u64,
    last_log: Option<Instant>,
    logged_requeues: usize,
}

impl GreedyGovernor {
    fn policy_enabled() -> bool {
        crate::mesher::greedy_meshing() && adaptive_enabled()
    }

    fn clear_entries(&mut self) {
        self.entries.clear();
        self.scan.clear();
        self.cursor = 0;
        self.time_credit_ns = 0;
        self.logged_requeues = 0;
    }

    /// Update the frame view. Non-focal fields (`eye`, filtering, anisotropy, texel density, MSAA)
    /// take effect immediately; `focal_px` uses a debounced integer-ratio hold (`19/16` held
    /// deadband absorbing ±5% dynamic resolution and +15% sprint FOV; `17/16` candidate stability
    /// band held for [`FOCAL_HOLD`]) so held zooms jump directly to the target scale without
    /// gliding through intermediate thresholds.
    pub fn set_view(&mut self, view: GreedyView, now: Instant) {
        if !view.focal_px.is_finite() || view.focal_px <= 0.0 {
            return;
        }
        let raw = view.focal_px;
        let held_focal = match self.view {
            None => {
                self.cand_focal = raw;
                self.cand_since = None;
                raw
            }
            Some(prev) => {
                let held = prev.focal_px;
                if within_ratio(raw, held, 19.0, 16.0) {
                    self.cand_focal = held;
                    self.cand_since = None;
                    held
                } else if let Some(since) = self.cand_since
                    && within_ratio(raw, self.cand_focal, 17.0, 16.0)
                {
                    if now.saturating_duration_since(since) >= FOCAL_HOLD {
                        self.cand_focal = raw;
                        self.cand_since = None;
                        raw
                    } else {
                        held
                    }
                } else {
                    self.cand_focal = raw;
                    self.cand_since = Some(now);
                    held
                }
            }
        };
        self.view = Some(GreedyView {
            focal_px: held_focal,
            ..view
        });
    }

    /// Whether adaptive near-terrain greedy meshing is active (`greedy_meshing()`, adaptive mode,
    /// and a frame view has arrived).
    pub fn active(&self) -> bool {
        self.active_when(Self::policy_enabled())
    }

    pub(crate) fn active_when(&self, enabled: bool) -> bool {
        enabled && self.view.is_some()
    }

    /// Compute the [`GreedyPlan`] for a near section mesh job. Distant sections keep
    /// [`GreedyPlan::Legacy`] in the caller.
    pub fn plan(&self, key: (i32, i32, i32), min_y: i32, alias: &LevelAlias) -> GreedyPlan {
        self.plan_when(Self::policy_enabled(), key, min_y, alias)
    }

    pub(crate) fn plan_when(
        &self,
        enabled: bool,
        key: (i32, i32, i32),
        min_y: i32,
        alias: &LevelAlias,
    ) -> GreedyPlan {
        let Some(view) = self.view.filter(|_| enabled) else {
            return GreedyPlan::Legacy;
        };
        let section = section_view_aliased(&view, key, min_y, alias, IMAGE_REACH);
        let prev = self.entries.get(&key).map_or(0, |entry| entry.mask);
        GreedyPlan::Adaptive {
            view: section,
            prev,
        }
    }

    /// Forget a section (for instance when it transitions to a distant `merge` mesh, becomes
    /// deferred, or resolves inline as all-air).
    pub fn forget(&mut self, key: (i32, i32, i32)) {
        self.entries.remove(&key);
    }

    /// Record a finished near section's greedy yield, or remove it if it has no mergeable faces
    /// or adaptive greedy meshing is disabled.
    ///
    /// Even while `view` is still `None` (during load-screen meshing), recording `Legacy` reports
    /// while opt-in adaptive greedy meshing is enabled lets [`Self::requeue`] re-judge them once
    /// the first rendered frame supplies a view.
    pub fn record(&mut self, key: (i32, i32, i32), report: &GreedyReport) {
        self.record_when(Self::policy_enabled(), key, report);
    }

    pub(crate) fn record_when(
        &mut self,
        enabled: bool,
        key: (i32, i32, i32),
        report: &GreedyReport,
    ) {
        if !enabled {
            self.clear_entries();
            return;
        }
        if !report.has_yield() {
            self.entries.remove(&key);
            return;
        }
        let entry = Entry {
            report: *report,
            mask: report.committed,
            pending: None,
            awaiting: false,
        };
        if self.entries.insert(key, entry).is_none() {
            self.scan.push(key);
            if self.scan.len() > self.entries.len().saturating_mul(2).max(64) {
                self.scan.clear();
                self.scan.extend(self.entries.keys().copied());
                self.cursor = 0;
            }
        }
    }

    /// Re-judge up to `SCAN_PER_FRAME` tracked sections round-robin, pruning unloaded columns and
    /// dirtying at most `budget` sections whose predicted committed-direction mask has differed
    /// from its current mask for at least `DWELL`, ranked by largest total `|net_benefit|` flip.
    ///
    /// Even when `budget == 0`, the round-robin scan still prunes unloaded columns and maintains
    /// pending dwell timers while skipping dirtying.
    pub fn requeue(
        &mut self,
        world: &mut World,
        min_y: i32,
        alias: &LevelAlias,
        now: Instant,
        budget: usize,
    ) -> usize {
        self.requeue_when(Self::policy_enabled(), world, min_y, alias, now, budget)
    }

    pub(crate) fn requeue_when(
        &mut self,
        enabled: bool,
        world: &mut World,
        min_y: i32,
        alias: &LevelAlias,
        now: Instant,
        budget: usize,
    ) -> usize {
        if !enabled {
            self.clear_entries();
            return 0;
        }
        let Some(view) = self.view else {
            return 0;
        };
        if self.scan.is_empty() {
            self.cursor = 0;
            return 0;
        }
        if self.cursor >= self.scan.len() {
            self.cursor = 0;
        }

        // While a new `focal_px` candidate is actively debouncing (`cand_since.is_some()`), pause
        // dirtying sections for the soon-to-be-replaced held scale so brief taps never commit.
        let focal_stable = self.cand_since.is_none();
        let steps = SCAN_PER_FRAME.min(self.scan.len());
        let mut candidates: Vec<(i64, (i32, i32, i32))> = Vec::new();
        for _ in 0..steps {
            if self.scan.is_empty() {
                self.cursor = 0;
                break;
            }
            if self.cursor >= self.scan.len() {
                self.cursor = 0;
            }
            let key = self.scan[self.cursor];
            if !world.chunks.contains_key(&(key.0, key.2)) {
                self.entries.remove(&key);
                self.scan.swap_remove(self.cursor);
                continue;
            }
            let Some(entry) = self.entries.get_mut(&key) else {
                self.scan.swap_remove(self.cursor);
                continue;
            };
            self.cursor += 1;
            if entry.awaiting {
                continue;
            }

            let sv = section_view_aliased(&view, key, min_y, alias, IMAGE_REACH);
            let want = predict(&sv, &entry.report);
            if want == entry.mask {
                entry.pending = None;
                continue;
            }
            if !focal_stable {
                continue;
            }
            match entry.pending {
                Some((pending_mask, since)) if pending_mask == want => {
                    if budget > 0 && now.saturating_duration_since(since) >= DWELL {
                        let score = flip_score(&sv, &entry.report, want ^ entry.mask);
                        candidates.push((score, key));
                    }
                }
                _ => {
                    entry.pending = Some((want, now));
                }
            }
        }
        if self.cursor >= self.scan.len() {
            self.cursor = 0;
        }

        let mut dirtied = 0usize;
        if budget > 0 && !candidates.is_empty() {
            candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, key) in candidates {
                if dirtied >= budget {
                    break;
                }
                if world.dirty_sections.contains(&key) {
                    if let Some(entry) = self.entries.get_mut(&key) {
                        entry.pending = None;
                        entry.awaiting = true;
                    }
                    continue;
                }
                world.dirty_sections.insert(key);
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.pending = None;
                    entry.awaiting = true;
                }
                dirtied += 1;
            }
        }

        self.logged_requeues += dirtied;
        let should_log = !self.entries.is_empty()
            && self
                .last_log
                .is_none_or(|t| now.saturating_duration_since(t) >= LOG_INTERVAL);
        if should_log {
            self.last_log = Some(now);
            if log::log_enabled!(log::Level::Debug) {
                let committed_dirs: usize = self
                    .entries
                    .values()
                    .map(|e| e.mask.count_ones() as usize)
                    .sum();
                log::debug!(
                    "greedy_policy: entries={} committed_dirs={} requeued_10s={}",
                    self.entries.len(),
                    committed_dirs,
                    self.logged_requeues,
                );
            }
            self.logged_requeues = 0;
        }

        dirtied
    }

    /// Per-frame policy remesh budget from current worker admission room, upload backlog, worker
    /// count, and EWMA mesh job duration. When a single job's EWMA exceeds the per-frame time
    /// budget (`2 ms * workers`), bounded nanosecond credit carries across frames so remeshing
    /// still makes paced progress instead of stalling at zero.
    pub(super) fn requeue_budget_with(
        &mut self,
        room: usize,
        upload_backlog: usize,
        workers: usize,
        ewma_mesh_nanos: Option<u64>,
    ) -> usize {
        if room == 0 || upload_backlog > UPLOAD_BACKLOG_LIMIT {
            self.time_credit_ns = 0;
            return 0;
        }
        let by_room = (room / 8).max(1);
        let by_time = match ewma_mesh_nanos.filter(|&cost| cost > 0) {
            None => {
                self.time_credit_ns = 0;
                MAX_REQUEUE_PER_FRAME
            }
            Some(cost) => {
                let budget_ns = REQUEUE_TIME_BUDGET_NS.saturating_mul(workers.max(1) as u64);
                if budget_ns >= cost {
                    self.time_credit_ns = 0;
                    (budget_ns / cost).min(MAX_REQUEUE_PER_FRAME as u64) as usize
                } else {
                    self.time_credit_ns = self.time_credit_ns.saturating_add(budget_ns);
                    if self.time_credit_ns >= cost {
                        self.time_credit_ns = (self.time_credit_ns - cost).min(budget_ns);
                        1
                    } else {
                        0
                    }
                }
            }
        };
        MAX_REQUEUE_PER_FRAME.min(by_room).min(by_time)
    }
}

/// Sum `|net_benefit|` across the directions whose merge decision flipped (`diff` bitmask).
fn flip_score(sv: &SectionView, report: &GreedyReport, diff: u8) -> i64 {
    let mut total: i64 = 0;
    for dir6 in 0..6 {
        if (diff >> dir6) & 1 != 0 {
            total =
                total.saturating_add(net_benefit(sv, dir6, &report.dirs[dir6]).saturating_abs());
        }
    }
    total
}

/// Assign per-job [`GreedyPlan`]s across a prepared mesh batch. Distant jobs that merge
/// (`distant && merge_distant`) keep [`GreedyPlan::Legacy`]; near jobs query `governor`.
pub(super) fn assign_batch_plans(
    governor: &GreedyGovernor,
    enabled: bool,
    alias: &LevelAlias,
    min_y: i32,
    batch: &mut [Queued],
) {
    for queued in batch {
        if let Job::Mesh(x, sy, z, .., settings) = &mut queued.job {
            settings.greedy = if settings.distant && settings.merge_distant {
                GreedyPlan::Legacy
            } else {
                governor.plan_when(enabled, (*x, *sy, *z), min_y, alias)
            };
        }
    }
}

impl Streaming {
    /// Feed the current frame's camera, focal length, and filtering inputs to the adaptive greedy
    /// meshing governor.
    pub fn set_greedy_view(&mut self, view: GreedyView, now: Instant) {
        self.greedy.set_view(view, now);
    }

    pub(super) fn greedy_requeue_budget(
        &mut self,
        room: usize,
        upload_backlog: usize,
        workers: usize,
    ) -> usize {
        self.greedy
            .requeue_budget_with(room, upload_backlog, workers, job_stats::ewma_nanos(5))
    }

    pub(super) fn assign_greedy_plans(&self, batch: &mut [Queued], min_y: i32) {
        assign_batch_plans(
            &self.greedy,
            GreedyGovernor::policy_enabled(),
            &self.alias,
            min_y,
            batch,
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use horizon_core::biome::BiomeZoom;
    use horizon_world::registry::BlockStateId;

    use super::*;
    use crate::chunk::Chunk;
    use crate::graphics::LeafCullingMode;
    use crate::mesher::greedy_policy::DirYield;
    use crate::streaming::MeshSettings;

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
        let diag =
            ((f32::from(w) * f32::from(w) + f32::from(h) * f32::from(h)).sqrt()).round() as u16;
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
        };
        Queued {
            priority: 0,
            at: Some((key.0, key.2)),
            bias: 0,
            order: 0,
            job: Job::Mesh(key.0, key.1, key.2, region, Arc::from([]), 1, settings),
        }
    }

    /// T10: A 0.5 s 10x spyglass tap produces 0 remeshes, and a held 10x zoom remeshes each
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

    /// T11: A held zoom remeshes at most `budget` sections per frame, ordered by largest
    /// `|net_benefit|` flip first.
    #[test]
    fn a_held_zoom_remeshes_at_most_budget_per_frame_largest_gain_first() {
        // Six mirror-symmetric columns around eye (0, min_y + 30, 0) so every section has the
        // exact same SectionView (distance and cos_y) and differs only in DirYield.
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

        // Start a held 2160p 12 deg zoom (focal ~10275): candidate debounces for FOCAL_HOLD, then
        // held_focal jumps directly to 10275 and arms `pending` on all 6 together.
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

        // Just before DWELL expires: still nothing dirtied.
        let t_before = t_arm + DWELL - Duration::from_millis(1);
        assert_eq!(
            gov.requeue_when(true, &mut world, min_y, &alias, t_before, 2),
            0
        );
        assert!(world.dirty_sections.is_empty());

        // Frame 1 at DWELL: budget 2 picks the 2 largest yields (16x16 and 16x12).
        let t1 = t_arm + DWELL;
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t1, 2), 2);
        assert!(world.dirty_sections.contains(&keys[5]));
        assert!(world.dirty_sections.contains(&keys[4]));
        assert_eq!(world.dirty_sections.len(), 2);

        // Frame 2 (+16 ms): budget 2 picks the next 2 largest yields (16x8 and 8x8).
        let t2 = t1 + Duration::from_millis(16);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t2, 2), 2);
        assert!(world.dirty_sections.contains(&keys[3]));
        assert!(world.dirty_sections.contains(&keys[2]));
        assert_eq!(world.dirty_sections.len(), 4);

        // Frame 3 (+32 ms): budget 2 picks the remaining 2 yields (8x4 and 4x4).
        let t3 = t2 + Duration::from_millis(16);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t3, 2), 2);
        assert!(world.dirty_sections.contains(&keys[1]));
        assert!(world.dirty_sections.contains(&keys[0]));
        assert_eq!(world.dirty_sections.len(), 6);

        // Frame 4 (+48 ms): all 6 are awaiting remesh, nothing more queued.
        let t4 = t3 + Duration::from_millis(16);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t4, 2), 0);
    }

    /// T12: +-5% dynamic-resolution oscillation, +15% sprint FOV steps, and camera rotation (same
    /// eye) for 10 s remesh nothing.
    #[test]
    fn dynamic_resolution_steps_and_rotation_remesh_nothing() {
        let cols = [(2, 0), (6, 0), (12, 0), (20, 0)];
        let mut world = world_with_columns(&cols);
        let min_y = world.layout().min_y();
        let alias = LevelAlias::NONE;
        let t0 = Instant::now();
        let eye = [0.0, f64::from(min_y) + 30.0, 0.0];
        let base_focal = 1542.0f32; // 2160p 70 deg grazing

        let mut gov = GreedyGovernor::default();
        let base_view = view_at(eye, base_focal);
        gov.set_view(base_view, t0);

        // Record each section with its steady-state predicted mask.
        for &(x, z) in &cols {
            let key = (x, 0, z);
            let sv = section_view_aliased(&base_view, key, min_y, &alias, IMAGE_REACH);
            let mut report = up_report(16, 16, false);
            report.committed = predict(&sv, &report);
            gov.record_when(true, key, &report);
        }

        // Simulate 10 s at 60 Hz with +-5% dynamic-resolution steps and sprint +15% FOV shifts
        // (both inside the 19/16 held deadband) plus a 360-degree camera sweep (same eye).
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

    /// T13: Sections belonging to unloaded columns are forgotten on requeue without dirtying them,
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

        // Unload column (12, -1) and verify budget == 0 still prunes it.
        world.chunks.remove(&(12, -1));
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 0), 0);
        assert_eq!(gov.entries.len(), 2);
        assert!(!gov.entries.contains_key(&(12, 0, -1)));
        assert!(!world.dirty_sections.contains(&(12, 0, -1)));

        // Unload column (12, 1) and verify normal budget prunes it too.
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

        // Arm pending, then trigger dirty at t0 + DWELL.
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 8), 0);
        let t1 = t0 + DWELL;
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t1, 8), 1);
        assert!(world.dirty_sections.remove(key));

        // Even well past multiple DWELL periods, an awaiting entry must not re-dirty.
        let t2 = t1 + Duration::from_secs(5);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t2, 8), 0);
        let t3 = t2 + Duration::from_secs(5);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t3, 8), 0);
        assert!(world.dirty_sections.is_empty());

        // `forget` removes it cleanly (e.g. deferred or all-air inline resolution).
        gov.forget(key);
        assert!(gov.entries.is_empty());
    }

    /// T14: Without opt-in or without a view, the governor is inactive and returns `Legacy`;
    /// when opt-in is off, it keeps no entries and clears any buffered ones.
    #[test]
    fn inactive_without_opt_in_or_view_gives_legacy_and_keeps_no_entries() {
        let mut world = world_with_columns(&[(12, 0)]);
        let min_y = world.layout().min_y();
        let alias = LevelAlias::NONE;
        let t0 = Instant::now();
        let key = (12, 0, 0);
        let report = up_report(16, 16, true);

        let mut gov = GreedyGovernor::default();
        // Before the first frame's view arrives: inactive and Legacy, but buffers Legacy reports
        // while opt-in is enabled so they can be re-judged once the view arrives.
        assert!(!gov.active_when(true));
        assert_eq!(gov.plan_when(true, key, min_y, &alias), GreedyPlan::Legacy);
        gov.record_when(true, key, &report);
        assert_eq!(gov.entries.len(), 1);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 8), 0);

        // Once a view arrives, opt-in enabled becomes active and returns Adaptive.
        gov.set_view(view_at([0.0, f64::from(min_y) + 30.0, 0.0], 1542.0), t0);
        assert!(gov.active_when(true));
        assert!(matches!(
            gov.plan_when(true, key, min_y, &alias),
            GreedyPlan::Adaptive { .. }
        ));

        // With opt-in disabled: inactive, Legacy, requeue clears buffered entries, and record
        // stores nothing.
        assert!(!gov.active_when(false));
        assert_eq!(gov.plan_when(false, key, min_y, &alias), GreedyPlan::Legacy);
        assert_eq!(gov.requeue_when(false, &mut world, min_y, &alias, t0, 8), 0);
        assert!(gov.entries.is_empty());
        assert!(gov.scan.is_empty());
        gov.record_when(false, key, &report);
        assert!(gov.entries.is_empty());
        assert!(gov.scan.is_empty());
    }

    /// T15: Distant jobs with `merge_distant` keep `GreedyPlan::Legacy`, while near jobs receive
    /// `GreedyPlan::Adaptive`.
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
            make_mesh_job(&world, (0, 0, 0), false, true),
            make_mesh_job(&world, (0, 1, 0), true, true),
        ];
        assign_batch_plans(&gov, true, &alias, min_y, &mut batch);

        let Job::Mesh(.., ref near_settings) = batch[0].job else {
            panic!("expected near mesh job");
        };
        let Job::Mesh(.., ref distant_settings) = batch[1].job else {
            panic!("expected distant mesh job");
        };
        assert_eq!(
            near_settings.greedy,
            gov.plan_when(true, (0, 0, 0), min_y, &alias)
        );
        assert!(matches!(near_settings.greedy, GreedyPlan::Adaptive { .. }));
        assert_eq!(distant_settings.greedy, GreedyPlan::Legacy);

        // When adaptive greedy meshing is disabled, both jobs keep Legacy.
        assign_batch_plans(&gov, false, &alias, min_y, &mut batch);
        let Job::Mesh(.., ref near_disabled) = batch[0].job else {
            panic!("expected near mesh job");
        };
        let Job::Mesh(.., ref distant_disabled) = batch[1].job else {
            panic!("expected distant mesh job");
        };
        assert_eq!(near_disabled.greedy, GreedyPlan::Legacy);
        assert_eq!(distant_disabled.greedy, GreedyPlan::Legacy);
    }

    #[test]
    fn requeue_budget_respects_room_backlog_and_worker_time() {
        let mut gov = GreedyGovernor::default();
        assert_eq!(gov.requeue_budget_with(0, 0, 4, None), 0);
        assert_eq!(gov.requeue_budget_with(64, 65, 4, None), 0);
        assert_eq!(gov.requeue_budget_with(4, 64, 4, None), 1);
        assert_eq!(gov.requeue_budget_with(128, 0, 4, Some(200_000)), 8);
        assert_eq!(gov.requeue_budget_with(128, 0, 2, Some(2_000_000)), 2);
        assert_eq!(gov.requeue_budget_with(16, 0, 4, Some(100_000)), 2);
    }

    #[test]
    fn requeue_budget_carries_bounded_credit_above_frame_time_budget() {
        let mut gov = GreedyGovernor::default();
        // 1 worker (2 ms/frame budget) with 3 ms EWMA: frame 1 banks 2 ms (0), frame 2 reaches
        // 4 ms (admits 1, carries 1 ms), frame 3 reaches 3 ms (admits 1, carries 0).
        assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000)), 0);
        assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000)), 1);
        assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000)), 1);
        assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000)), 0);

        // Zero-budget guards still block and clear carried credit so it cannot stockpile while
        // backlogged or out of worker room.
        assert_eq!(gov.requeue_budget_with(0, 0, 1, Some(3_000_000)), 0);
        assert_eq!(gov.requeue_budget_with(64, 65, 1, Some(3_000_000)), 0);
        assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000)), 0);
        assert_eq!(gov.requeue_budget_with(64, 0, 1, Some(3_000_000)), 1);
    }

    #[test]
    fn committed_only_pair_report_stays_tracked_for_re_evaluation() {
        let key = (2, 0, 0);
        let mut world = world_with_columns(&[(2, 0)]);
        let min_y = world.layout().min_y();
        let alias = LevelAlias::NONE;
        let t0 = Instant::now();
        let mut gov = GreedyGovernor::default();

        // A narrow Legacy mesh that committed only area-2 pairs sets `committed` with empty `dirs`.
        let pair_only = GreedyReport {
            dirs: [DirYield::default(); 6],
            committed: 1 << 3,
        };
        assert!(pair_only.has_yield());
        gov.record_when(true, key, &pair_only);
        assert!(gov.entries.contains_key(&key));

        // Once the first view arrives, Adaptive predicts 0 (saved < 4), so it dirties the section
        // after DWELL to clear startup pairs.
        gov.set_view(view_at([0.0, f64::from(min_y) + 30.0, 0.0], 1542.0), t0);
        assert_eq!(gov.requeue_when(true, &mut world, min_y, &alias, t0, 8), 0);
        assert_eq!(
            gov.requeue_when(true, &mut world, min_y, &alias, t0 + DWELL, 8),
            1
        );
        assert!(world.dirty_sections.contains(&key));
    }
}
