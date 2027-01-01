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
    DirYield, GreedyPlan, GreedyReport, GreedyView, SectionView, adaptive_enabled, net_benefit,
    predict, section_view_aliased,
};
use crate::world::World;

use super::{IMAGE_REACH, Job, Queued, Streaming, job_stats};

/// Maximum tracked sections scanned round-robin per frame in [`GreedyGovernor::requeue`].
const SCAN_PER_FRAME: usize = 2048;

/// How long a new `focal_px` outside the held deadband must stay steady before `held_focal` jumps
/// straight to it (eliminating intermediate-scale gliding during zoom transitions).
pub(super) const FOCAL_HOLD: Duration = Duration::from_millis(400);

/// How long a predicted mask change must hold before a section is dirtied for remeshing.
pub(super) const DWELL: Duration = Duration::from_millis(400);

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

pub(super) struct Entry {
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
    pub(super) entries: FxHashMap<(i32, i32, i32), Entry>,
    pub(super) scan: Vec<(i32, i32, i32)>,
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

    /// Record a finished near section mesh. While `view` is still `None` during load-screen
    /// meshing, `Legacy` skips yield reporting so non-empty sections are recorded with a
    /// placeholder all-directions mask and paced through [`Self::requeue`] once a view arrives.
    pub fn record_mesh(&mut self, key: (i32, i32, i32), report: &GreedyReport, has_solid: bool) {
        self.record_mesh_when(Self::policy_enabled(), key, report, has_solid);
    }

    pub(crate) fn record_mesh_when(
        &mut self,
        enabled: bool,
        key: (i32, i32, i32),
        report: &GreedyReport,
        has_solid: bool,
    ) {
        if enabled && self.view.is_none() && !report.has_yield() && has_solid {
            let pre_view = GreedyReport {
                dirs: [DirYield::default(); 6],
                committed: 0x3F,
            };
            self.record_when(true, key, &pre_view);
            return;
        }
        self.record_when(enabled, key, report);
    }

    /// Record a finished near section's greedy yield, or remove it if it has no mergeable faces
    /// or adaptive greedy meshing is disabled.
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
/// (`(distant || flat_light) && merge_distant`) keep [`GreedyPlan::Legacy`]; near jobs query
/// `governor`.
pub(super) fn assign_batch_plans(
    governor: &GreedyGovernor,
    enabled: bool,
    alias: &LevelAlias,
    min_y: i32,
    batch: &mut [Queued],
) {
    for queued in batch {
        if let Job::Mesh(x, sy, z, .., settings) = &mut queued.job {
            settings.greedy = if (settings.distant || settings.flat_light) && settings.merge_distant
            {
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
