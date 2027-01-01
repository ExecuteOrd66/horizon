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
pub(super) const FOCAL_HOLD: Duration = Duration::from_millis(400);

/// How long a predicted mask change must hold before a section is dirtied for remeshing.
pub(super) const DWELL: Duration = Duration::from_millis(400);

/// Minimum interval between `log::debug!` summaries emitted by [`GreedyGovernor::requeue`].
const LOG_INTERVAL: Duration = Duration::from_secs(10);

/// Target policy-triggered remesh rate (sections/second), equivalent to 8/frame at 60 fps and
/// 2/frame at 240 fps so higher frame rates do not multiply remesh work.
const TARGET_REQUEUE_PER_SEC: u64 = 480;

/// Maximum sections admitted in a single update after a slow frame or hitch.
const MAX_REQUEUE_BURST: usize = 8;

/// Upload backlog above which policy remeshes pause so real terrain uploads catch up.
const UPLOAD_BACKLOG_LIMIT: usize = 64;

/// Denominator of elapsed wall time per worker reserved for policy remeshes (`1/8` = 12.5%,
/// matching 2 ms per 16 ms frame at 60 fps and 0.5 ms per 4 ms frame at 240 fps).
const REQUEUE_TIME_SHARE_DEN: u64 = 8;

/// Default step used on the very first budget tick when no prior timestamp exists (60 Hz).
const DEFAULT_BUDGET_STEP: Duration = Duration::from_micros(16_667);

/// Upper clamp on elapsed time fed into a single budget tick so stalls do not cause a burst.
const MAX_BUDGET_STEP: Duration = Duration::from_millis(50);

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
    last_budget_at: Option<Instant>,
    /// Fractional section credit in thousandths of a section, capped at `MAX_REQUEUE_BURST * 1000`.
    section_credit_milli: u64,
    /// Bounded nanosecond carry-over so jobs slower than the per-step time share still make paced
    /// progress instead of stalling at zero.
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
        self.last_budget_at = None;
        self.section_credit_milli = 0;
        self.time_credit_ns = 0;
        self.logged_requeues = 0;
    }

    /// Whether a frame or initial spawn view has been supplied.
    pub fn has_view(&self) -> bool {
        self.view.is_some()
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

    /// Elapsed-time policy remesh budget from current worker admission room, upload backlog,
    /// worker count, EWMA mesh job duration, and elapsed time since the previous tick.
    ///
    /// Both the section rate (`480/s`, i.e. 8/frame at 60 fps and 2/frame at 240 fps) and the
    /// worker time share (`1/8` of elapsed wall time per worker) scale with `dt` so higher frame
    /// rates do not multiply remesh work, while bounded carry-over credits let slow jobs and fast
    /// frames make smooth progress without stalling at zero or bursting after stalls.
    pub(super) fn requeue_budget_with(
        &mut self,
        room: usize,
        upload_backlog: usize,
        workers: usize,
        ewma_mesh_nanos: Option<u64>,
        dt: Duration,
    ) -> usize {
        if room == 0 || upload_backlog > UPLOAD_BACKLOG_LIMIT {
            self.section_credit_milli = 0;
            self.time_credit_ns = 0;
            return 0;
        }
        let dt_ns = dt.min(MAX_BUDGET_STEP).as_nanos() as u64;
        if dt_ns == 0 {
            return 0;
        }
        let by_room = (room / 8).max(1);

        let added_milli = dt_ns.saturating_mul(TARGET_REQUEUE_PER_SEC) / 1_000_000;
        let avail_milli = self.section_credit_milli.saturating_add(added_milli);
        let unclamped_rate = (avail_milli / 1000) as usize;

        let workers_u64 = workers.max(1) as u64;
        let (unclamped_time, avail_ns) = match ewma_mesh_nanos.filter(|&cost| cost > 0) {
            None => (MAX_REQUEUE_BURST, 0u64),
            Some(cost) => {
                let added_ns = (dt_ns / REQUEUE_TIME_SHARE_DEN).saturating_mul(workers_u64);
                let avail_ns = self.time_credit_ns.saturating_add(added_ns);
                ((avail_ns / cost) as usize, avail_ns)
            }
        };

        let admitted = MAX_REQUEUE_BURST
            .min(by_room)
            .min(unclamped_rate)
            .min(unclamped_time);

        self.section_credit_milli = if admitted < unclamped_rate {
            0
        } else {
            avail_milli.saturating_sub((admitted as u64) * 1000)
        };
        self.time_credit_ns = match ewma_mesh_nanos.filter(|&cost| cost > 0) {
            Some(cost) if admitted == unclamped_time => {
                avail_ns.saturating_sub((admitted as u64).saturating_mul(cost))
            }
            _ => 0,
        };
        admitted
    }

    /// Compute elapsed time since the previous budget tick and return this tick's remesh budget.
    pub(super) fn requeue_budget_at(
        &mut self,
        room: usize,
        upload_backlog: usize,
        workers: usize,
        ewma_mesh_nanos: Option<u64>,
        now: Instant,
    ) -> usize {
        let dt = self
            .last_budget_at
            .replace(now)
            .map_or(DEFAULT_BUDGET_STEP, |prev| {
                now.saturating_duration_since(prev)
            });
        self.requeue_budget_with(room, upload_backlog, workers, ewma_mesh_nanos, dt)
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
        now: Instant,
    ) -> usize {
        self.greedy
            .requeue_budget_at(room, upload_backlog, workers, job_stats::ewma_nanos(5), now)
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
