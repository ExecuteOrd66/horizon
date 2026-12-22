//! Permanent finding code catalog (`HW1001`–`HW1801`) with Cortex-A53/A55 vs desktop rationale,
//! remediation patterns, and before/after Rust examples.

use crate::schema::{Remediation, Severity};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleDoc {
    pub code: &'static str,
    pub title_id: &'static str,
    pub title: &'static str,
    pub default_severity: Severity,
    pub summary: &'static str,
    pub arm_vs_desktop: &'static str,
    pub pattern: &'static str,
    pub doc: &'static str,
    pub snippet_id: &'static str,
    pub before: &'static str,
    pub after: &'static str,
}

impl RuleDoc {
    pub fn remediation(&self) -> Remediation {
        Remediation {
            pattern: self.pattern.into(),
            doc: self.doc.into(),
            snippet_id: self.snippet_id.into(),
        }
    }
}

macro_rules! rules_table {
    ($($code:literal => $sev:ident, $tid:literal, $title:literal, $pat:literal, $doc:literal, $snip:literal | $sum:literal | $arm:literal | $bef:literal | $aft:literal;)*) => {
        &[$(RuleDoc {
            code: $code, title_id: $tid, title: $title, default_severity: Severity::$sev,
            summary: $sum, arm_vs_desktop: $arm, pattern: $pat, doc: $doc, snippet_id: $snip,
            before: $bef, after: $aft,
        }),*]
    };
}

pub const RULES: &[RuleDoc] = rules_table! {
    "HW1001" => Notice, "alloc_in_hot_hook", "Heap allocation reachable from a hot hook", "reuse_scratch_or_stack_buffer", "docs/modding/src/how-to/performance.md#scratch-buffers", "rs:stack_array_or_scratch"
        | "An allocator call (`__rust_alloc` / `__rust_realloc` / `__rust_alloc_zeroed`) is reachable from a per-tick, per-entity, per-block-entity, or per-frame hook."
        | "Out-of-order desktops hide allocator metadata walks with deep ROBs and large L2/L3 caches, whereas in-order Cortex-A53/A55 cores stall 300–600+ cycles per allocation and quickly burn the 38.46 ms tick ceiling across 200+ block entities."
        | "fn block_entity_tick(&mut self, ev: &mut Event) {\n    let mut scratch = Vec::new();\n    scratch.push(ev.pos);\n}"
        | "fn block_entity_tick(&mut self, ev: &mut Event) {\n    let mut scratch = [BlockPos::ZERO; 8];\n    scratch[0] = ev.pos;\n}";
    "HW1002" => Warn, "alloc_in_loop_hot_hook", "Heap allocation inside a loop in a hot hook", "hoist_scratch_buffer", "docs/modding/src/how-to/performance.md#scratch-buffers", "rs:scratch_vec_clear"
        | "An allocator call sits inside a loop reachable from a hot hook, multiplying allocator overhead by both loop trip count and per-tick call count."
        | "Even a 16-iteration loop across 200 ticking block entities produces 3,200 allocations per tick — over 1.2M cycles (~0.8 ms+) on Cortex-A55 before any gameplay work."
        | "for pos in neighbors {\n    let key = format!(\"slot_{pos}\");\n    process(&key);\n}"
        | "self.scratch_buf.clear();\nfor pos in neighbors {\n    self.scratch_buf.clear();\n    use std::fmt::Write;\n    let _ = write!(&mut self.scratch_buf, \"slot_{pos}\");\n    process(&self.scratch_buf);\n}";
    "HW1101" => Warn, "host_call_in_loop", "Host boundary call inside a loop in a hot hook", "batch_or_hoist_host_calls", "docs/modding/src/how-to/performance.md#host-calls", "rs:hoist_host_query"
        | "A WASM-to-host import call runs inside a loop in a hot hook. Each crossing pays trampoline, wire encode/decode, and host query latency."
        | "Host crossings serialize on in-order ARM (~480+ cycles fixed overhead plus world query misses); batching or hoisting queries outside loops reduces both ARM WCET and desktop frame jitter."
        | "for slot in 0..27 {\n    if host.block_state(pos) == target { /* ... */ }\n}"
        | "let state = host.block_state(pos);\nif state == target {\n    for slot in 0..27 { /* ... */ }\n}";
    "HW1102" => Notice, "repeated_host_query", "Repeated identical host query in one hot hook", "cache_host_query_in_local", "docs/modding/src/how-to/performance.md#host-calls", "rs:cache_local_query"
        | "The same host import is invoked 3 or more times in one hot function, suggesting an easily cacheable lookup."
        | "Eliminating redundant boundary crossings cuts fixed trampoline cycles linearly on Cortex-A53/A55 and lowers wire traffic on desktop."
        | "if host.day_time() > 1000 && host.day_time() < 12000 && host.day_time() % 20 == 0 {}"
        | "let t = host.day_time();\nif t > 1000 && t < 12000 && t % 20 == 0 {}";
    "HW1201" => Warn, "data_or_asset_read_on_tick", "Data or asset lookup reachable from a hot hook (agent rule 8)", "cache_in_reload_hook", "docs/modding/src/how-to/performance.md#reload-caching", "rs:reload_cache"
        | "Resource, recipe, tag, or registry data reads appear reachable from a non-reload hot hook instead of being cached once per reload."
        | "Parsing or scanning data packs on the tick causes multi-millisecond tail spikes on both ARM and desktop CPUs. Load once in a reload hook and index by numeric ID."
        | "fn server_tick_post(&mut self, host: &mut Host) {\n    let cfg = host.read_data(\"my_mod:rates.json\");\n}"
        | "fn add_server_reload_listeners(&mut self, host: &mut ReloadHost) {\n    self.rates = parse_rates(host.read_data(\"my_mod:rates.json\"));\n}";
    "HW1301" => Warn, "blocking_io_or_sleep_in_hook", "Blocking I/O, sleep, or contended mutex inside a hot hook", "offload_to_reload_or_async_api", "docs/modding/src/how-to/performance.md#no-blocking-io", "rs:no_blocking_io"
        | "Detected `std::fs`, `std::net`, `std::thread::sleep`, or blocking network/disk calls in a hot hook. Blocking on the server tick or render thread stalls the entire tick/frame."
        | "A single synchronous disk flush or sleep stalls every player regardless of CPU speed and immediately breaches the 38.46 ms tick / 12.82 ms frame budget."
        | "fn server_tick_post(&mut self, _ev: &mut Event) {\n    let _ = std::fs::read_to_string(\"config.toml\");\n}"
        | "// Load once during startup/reload and reuse parsed state in memory.";
    "HW1302" => Warn, "adhoc_thread_or_pool_spawn", "Ad-hoc OS thread or private thread pool creation in mod code", "avoid_adhoc_threads", "docs/modding/src/how-to/performance.md#thread-hygiene", "rs:no_adhoc_threads"
        | "Spawning OS threads (`std::thread::spawn`) or private `rayon::ThreadPoolBuilder` pools oversubscribes cores, fragments L3 cache on desktop CPUs, and adds preemption jitter on 1–4 core ARM."
        | "Extra threads evict hot working sets on desktop CPUs (Zen 2 dual-CCX / Zen 5 V-Cache) and cause severe context-switch stalls on entry-level ARM."
        | "std::thread::spawn(move || heavy_work());"
        | "// Keep per-tick work bounded and synchronous, or use Horizon's host async APIs.";
    "HW1401" => Notice, "nested_unbounded_loop", "Deeply nested or unbounded-looking loop in a hot hook", "bound_work_per_tick", "docs/modding/src/how-to/performance.md#bounded-loops", "rs:bounded_cursor_scan"
        | "Detected loop nesting depth >= 2 in a hot hook. Unbounded quadratic/cubic scans scale poorly under dense entity or block-entity loads."
        | "In-order Cortex-A53/A55 cores cannot overlap outer-loop cache misses with inner-loop compute; cap per-tick work or maintain an incremental spatial index."
        | "for x in -16..=16 { for y in -16..=16 { for z in -16..=16 { check(x, y, z); } } }"
        | "// Scan a fixed slice per tick (e.g. 16 cells/tick) using a persisted cursor.";
    "HW1501" => Notice, "asm_or_wasm_loop_stall", "High-latency microarchitectural stall inside a hot loop", "replace_div_or_libm_with_shift_mul", "docs/modding/src/how-to/performance.md#loop-stalls", "rs:fixed_point_mul_shift"
        | "Detected an integer divide (`div`/`idiv`/`udiv`/`sdiv`), `libm` rounding call (`floor`/`ceil`/`round`/`trunc`), atomic RMW (`lock`/LSE), masked move (`vmaskmovps`), or in-loop `vzeroupper` inside a hot loop."
        | "Hardware integer division costs 12–30+ cycles per iteration on Cortex-A53/A55 and saturates the divider unit on Zen 2 (`znver2`) and Skylake; `libm` calls flush volatile registers every iteration."
        | "for x in items { sum += x / 10; }"
        | "// Multiply-shift reciprocal (or hoist divisor outside the loop):\nfor x in items { sum += (u64::from(x) * 0xCCCD) >> 19; }";
    "HW1601" => Info, "scalar_float_loop_simd_candidate", "Scalar floating-point loop over array data (vectorization opportunity)", "structure_as_soa_batch", "docs/modding/src/how-to/performance.md#data-layout", "rs:soa_batch_loop"
        | "A hot loop performs 4 or more scalar `f32` operations per iteration without SIMD instructions."
        | "Restructuring data into contiguous arrays (SoA) allows LLVM/Cranelift to schedule tighter load/ALU streams on both NEON and AVX2."
        | "for e in &mut entries { e.val = e.a * e.b + e.c; }"
        | "for ((val, &a), (&b, &c)) in vals.iter_mut().zip(as_).zip(bs.iter().zip(cs)) {\n    *val = a * b + c;\n}";
    "HW1701" => Notice, "missing_unchanged_reply_lever", "Per-tick block entity hook never uses `BlockEntityTickReply::Unchanged`", "return_unchanged_when_idle", "docs/modding/src/how-to/performance.md#unchanged-reply", "rs:block_entity_unchanged"
        | "`block_entity_tick` defaults to `Changed`, which re-encodes the NBT/item snapshot, dirties the chunk, and notifies comparators on every tick even when nothing changed."
        | "Setting `*event.reply = BlockEntityTickReply::Unchanged` on idle ticks eliminates wire marshaling and chunk dirtying across hundreds of idle machines on both ARM and desktop."
        | "fn block_entity_tick(&mut self, event: &mut BlockEntityTickEvent, _host: &mut Host) {\n    if !is_active(event) { return; }\n}"
        | "fn block_entity_tick(&mut self, event: &mut BlockEntityTickEvent, _host: &mut Host) {\n    if !is_active(event) {\n        *event.reply = BlockEntityTickReply::Unchanged;\n        return;\n    }\n}";
    "HW1801" => Warn, "estimated_tick_share_exceeds_threshold", "Estimated per-tick WCET share exceeds advisory threshold on Cortex-A55", "reduce_per_call_cost_or_cadence", "docs/modding/src/how-to/performance.md#wcet-budgets", "rs:throttle_or_cache_hot_hook"
        | "The hook's high-band per-tick estimate exceeds 2.5% (notice) or 10% (warn) of the entry-level ARM Cortex-A55 domain budget (38.46 ms server tick / 12.82 ms client frame)."
        | "Static estimates are bands, not points — confirm with `cargo horizon-mod wcet` and `/modprofile report` on realistic world state, and override unrealistic default call counts via `[package.metadata.horizon.wcet]` in `Cargo.toml`."
        | "// Running expensive scan on every tick for every block entity"
        | "// Gate expensive maintenance on a staggered tick interval or cache results:\nif (tick_count + pos_hash) % 20 != 0 {\n    *event.reply = BlockEntityTickReply::Unchanged;\n    return;\n}";
};

pub fn explain(code: &str) -> Option<&'static RuleDoc> {
    let q = code.trim();
    RULES.iter().find(|r| r.code.eq_ignore_ascii_case(q))
}
