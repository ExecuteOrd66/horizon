---
name: mod-performance
description: Analyze and optimize Horizon code mods (native or WASM) using the advisory static timing analysis / worst-case tick timing (WCET) SDK tools (`cargo horizon-mod wcet` and `cargo horizon-mod mcp`, backed by `horizon-timing-analysis-core`). Use when choosing hooks, fixing HW1001–HW1801 findings on per-tick/per-entity/per-block-entity/per-frame hooks, inspecting loop assembly with `llvm-mca`, or verifying changes with `mod_wcet_diff`.
---

# Horizon Mod Performance & Advisory Timing Analysis (WCET)

Use Horizon's advisory static timing analysis — worst-case tick timing / worst-case execution time (WCET) tooling, powered by `horizon-timing-analysis-core` — before finishing any code mod. All results are **advisory only** — they never change exit codes of `build`, `check`, `fits`, `registry`, or packaging, never mutate shipped `.wasm`/`.hmod` artifacts, and never refuse, throttle, or unload a mod at runtime.

Full human-readable reference: `docs/modding/src/how-to/performance.md`.

## 1. The optimization workflow

Follow this loop when writing or optimizing a code mod:

1. **Pick the right hook before writing code (`mod_hook_cadence`):**
   Query `mod_hook_cadence` (or `cargo horizon-mod hooks <text>`) to check a hook's `cadence`, `domain`, `thread`, default workload, and `has_unchanged_lever`. Prefer a `Part` method (Agent Rule 2) or a low-cadence hook (`reload`, `world_open`, `per_event`) over a per-tick scan.
2. **Build (`cargo horizon-mod build` / `build --wasm`):**
   Successful builds print at most a single advisory line when unsuppressed `warn` findings exist (`HORIZON_MOD_ADVISORY=0` silences it).
3. **Analyze (`mod_wcet_analyze` or `cargo horizon-mod wcet --format json --out base.json`):**
   Review `findings`, `hooks`, `loops`, and `domain_rollup`. Estimates are reported as `low`/`typical`/`high` bands (never point guarantees) against:
   - **Server tick:** `38.46 ms` (20 Hz with 1.3× safety headroom; `57,692,308` cycles @ 1.5 GHz / `69,230,769` cycles @ 1.8 GHz on entry-level in-order `cortex-a55`).
   - **Client frame:** `12.82 ms` (60 Hz with 1.3× headroom).
   - **Worldgen worker:** `38.46 ms` (off the server tick thread; rolled up separately).
   - **Targets tracked simultaneously:** `cortex-a55`, `cortex-a53` (in-order ARM baseline) plus `znver2`, `znver4`, `znver5`, `skylake`, `alderlake` (desktop x86-64 non-regression).
4. **Diagnose (`mod_wcet_explain` + `mod_asm_mca`):**
   - Call `mod_wcet_explain` (or `cargo horizon-mod wcet --explain CODE`) for any `HW1xxx` finding.
   - Call `mod_asm_mca` (or `cargo horizon-mod wcet --asm FILE --show-asm`) on emitted assembly for hot loops to inspect `cycles_per_iter`, `ipc`, `bottleneck`, and `HW1501` microarchitectural stalls.
5. **Apply a remediation pattern** from §3 below, or document an explicit suppression in `Cargo.toml` (§4).
6. **Diff (`mod_wcet_diff` or `cargo horizon-mod wcet --baseline base.json --format json`):**
   Confirm `new_findings` is empty, fixed finding IDs appear in `resolved_findings`, and `regressions` shows no ≥ 5% regressions on either Cortex-A55 or desktop x86-64 targets.
7. **Verify live truth (`cargo horizon-mod run` + `/modprofile report`):**
   Static estimates ignore world-dependent cache misses and host-work cascades; confirm real per-tick shares in a live world.

## 2. MCP tools (`cargo horizon-mod mcp`) & CLI equivalents

| MCP tool | CLI equivalent | Purpose |
|---|---|---|
| `mod_hook_cadence` | `cargo horizon-mod hooks <text>` | Look up cadence, domain, thread, default workload, and `Unchanged` lever before coding |
| `mod_wcet_analyze` | `cargo horizon-mod wcet [<path>] --format json` | Static scan + optional `llvm-mca` across CPUs; trims to `budget_tokens` in MCP |
| `mod_wcet_explain` | `cargo horizon-mod wcet --explain CODE` | Rationale, ARM vs desktop impact, and before/after snippet for `HW1001`–`HW1801` |
| `mod_asm_mca` | `cargo horizon-mod wcet --asm FILE --show-asm` | Loop stall scan (`HW1501`) and `llvm-mca` throughput/IPC per CPU |
| `mod_wcet_diff` | `cargo horizon-mod wcet --baseline base.json --format json` | Compare finding IDs and typical per-tick bands against a saved baseline |

## 3. Remediation patterns (keyed by `snippet_id`)

Every code below is gated to hot cadences (`per_tick`, `per_frame`, `per_entity_tick`, `per_block_entity_tick`, `per_random_tick`, `per_chunk_load`, `per_neighbor_update`, `per_block_query`, `per_packet`, `worker`). Startup, reload, and world-open hooks never trigger hot-path findings.

### `rs:stack_array_or_scratch` (`HW1001` — heap allocation in hot hook)

Replace small temporary `Vec`s with fixed stack arrays or a reusable buffer on `self`:

```rust,ignore
// Before
fn block_entity_tick(&mut self, ev: &mut Event) {
    let mut scratch = Vec::new();
    scratch.push(ev.pos);
}

// After
fn block_entity_tick(&mut self, ev: &mut Event) {
    let mut scratch = [BlockPos::ZERO; 8];
    scratch[0] = ev.pos;
}
```

### `rs:scratch_vec_clear` (`HW1002` — heap allocation inside a loop)

Hoist `String`/`Vec` allocations out of the loop and reuse capacity with `.clear()`:

```rust,ignore
// Before
for pos in neighbors {
    let key = format!("slot_{pos}");
    process(&key);
}

// After
use std::fmt::Write;
for pos in neighbors {
    self.scratch_buf.clear();
    let _ = write!(&mut self.scratch_buf, "slot_{pos}");
    process(&self.scratch_buf);
}
```

### `rs:hoist_host_query` (`HW1101` — host boundary call inside a loop)

Hoist loop-invariant host queries out of the loop, batch writes instead of issuing per-element host calls, and prefer `Part` methods for per-block/per-entity behavior:

```rust,ignore
// Before
for slot in 0..27 {
    if host.block_state(pos) == target { /* ... */ }
}

// After
let state = host.block_state(pos);
if state == target {
    for slot in 0..27 { /* ... */ }
}
```

### `rs:cache_local_query` (`HW1102` — repeated identical host query)

Bind repeated identical queries in a hook to a local variable once:

```rust,ignore
// Before
if host.day_time() > 1000 && host.day_time() < 12000 && host.day_time() % 20 == 0 {}

// After
let t = host.day_time();
if t > 1000 && t < 12000 && t % 20 == 0 {}
```

### `rs:reload_cache` (`HW1201` — data or asset read on the tick, Agent Rule 8)

Parse data packs, recipes, tags, and config tables once during reload (`add_server_reload_listeners` / `tags_updated`) and index by numeric ID on the tick:

```rust,ignore
// Before
fn server_tick_post(&mut self, host: &mut Host) {
    let cfg = host.read_data("my_mod:rates.json");
}

// After
fn add_server_reload_listeners(&mut self, host: &mut ReloadHost) {
    self.rates = parse_rates(host.read_data("my_mod:rates.json"));
}
```

### `rs:no_blocking_io` (`HW1301` — blocking I/O, sleep, or contended lock)

Never call `std::fs`, `std::net`, `std::thread::sleep`, or block on contended locks inside a hook. Load files at startup/reload, and use Horizon's non-blocking `host.http_get` + `Hooks::http_response` / `Hooks::client_http_response` for web requests.

```rust,ignore
// Before
fn server_tick_post(&mut self, _ev: &mut Event) {
    let _ = std::fs::read_to_string("config.toml");
}

// After
// Load once during startup/reload and read the parsed state from memory on tick.
```

### `rs:no_adhoc_threads` (`HW1302` — ad-hoc thread or private pool spawn)

Never spawn raw `std::thread::spawn` workers or private `rayon::ThreadPoolBuilder` pools (they oversubscribe 1–4 core ARM and evict L3 cache on desktop CPUs). Keep per-tick work bounded and synchronous, or use Horizon's host async APIs.

### `rs:bounded_cursor_scan` (`HW1401` — nested or unbounded loop)

Spread multi-dimensional scans across ticks with a persisted cursor so per-tick work has a hard upper bound:

```rust,ignore
// Before
for x in -16..=16 { for y in -16..=16 { for z in -16..=16 { check(x, y, z); } } }

// After
const CELLS_PER_TICK: usize = 16;
for _ in 0..CELLS_PER_TICK {
    let (x, y, z) = self.next_cursor_pos();
    check(x, y, z);
}
```

### `rs:fixed_point_mul_shift` (`HW1501` — microarchitectural stall in hot loop)

Eliminate integer division (`div`/`idiv`/`udiv`/`sdiv`), `libm` rounding calls, in-loop atomics (`lock`/LSE), masked moves, and in-loop `vzeroupper`. Replace constant-divisor integer divides with multiply-shift reciprocals or hoist invariant divides outside the loop:

```rust,ignore
// Before
for x in items { sum += x / 10; }

// After (exact for u32 x: floor(x / 10) == (x * 0xCCCD) >> 19 for small ranges, or u64 reciprocal)
for x in items { sum += (u64::from(x) * 0xCCCD) >> 19; }
```

### `rs:soa_batch_loop` (`HW1601` — scalar float loop / data layout)

Prefer contiguous Structure-of-Arrays (SoA) slices over scattered Array-of-Structs (AoS) loops so Cranelift and LLVM schedule tighter load/ALU streams. In hot hooks, also avoid default SipHash `std::collections::HashMap` lookups when a dense `Vec` indexed by numeric ID or a tiny sorted slice fits.

```rust,ignore
// Before
for e in &mut entries { e.val = e.a * e.b + e.c; }

// After
for ((val, &a), (&b, &c)) in vals.iter_mut().zip(as_).zip(bs.iter().zip(cs)) {
    *val = a * b + c;
}
```

### `rs:block_entity_unchanged` (`HW1701` — missing `BlockEntityTickReply::Unchanged`)

Set `*event.reply = BlockEntityTickReply::Unchanged` on idle ticks to skip wire snapshot encoding, chunk dirtying, and comparator updates:

```rust,ignore
// Before
fn block_entity_tick(&mut self, event: &mut BlockEntityTickEvent, _host: &mut Host) {
    if !is_active(event) { return; }
}

// After
fn block_entity_tick(&mut self, event: &mut BlockEntityTickEvent, _host: &mut Host) {
    if !is_active(event) {
        *event.reply = BlockEntityTickReply::Unchanged;
        return;
    }
}
```

### `rs:throttle_or_cache_hot_hook` (`HW1801` — estimated per-tick share above threshold)

Stagger periodic maintenance across ticks (seeded by position hash so machines do not align on the same tick) and return `Unchanged` on skipped ticks:

```rust,ignore
// Before: expensive work on every tick for every block entity

// After
if (tick_count + pos_hash) % 20 != 0 {
    *event.reply = BlockEntityTickReply::Unchanged;
    return;
}
```

## 4. Overrides & suppressions (`Cargo.toml` ONLY)

Put workload overrides and finding suppressions in `Cargo.toml` under `[package.metadata.horizon.wcet]`. **NEVER add WCET fields to `horizon-mod.toml`** — unknown fields in `horizon-mod.toml` are refused by the manifest validator (Agent Rule 6).

```toml
[package.metadata.horizon.wcet.workload]
block_entity_tick = { typical = 25, heavy = 200 }

[[package.metadata.horizon.wcet.allow]]
code = "HW1001"
hook = "server_tick_post"   # optional; omit or use "*" for all hooks
reason = "allocates only on rare phase transition (~1/6000 ticks)"
```

Suppressions require a non-empty `reason` and remain visible in JSON reports with `"suppressed": true`.
