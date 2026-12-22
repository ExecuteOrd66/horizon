# Performance and advisory WCET

Horizon ships static timing analysis — worst-case tick timing / worst-case execution time (WCET) guidance, powered by `horizon-timing-analysis-core` — in `cargo horizon-mod` so you can spot expensive hot-path patterns on both entry-level ARM hardware and desktop x86-64 CPUs before players hit tick lag.

## Advisory-only guarantee

The WCET tooling is **strictly advisory**:

- **Never blocks a build or release.** `cargo horizon-mod wcet` exits `0` on every analysis outcome, including degraded runs where `llvm-mca` is not installed or an input file cannot be parsed (only CLI syntax errors exit non-zero). There is intentionally no `--deny` or `--fail-on` flag.
- **Never alters `build`, `check`, `fits`, or `registry`.** Severities are strictly `info`, `notice`, and `warn` — there is no `error` level.
- **Never mutates shipped artifacts.** Static analysis only reads your source tree, `.wasm`, `.hmod`, or assembly files; it never modifies `mod.wasm` or `.hmod`.
- **Never intervenes at runtime.** Horizon never refuses, throttles, or unloads a mod because of an advisory finding. Note that the pre-existing WASM epoch interruption deadline (~100 ms per non-load call) is a crash/infinite-loop safety guard, not a performance target.

## WCET budgets

Horizon targets steady gameplay on entry-level in-order ARM cores while ensuring optimizations never regress desktop x86-64 throughput. Each domain budget divides the raw tick or frame interval by a **1.3× safety headroom** factor:

| Domain | Target rate | Raw interval | Budget (1.3× headroom) | Cortex-A55 cycle ceiling |
|---|---:|---:|---:|---|
| `server_tick` | 20 Hz | 50.00 ms | **38.46 ms** | `57,692,308` @ 1.5 GHz / `69,230,769` @ 1.8 GHz |
| `client_frame` | 60 Hz | 16.67 ms | **12.82 ms** | — |
| `worldgen` | background worker | — | **38.46 ms** | Runs off the server tick thread; never summed into `server_tick` |

### Reference CPU profiles

Every run evaluates both entry-level in-order ARM cores and desktop x86-64 non-regression profiles by default (or `all` to include `neoverse-n2`):

| Profile | Alias | Arch | Pipeline | Clock | Min `llvm-mca` | Role |
|---|---|---|---|---:|---:|---|
| `cortex-a55` | `a55` | `aarch64` | In-order | 1.5 GHz | LLVM 14 | Entry ARM baseline |
| `cortex-a53` | `a53` | `aarch64` | In-order | 1.4 GHz | LLVM 14 | Entry ARM baseline |
| `neoverse-n2` | `n2` | `aarch64` | Out-of-order | 2.8 GHz | LLVM 15 | Midrange/server ARM (included via `--target all`) |
| `znver2` | `znver2` | `x86_64` | Out-of-order | 3.6 GHz | LLVM 14 | Desktop x86-64 baseline |
| `znver4` | `znver4` | `x86_64` | Out-of-order | 4.5 GHz | LLVM 16 | Desktop x86-64 reference |
| `znver5` | `znver5` | `x86_64` | Out-of-order | 4.7 GHz | LLVM 19 | Desktop x86-64 reference |
| `skylake` | `skylake` | `x86_64` | Out-of-order | 3.6 GHz | LLVM 14 | Desktop x86-64 reference |
| `alderlake` | `alderlake` | `x86_64` | Out-of-order | 4.4 GHz | LLVM 15 | Desktop x86-64 reference |

If your installed `llvm-mca` is older than a profile's minimum version (for example LLVM 18 lacks `znver5`), or if `llvm-mca` is absent, that stage is recorded in `skipped` and the rest of the report still succeeds.

### Why in-order ARM differs from desktop CPUs

Out-of-order desktop cores (`znver2`–`znver5`, `skylake`, `alderlake`) hide allocator metadata walks, load-use latency, and occasional branches behind deep reorder buffers and large L2/L3 caches. In-order `cortex-a53`/`cortex-a55` cores stall immediately on load-use chains, hardware integer divisions (12–30+ cycles/iter), and boundary crossings (~480+ fixed cycles per WASM-to-host call). Fixing those stalls cuts ARM worst-case tick time dramatically and typically reduces desktop frame jitter as well.

### Bands, not certified points — and `HW1801`

Static analysis models instruction throughput and estimated call counts without seeing real world state, cache misses, or downstream host work. Every JSON estimate is therefore a `low`/`typical`/`high` **band** paired with a `confidence` (`low`, `medium`, `high`) — never a single certified point.

**`HW1801` (`estimated_tick_share_exceeds_threshold`, default: `warn`)** fires when a hook's high-band per-tick estimate exceeds **2.5%** (`notice`) or **10%** (`warn`) of the `cortex-a55` domain budget (`38.46 ms` server tick / `12.82 ms` client frame).

When `HW1801` triggers:
1. Check whether the default per-tick call count matches your mod; if your block entity is rare, override it in `Cargo.toml` under `[package.metadata.horizon.wcet.workload]`.
2. Measure real per-tick shares in a live world with `/modprofile start`, play, then `/modprofile stop` and `/modprofile report`.
3. Stagger expensive periodic maintenance across ticks (seeded by position hash so instances spread evenly) and return `Unchanged` on skipped ticks (`snippet_id: rs:throttle_or_cache_hot_hook`):

```rust,ignore
// Before: expensive maintenance runs on every tick for every block entity

// After: stagger work across 20 ticks and skip reply encoding on idle ticks
if (tick_count + pos_hash) % 20 != 0 {
    *event.reply = BlockEntityTickReply::Unchanged;
    return;
}
```

## Running the tooling

### Static analysis CLI

Run `cargo horizon-mod wcet` on a mod workspace directory, a `.hmod` archive, or a compiled `mod.wasm`:

```sh
cargo horizon-mod wcet
cargo horizon-mod wcet --format json --out target/wcet-base.json
cargo horizon-mod wcet --target a55,a53,znver2,znver5,skylake,alderlake --domain server_tick
cargo horizon-mod wcet --baseline target/wcet-base.json --format json
cargo horizon-mod wcet --asm target/hot_loop.s --show-asm
cargo horizon-mod wcet --explain HW1002
```

Supported flags:

- `[<path>]` — mod folder (default `.`), `.hmod` archive, or `.wasm` binary.
- `--target <list|all>` — comma-separated CPU names or aliases (`a55`, `a53`, `n2`, `znver2`, `znver4`, `znver5`, `skylake`, `alderlake`, or `all`).
- `--domain <name>` — filter hooks to `server_tick`, `client_frame`, `worldgen`, or `none`.
- `--format text|json` — human summary (`text`, default) or versioned `horizon-mod-wcet` v1 JSON (`json`).
- `--out FILE` — write the JSON report to `FILE`.
- `--baseline FILE` — diff against a saved baseline JSON report (flags ≥ 5% typical regressions/improvements and tracks finding IDs).
- `--no-mca` — skip `llvm-mca` execution even when installed.
- `--asm FILE` / `--show-asm` — scan an x86-64 or AArch64 assembly file for loop stalls and `llvm-mca` throughput, optionally including loop assembly in the output.
- `--explain CODE` — print the rule description, ARM vs desktop rationale, and before/after example for any permanent `HW1xxx` code.

### Build and check advisory line

After a successful `cargo horizon-mod build` or `cargo horizon-mod check`, the CLI runs a fast static pass (never `llvm-mca`) and prints **at most one line**, only when unsuppressed `warn` findings exist. In `cargo horizon-mod check <file> --json`, an optional `"advisory"` key is included only when warnings are present.

To silence the implicit one-line advisory in shells or scripts, set:

```sh
HORIZON_MOD_ADVISORY=0 cargo horizon-mod build
```

(`HORIZON_MOD_ADVISORY=false` also disables it.)

### Hook cadence lookup and agent MCP server

- `cargo horizon-mod hooks <text>` searches the SDK hook surface and shows hook metadata.
- `cargo horizon-mod mcp` starts an offline stdio Model Context Protocol server exposing five advisory tools for coding agents: `mod_hook_cadence`, `mod_wcet_analyze`, `mod_wcet_explain`, `mod_asm_mca`, and `mod_wcet_diff`.

## Configuring workloads and suppressions

Put all WCET configuration in **`Cargo.toml`** under `[package.metadata.horizon.wcet]`.

> **Never put WCET settings in `horizon-mod.toml`.** The game's manifest validator refuses unknown fields in `horizon-mod.toml` (see [The manifest and the package](../reference/manifest.md)). Cargo ignores `[package.metadata.*]` and the game never reads or packages it, keeping your mod compatible across Horizon builds.

```toml
[package.metadata.horizon.wcet.workload]
block_entity_tick = { typical = 50, heavy = 400 }

[[package.metadata.horizon.wcet.allow]]
code = "HW1201"
hook = "server_tick_post"   # optional; omit or use "*" to match all hooks
reason = "one-shot cache warm guarded by AtomicBool"
```

Rules for suppressions:

- `reason` is **mandatory** and must be non-empty; an empty reason does not suppress a finding.
- Suppressed findings are omitted from the default `warn` count and one-line `build`/`check` advisory, but stay visible in JSON output with `"suppressed": true` and `"suppression_reason"` so reviewers and agents can audit them.

## Hook cadence and default workloads

Static findings are **cadence-gated** to prevent alert fatigue. Lifecycle and rare hooks (`startup`, `reload`, `world_open`, `per_event`, `unknown`) never emit hot-path findings — they may allocate, load files, and build tables freely.

Cadence is classified semantically rather than by naive substring matching: for example, `block_entity_ticks` is a one-time `world_open` query, whereas `block_entity_tick` runs every tick (`per_block_entity_tick`).

| Cadence | Hot? | Typical calls/tick | Heavy calls/tick | Default workload basis |
|---|---|---:|---:|---|
| `per_block_entity_tick` | yes | 200 | 2,000 | Ticking block entities of one mod in simulation distance (1 player / 20-player server) |
| `per_entity_tick` | yes | 128 | 2,048 | Loaded ticking entities (steady / dense WCET tick) |
| `per_random_tick` | yes | 300 | 2,400 | Random block ticks across loaded simulation chunks per server tick |
| `per_neighbor_update` | yes | 64 | 1,024 | Neighbor updates during redstone/piston/fluid cascades |
| `per_block_query` | yes | 256 | 4,096 | Per-block queries during lighting, meshing, or pathfinding |
| `per_chunk_load` | yes | 2 | 16 | Chunks loaded or generated per tick during exploration bursts |
| `per_packet` | yes | 20 | 200 | Network packets processed per tick (10-bot / 100-bot load) |
| `per_tick` | yes | 1 | 1 | Once per server or client tick |
| `per_frame` | yes | 1 | 1 | Once per rendered client frame (60 Hz target) |
| `worker` | yes | 1 | 4 | Background worldgen/meshing worker task per chunk |
| `startup`, `reload`, `world_open`, `per_event`, `unknown` | no | 0 | 0 | Lifecycle or rare hook (not summed into per-tick WCET) |

## Finding codes

Finding codes are permanent. Run `cargo horizon-mod wcet --explain CODE` at any time for a quick CLI reference.

| Code | Default severity | Summary | Section |
|---|---|---|---|
| `HW1001` | `notice` | Heap allocation reachable from a hot hook | [Scratch buffers](#scratch-buffers) |
| `HW1002` | `warn` | Heap allocation inside a loop in a hot hook | [Scratch buffers](#scratch-buffers) |
| `HW1101` | `warn` | Host boundary call inside a loop in a hot hook | [Host calls](#host-calls) |
| `HW1102` | `notice` | Repeated identical host query (3+ times) in one hot hook | [Host calls](#host-calls) |
| `HW1201` | `warn` | Data, recipe, tag, or asset read on the tick | [Reload caching](#reload-caching) |
| `HW1301` | `warn` | Blocking I/O, sleep, or contended mutex in a hot hook | [No blocking IO](#no-blocking-io) |
| `HW1302` | `warn` | Ad-hoc OS thread or private thread pool creation | [Thread hygiene](#thread-hygiene) |
| `HW1401` | `notice` | Deeply nested (depth ≥ 2) or unbounded-looking loop in a hot hook | [Bounded loops](#bounded-loops) |
| `HW1501` | `notice` | High-latency microarchitectural stall inside a hot loop | [Loop stalls](#loop-stalls) |
| `HW1601` | `info` | Scalar `f32` loop over array data (vectorization/layout candidate) | [Data layout](#data-layout) |
| `HW1701` | `notice` | `block_entity_tick` never sets `BlockEntityTickReply::Unchanged` | [Unchanged reply](#unchanged-reply) |
| `HW1801` | `warn` | Estimated Cortex-A55 per-tick share exceeds 2.5% (`notice`) / 10% (`warn`) | [WCET budgets](#wcet-budgets) |

### Scratch buffers

Covers **`HW1001`** (`notice`, heap allocation in a hot hook) and **`HW1002`** (`warn`, heap allocation inside a loop in a hot hook).

On in-order `cortex-a53`/`cortex-a55` cores, each allocator call (`__rust_alloc`, `__rust_realloc`, `__rust_alloc_zeroed`) costs roughly 360–600+ cycles. A 16-iteration loop across 200 ticking block entities produces 3,200 allocations per tick — over 1.2M cycles (~0.8 ms+) before doing any gameplay work.

For small fixed-upper-bound collections, stay on the stack (`rs:stack_array_or_scratch`):

```rust,ignore
// Before (HW1001)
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

Inside loops, hoist `Vec` or `String` buffers onto your struct and `.clear()` them each iteration (`rs:scratch_vec_clear`):

```rust,ignore
// Before (HW1002)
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

### Host calls

Covers **`HW1101`** (`warn`, host call inside a loop) and **`HW1102`** (`notice`, repeated identical host query 3+ times in one hot hook).

Every WASM-to-host crossing pays trampoline overhead, wire encode/decode, and host query latency (~480+ fixed cycles on Cortex-A55 before world lookup misses). Native mods skip wire marshaling but still pay host query and transaction work. Also prefer a [Part](../concepts/parts.md) method for per-block, per-item, or per-entity moments instead of scanning globally on tick hooks.

Hoist invariant host queries outside loops and batch host writes where possible (`rs:hoist_host_query`):

```rust,ignore
// Before (HW1101)
for slot in 0..27 {
    if host.block_state(pos) == target { /* ... */ }
}

// After
let state = host.block_state(pos);
if state == target {
    for slot in 0..27 { /* ... */ }
}
```

Bind repeated identical queries in the same hook to a local variable (`rs:cache_local_query`):

```rust,ignore
// Before (HW1102)
if host.day_time() > 1000 && host.day_time() < 12000 && host.day_time() % 20 == 0 {}

// After
let t = host.day_time();
if t > 1000 && t < 12000 && t % 20 == 0 {}
```

### Reload caching

Covers **`HW1201`** (`warn`, data or asset read reachable from a hot hook).

Reading and parsing data packs, recipes, tags, or registry tables on the tick causes multi-millisecond tail spikes on both ARM and desktop CPUs. Load and parse once in a reload hook (see [Cache reload-stable recipe definitions](items/reload-stable-recipes.md)) and index by numeric ID during gameplay (`rs:reload_cache`):

```rust,ignore
// Before (HW1201)
fn server_tick_post(&mut self, host: &mut Host) {
    let cfg = host.read_data("my_mod:rates.json");
}

// After
fn add_server_reload_listeners(&mut self, host: &mut ReloadHost) {
    self.rates = parse_rates(host.read_data("my_mod:rates.json"));
}
```

### No blocking IO

Covers **`HW1301`** (`warn`, blocking I/O, sleep, or contended mutex in a hot hook).

Calling `std::fs::*`, `std::net::*`, `std::thread::sleep`, or waiting on a contended mutex inside a server tick or client frame hook stalls the entire tick or frame regardless of CPU speed.

- Read local configuration and data files once during startup or reload, then read the parsed structure from memory on ticks (`rs:no_blocking_io`).
- For web requests in native mods, use the host's non-blocking [HTTP requests](world/http-requests.md) API (`host.http_get` with `Hooks::http_response` / `Hooks::client_http_response`).

```rust,ignore
// Before (HW1301)
fn server_tick_post(&mut self, _ev: &mut Event) {
    let _ = std::fs::read_to_string("config.toml");
}

// After
// Load once during startup/reload and reuse the parsed state in memory.
```

### Thread hygiene

Covers **`HW1302`** (`warn`, ad-hoc OS thread or private thread pool creation).

Spawning raw OS threads (`std::thread::spawn`) or private `rayon::ThreadPoolBuilder` pools oversubscribes cores, adds preemption jitter on 1–4 core ARM devices, and evicts hot working sets from L3 cache on desktop CPUs (`znver2` dual-CCX / `znver5` V-Cache).

Keep per-tick work bounded and synchronous, or use Horizon's host async APIs (`rs:no_adhoc_threads`):

```rust,ignore
// Before (HW1302)
std::thread::spawn(move || heavy_work());

// After
// Keep per-tick work bounded and synchronous, or use Horizon's host async APIs.
```

### Bounded loops

Covers **`HW1401`** (`notice`, nested depth ≥ 2 or unbounded-looking loop in a hot hook).

Quadratic and cubic scans scale poorly under dense entity or block-entity loads, and in-order `cortex-a53`/`cortex-a55` cores cannot overlap outer-loop cache misses with inner-loop compute. Maintain a spatial index or spread volume scans across ticks with a persisted cursor (`rs:bounded_cursor_scan`):

```rust,ignore
// Before (HW1401)
for x in -16..=16 { for y in -16..=16 { for z in -16..=16 { check(x, y, z); } } }

// After
// Scan a fixed slice per tick (e.g. 16 cells/tick) using a persisted cursor.
const CELLS_PER_TICK: usize = 16;
for _ in 0..CELLS_PER_TICK {
    let (x, y, z) = self.next_cursor_pos();
    check(x, y, z);
}
```

### Loop stalls

Covers **`HW1501`** (`notice`, microarchitectural stall inside a hot loop).

Detects high-latency operations inside inner loops:

- **Integer division** (`div`/`idiv`/`udiv`/`sdiv`): 12–30+ cycles per iteration on Cortex-A53/A55 and saturates the divider unit on `znver2` and `skylake`.
- **`libm` rounding calls** (`floor`/`ceil`/`round`/`trunc`): flush volatile registers every iteration.
- **Atomic RMW** (`lock`/LSE) inside loops: serializes memory ordering across cores.
- **Masked moves (`vmaskmovps`) and in-loop `vzeroupper`:** stall x86-64 vector pipelines.

Hoist invariant divisors outside the loop or use an exact multiply-shift reciprocal (`rs:fixed_point_mul_shift`):

```rust,ignore
// Before (HW1501)
for x in items { sum += x / 10; }

// After: multiply-shift reciprocal (or hoist divisor outside the loop)
for x in items { sum += (u64::from(x) * 0xCCCD) >> 19; }
```

### Data layout

Covers **`HW1601`** (`info`, scalar `f32` loop over array data).

When a hot loop performs 4 or more scalar `f32` operations per iteration over scattered structs (Array-of-Structs), splitting hot fields into contiguous parallel slices (Structure-of-Arrays) improves cache density and lets LLVM/Cranelift schedule tighter load/ALU streams on both NEON and AVX2 (`rs:soa_batch_loop`). In hot hooks, also prefer dense `Vec` tables indexed by numeric ID or small sorted slices over default SipHash `HashMap` lookups.

```rust,ignore
// Before (HW1601)
for e in &mut entries { e.val = e.a * e.b + e.c; }

// After
for ((val, &a), (&b, &c)) in vals.iter_mut().zip(as_).zip(bs.iter().zip(cs)) {
    *val = a * b + c;
}
```

### Unchanged reply

Covers **`HW1701`** (`notice`, `block_entity_tick` never uses `BlockEntityTickReply::Unchanged`).

`block_entity_tick` defaults to `Changed`, which re-encodes the NBT/item snapshot across the wire, dirties the chunk, and notifies comparators on every tick even when a machine is idle. Setting `*event.reply = BlockEntityTickReply::Unchanged` on idle ticks eliminates that work across hundreds of idle block entities on both ARM and desktop (`rs:block_entity_unchanged`):

```rust,ignore
// Before (HW1701)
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
