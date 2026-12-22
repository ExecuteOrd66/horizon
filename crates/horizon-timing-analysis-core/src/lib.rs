//! Advisory-only static timing analysis (worst-case tick timing / WCET) and performance
//! guidance core for Horizon mods.
//!
//! Hard invariants: `advisory_only: true`, severities strictly `Info | Notice | Warn`,
//! `#![forbid(unsafe_code)]`, and zero mutation of mod artifacts.

#![forbid(unsafe_code)]

pub mod asm_mca;
pub mod budgets;
pub mod cadence;
pub mod diff;
pub mod explain;
pub mod schema;
pub mod source_scan;
pub mod wasm_scan;

use crate::budgets::{CpuProfile, Domain, SHARE_NOTICE_PCT, SHARE_WARN_PCT, default_budgets};
use crate::cadence::{Cadence, HORIZON_HOOK_CADENCE, classify_hook};
use crate::explain::explain as lookup_rule;
use crate::schema::*;
use crate::source_scan::{DiscoveredHook, ModSourceScan, scan_mod_dir};
use crate::wasm_scan::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct AnalyzeOptions<'a> {
    pub tool_name: &'a str,
    pub tool_version: &'a str,
    pub targets: Vec<&'static CpuProfile>,
    pub domain_filter: Option<Domain>,
    pub hook_filter: Vec<String>,
    pub wasm_bytes: Option<&'a [u8]>,
    pub asm_text: Option<&'a str>,
    pub run_mca: bool,
    pub show_asm: bool,
}

impl Default for AnalyzeOptions<'static> {
    fn default() -> Self {
        Self {
            tool_name: "cargo-horizon-mod",
            tool_version: env!("CARGO_PKG_VERSION"),
            targets: budgets::resolve_targets(None).expect("default targets"),
            domain_filter: None,
            hook_filter: Vec::new(),
            wasm_bytes: None,
            asm_text: None,
            run_mca: true,
            show_asm: false,
        }
    }
}

pub fn analyze_mod_dir(root: &Path, opts: &AnalyzeOptions<'_>) -> WcetReport {
    build_report(scan_mod_dir(root), opts)
}

fn stub_report(
    id: &str,
    ver: &str,
    kind: &str,
    wasm: Option<&[u8]>,
    opts: &AnalyzeOptions<'_>,
) -> WcetReport {
    let mut o = opts.clone();
    o.wasm_bytes = wasm;
    let s = ModSourceScan {
        mod_id: id.into(),
        mod_version: ver.into(),
        mod_kind: kind.into(),
        ..Default::default()
    };
    build_report(s, &o)
}

pub fn analyze_wasm_bytes(
    id: &str,
    ver: &str,
    wasm: &[u8],
    opts: &AnalyzeOptions<'_>,
) -> WcetReport {
    stub_report(id, ver, "wasm", Some(wasm), opts)
}

pub fn analyze_content_mod(id: &str, ver: &str, opts: &AnalyzeOptions<'_>) -> WcetReport {
    stub_report(id, ver, "content", None, opts)
}

pub fn degraded_report(
    id: &str,
    ver: &str,
    kind: &str,
    layer: &str,
    reason: String,
    opts: &AnalyzeOptions<'_>,
) -> WcetReport {
    let mut r = stub_report(id, ver, kind, None, opts);
    r.status = ReportStatus::Degraded;
    r.skipped.push(SkippedItem::new(layer, reason));
    r
}

fn build_report(source: ModSourceScan, opts: &AnalyzeOptions<'_>) -> WcetReport {
    let (mut skipped, mut status, mut sha) = (Vec::new(), ReportStatus::Ok, None);
    let wasm = match opts.wasm_bytes {
        Some(b) => {
            sha = Some(sha256_hex(b));
            analyze_wasm(b)
                .map_err(|e| {
                    status = ReportStatus::Degraded;
                    skipped.push(SkippedItem::new("wasm_static", e));
                })
                .ok()
        }
        None => {
            if source.mod_kind == "wasm" {
                skipped.push(SkippedItem::new("wasm_static", "no built mod.wasm found; run `cargo horizon-mod build --wasm` for bytecode analysis"));
            }
            None
        }
    };

    let (loops, llvm_mca) = if let Some(asm) = opts.asm_text {
        let h = opts.hook_filter.first().map_or("asm_input", String::as_str);
        let (lps, sk, ver) = asm_mca::analyze_asm(
            asm,
            h,
            &source.mod_id,
            &opts.targets,
            opts.run_mca,
            opts.show_asm,
        );
        skipped.extend(sk);
        (lps, ver)
    } else if opts.run_mca {
        skipped.push(SkippedItem::new(
            "aot",
            "no assembly input (--asm) provided; using static bytecode/source cost model",
        ));
        (
            Vec::new(),
            asm_mca::detect_llvm_mca_version().map(|(_, v)| v),
        )
    } else {
        (Vec::new(), None)
    };

    // Match source hooks to boundary-exact WASM symbols. If stripped (zero matches), keep source
    // hooks on source static metrics and attribute WASM once on a single `horizon_hook` entry.
    let mut matched = false;
    let mut inputs: Vec<(DiscoveredHook, Option<WasmFuncSummary>)> = source
        .hooks
        .iter()
        .map(|dh| {
            let ws = wasm
                .as_ref()
                .and_then(|wa| Some(reachable_summary(wa, Some(find_wasm_root(wa, &dh.hook)?))));
            matched |= ws.is_some();
            (dh.clone(), ws)
        })
        .collect();
    if let Some(ref wa) = wasm
        && !matched
    {
        let dh = DiscoveredHook {
            hook: "horizon_hook".into(),
            symbol: format!("{}::horizon_hook", source.mod_id),
            file: String::new(),
            line: 0,
            body: String::new(),
        };
        inputs.push((
            dh,
            Some(reachable_summary(
                wa,
                wa.exports.get("horizon_hook").copied(),
            )),
        ));
    }

    let (mut hooks, mut findings) = (Vec::new(), Vec::new());
    let mut sink = Sink {
        out: &mut findings,
        cfg: &source.config,
    };
    for (dh, ws) in &inputs {
        if let Some(hr) = analyze_hook(dh, ws.as_ref(), opts, &mut sink) {
            hooks.push(hr);
        }
    }
    for haz in &source.hazards {
        let info = classify_hook(&haz.hook, None, None);
        if (!opts.hook_filter.is_empty() && !opts.hook_filter.iter().any(|f| f == &haz.hook))
            || opts
                .domain_filter
                .is_some_and(|d| info.domain != d && haz.code != "HW1302")
        {
            continue;
        }
        let conf = if haz.code == "HW1701" {
            Confidence::Medium
        } else {
            Confidence::High
        };
        let dis = format!("{}:{}", haz.line, haz.detail);
        let ctx = (
            &*haz.hook,
            info.cadence,
            Some(haz.file.clone()),
            Some(haz.line),
        );
        sink.add(
            &ctx,
            (haz.code, &dis, None, conf),
            haz.detail.clone(),
            ev1("detail", json!(haz.detail)),
        );
    }
    for lp in &loops {
        let ctx = (&*lp.hook, Cadence::PerTick, lp.file.clone(), lp.line);
        for tag in &lp.asm_findings {
            let (dis, msg) = (
                format!("{}:{tag}", lp.id),
                format!("Loop {} contains stall `{tag}`", lp.id),
            );
            sink.add(
                &ctx,
                ("HW1501", &dis, None, Confidence::High),
                msg,
                ev2("loop_id", json!(lp.id), "stall", json!(tag)),
            );
        }
    }

    let domain_rollup = build_domain_rollup(&hooks, &opts.targets);
    let summary = summarize_findings(&findings, &domain_rollup);
    let eq = if opts.wasm_bytes.is_some() {
        "identical"
    } else {
        "not_applicable"
    };
    let tool = ToolInfo {
        name: opts.tool_name.into(),
        version: opts.tool_version.into(),
        llvm_mca,
    };
    let mod_info = ModInfo {
        id: source.mod_id,
        version: source.mod_version,
        kind: source.mod_kind,
        artifact_sha256: sha,
        artifact_equivalence: eq.into(),
    };
    let targets = opts.targets.iter().map(|c| c.name.into()).collect();
    WcetReport {
        format: FORMAT.into(),
        schema_version: SCHEMA_VERSION,
        tool,
        status,
        advisory_only: true,
        mod_info,
        budgets: default_budgets(),
        targets,
        skipped,
        hooks,
        loops,
        findings,
        domain_rollup,
        summary,
        truncated: false,
    }
}

type Ctx<'a> = (&'a str, Cadence, Option<String>, Option<u32>);
type Meta<'a> = (&'a str, &'a str, Option<Severity>, Confidence);
struct Sink<'a> {
    out: &'a mut Vec<Finding>,
    cfg: &'a WcetConfig,
}

impl Sink<'_> {
    fn add(
        &mut self,
        ctx: &Ctx<'_>,
        meta: Meta<'_>,
        msg: String,
        ev: BTreeMap<String, Value>,
    ) -> Option<&mut Finding> {
        let (code, dis, sev_ov, conf) = meta;
        let rule = lookup_rule(code).expect("finding code in RULES");
        let raw = sev_ov.unwrap_or(rule.default_severity);
        let sev = if conf == Confidence::Low && raw == Severity::Warn {
            Severity::Notice
        } else {
            raw
        };
        let reason = self.cfg.suppression_reason(code, ctx.0).map(str::to_owned);
        let id = stable_id(
            'f',
            &[
                code,
                ctx.0,
                ctx.2.as_deref().unwrap_or(""),
                rule.title_id,
                dis,
            ],
        );
        if self.out.iter().any(|f| f.id == id) {
            return None;
        }
        self.out.push(Finding {
            code: code.into(),
            id,
            severity: sev,
            confidence: conf,
            hook: ctx.0.into(),
            cadence: ctx.1,
            file: ctx.2.clone(),
            line: ctx.3,
            title_id: rule.title_id.into(),
            message: msg,
            evidence: ev,
            impact: None,
            remediation: rule.remediation(),
            suppressed: reason.is_some(),
            suppression_reason: reason,
        });
        self.out.last_mut()
    }
}

fn analyze_hook(
    dh: &DiscoveredHook,
    ws: Option<&WasmFuncSummary>,
    opts: &AnalyzeOptions<'_>,
    sink: &mut Sink<'_>,
) -> Option<HookReport> {
    if !opts.hook_filter.is_empty() && !opts.hook_filter.iter().any(|f| f == &dh.hook) {
        return None;
    }
    let info = if dh.hook == "horizon_hook" {
        HORIZON_HOOK_CADENCE
    } else {
        classify_hook(&dh.hook, None, None)
    };
    if opts.domain_filter.is_some_and(|d| info.domain != d) {
        return None;
    }
    let (typ, heavy, src) = match sink.cfg.workload.get(&dh.hook) {
        Some(ov) => (ov.typical, ov.heavy, "cargo_toml:metadata.horizon.wcet"),
        None => {
            let d = info.cadence.default_workload();
            (d.typical, d.heavy, "manifest:mod_workloads")
        }
    };
    let metrics = ws.map_or_else(
        || estimate_source_metrics(&dh.body, info.payload_variable),
        |s| to_static_metrics(s, info.payload_variable),
    );
    let estimates = estimate_hook_costs(
        &metrics,
        info.domain,
        typ,
        heavy,
        &opts.targets,
        ws.is_some(),
    );
    let (file, line) = (
        (!dh.file.is_empty()).then(|| dh.file.clone()),
        (dh.line != 0).then_some(dh.line),
    );

    if info.cadence.is_hot() {
        let ctx = (&*dh.hook, info.cadence, file.clone(), line);
        if let Some(s) = ws {
            collect_wasm_findings(s, &ctx, typ, sink);
        }
        if let Some(b) = info.domain.budget_ms()
            && let Some(a55) = estimates.iter().find(|e| e.cpu == "cortex-a55")
        {
            let pct = a55.per_tick_ms.high / b * 100.0;
            if pct >= SHARE_NOTICE_PCT {
                let sev = if pct >= SHARE_WARN_PCT {
                    Severity::Warn
                } else {
                    Severity::Notice
                };
                let (lo, hi) = (a55.per_tick_ms.low, a55.per_tick_ms.high);
                let msg = format!(
                    "Estimated Cortex-A55 high-band tick share is {pct:.1}% of {b:.2} ms ({lo:.3}–{hi:.3} ms/tick)"
                );
                let ev = BTreeMap::from([
                    ("high_pct_budget".into(), json!(r2(pct))),
                    ("domain_budget_ms".into(), json!(b)),
                    ("calls_per_tick_heavy".into(), json!(heavy)),
                ]);
                if let Some(f) = sink.add(&ctx, ("HW1801", "", Some(sev), a55.confidence), msg, ev)
                {
                    f.impact = Some(FindingImpact {
                        cpu: "cortex-a55".into(),
                        per_tick_ms: RangeBand { low: lo, high: hi },
                    });
                }
            }
        }
    }
    let entry = HookEntry {
        symbol: dh.symbol.clone(),
        file,
        line,
    };
    let workload = HookWorkload {
        calls_per_tick: CallsPerTick {
            typical: typ,
            heavy,
        },
        source: src.into(),
    };
    Some(HookReport {
        hook: dh.hook.clone(),
        cadence: info.cadence,
        domain: info.domain,
        thread: info.thread,
        entry,
        workload,
        static_metrics: metrics,
        estimates,
    })
}

/// Boundary-aware WASM symbol matcher (never matches `block_entity_ticks` for `block_entity_tick`).
pub fn wasm_symbol_matches_hook(sym: &str, hook: &str) -> bool {
    if sym == hook || sym.ends_with(&format!("::{hook}")) {
        return true;
    }
    let (bytes, lp) = (sym.as_bytes(), hook.len().to_string());
    let id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for (s, _) in sym.match_indices(hook) {
        let e = s + hook.len();
        if (s == 0 || !id(bytes[s - 1])) && (e == bytes.len() || !id(bytes[e])) {
            return true;
        }
        let pre =
            sym[..s].ends_with(&lp) && (s == lp.len() || !bytes[s - lp.len() - 1].is_ascii_digit());
        let r = &sym[e..];
        if pre && (r.is_empty() || r.starts_with('E') || (r.starts_with("17h") && r.len() > 3)) {
            return true;
        }
    }
    false
}

fn find_wasm_root(wa: &WasmAnalysis, hook: &str) -> Option<u32> {
    let suf = format!("::{hook}");
    wa.functions
        .iter()
        .find(|f| f.name == hook || f.name.ends_with(&suf))
        .or_else(|| {
            wa.functions
                .iter()
                .find(|f| wasm_symbol_matches_hook(&f.name, hook))
        })
        .map(|f| f.func_index)
}

fn ev1(k: &str, v: Value) -> BTreeMap<String, Value> {
    BTreeMap::from([(k.into(), v)])
}
fn ev2(k1: &str, v1: Value, k2: &str, v2: Value) -> BTreeMap<String, Value> {
    BTreeMap::from([(k1.into(), v1), (k2.into(), v2)])
}

fn collect_wasm_findings(ws: &WasmFuncSummary, ctx: &Ctx<'_>, typ: u64, sink: &mut Sink<'_>) {
    use Confidence::{High as H, Low as L, Medium as M};
    let (h, m) = (ctx.0, &ws.metrics);
    macro_rules! stat {
        ($code:expr, $dis:expr, $sev:expr, $conf:expr, $k:expr => $v:expr, $lbl:expr) => {{
            let v = $v;
            let msg = format!("{v} {} reachable from `{h}`", $lbl);
            sink.add(ctx, ($code, $dis, $sev, $conf), msg, ev1($k, json!(v)));
        }};
        ($code:expr, $dis:expr, $sev:expr, $conf:expr, $k:expr => $v:expr, $lbl:expr, typ: $t:expr) => {{
            let v = $v;
            let msg = format!("{v} {} reachable from `{h}`", $lbl);
            let ev = ev2($k, json!(v), "per_tick_calls_typical", json!($t));
            sink.add(ctx, ($code, $dis, $sev, $conf), msg, ev);
        }};
    }
    if m.alloc_sites_in_loops > 0 {
        stat!("HW1002", "", None, H, "alloc_sites_in_loops" => m.alloc_sites_in_loops, "allocator call site(s) inside loops", typ: typ);
    } else if m.alloc_sites > 0 {
        stat!("HW1001", "", None, H, "alloc_sites" => m.alloc_sites, "allocator call site(s)", typ: typ);
    }
    if m.host_calls_in_loops > 0 {
        let sev = Some(if ctx.1.is_high_fanout() {
            Severity::Warn
        } else {
            Severity::Notice
        });
        stat!("HW1101", "", sev, M, "host_calls_in_loops" => m.host_calls_in_loops, "host import call(s) inside loops");
    }
    for (imp, &cnt) in &m.by_import {
        if cnt >= 3 {
            let msg = format!(
                "Host import `{imp}` called {cnt} times in `{h}`; consider caching locally"
            );
            sink.add(
                ctx,
                ("HW1102", imp, None, M),
                msg,
                ev2("import", json!(imp), "call_sites", json!(cnt)),
            );
        }
    }
    if ws.data_read_sites > 0 {
        stat!("HW1201", "", None, H, "data_read_sites" => ws.data_read_sites, "data/resource read import(s)");
    }
    if m.max_loop_depth >= 2 && ctx.1.is_high_fanout() {
        stat!("HW1401", "", None, L, "max_loop_depth" => m.max_loop_depth, "nested loop depth");
    }
    if ws.int_div_in_loops > 0 {
        stat!("HW1501", "wasm:int_div_in_loops", None, H, "int_div_in_loops" => ws.int_div_in_loops, "integer div/rem op(s) in loops");
    }
    if ws.scalar_f32_loop_ops >= 4 && !ws.has_simd_ops {
        stat!("HW1601", "", None, L, "scalar_f32_loop_ops" => ws.scalar_f32_loop_ops, "scalar f32 op(s) in loops with no SIMD");
    }
}

fn estimate_source_metrics(body: &str, payload_variable: bool) -> StaticMetrics {
    let (mut loops, mut allocs, mut host_calls, mut instrs) = (0u64, 0u64, 0u64, 0u64);
    for l in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
        instrs += 4;
        loops +=
            u64::from(l.starts_with("for ") || l.starts_with("while ") || l.starts_with("loop "));
        allocs += u64::from(
            "Vec::new|vec![|format!(|.to_string()|HashMap::new"
                .split('|')
                .any(|p| l.contains(p)),
        );
        host_calls += u64::from(l.contains("host."));
    }
    let (hl, al) = if loops > 0 {
        (host_calls, allocs)
    } else {
        (0, 0)
    };
    StaticMetrics {
        straight_line_instructions: instrs.max(24),
        loops,
        max_loop_depth: u32::from(loops > 0),
        host_call_sites: host_calls,
        host_calls_in_loops: hl,
        by_import: BTreeMap::new(),
        alloc_sites: allocs,
        alloc_sites_in_loops: al,
        payload_class: if payload_variable {
            "variable"
        } else {
            "fixed"
        }
        .into(),
    }
}

fn build_domain_rollup(hooks: &[HookReport], targets: &[&CpuProfile]) -> Vec<DomainRollup> {
    let mut acc: BTreeMap<(Domain, &str), (f64, f64)> = BTreeMap::new();
    for h in hooks.iter().filter(|h| h.domain != Domain::None) {
        for est in &h.estimates {
            if let Some(cpu) = targets.iter().find(|c| c.name == est.cpu) {
                let e = acc.entry((h.domain, cpu.name)).or_default();
                (e.0, e.1) = (e.0 + est.per_tick_ms.typical, e.1 + est.per_tick_ms.high);
            }
        }
    }
    acc.into_iter()
        .filter_map(|((domain, cpu), (t, h))| {
            let b = domain.budget_ms()?;
            let per_tick_ms = BudgetShareBand {
                typical: r4(t),
                high: r4(h),
            };
            let pct_cpu_budget = BudgetShareBand {
                typical: r2(t / b * 100.0),
                high: r2(h / b * 100.0),
            };
            Some(DomainRollup {
                domain,
                cpu: cpu.into(),
                per_tick_ms,
                pct_cpu_budget,
            })
        })
        .collect()
}

fn summarize_findings(findings: &[Finding], rollups: &[DomainRollup]) -> ReportSummary {
    let (mut info, mut notice, mut warn, mut suppressed) = (0, 0, 0, 0);
    for f in findings {
        if f.suppressed {
            suppressed += 1;
        } else {
            match f.severity {
                Severity::Info => info += 1,
                Severity::Notice => notice += 1,
                Severity::Warn => warn += 1,
            }
        }
    }
    let over = rollups
        .iter()
        .any(|r| r.cpu == "cortex-a55" && r.pct_cpu_budget.high >= SHARE_WARN_PCT);
    let hl = match (warn > 0, over, notice > 0) {
        (true, true, _) => "per_tick_high_band_exceeds_10pct_a55",
        (true, false, _) => "advisory_warnings_present",
        (false, _, true) => "advisory_notices_present",
        _ => "no_advisory_warnings",
    };
    ReportSummary {
        info,
        notice,
        warn,
        suppressed,
        headline_id: hl.into(),
    }
}

pub fn one_line_advisory(r: &WcetReport) -> Option<String> {
    if r.summary.warn == 0 {
        return None;
    }
    let top = r
        .findings
        .iter()
        .find(|f| !f.suppressed && f.severity == Severity::Warn)
        .map_or("mod", |f| f.hook.as_str());
    let est = r
        .hooks
        .iter()
        .find(|h| h.hook == top)
        .and_then(|h| h.estimates.iter().find(|e| e.cpu == "cortex-a55"));
    let band = match est {
        Some(e) => format!(
            "{top}: ~{:.2}–{:.2} ms/tick on Cortex-A55",
            e.per_tick_ms.low, e.per_tick_ms.high
        ),
        None => format!("{top} has advisory warnings"),
    };
    let (w, pl) = (
        r.summary.warn,
        if r.summary.warn == 1 { "note" } else { "notes" },
    );
    Some(format!(
        "advisory: {w} performance {pl} ({band}). Run `cargo horizon-mod wcet` for details."
    ))
}

pub fn render_text_summary(r: &WcetReport) -> String {
    let (mut out, m, s) = (String::new(), &r.mod_info, &r.summary);
    let (sb, cb, wb) = (
        budgets::SERVER_TICK_BUDGET_MS,
        budgets::CLIENT_FRAME_BUDGET_MS,
        budgets::WORLDGEN_BUDGET_MS,
    );
    let (id, ver, kind) = (&m.id, &m.version, &m.kind);
    let _ = writeln!(
        out,
        "Horizon Mod WCET Advisory (advisory only, never blocks) — {id} {ver} ({kind})\nBudgets: server_tick {sb:.2} ms (20 TPS / 1.3x) | client_frame {cb:.2} ms (60 Hz / 1.3x) | worldgen {wb:.2} ms"
    );
    if !r.domain_rollup.is_empty() {
        out.push_str("Domain rollups (estimated bands, not point guarantees):\n");
        for d in &r.domain_rollup {
            let (dom, cpu, mt, mh, pt, ph) = (
                d.domain.as_str(),
                &d.cpu,
                d.per_tick_ms.typical,
                d.per_tick_ms.high,
                d.pct_cpu_budget.typical,
                d.pct_cpu_budget.high,
            );
            let _ = writeln!(
                out,
                "  {dom} [{cpu}]: {mt:.3}–{mh:.3} ms/tick ({pt:.1}%–{ph:.1}% of budget)"
            );
        }
    }
    let warns: Vec<&Finding> = r
        .findings
        .iter()
        .filter(|f| !f.suppressed && f.severity == Severity::Warn)
        .collect();
    let (w, n, i, sup) = (s.warn, s.notice, s.info, s.suppressed);
    if warns.is_empty() {
        let _ = writeln!(
            out,
            "Findings: 0 warn, {n} notice, {i} info ({sup} suppressed)"
        );
    } else {
        let _ = writeln!(
            out,
            "Warnings ({w} warn; also {n} notice, {i} info, {sup} suppressed — pass `--format json` for full report):"
        );
        for f in warns {
            let loc = match (&f.file, f.line) {
                (Some(fl), Some(ln)) => format!(" ({fl}:{ln})"),
                (Some(fl), None) => format!(" ({fl})"),
                _ => String::new(),
            };
            let (c, h, msg, pat) = (&f.code, &f.hook, &f.message, &f.remediation.pattern);
            let _ = writeln!(
                out,
                "  [warn] {c} [{h}]{loc}: {msg}\n         remediation: {pat} (run `cargo horizon-mod wcet --explain {c}`)"
            );
        }
    }
    if !r.skipped.is_empty() {
        out.push_str("Skipped layers:\n");
        for sk in &r.skipped {
            let cpu = sk
                .cpu
                .as_deref()
                .map_or(String::new(), |c| format!(" [{c}]"));
            let _ = writeln!(out, "  - {}{cpu}: {}", sk.layer, sk.reason);
        }
    }
    out
}

pub fn trim_for_token_budget(report: &mut WcetReport, budget_tokens: usize, pretty: bool) {
    let limit = budget_tokens.saturating_mul(4).max(800);
    let over = |r: &WcetReport| {
        (if pretty {
            serde_json::to_string_pretty(r)
        } else {
            serde_json::to_string(r)
        })
        .is_ok_and(|t| t.len() > limit)
    };
    if !over(report) {
        return;
    }
    report.findings.sort_by(|a, b| {
        a.suppressed
            .cmp(&b.suppressed)
            .then(b.severity.cmp(&a.severity))
            .then(a.code.cmp(&b.code))
    });
    let hi = |h: &HookReport| h.estimates.first().map_or(0.0, |e| e.per_tick_ms.high);
    report.hooks.sort_by(|a, b| hi(b).total_cmp(&hi(a)));
    report.truncated |=
        report.findings.len() > 8 || report.hooks.len() > 8 || report.loops.len() > 6;
    report.findings.truncate(8);
    report.hooks.truncate(8);
    report.loops.truncate(6);
    while over(report) {
        if !report.loops.is_empty() {
            report.loops.pop();
        } else if report.findings.len() > 1 {
            report.findings.pop();
        } else if report.hooks.len() > 1 {
            report.hooks.pop();
        } else {
            break;
        }
        report.truncated = true;
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn r4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests;
