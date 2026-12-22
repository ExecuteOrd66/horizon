//! Static WASM binary analyzer (`wasmparser`).

use crate::budgets::{A55_1500MHZ_TICK_CYCLES, A55_1800MHZ_TICK_CYCLES, CpuProfile, Domain};
use crate::schema::{Band, BudgetShareBand, Confidence, CpuEstimate, StaticMetrics};
use std::collections::{BTreeMap, BTreeSet};
use wasmparser::{ExternalKind, Operator as Op, Parser, Payload};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportKind {
    Alloc,
    DataRead,
    HostCall,
    Other,
}

macro_rules! wasm_dto {
    ($($(#[$m:meta])* struct $n:ident { $($f:ident : $t:ty),* $(,)? };)*) => {
        $(#[derive(Clone, Debug, Default)] $(#[$m])* pub struct $n { $(pub $f: $t),* })*
    };
}

wasm_dto! {
    #[derive(PartialEq, Eq)] struct WasmFuncSummary {
        func_index: u32, name: String, metrics: StaticMetrics, data_read_sites: u64,
        int_div_in_loops: u64, scalar_f32_loop_ops: u64, has_simd_ops: bool,
        callees: BTreeSet<u32>, callees_in_loops: BTreeSet<u32>,
    };
    struct WasmAnalysis { exports: BTreeMap<String, u32>, functions: Vec<WasmFuncSummary>, aggregate: WasmFuncSummary };
}

fn classify_import(module: &str, name: &str) -> ImportKind {
    let (m, n) = (module.to_ascii_lowercase(), name.to_ascii_lowercase());
    if "__rust_alloc|__rust_realloc|__rdl_alloc"
        .split('|')
        .any(|k| n.contains(k))
        || matches!(n.as_str(), "malloc" | "realloc" | "calloc")
    {
        ImportKind::Alloc
    } else if "read_data|read_asset|read_resource|load_resource|data_pack"
        .split('|')
        .any(|k| n.contains(k))
    {
        ImportKind::DataRead
    } else if m.contains("horizon")
        || (m == "env" && (n.starts_with("host_") || n.contains("horizon_host")))
    {
        ImportKind::HostCall
    } else {
        ImportKind::Other
    }
}

pub fn analyze_wasm(bytes: &[u8]) -> Result<WasmAnalysis, String> {
    let (mut a, mut imports, mut names, mut bodies) = (
        WasmAnalysis::default(),
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
    );
    let (mut def_cur, mut seen_code) = (0u32, false);
    let err = |e: wasmparser::BinaryReaderError| format!("wasm error: {e}");
    for payload in Parser::new(0).parse_all(bytes) {
        match payload.map_err(err)? {
            Payload::ImportSection(r) => {
                for imp in r.into_imports() {
                    let imp = imp.map_err(err)?;
                    if matches!(imp.ty, wasmparser::TypeRef::Func(_)) {
                        imports.push((
                            format!("{}::{}", imp.module, imp.name),
                            classify_import(imp.module, imp.name),
                        ));
                    }
                }
            }
            Payload::ExportSection(r) => {
                for exp in r {
                    let exp = exp.map_err(err)?;
                    if exp.kind == ExternalKind::Func {
                        a.exports.insert(exp.name.into(), exp.index);
                        names
                            .entry(exp.index)
                            .or_insert_with(|| exp.name.to_owned());
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                if !seen_code {
                    (def_cur, seen_code) = (imports.len() as u32, true);
                }
                bodies.push(scan_func_body(def_cur, &body, &imports)?);
                def_cur += 1;
            }
            Payload::CustomSection(sec) if sec.name() == "name" => {
                let br = wasmparser::BinaryReader::new(sec.data(), sec.data_offset());
                for sub in wasmparser::NameSectionReader::new(br) {
                    if let Ok(wasmparser::Name::Function(map)) = sub {
                        for n in map.into_iter().flatten() {
                            names.insert(n.index, n.name.to_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut agg = WasmFuncSummary {
        name: "module_aggregate".into(),
        ..Default::default()
    };
    for mut s in bodies {
        if let Some(n) = names.get(&s.func_index) {
            s.name = n.clone();
        }
        merge_base(&mut agg, &s);
        a.functions.push(s);
    }
    a.aggregate = agg;
    Ok(a)
}

fn scan_func_body(
    fidx: u32,
    body: &wasmparser::FunctionBody<'_>,
    imports: &[(String, ImportKind)],
) -> Result<WasmFuncSummary, String> {
    let mut s = WasmFuncSummary {
        func_index: fidx,
        name: format!("func[{fidx}]"),
        ..Default::default()
    };
    let (mut blocks, mut depth) = (Vec::new(), 0u32);
    let err = |e: wasmparser::BinaryReaderError| format!("wasm operator error: {e}");
    for op in body.get_operators_reader().map_err(err)? {
        s.metrics.straight_line_instructions += 1;
        match op.map_err(err)? {
            Op::Loop { .. } => {
                blocks.push(true);
                depth += 1;
                s.metrics.loops += 1;
                s.metrics.max_loop_depth = s.metrics.max_loop_depth.max(depth);
            }
            Op::Block { .. } | Op::If { .. } | Op::Try { .. } | Op::TryTable { .. } => {
                blocks.push(false)
            }
            Op::End if blocks.pop() == Some(true) => depth = depth.saturating_sub(1),
            Op::Call { function_index: fi } => {
                if let Some((key, kind)) = imports.get(fi as usize) {
                    let in_lp = u64::from(depth > 0);
                    match kind {
                        ImportKind::Alloc => {
                            s.metrics.alloc_sites += 1;
                            s.metrics.alloc_sites_in_loops += in_lp;
                        }
                        ImportKind::DataRead | ImportKind::HostCall => {
                            *s.metrics.by_import.entry(key.clone()).or_default() += 1;
                            s.data_read_sites += u64::from(*kind == ImportKind::DataRead);
                            s.metrics.host_call_sites += 1;
                            s.metrics.host_calls_in_loops += in_lp;
                        }
                        ImportKind::Other => {}
                    }
                } else {
                    s.callees.insert(fi);
                    if depth > 0 {
                        s.callees_in_loops.insert(fi);
                    }
                }
            }
            Op::I32DivS
            | Op::I32DivU
            | Op::I32RemS
            | Op::I32RemU
            | Op::I64DivS
            | Op::I64DivU
            | Op::I64RemS
            | Op::I64RemU
                if depth > 0 =>
            {
                s.int_div_in_loops += 1
            }
            Op::F32Add
            | Op::F32Sub
            | Op::F32Mul
            | Op::F32Div
            | Op::F32Min
            | Op::F32Max
            | Op::F32Sqrt
                if depth > 0 =>
            {
                s.scalar_f32_loop_ops += 1
            }
            Op::V128Load { .. }
            | Op::V128Store { .. }
            | Op::F32x4Add
            | Op::F32x4Mul
            | Op::I32x4Add => s.has_simd_ops = true,
            _ => {}
        }
    }
    Ok(s)
}

fn merge_base(dst: &mut WasmFuncSummary, f: &WasmFuncSummary) {
    let (dm, fm) = (&mut dst.metrics, &f.metrics);
    dm.straight_line_instructions += fm.straight_line_instructions;
    dm.loops += fm.loops;
    dm.max_loop_depth = dm.max_loop_depth.max(fm.max_loop_depth);
    dm.alloc_sites += fm.alloc_sites;
    dm.alloc_sites_in_loops += fm.alloc_sites_in_loops;
    dm.host_call_sites += fm.host_call_sites;
    dm.host_calls_in_loops += fm.host_calls_in_loops;
    dst.data_read_sites += f.data_read_sites;
    dst.int_div_in_loops += f.int_div_in_loops;
    dst.scalar_f32_loop_ops += f.scalar_f32_loop_ops;
    dst.has_simd_ops |= f.has_simd_ops;
    for (k, &v) in &fm.by_import {
        *dm.by_import.entry(k.clone()).or_default() += v;
    }
}

/// Transitive metrics from `root` (`visited_any` & `visited_in_loop` kept separate to prevent double-counting).
pub fn reachable_summary(analysis: &WasmAnalysis, root: Option<u32>) -> WasmFuncSummary {
    let by_idx: BTreeMap<u32, &WasmFuncSummary> = analysis
        .functions
        .iter()
        .map(|f| (f.func_index, f))
        .collect();
    let Some(root) = root.filter(|r| by_idx.contains_key(r)) else {
        return analysis.aggregate.clone();
    };
    let (mut vis_any, mut vis_loop, mut stack) =
        (BTreeSet::new(), BTreeSet::new(), vec![(root, false)]);
    let mut out = WasmFuncSummary {
        func_index: root,
        name: by_idx[&root].name.clone(),
        ..Default::default()
    };
    while let Some((idx, in_loop)) = stack.pop() {
        let Some(f) = by_idx.get(&idx) else { continue };
        let (first, promoted) = (vis_any.insert(idx), in_loop && vis_loop.insert(idx));
        if !first && !promoted {
            continue;
        }
        if first {
            merge_base(&mut out, f);
        }
        if promoted {
            let (om, fm) = (&mut out.metrics, &f.metrics);
            om.max_loop_depth = om.max_loop_depth.max(fm.max_loop_depth + 1);
            om.alloc_sites_in_loops += fm.alloc_sites.saturating_sub(fm.alloc_sites_in_loops);
            om.host_calls_in_loops += fm.host_call_sites.saturating_sub(fm.host_calls_in_loops);
        }
        for &c in &f.callees {
            let cl = in_loop || f.callees_in_loops.contains(&c);
            if !vis_any.contains(&c) || (cl && !vis_loop.contains(&c)) {
                stack.push((c, cl));
            }
        }
    }
    out
}

pub fn to_static_metrics(s: &WasmFuncSummary, payload_variable: bool) -> StaticMetrics {
    let mut m = s.metrics.clone();
    m.payload_class = if payload_variable {
        "variable"
    } else {
        "fixed"
    }
    .into();
    m
}

pub fn estimate_hook_costs(
    m: &StaticMetrics,
    domain: Domain,
    typ: u64,
    heavy: u64,
    targets: &[&CpuProfile],
    has_wasm: bool,
) -> Vec<CpuEstimate> {
    let method = if has_wasm {
        "wasm_static+cost_model"
    } else {
        "source_static+cost_model"
    };
    let conf = if !has_wasm || m.loops > 0 {
        Confidence::Low
    } else {
        Confidence::Medium
    };
    let (ops, lp, ct, ch) = (
        m.straight_line_instructions.max(24) as f64,
        m.loops as f64,
        typ as f64,
        heavy as f64,
    );
    let (hs, hl, as_, al) = (
        m.host_call_sites as f64,
        m.host_calls_in_loops as f64,
        m.alloc_sites as f64,
        m.alloc_sites_in_loops as f64,
    );
    let band = |l, t, h| Band {
        low: l,
        typical: t,
        high: h,
    };
    targets
        .iter()
        .map(|cpu| {
            let cyc = |lm, om, cm| {
                ((ops + lp * lm) * om) / cpu.est_ipc
                    + (hs + hl * cm) * cpu.host_call_fixed_cycles
                    + (as_ + al * cm) * cpu.alloc_cycles
            };
            let (c_lo, c_ty, c_hi) = (
                cyc(16.0, 1.4, 0.0),
                cyc(96.0, 1.8, 4.0),
                cyc(512.0, 2.5, 32.0),
            );
            let ns = band(r2(c_lo / cpu.ghz), r2(c_ty / cpu.ghz), r2(c_hi / cpu.ghz));
            let ms = band(
                r4(ns.low * ct / 1e6),
                r4(ns.typical * ct / 1e6),
                r4(ns.high * ch / 1e6),
            );
            let sh = |cap: u64| BudgetShareBand {
                typical: r2(c_ty * ct / cap as f64 * 100.0),
                high: r2(c_hi * ch / cap as f64 * 100.0),
            };
            let a55 = cpu.name == "cortex-a55" && domain == Domain::ServerTick;
            CpuEstimate {
                cpu: cpu.name.into(),
                method: method.into(),
                confidence: conf,
                per_call_ns: ns,
                per_tick_ms: ms,
                pct_a55_1500mhz_budget: a55.then(|| sh(A55_1500MHZ_TICK_CYCLES)),
                pct_a55_1800mhz_budget: a55.then(|| sh(A55_1800MHZ_TICK_CYCLES)),
                est_cpu_ms: Some(ms.typical),
            }
        })
        .collect()
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn r4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
