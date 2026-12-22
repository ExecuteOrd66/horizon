//! `cargo horizon-mod mcp`: offline MCP server (`2026-07-28` + `2025-06-18`) via `horizon_mcp`.

use crate::wcet::analyze_path;
use horizon_timing_analysis_core::asm_mca::analyze_asm;
use horizon_timing_analysis_core::budgets::{Domain, resolve_targets};
use horizon_timing_analysis_core::cadence::{HookCadenceInfo, KNOWN_HOOK_CADENCES, classify_hook};
use horizon_timing_analysis_core::diff::diff_reports;
use horizon_timing_analysis_core::explain::{RULES, explain};
use horizon_timing_analysis_core::schema::WcetReport;
use horizon_timing_analysis_core::{AnalyzeOptions, trim_for_token_budget};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

const INSTRUCTIONS: &str = concat!(
    "Advisory-only performance and WCET guidance for Horizon mods (Cortex-A53/A55 38.46 ms tick / 12.82 ms frame + desktop x86-64). Start with mod_hook_cadence, run mod_wcet_analyze after edits, inspect with mod_wcet_explain or mod_asm_mca, compare with mod_wcet_diff. ",
    horizon_mcp::untrusted_rule!()
);

const TOOLS_JSON: &str = r#"[
  {"name":"mod_wcet_analyze","description":"Run advisory-only static WCET analysis on a mod folder, .hmod, or .wasm. Never blocks or mutates artifacts.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"targets":{"type":"array","items":{"type":"string"}},"domain":{"type":"string","enum":["server_tick","client_frame","worldgen","none"]},"hooks":{"type":"array","items":{"type":"string"}},"no_mca":{"type":"boolean"},"budget_tokens":{"type":"integer","minimum":200}}}},
  {"name":"mod_wcet_diff","description":"Compare two horizon-mod-wcet JSON reports (or baseline JSON vs mod path).","inputSchema":{"type":"object","required":["base"],"properties":{"base":{"type":"string"},"head":{"type":"string"}}}},
  {"name":"mod_asm_mca","description":"Analyze x86-64 or AArch64 assembly loops for HW1501 stalls and optional llvm-mca throughput.","inputSchema":{"type":"object","properties":{"asm":{"type":"string"},"asm_path":{"type":"string"},"hook":{"type":"string"},"cpus":{"type":"array","items":{"type":"string"}},"show_asm":{"type":"boolean"}}}},
  {"name":"mod_wcet_explain","description":"Explain a permanent HW1xxx advisory code with Cortex-A53/A55 vs desktop rationale and Rust remediation.","inputSchema":{"type":"object","required":["code"],"properties":{"code":{"type":"string"}}}},
  {"name":"mod_hook_cadence","description":"Look up hook cadence, budget domain, thread, and default per-tick workload assumptions.","inputSchema":{"type":"object","properties":{"hooks":{"type":"array","items":{"type":"string"}},"text":{"type":"string"}}}}
]"#;

pub(crate) fn server() -> horizon_mcp::Server<'static> {
    horizon_mcp::Server::new("cargo-horizon-mod", env!("CARGO_PKG_VERSION"), INSTRUCTIONS)
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    if let Some(a) = args.first() {
        return Err(format!(
            "unexpected argument `{a}` for `cargo horizon-mod mcp` (takes no arguments)"
        ));
    }
    server().serve(handle_method)
}

pub(crate) fn handle_method(method: &str, params: &Value) -> Result<Value, (i64, String)> {
    match method {
        "tools/list" => {
            Ok(json!({ "tools": serde_json::from_str::<Value>(TOOLS_JSON).expect("TOOLS_JSON") }))
        }
        "tools/call" => call_tool(params),
        _ => Err((-32601, format!("unknown method `{method}`"))),
    }
}

fn bad(msg: impl Into<String>) -> (i64, String) {
    (-32602, msg.into())
}
fn sarg<'a>(a: &'a Value, k: &str) -> Option<&'a str> {
    a.get(k).and_then(Value::as_str)
}
fn csv(a: &Value, k: &str) -> Option<String> {
    let s = a
        .get(k)?
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(",");
    (!s.is_empty()).then_some(s)
}

fn call_tool(params: &Value) -> Result<Value, (i64, String)> {
    let name = sarg(params, "name").ok_or_else(|| bad("missing tool `name`"))?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let (payload, untrusted) = match name {
        "mod_wcet_analyze" => (tool_analyze(&args)?, true),
        "mod_wcet_diff" => (tool_diff(&args)?, true),
        "mod_asm_mca" => (tool_asm_mca(&args)?, true),
        "mod_wcet_explain" => (tool_explain(&args)?, false),
        "mod_hook_cadence" => (tool_hook_cadence(&args), false),
        _ => return Err(bad(format!("unknown tool `{name}`"))),
    };
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into());
    let mut res = json!({ "content": [{ "type": "text", "text": text }], "structuredContent": payload, "isError": false });
    if untrusted {
        horizon_mcp::mark_untrusted(&mut res);
    }
    Ok(res)
}

fn tool_analyze(a: &Value) -> Result<Value, (i64, String)> {
    let targets = resolve_targets(csv(a, "targets").as_deref()).map_err(bad)?;
    let domain_filter = sarg(a, "domain")
        .map(|d| Domain::parse(d).ok_or_else(|| bad(format!("unknown domain `{d}`"))))
        .transpose()?;
    let hook_filter = a
        .get("hooks")
        .and_then(Value::as_array)
        .map(|v| {
            v.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let opts = AnalyzeOptions {
        tool_version: env!("CARGO_PKG_VERSION"),
        targets,
        domain_filter,
        hook_filter,
        run_mca: !a.get("no_mca").and_then(Value::as_bool).unwrap_or(false),
        ..Default::default()
    };
    let budget = a
        .get("budget_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(1500) as usize;
    let mut report = analyze_path(Path::new(sarg(a, "path").unwrap_or(".")), opts);
    trim_for_token_budget(&mut report, budget, true);
    serde_json::to_value(&report).map_err(|e| (-32603, e.to_string()))
}

fn tool_diff(a: &Value) -> Result<Value, (i64, String)> {
    let base_p = sarg(a, "base").ok_or_else(|| bad("missing `base` path"))?;
    let head_arg = sarg(a, "head").unwrap_or(".");
    let read_rep = |p: &str, lbl: &str| -> Result<WcetReport, (i64, String)> {
        let s = fs::read_to_string(p).map_err(|e| bad(format!("cannot read `{p}`: {e}")))?;
        serde_json::from_str(&s).map_err(|e| bad(format!("invalid {lbl} JSON `{p}`: {e}")))
    };
    let (base, hp) = (read_rep(base_p, "baseline")?, Path::new(head_arg));
    let head = if hp.is_file() && hp.extension().and_then(|e| e.to_str()) == Some("json") {
        read_rep(head_arg, "head")?
    } else {
        analyze_path(
            hp,
            AnalyzeOptions {
                tool_version: env!("CARGO_PKG_VERSION"),
                run_mca: false,
                ..Default::default()
            },
        )
    };
    serde_json::to_value(diff_reports(&base, &head)).map_err(|e| (-32603, e.to_string()))
}

fn tool_asm_mca(a: &Value) -> Result<Value, (i64, String)> {
    let asm = match (sarg(a, "asm"), sarg(a, "asm_path")) {
        (Some(s), _) => s.to_owned(),
        (None, Some(p)) => {
            fs::read_to_string(p).map_err(|e| bad(format!("cannot read `{p}`: {e}")))?
        }
        _ => return Err(bad("provide either `asm` or `asm_path`")),
    };
    let targets = resolve_targets(csv(a, "cpus").as_deref()).map_err(bad)?;
    let hook = sarg(a, "hook").unwrap_or("asm_snippet");
    let show = a.get("show_asm").and_then(Value::as_bool).unwrap_or(false);
    let (loops, skipped, ver) = analyze_asm(&asm, hook, hook, &targets, true, show);
    Ok(json!({ "advisory_only": true, "llvm_mca": ver, "loops": loops, "skipped": skipped }))
}

fn tool_explain(a: &Value) -> Result<Value, (i64, String)> {
    let code = sarg(a, "code").ok_or_else(|| bad("missing `code`"))?;
    match explain(code) {
        Some(doc) => serde_json::to_value(doc).map_err(|e| (-32603, e.to_string())),
        None => Ok(
            json!({ "advisory_only": true, "code": code, "status": "unknown_or_retired", "known_codes": RULES.iter().map(|r| r.code).collect::<Vec<_>>() }),
        ),
    }
}

fn cadence_row(hook: &str, i: HookCadenceInfo) -> Value {
    json!({ "hook": hook, "cadence": i.cadence, "hot": i.cadence.is_hot(), "domain": i.domain, "thread": i.thread, "default_workload": i.cadence.default_workload(), "has_unchanged_lever": i.has_unchanged_lever })
}

fn tool_hook_cadence(a: &Value) -> Value {
    let rows: Vec<Value> = if let Some(list) = a.get("hooks").and_then(Value::as_array) {
        list.iter()
            .filter_map(Value::as_str)
            .map(|n| {
                cadence_row(
                    n.strip_prefix("hook:").unwrap_or(n),
                    classify_hook(n, None, None),
                )
            })
            .collect()
    } else {
        let q = sarg(a, "text").unwrap_or("").to_ascii_lowercase();
        KNOWN_HOOK_CADENCES
            .iter()
            .filter(|i| q.is_empty() || i.hook.to_ascii_lowercase().contains(&q))
            .map(|&i| cadence_row(i.hook, i))
            .collect()
    };
    json!({ "advisory_only": true, "hooks": rows })
}
