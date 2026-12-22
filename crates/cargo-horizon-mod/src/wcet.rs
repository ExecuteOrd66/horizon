//! `cargo horizon-mod wcet`: advisory-only static WCET & performance guidance (P1 never-block, P4 read-only).

use crate::cli::{Flag, Positionals, Spec};
use horizon_timing_analysis_core::budgets::{Domain, resolve_targets};
use horizon_timing_analysis_core::diff::diff_reports;
use horizon_timing_analysis_core::explain::{RULES, explain};
use horizon_timing_analysis_core::schema::{ReportStatus, SkippedItem, WcetReport};
use horizon_timing_analysis_core::{
    AnalyzeOptions, analyze_content_mod, analyze_mod_dir, analyze_wasm_bytes, degraded_report,
    one_line_advisory, render_text_summary,
};
use std::fs;
use std::io::{self, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

pub const ADVISORY_ENV: &str = "HORIZON_MOD_ADVISORY";

pub(crate) const WCET_SPEC: Spec = Spec {
    command: "wcet",
    usage: "cargo horizon-mod wcet [<path>] [--target a55,a53,znver2,znver4,znver5,skylake,alderlake|all] [--domain server_tick|client_frame|worldgen] [--format text|json] [--out FILE] [--baseline FILE] [--no-mca] [--asm FILE] [--show-asm] [--explain CODE]",
    flags: &[
        Flag::value("--target"),
        Flag::value("--domain"),
        Flag::value("--format"),
        Flag::value("--out"),
        Flag::value("--baseline"),
        Flag::bool("--no-mca"),
        Flag::value("--asm"),
        Flag::bool("--show-asm"),
        Flag::value("--explain"),
    ],
    positionals: Positionals::at_most(1),
    passthrough: false,
};

fn write_json(out: &mut dyn Write, val: &impl serde::Serialize) -> Result<(), String> {
    let s = serde_json::to_string_pretty(val).unwrap_or_else(|_| "{}".into());
    writeln!(out, "{s}").map_err(|e| e.to_string())
}

pub(crate) fn run(args: &[String], stdout: &mut dyn Write) -> Result<(), String> {
    let p = WCET_SPEC.parse(args)?;
    let fmt = p.value("--format").unwrap_or("text");
    if fmt != "text" && fmt != "json" {
        return Err(format!(
            "unknown `--format` value `{fmt}` (expected `text` or `json`)"
        ));
    }
    if let Some(code) = p.value("--explain") {
        return run_explain(code, fmt, stdout);
    }
    let targets = resolve_targets(p.value("--target"))?;
    let domain_filter = match p.value("--domain") {
        Some(raw) => Some(Domain::parse(raw).ok_or_else(|| format!("unknown `--domain` value `{raw}` (expected server_tick, client_frame, worldgen, or none)"))?),
        None => None,
    };
    let target_path = PathBuf::from(p.positionals().first().copied().unwrap_or("."));
    let (asm_text, asm_err) = match p.value("--asm") {
        Some(f) => match fs::read_to_string(f) {
            Ok(s) => (Some(s), None),
            Err(e) => (
                None,
                Some(format!("could not read `--asm` file `{f}`: {e}")),
            ),
        },
        None => (None, None),
    };
    let opts = AnalyzeOptions {
        tool_version: env!("CARGO_PKG_VERSION"),
        targets,
        domain_filter,
        asm_text: asm_text.as_deref(),
        run_mca: !p.has("--no-mca") && asm_err.is_none(),
        show_asm: p.has("--show-asm"),
        ..Default::default()
    };
    let mut report = analyze_path(&target_path, opts);
    if let Some(reason) = asm_err {
        report.status = ReportStatus::Degraded;
        report.skipped.push(SkippedItem::new("asm", reason));
    }
    if let Some(out_p) = p.value("--out")
        && let Ok(pretty) = serde_json::to_string_pretty(&report)
    {
        let _ = fs::write(out_p, format!("{pretty}\n"));
    }
    if let Some(base_p) = p.value("--baseline") {
        return emit_baseline_diff(base_p, &report, fmt, stdout);
    }
    if fmt == "json" {
        write_json(stdout, &report)
    } else {
        write!(stdout, "{}", render_text_summary(&report)).map_err(|e| e.to_string())
    }
}

fn emit_baseline_diff(
    base_p: &str,
    report: &WcetReport,
    fmt: &str,
    out: &mut dyn Write,
) -> Result<(), String> {
    match fs::read_to_string(base_p)
        .ok()
        .and_then(|s| serde_json::from_str::<WcetReport>(&s).ok())
    {
        Some(b) => {
            let d = diff_reports(&b, report);
            if fmt == "json" {
                return write_json(out, &d);
            }
            let (r, i, n, res) = (
                d.regressions.len(),
                d.improvements.len(),
                d.new_findings.len(),
                d.resolved_findings.len(),
            );
            writeln!(out, "Horizon Mod WCET Diff (advisory only): {r} regression(s), {i} improvement(s), {n} new finding(s), {res} resolved finding(s)").map_err(|e| e.to_string())
        }
        None if fmt == "json" => {
            let mut deg = report.clone();
            deg.status = ReportStatus::Degraded;
            deg.skipped.push(SkippedItem::new(
                "baseline_diff",
                format!("could not read baseline report `{base_p}`"),
            ));
            write_json(out, &deg)
        }
        None => {
            writeln!(
                out,
                "advisory: baseline `{base_p}` could not be read; showing current report."
            )
            .map_err(|e| e.to_string())?;
            write!(out, "{}", render_text_summary(report)).map_err(|e| e.to_string())
        }
    }
}

fn run_explain(code: &str, fmt: &str, out: &mut dyn Write) -> Result<(), String> {
    if let Some(d) = explain(code) {
        if fmt == "json" {
            return write_json(out, d);
        }
        let (c, t, sev, sum, arm, bef, aft, doc) = (
            d.code,
            d.title,
            d.default_severity.as_str(),
            d.summary,
            d.arm_vs_desktop,
            d.before,
            d.after,
            d.doc,
        );
        return writeln!(out, "{c} — {t} [{sev}]\n\nSummary:\n  {sum}\n\nCortex-A53/A55 vs Desktop:\n  {arm}\n\nBefore:\n{bef}\n\nAfter:\n{aft}\n\nReference: {doc}").map_err(|e| e.to_string());
    }
    if fmt == "json" {
        writeln!(out, "{}", serde_json::json!({ "advisory_only": true, "code": code, "status": "unknown_or_retired" })).map_err(|e| e.to_string())
    } else {
        let known = RULES.iter().map(|r| r.code).collect::<Vec<_>>().join(", ");
        writeln!(
            out,
            "Unknown or retired advisory code `{code}`. Known codes: {known}"
        )
        .map_err(|e| e.to_string())
    }
}

pub(crate) fn analyze_path(path: &Path, opts: AnalyzeOptions<'_>) -> WcetReport {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if path.is_file() && ext == "wasm" {
        let bytes = fs::read(path).unwrap_or_default();
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("wasm_mod");
        return analyze_wasm_bytes(id, "0.0.0", &bytes, &opts);
    }
    if path.is_file() && ext == "hmod" {
        return match read_hmod(path) {
            Hmod::Wasm(id, ver, bytes) => analyze_wasm_bytes(&id, &ver, &bytes, &opts),
            Hmod::Content(id, ver) => analyze_content_mod(&id, &ver, &opts),
            Hmod::Invalid(id, reason) => {
                degraded_report(&id, "0.0.0", "hmod", "hmod", reason, &opts)
            }
        };
    }
    let existing = find_existing_wasm(path);
    let dir_opts = AnalyzeOptions {
        wasm_bytes: existing.as_deref(),
        ..opts
    };
    analyze_mod_dir(path, &dir_opts)
}

pub(crate) fn advisory_enabled() -> bool {
    std::env::var(ADVISORY_ENV).map_or(true, |v| {
        let t = v.trim();
        t != "0" && !t.eq_ignore_ascii_case("false")
    })
}

fn run_fast(f: impl FnOnce(AnalyzeOptions<'static>) -> Option<WcetReport>) -> Option<String> {
    if !advisory_enabled() {
        return None;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let opts = AnalyzeOptions {
            tool_version: env!("CARGO_PKG_VERSION"),
            targets: resolve_targets(Some("a55,znver2")).ok()?,
            run_mca: false,
            ..Default::default()
        };
        one_line_advisory(&f(opts)?)
    }))
    .ok()
    .flatten()
}

pub(crate) fn fast_advisory_for_dir(root: &Path) -> Option<String> {
    run_fast(|opts| Some(analyze_path(root, opts)))
}

pub(crate) fn fast_advisory_for_hmod(path: &Path) -> Option<String> {
    run_fast(|opts| {
        let Hmod::Wasm(id, ver, bytes) = read_hmod(path) else {
            return None;
        };
        Some(analyze_wasm_bytes(&id, &ver, &bytes, &opts))
    })
}

enum Hmod {
    Wasm(String, String, Vec<u8>),
    Content(String, String),
    Invalid(String, String),
}

fn find_existing_wasm(root: &Path) -> Option<Vec<u8>> {
    let direct = root.join("mod.wasm");
    if direct.is_file() {
        return fs::read(&direct).ok();
    }
    for e in fs::read_dir(root.join("target").join("horizon-mod"))
        .ok()?
        .flatten()
    {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) == Some("hmod")
            && let Hmod::Wasm(_, _, b) = read_hmod(&p)
        {
            return Some(b);
        }
    }
    None
}

fn read_hmod(path: &Path) -> Hmod {
    let fb = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("hmod")
        .to_owned();
    let file = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) => return Hmod::Invalid(fb, format!("cannot open .hmod archive: {e}")),
    };
    let mut arc = match zip::ZipArchive::new(file) {
        Ok(a) => a,
        Err(e) => return Hmod::Invalid(fb, format!("invalid .hmod zip archive: {e}")),
    };
    let (mut id, mut ver) = (fb, "0.0.0".to_owned());
    if let Ok(mut e) = arc.by_name("horizon-mod.toml") {
        let mut text = String::new();
        if e.read_to_string(&mut text).is_ok() {
            let (mid, mver, _) =
                horizon_timing_analysis_core::source_scan::parse_manifest_meta(&text);
            if let Some(s) = mid {
                id = s;
            }
            if let Some(s) = mver {
                ver = s;
            }
        }
    }
    match arc.by_name("mod.wasm") {
        Ok(mut e) => {
            let mut buf = Vec::new();
            match e.read_to_end(&mut buf) {
                Ok(_) => Hmod::Wasm(id, ver, buf),
                Err(err) => Hmod::Invalid(id, format!("cannot read mod.wasm from .hmod: {err}")),
            }
        }
        Err(zip::result::ZipError::FileNotFound) => Hmod::Content(id, ver),
        Err(err) => Hmod::Invalid(id, format!("invalid mod.wasm entry in .hmod: {err}")),
    }
}

#[cfg(test)]
pub(crate) fn run_to_string(args: &[String]) -> Result<String, String> {
    let mut buf = Vec::new();
    run(args, &mut buf)?;
    String::from_utf8(buf).map_err(|e| e.to_string())
}

pub(crate) fn write_advisory_line(line: Option<String>, out: &mut dyn Write) -> io::Result<()> {
    if let Some(msg) = line {
        writeln!(out, "{msg}")?;
    }
    Ok(())
}
