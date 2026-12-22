//! Assembly inner-loop extraction, stall detection (`HW1501`), and optional `llvm-mca` driver.

use crate::budgets::{CpuArch, CpuProfile};
use crate::schema::{LoopMcaEntry, LoopReport, SkippedItem, stable_id};
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

pub fn detect_llvm_mca_version() -> Option<(u32, String)> {
    let out = Command::new("llvm-mca").arg("--version").output().ok()?;
    let txt = out
        .status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout))?;
    let ver = txt
        .lines()
        .find(|l| l.contains("LLVM version"))?
        .split("LLVM version")
        .nth(1)?
        .split_whitespace()
        .next()?;
    Some((ver.split('.').next()?.parse().ok()?, ver.into()))
}

/// Strip `llvm-objdump` address prefix (`1004:`) and optional raw hex bytes (`8b 04 8f` / `b8617800`).
pub fn strip_objdump_prefix(line: &str) -> (Option<u64>, String) {
    let t = line.trim();
    let Some((addr, rest)) = t.split_once(':') else {
        return (None, t.into());
    };
    if addr.is_empty() || !addr.chars().all(|c| c.is_ascii_hexdigit()) || rest.trim().is_empty() {
        return (None, t.into());
    }
    let is_hex = |tok: &str, n: usize| tok.len() == n && tok.chars().all(|c| c.is_ascii_hexdigit());
    fn split(s: &str) -> Option<(&str, &str)> {
        let s = s.trim_start();
        (!s.is_empty()).then(|| {
            s.find(char::is_whitespace)
                .map_or((s, ""), |p| (&s[..p], s[p..].trim_start()))
        })
    }
    let mut cur = rest.trim_start();
    if let Some((tok, tail)) = split(cur)
        && is_hex(tok, 8)
        && !tail.is_empty()
    {
        cur = tail;
    } else {
        let mut stripped = false;
        while let Some((tok, tail)) = split(cur) {
            if !is_hex(tok, 2) {
                break;
            }
            if tail.is_empty() {
                cur = if stripped { "" } else { cur };
                break;
            }
            (cur, stripped) = (tail, true);
        }
    }
    (u64::from_str_radix(addr, 16).ok(), cur.into())
}

fn strip_sym(s: &str) -> &str {
    match s.find(" <") {
        Some(p) if s.ends_with('>') => s[..p].trim_end(),
        _ => s,
    }
}

pub fn detect_asm_arch(asm: &str) -> CpuArch {
    const ARM: &str =
        "cbnz|cbz|b.ne|b.eq|b.lt|ldr |str |stp |ldp |subs |adds |eor |orr |udiv |sdiv ";
    const X86: &str = "movq |movl |vaddps |jne |jb |idivl |divl ";
    let (mut a64, mut x86) = (0usize, 0usize);
    for line in asm.lines().take(200) {
        let (_, c) = strip_objdump_prefix(line);
        let is_a =
            c.contains("x0,") || c.contains("w0,") || ARM.split('|').any(|p| c.starts_with(p));
        let is_x = c.contains("%r")
            || c.contains("%xmm")
            || c.contains("%ymm")
            || X86.split('|').any(|p| c.starts_with(p));
        (a64, x86) = (a64 + usize::from(is_a), x86 + usize::from(is_x));
    }
    if a64 > x86 {
        CpuArch::Aarch64
    } else {
        CpuArch::X86_64
    }
}

const BRANCHES: &str = "jne|je|jl|jle|jg|jge|jb|jbe|ja|jae|jmp|b|b.ne|b.eq|b.lt|b.le|b.gt|b.ge|b.lo|b.ls|b.hi|b.hs|cbz|cbnz|tbz|tbnz";

pub fn extract_inner_loops(asm: &str, symbol_hint: &str) -> Vec<(String, Vec<String>)> {
    let parsed: Vec<(Option<u64>, String)> = asm.lines().map(strip_objdump_prefix).collect();
    let (mut labels, mut addrs, mut loops) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
    let mut sym = symbol_hint.to_owned();
    let collect = |sl: &[(Option<u64>, String)]| -> Vec<String> {
        sl.iter()
            .map(|(_, l)| strip_sym(l).to_owned())
            .filter(|s| {
                !s.is_empty()
                    && !s.ends_with(':')
                    && !matches!(s.as_bytes()[0], b'.' | b'#' | b';')
                    && !s.starts_with("//")
            })
            .collect()
    };

    for (idx, (addr, insn)) in parsed.iter().enumerate() {
        let t = insn.as_str();
        if t.is_empty() || matches!(t.as_bytes()[0], b';' | b'#') || t.starts_with("//") {
            continue;
        }
        if let Some(a) = *addr {
            addrs.insert(a, idx);
        }
        if let Some(lbl) = t.strip_suffix(':') {
            if !lbl.starts_with('.') {
                sym = match (lbl.find('<'), lbl.rfind('>')) {
                    (Some(s), Some(e)) if e > s + 1 => lbl[s + 1..e].into(),
                    _ => lbl.into(),
                };
            }
            labels.insert(lbl.to_owned(), idx);
            continue;
        }
        let Some(mn) = t.split_whitespace().next() else {
            continue;
        };
        if !BRANCHES.split('|').any(|b| b == mn) {
            continue;
        }
        let Some(tgt) = strip_sym(t)
            .split([',', ' ', '\t'])
            .rfind(|s| !s.is_empty())
        else {
            continue;
        };
        let start = labels
            .get(tgt)
            .filter(|&&s| s < idx && idx - s <= 128)
            .map(|&s| s + 1)
            .or_else(|| {
                let hex = tgt
                    .strip_prefix("0x")
                    .or_else(|| tgt.strip_prefix("0X"))
                    .unwrap_or(tgt);
                addrs
                    .get(&u64::from_str_radix(hex, 16).ok()?)
                    .copied()
                    .filter(|&s| s <= idx && idx - s <= 128)
            });
        if let Some(s) = start {
            let body = collect(&parsed[s..=idx]);
            if !body.is_empty() {
                loops.push((sym.clone(), body));
            }
        }
    }
    if loops.is_empty() {
        let body = collect(&parsed);
        if !body.is_empty() {
            loops.push((sym, body));
        }
    }
    loops
}

pub fn detect_asm_stalls(body: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for line in body {
        let low = line.to_ascii_lowercase();
        let m = low.split_whitespace().next().unwrap_or("");
        let checks = [
            (
                "div|divl|divq|idiv|idivl|idivq|udiv|sdiv"
                    .split('|')
                    .any(|d| d == m),
                "HW1501:int_div_in_loop",
            ),
            (
                matches!(m, "vmaskmovps" | "vmaskmovpd" | "vpmaskmovd"),
                "HW1501:masked_move_in_loop",
            ),
            (m == "vzeroupper", "HW1501:vzeroupper_in_loop"),
            (
                m == "lock" || m.starts_with("ldadd") || m.starts_with("cas") || m == "swpal",
                "HW1501:atomic_rmw_in_loop",
            ),
            (
                matches!(m, "call" | "callq" | "bl")
                    && "floorf|ceilf|roundf|truncf|floor@|ceil@|round@"
                        .split('|')
                        .any(|f| low.contains(f)),
                "HW1501:libm_rounding_in_loop",
            ),
        ];
        for (hit, tag) in checks {
            if hit && !out.iter().any(|s: &String| s == tag) {
                out.push(tag.into());
            }
        }
    }
    out
}

pub fn analyze_asm(
    asm: &str,
    hook: &str,
    sym_hint: &str,
    targets: &[&CpuProfile],
    run_mca: bool,
    show_asm: bool,
) -> (Vec<LoopReport>, Vec<SkippedItem>, Option<String>) {
    let (arch, extracted) = (detect_asm_arch(asm), extract_inner_loops(asm, sym_hint));
    let mca_ver = run_mca.then(detect_llvm_mca_version).flatten();
    let (mut skipped, mut eligible) = (Vec::new(), Vec::new());
    if run_mca && mca_ver.is_none() {
        skipped.push(SkippedItem::new(
            "mca",
            "llvm-mca not found on PATH; install LLVM to enable cycle-level modeling",
        ));
    }
    if let Some((major, ref ver)) = mca_ver {
        for &cpu in targets.iter().filter(|c| c.arch == arch) {
            if major < cpu.llvm_mca_min_version {
                let reason = format!(
                    "llvm-mca {ver} lacks {}; requires LLVM >= {}",
                    cpu.name, cpu.llvm_mca_min_version
                );
                skipped.push(SkippedItem {
                    layer: "mca".into(),
                    cpu: Some(cpu.name.into()),
                    reason,
                });
            } else {
                eligible.push(cpu);
            }
        }
    }
    let reports = extracted
        .into_iter()
        .enumerate()
        .map(|(idx, (sym, body))| {
            let (asm_findings, text) = (detect_asm_stalls(&body), body.join("\n"));
            let mca = eligible
                .iter()
                .filter_map(|cpu| run_llvm_mca(&body, cpu))
                .collect();
            let id = stable_id('l', &[hook, &sym, &idx.to_string(), &text]);
            LoopReport {
                id,
                hook: hook.into(),
                symbol: Some(sym),
                depth: 1,
                instruction_count: body.len(),
                mca,
                asm_findings,
                asm: show_asm.then_some(text),
                ..Default::default()
            }
        })
        .collect();
    (reports, skipped, mca_ver.map(|(_, v)| v))
}

pub fn run_llvm_mca(body: &[String], cpu: &CpuProfile) -> Option<LoopMcaEntry> {
    let args = [
        format!("-mtriple={}", cpu.arch.triple()),
        format!("-mcpu={}", cpu.name),
        "-iterations=100".into(),
        "-bottleneck-analysis=false".into(),
    ];
    let mut child = Command::new("llvm-mca")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        for l in body {
            let _ = writeln!(stdin, "{l}");
        }
    }
    let out = child.wait_with_output().ok()?;
    out.status
        .success()
        .then(|| parse_mca_stdout(&String::from_utf8_lossy(&out.stdout), cpu.name))
        .flatten()
}

pub fn parse_mca_stdout(stdout: &str, cpu_name: &str) -> Option<LoopMcaEntry> {
    let (mut ipc, mut rt, mut total, mut iters): (Option<f64>, Option<f64>, Option<f64>, f64) =
        (None, None, None, 100.0);
    for t in stdout.lines().map(str::trim) {
        if let Some(v) = t.strip_prefix("Iterations:")
            && let Ok(n) = v.trim().parse::<f64>()
            && n > 0.0
        {
            iters = n;
        } else if let Some(v) = t.strip_prefix("Total Cycles:") {
            total = v.trim().parse().ok();
        } else if let Some(v) = t.strip_prefix("IPC:") {
            ipc = v.trim().parse().ok();
        } else if let Some(v) = t.strip_prefix("Block RThroughput:") {
            rt = v.trim().parse().ok();
        }
    }
    let cpi = total
        .map(|tc| (tc / iters * 100.0).round() / 100.0)
        .or(rt)?;
    Some(LoopMcaEntry {
        cpu: cpu_name.into(),
        cycles_per_iter: cpi,
        ipc: ipc.unwrap_or(0.0),
        rthroughput: rt,
        bottleneck: None,
    })
}
