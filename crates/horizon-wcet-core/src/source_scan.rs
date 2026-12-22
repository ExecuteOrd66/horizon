//! Lightweight Rust source & manifest scanner (read-only, never follows symlinks).

use crate::cadence::{KNOWN_HOOK_CADENCES, classify_hook};
use crate::schema::WcetConfig;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

macro_rules! scan_dto {
    ($($(#[$m:meta])* struct $n:ident { $($f:ident : $t:ty),* $(,)? };)*) => {
        $(#[derive(Clone, Debug)] $(#[$m])* pub struct $n { $(pub $f: $t),* })*
    };
}

scan_dto! {
    #[derive(PartialEq, Eq)] struct DiscoveredHook { hook: String, symbol: String, file: String, line: u32, body: String };
    #[derive(PartialEq, Eq)] struct SourceHazard { code: &'static str, hook: String, file: String, line: u32, detail: String };
    #[derive(Default)] struct ModSourceScan { mod_id: String, mod_version: String, mod_kind: String, config: WcetConfig, hooks: Vec<DiscoveredHook>, hazards: Vec<SourceHazard> };
}

/// Extract `(id, version, kind)` from `horizon-mod.toml`.
pub fn parse_manifest_meta(text: &str) -> (Option<String>, Option<String>, Option<&'static str>) {
    let Ok(v) = toml::from_str::<toml::Value>(text) else {
        return (None, None, None);
    };
    let get = |k| {
        v.get("mod")
            .and_then(|m| m.get(k))
            .or_else(|| v.get(k))
            .and_then(toml::Value::as_str)
            .map(str::to_owned)
    };
    let kind = if v.get("wasm").is_some() {
        Some("wasm")
    } else if v.get("native").is_some() {
        Some("native")
    } else {
        None
    };
    (get("id"), get("version"), kind)
}

pub fn scan_mod_dir(root: &Path) -> ModSourceScan {
    let id = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let mut scan = ModSourceScan {
        mod_id: id.into(),
        mod_version: "0.0.0".into(),
        mod_kind: "content".into(),
        ..Default::default()
    };
    if let Ok(txt) = fs::read_to_string(root.join("horizon-mod.toml")) {
        let (mid, mver, mkind) = parse_manifest_meta(&txt);
        if let Some(s) = mid {
            scan.mod_id = s;
        }
        if let Some(s) = mver {
            scan.mod_version = s;
        }
        if let Some(k) = mkind {
            scan.mod_kind = k.into();
        }
    }
    if let Ok(txt) = fs::read_to_string(root.join("Cargo.toml")) {
        if scan.mod_kind == "content" {
            scan.mod_kind = "native".into();
        }
        if let Ok(cfg) = WcetConfig::from_cargo_toml(&txt) {
            scan.config = cfg;
        }
    }
    let mut files = Vec::new();
    collect_rs_files(&root.join("src"), &mut files);
    files.sort();
    let known: BTreeSet<&str> = KNOWN_HOOK_CADENCES.iter().map(|h| h.hook).collect();
    for path in files {
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        scan_rust_file(&rel, &content, &known, &mut scan);
    }
    scan
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let Ok(ft) = e.file_type() else { continue };
        let p = e.path();
        if ft.is_dir() {
            collect_rs_files(&p, out);
        } else if ft.is_file() && p.extension().and_then(|x| x.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

#[derive(Clone, Copy, Default)]
enum Lex {
    #[default]
    Code,
    Str,
    Raw(usize),
    Block(u32),
}

/// Strip `//`, nested `/* ... */`, string/raw-string literals, and char literals from one Rust line.
fn sanitize_rust_line(line: &str, mode: &mut Lex) -> String {
    let (b, mut out, mut i) = (line.as_bytes(), String::with_capacity(line.len()), 0);
    while i < b.len() {
        let p = b.get(i..i + 2);
        match *mode {
            Lex::Block(d) => match p {
                Some(b"/*") => (*mode, i) = (Lex::Block(d + 1), i + 2),
                Some(b"*/") => {
                    (*mode, i) = (if d == 1 { Lex::Code } else { Lex::Block(d - 1) }, i + 2);
                    out.push(' ');
                }
                _ => i += 1,
            },
            Lex::Raw(h)
                if b[i] == b'"'
                    && b.get(i + 1..i + 1 + h)
                        .is_some_and(|s| s.iter().all(|&c| c == b'#')) =>
            {
                (*mode, i) = (Lex::Code, i + 1 + h);
                out.push(' ');
            }
            Lex::Raw(_) => i += 1,
            Lex::Str if b[i] == b'\\' => {
                i += 1 + line
                    .get(i + 1..)
                    .and_then(|s| s.chars().next())
                    .map_or(0, char::len_utf8)
            }
            Lex::Str if b[i] == b'"' => {
                (*mode, i) = (Lex::Code, i + 1);
                out.push(' ');
            }
            Lex::Str => i += 1,
            Lex::Code if p == Some(b"//") => break,
            Lex::Code if p == Some(b"/*") => {
                (*mode, i) = (Lex::Block(1), i + 2);
                out.push(' ');
            }
            Lex::Code => {
                let prev_id = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
                if !prev_id && let Some((adv, h)) = raw_str_start(b, i) {
                    (*mode, i) = (Lex::Raw(h), i + adv);
                    out.push(' ');
                } else if b[i] == b'"' {
                    (*mode, i) = (Lex::Str, i + 1);
                    out.push(' ');
                } else if b[i] == b'\''
                    && let Some(end_q) = char_lit_end(line, i)
                {
                    i = end_q + 1;
                    out.push(' ');
                } else {
                    let ch = line[i..].chars().next().expect("utf8");
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
    }
    out
}

fn raw_str_start(b: &[u8], i: usize) -> Option<(usize, usize)> {
    let mut k = i + usize::from(matches!(b[i], b'b' | b'c') && b.get(i + 1) == Some(&b'r'));
    if b.get(k) != Some(&b'r') {
        return None;
    }
    k += 1;
    let h0 = k;
    while b.get(k) == Some(&b'#') {
        k += 1;
    }
    (b.get(k) == Some(&b'"')).then_some((k + 1 - i, k - h0))
}

fn char_lit_end(line: &str, q: usize) -> Option<usize> {
    let b = line.as_bytes();
    if b.get(q + 1) == Some(&b'\\') {
        return match b.get(q + 2) {
            Some(&b'u') => line[q + 3..]
                .find('\'')
                .filter(|&o| {
                    b[q + 3..q + 3 + o]
                        .iter()
                        .all(|c| c.is_ascii_hexdigit() || matches!(c, b'{' | b'}' | b'_'))
                })
                .map(|o| q + 3 + o),
            Some(&b'x') => (b.get(q + 5) == Some(&b'\'')).then_some(q + 5),
            Some(_) => (b.get(q + 3) == Some(&b'\'')).then_some(q + 3),
            None => None,
        };
    }
    let ch = line[q + 1..].chars().next().filter(|&c| c != '\'')?;
    let end = q + 1 + ch.len_utf8();
    (b.get(end) == Some(&b'\'')).then_some(end)
}

fn scan_rust_file(rel: &str, content: &str, known: &BTreeSet<&str>, scan: &mut ModSourceScan) {
    let mut mode = Lex::Code;
    let lines: Vec<String> = content
        .lines()
        .map(|l| sanitize_rust_line(l, &mut mode))
        .collect();
    let (mut in_test, mut depth, mut saw_brace, mut i) = (false, 0i32, false, 0usize);

    while i < lines.len() {
        let t = lines[i].trim();
        let test_code = if let Some(after) = t.strip_prefix("#[cfg(test)]") {
            (in_test, depth, saw_brace) = (true, 0, false);
            Some(after)
        } else {
            in_test.then_some(t)
        };
        if let Some(code) = test_code {
            for ch in code.chars() {
                if ch == '{' {
                    (depth, saw_brace) = (depth + 1, true);
                } else if ch == '}' {
                    depth -= 1;
                    if saw_brace && depth <= 0 {
                        in_test = false;
                        break;
                    }
                } else if ch == ';' && !saw_brace && depth == 0 {
                    in_test = false;
                    break;
                }
            }
            i += 1;
            continue;
        }
        let Some(name) = parse_fn_name(t) else {
            i += 1;
            continue;
        };
        let cand = known.contains(name)
            || name.ends_with("_tick")
            || name.ends_with("_tick_pre")
            || name.ends_with("_tick_post")
            || name.starts_with("render_");
        let (end_idx, body) = extract_fn_body(&lines, i);
        let ln = (i + 1) as u32;
        if cand {
            let info = classify_hook(name, None, None);
            let sym = format!("{}::{name}", scan.mod_id);
            scan.hooks.push(DiscoveredHook {
                hook: name.into(),
                symbol: sym,
                file: rel.into(),
                line: ln,
                body: body.clone(),
            });
            if info.cadence.is_hot() {
                scan_hazards(name, rel, i, &lines[i..=end_idx], true, scan);
                if info.has_unchanged_lever && !body.contains("Unchanged") {
                    let detail =
                        "block_entity_tick never sets BlockEntityTickReply::Unchanged".into();
                    scan.hazards.push(SourceHazard {
                        code: "HW1701",
                        hook: name.into(),
                        file: rel.into(),
                        line: ln,
                        detail,
                    });
                }
            }
        } else {
            scan_hazards(name, rel, i, &lines[i..=end_idx], false, scan);
        }
        i = end_idx + 1;
    }
}

const HAZARD_RULES: &[(&str, bool, &str, &str)] = &[
    (
        "HW1301",
        true,
        "blocking I/O or sleep in hot hook",
        "std::fs::|File::open|File::create|std::net::|TcpStream::|thread::sleep(",
    ),
    (
        "HW1302",
        false,
        "ad-hoc thread or pool spawn",
        "thread::spawn(|thread::Builder|ThreadPoolBuilder",
    ),
    (
        "HW1201",
        true,
        "data/asset read inside hot hook",
        "read_data(|read_asset(|read_resource(",
    ),
];

fn scan_hazards(
    hook: &str,
    file: &str,
    start: usize,
    slice: &[String],
    hot: bool,
    scan: &mut ModSourceScan,
) {
    let mut seen = [false; 3];
    for (off, raw) in slice.iter().enumerate() {
        let l = raw.trim();
        if l.is_empty() {
            continue;
        }
        for (idx, &(code, hot_only, label, pats)) in HAZARD_RULES.iter().enumerate() {
            if !seen[idx] && (!hot_only || hot) && pats.split('|').any(|p| l.contains(p)) {
                seen[idx] = true;
                let (detail, line) = (format!("{label}: `{l}`"), (start + off + 1) as u32);
                scan.hazards.push(SourceHazard {
                    code,
                    hook: hook.into(),
                    file: file.into(),
                    line,
                    detail,
                });
            }
        }
    }
}

fn parse_fn_name(t: &str) -> Option<&str> {
    let rest = ["pub(crate) fn ", "pub(super) fn ", "pub fn ", "fn "]
        .iter()
        .find_map(|p| t.strip_prefix(p))?;
    let name = rest.split(['(', '<', ' ']).next()?.trim();
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then_some(name)
}

fn extract_fn_body(lines: &[String], start: usize) -> (usize, String) {
    let (mut depth, mut opened, mut out) = (0i32, false, String::new());
    for (idx, line) in lines.iter().enumerate().skip(start) {
        out.push_str(line);
        out.push('\n');
        for ch in line.chars() {
            if ch == '{' {
                (depth, opened) = (depth + 1, true);
            } else if ch == '}' {
                depth -= 1;
            }
        }
        if (opened && depth <= 0) || (!opened && line.trim_end().ends_with(';')) {
            return (idx, out);
        }
    }
    (lines.len().saturating_sub(1), out)
}
