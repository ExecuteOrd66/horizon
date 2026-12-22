//! End-to-end contract tests for `cargo horizon-mod wcet`, `check` advisory integration,
//! artifact non-mutation (P4), and the `cargo horizon-mod mcp` server across MCP revisions.

use crate::{check, mcp, wcet};
use horizon_mcp::{
    CLIENT_CAPABILITIES_KEY, LEGACY, LIST_TTL_MS, MODERN, SERVER_INFO_KEY, UNTRUSTED_NOTICE,
    VERSION_KEY,
};
use horizon_mod_package::{Package, index::Kind, manifest::sha512_of};
use horizon_timing_analysis_core::schema::{
    FORMAT, ReportStatus, SCHEMA_VERSION, Severity, WcetReport,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn sha256_file_hex(path: &Path) -> String {
    let bytes = fs::read(path).expect("read file for sha256");
    let digest = Sha256::digest(&bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Valid Horizon shared WASM member (`dylink.0` + required exports + valid import namespaces)
/// crafted to trigger max-severity `warn` findings:
/// - `block_entity_tick`: alloc in loop (`HW1002`), host call in loop (`HW1101`), data read (`HW1201`)
/// - `entity_tick`: straight-line (0 loops => `Confidence::Medium`) heavy host calls (`HW1801` warn)
/// - `horizon_hook`: calls `block_entity_tick` so standalone `.hmod` inspection also warns.
fn max_severity_wasm_bytes() -> Vec<u8> {
    wat::parse_str(
        r#"
        (module
          (@custom "dylink.0" "\01\04\00\00\00\00")
          (import "env" "__rust_alloc" (func $alloc (param i32 i32) (result i32)))
          (import "horizon" "Host::block_state#v1" (func $block_state (param i32) (result i32)))
          (import "horizon" "Host::read_data#v1" (func $read_data (param i32) (result i32)))
          (func (export "horizon_layout"))
          (func (export "horizon_in"))
          (func $block_entity_tick (export "block_entity_tick") (param $n i32) (result f32)
            (local $i i32)
            (local $acc f32)
            (drop (call $read_data (i32.const 0)))
            (drop (call $block_state (i32.const 1)))
            (drop (call $block_state (i32.const 2)))
            (drop (call $block_state (i32.const 3)))
            (loop $l
              (drop (call $alloc (i32.const 64) (i32.const 8)))
              (drop (call $block_state (local.get $i)))
              (local.set $i (i32.div_u (local.get $i) (i32.const 3)))
              (local.set $acc (f32.add (local.get $acc) (f32.const 1.0)))
              (local.set $acc (f32.mul (local.get $acc) (f32.const 2.0)))
              (local.set $acc (f32.sub (local.get $acc) (f32.const 0.5)))
              (local.set $acc (f32.add (local.get $acc) (f32.const 0.25)))
              (br_if $l (i32.lt_u (local.get $i) (local.get $n)))
            )
            (local.get $acc)
          )
          (func (export "entity_tick")
            (drop (call $block_state (i32.const 1)))
            (drop (call $block_state (i32.const 2)))
            (drop (call $block_state (i32.const 3)))
            (drop (call $block_state (i32.const 4)))
            (drop (call $block_state (i32.const 5)))
            (drop (call $block_state (i32.const 6)))
            (drop (call $block_state (i32.const 7)))
            (drop (call $block_state (i32.const 8)))
            (drop (call $block_state (i32.const 9)))
            (drop (call $block_state (i32.const 10)))
          )
          (func (export "horizon_hook")
            (drop (call $block_entity_tick (i32.const 4)))
          )
        )
        "#,
    )
    .expect("valid max-severity WAT module")
}

/// Minimal valid Horizon shared WASM member with zero advisory warnings.
fn clean_wasm_bytes() -> Vec<u8> {
    wat::parse_str(
        r#"(module (@custom "dylink.0" "\01\04\00\00\00\00")
            (func (export "horizon_layout"))
            (func (export "horizon_in"))
            (func (export "horizon_hook")))"#,
    )
    .expect("valid clean WAT module")
}

fn write_hmod(dir: &Path, filename: &str, id: &str, wasm_bytes: Option<&[u8]>) -> PathBuf {
    let manifest = match wasm_bytes {
        Some(bytes) => format!(
            "id = \"{id}\"\nname = \"Test {id}\"\nversion = \"0.1.0\"\napi = \"0.2\"\n\
             capabilities = [\"registries\"]\n[wasm]\nsha512 = \"{}\"\ntoolchain = \"1.99.1\"\nbuilt_with = \"test\"\n",
            sha512_of(bytes)
        ),
        None => format!(
            "id = \"{id}\"\nname = \"Test {id}\"\nversion = \"0.1.0\"\napi = \"0.2\"\n\
             capabilities = [\"registries\"]\n"
        ),
    };
    let files: Vec<(&str, &[u8])> = match wasm_bytes {
        Some(bytes) => vec![("mod.wasm", bytes)],
        None => vec![],
    };
    let path = dir.join(filename);
    fs::write(&path, Package::write_files(&manifest, &files).unwrap()).unwrap();
    path
}

fn create_max_severity_workspace(root: &Path, wasm_bytes: &[u8]) {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("horizon-mod.toml"),
        format!(
            "id = \"heavy_mod\"\nname = \"Heavy Mod\"\nversion = \"0.1.0\"\napi = \"0.2\"\n\
             capabilities = [\"registries\"]\n[wasm]\nsha512 = \"{}\"\ntoolchain = \"1.99.1\"\nbuilt_with = \"test\"\n",
            sha512_of(wasm_bytes)
        ),
    )
    .unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"heavy_mod\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/lib.rs"),
        r#"
pub struct HeavyMod;

impl HeavyMod {
    pub fn block_entity_tick(&mut self) {
        let _ = std::thread::sleep(std::time::Duration::from_millis(1));
        std::thread::spawn(|| {});
    }

    pub fn entity_tick(&mut self) {
        let _ = 1;
    }
}
"#,
    )
    .unwrap();
    fs::write(root.join("mod.wasm"), wasm_bytes).unwrap();
}

#[test]
fn p1_never_block_contract_across_wcet_and_check() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("heavy_mod");
    let heavy_wasm = max_severity_wasm_bytes();
    create_max_severity_workspace(&ws, &heavy_wasm);

    let heavy_hmod = write_hmod(tmp.path(), "heavy_mod.hmod", "heavy_mod", Some(&heavy_wasm));
    let clean_wasm = clean_wasm_bytes();
    let clean_wasm_hmod = write_hmod(
        tmp.path(),
        "clean_wasm.hmod",
        "clean_wasm",
        Some(&clean_wasm),
    );
    let clean_content_hmod = write_hmod(tmp.path(), "clean_content.hmod", "clean_content", None);
    let corrupt_wasm = tmp.path().join("corrupt.wasm");
    fs::write(&corrupt_wasm, b"not-a-valid-wasm-binary").unwrap();

    let ws_s = ws.to_str().unwrap();
    let heavy_hmod_s = heavy_hmod.to_str().unwrap();
    let wasm_s = ws.join("mod.wasm");
    let wasm_s = wasm_s.to_str().unwrap();
    let corrupt_s = corrupt_wasm.to_str().unwrap();

    // 1. Workspace JSON analysis exits Ok(()) and contains all 6 max-severity `warn` findings.
    let json_out = wcet::run_to_string(&args(&[ws_s, "--format", "json", "--no-mca"]))
        .expect("wcet json on max-severity workspace must exit Ok");
    let report: WcetReport = serde_json::from_str(&json_out).expect("valid WcetReport JSON");
    assert!(report.advisory_only);
    assert_eq!(report.format, FORMAT);
    assert_eq!(report.schema_version, SCHEMA_VERSION);
    assert_eq!(report.status, ReportStatus::Ok);

    for expected_code in ["HW1002", "HW1101", "HW1201", "HW1301", "HW1302", "HW1801"] {
        let found = report
            .findings
            .iter()
            .find(|f| f.code == expected_code && f.severity == Severity::Warn && !f.suppressed);
        assert!(
            found.is_some(),
            "expected unsuppressed warn finding {expected_code}; got {:?}",
            report
                .findings
                .iter()
                .map(|f| (&f.code, f.severity, f.suppressed))
                .collect::<Vec<_>>()
        );
    }

    // 2. Text & JSON outputs on workspace, .hmod, and .wasm all exit Ok(()).
    let text_ws = wcet::run_to_string(&args(&[ws_s, "--no-mca"])).expect("wcet text on workspace");
    assert!(text_ws.contains("advisory only, never blocks"), "{text_ws}");
    assert!(text_ws.contains("HW1002"), "{text_ws}");

    let text_hmod =
        wcet::run_to_string(&args(&[heavy_hmod_s, "--no-mca"])).expect("wcet text on .hmod");
    assert!(text_hmod.contains("HW1002"), "{text_hmod}");

    let json_hmod = wcet::run_to_string(&args(&[heavy_hmod_s, "--format", "json", "--no-mca"]))
        .expect("wcet json on .hmod");
    let hmod_report: WcetReport = serde_json::from_str(&json_hmod).unwrap();
    assert!(hmod_report.advisory_only);
    assert!(hmod_report.summary.warn > 0);

    let json_wasm = wcet::run_to_string(&args(&[wasm_s, "--format", "json", "--no-mca"]))
        .expect("wcet json on .wasm");
    let wasm_report: WcetReport = serde_json::from_str(&json_wasm).unwrap();
    assert!(wasm_report.advisory_only);

    // 3. `--explain` exits Ok(()) for both known and unknown/retired codes in text & json.
    let exp_text = wcet::run_to_string(&args(&["--explain", "HW1002"])).expect("explain text");
    assert!(exp_text.contains("HW1002"), "{exp_text}");
    let exp_json = wcet::run_to_string(&args(&["--explain", "HW1002", "--format", "json"]))
        .expect("explain json");
    let exp_val: Value = serde_json::from_str(&exp_json).unwrap();
    assert_eq!(exp_val["code"], "HW1002");

    let unk_text = wcet::run_to_string(&args(&["--explain", "HW9999"])).expect("unknown text");
    assert!(unk_text.contains("HW9999"), "{unk_text}");
    let unk_json = wcet::run_to_string(&args(&["--explain", "HW9999", "--format", "json"]))
        .expect("unknown json");
    let unk_val: Value = serde_json::from_str(&unk_json).unwrap();
    assert_eq!(unk_val["status"], "unknown_or_retired");
    assert_eq!(unk_val["advisory_only"], true);

    // 4. `--baseline` exits Ok(()) for both valid and unreadable baseline files.
    let baseline_path = tmp.path().join("baseline.json");
    let baseline_s = baseline_path.to_str().unwrap();
    wcet::run_to_string(&args(&[
        clean_wasm_hmod.to_str().unwrap(),
        "--format",
        "json",
        "--no-mca",
        "--out",
        baseline_s,
    ]))
    .expect("write baseline report via --out");
    assert!(baseline_path.is_file());

    let diff_text = wcet::run_to_string(&args(&[ws_s, "--no-mca", "--baseline", baseline_s]))
        .expect("baseline diff text");
    assert!(diff_text.contains("Horizon Mod WCET Diff"), "{diff_text}");

    let diff_json = wcet::run_to_string(&args(&[
        ws_s,
        "--format",
        "json",
        "--no-mca",
        "--baseline",
        baseline_s,
    ]))
    .expect("baseline diff json");
    let diff_val: Value = serde_json::from_str(&diff_json).unwrap();
    assert_eq!(diff_val["advisory_only"], true);
    assert!(!diff_val["new_findings"].as_array().unwrap().is_empty());

    let missing_baseline = tmp.path().join("does_not_exist.json");
    let missing_s = missing_baseline.to_str().unwrap();
    let bad_base_text = wcet::run_to_string(&args(&[ws_s, "--no-mca", "--baseline", missing_s]))
        .expect("unreadable baseline text must still exit Ok");
    assert!(
        bad_base_text.contains("could not be read"),
        "{bad_base_text}"
    );

    let bad_base_json = wcet::run_to_string(&args(&[
        ws_s,
        "--format",
        "json",
        "--no-mca",
        "--baseline",
        missing_s,
    ]))
    .expect("unreadable baseline json must still exit Ok");
    let bad_base_report: WcetReport = serde_json::from_str(&bad_base_json).unwrap();
    assert_eq!(bad_base_report.status, ReportStatus::Degraded);
    assert!(
        bad_base_report
            .skipped
            .iter()
            .any(|s| s.layer == "baseline_diff")
    );

    // 5. Degraded / corrupt `.wasm` input exits Ok(()) and records `Degraded` status cleanly.
    let corrupt_text =
        wcet::run_to_string(&args(&[corrupt_s, "--no-mca"])).expect("corrupt wasm text must Ok");
    assert!(corrupt_text.contains("wasm_static"), "{corrupt_text}");

    let corrupt_json = wcet::run_to_string(&args(&[corrupt_s, "--format", "json", "--no-mca"]))
        .expect("corrupt wasm json must Ok");
    let corrupt_report: WcetReport = serde_json::from_str(&corrupt_json).unwrap();
    assert_eq!(corrupt_report.status, ReportStatus::Degraded);
    assert!(corrupt_report.advisory_only);
    assert!(
        corrupt_report
            .skipped
            .iter()
            .any(|s| s.layer == "wasm_static")
    );

    // 6. `check::check` never blocks on max-severity `.hmod`, and emits `"advisory"` ONLY when
    //    warn findings exist (omitting `"advisory"` for clean wasm and clean content `.hmod`).
    let heavy_check = check::check(&heavy_hmod, Kind::Mod, None, None)
        .expect("check::check must succeed on max-severity wasm .hmod");
    assert!(heavy_check.wasm);
    assert!(
        heavy_check.advisory.is_some(),
        "expected advisory line for max-severity wasm .hmod"
    );
    let heavy_json = heavy_check.json();
    assert!(
        heavy_json
            .get("advisory")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("advisory:")),
        "expected advisory string in check JSON: {heavy_json}"
    );
    assert!(heavy_check.text().contains("advisory:"));

    let clean_wasm_check = check::check(&clean_wasm_hmod, Kind::Mod, None, None)
        .expect("check::check must succeed on clean wasm .hmod");
    assert!(clean_wasm_check.wasm);
    assert!(clean_wasm_check.advisory.is_none());
    assert!(
        clean_wasm_check.json().get("advisory").is_none(),
        "clean wasm .hmod must omit advisory key"
    );

    let clean_content_check = check::check(&clean_content_hmod, Kind::Mod, None, None)
        .expect("check::check must succeed on clean content .hmod");
    assert!(!clean_content_check.wasm);
    assert!(clean_content_check.advisory.is_none());
    assert!(
        clean_content_check.json().get("advisory").is_none(),
        "clean content .hmod must omit advisory key"
    );
}

#[test]
fn p4_non_mutation_preserves_artifact_sha256() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("non_mut_mod");
    let wasm_bytes = max_severity_wasm_bytes();
    create_max_severity_workspace(&ws, &wasm_bytes);

    let wasm_path = ws.join("mod.wasm");
    let hmod_path = write_hmod(
        tmp.path(),
        "non_mut_mod.hmod",
        "non_mut_mod",
        Some(&wasm_bytes),
    );

    let wasm_before = sha256_file_hex(&wasm_path);
    let hmod_before = sha256_file_hex(&hmod_path);

    let ws_s = ws.to_str().unwrap();
    let wasm_s = wasm_path.to_str().unwrap();
    let hmod_s = hmod_path.to_str().unwrap();

    for cmd in [
        args(&[ws_s, "--no-mca"]),
        args(&[ws_s, "--format", "json", "--no-mca"]),
        args(&[wasm_s, "--no-mca"]),
        args(&[wasm_s, "--format", "json", "--no-mca"]),
        args(&[hmod_s, "--no-mca"]),
        args(&[hmod_s, "--format", "json", "--no-mca"]),
    ] {
        wcet::run_to_string(&cmd).expect("wcet::run must succeed");
    }

    assert_eq!(
        sha256_file_hex(&wasm_path),
        wasm_before,
        "mod.wasm must be byte-identical after wcet::run"
    );
    assert_eq!(
        sha256_file_hex(&hmod_path),
        hmod_before,
        ".hmod archive must be byte-identical after wcet::run"
    );
}

fn mcp_request(id: i64, method: &str, params: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
}

fn with_modern_meta(mut params: Value) -> Value {
    let mut meta = Map::new();
    meta.insert(VERSION_KEY.to_owned(), json!(MODERN));
    meta.insert(CLIENT_CAPABILITIES_KEY.to_owned(), json!({}));
    params["_meta"] = Value::Object(meta);
    params
}

fn send_mcp(req: Value) -> Value {
    let server = mcp::server();
    let mut app = mcp::handle_method;
    server
        .handle_line(&req.to_string(), &mut app)
        .expect("request must yield a JSON-RPC reply")
}

fn has_untrusted_notice(result: &Value) -> bool {
    result["content"]
        .as_array()
        .is_some_and(|blocks| blocks.iter().any(|b| b["text"] == UNTRUSTED_NOTICE))
}

#[test]
fn mcp_protocol_modern_and_legacy_cover_all_tools_untrusted_and_budget_truncation() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("mcp_heavy");
    let heavy_wasm = max_severity_wasm_bytes();
    create_max_severity_workspace(&ws, &heavy_wasm);
    let clean_hmod = write_hmod(
        tmp.path(),
        "mcp_clean.hmod",
        "mcp_clean",
        Some(&clean_wasm_bytes()),
    );
    let baseline_json = tmp.path().join("mcp_baseline.json");
    wcet::run_to_string(&args(&[
        clean_hmod.to_str().unwrap(),
        "--format",
        "json",
        "--no-mca",
        "--out",
        baseline_json.to_str().unwrap(),
    ]))
    .expect("create baseline for mod_wcet_diff");

    let ws_s = ws.to_str().unwrap();
    let baseline_s = baseline_json.to_str().unwrap();
    let sample_asm = r#"
hot_div_loop:
.LBB0_1:
    movl (%rdi,%rcx,4), %eax
    xorl %edx, %edx
    divl %esi
    addl %eax, %r8d
    incq %rcx
    cmpq %r9, %rcx
    jne .LBB0_1
"#;

    let expected_tools = [
        "mod_wcet_analyze",
        "mod_wcet_diff",
        "mod_asm_mca",
        "mod_wcet_explain",
        "mod_hook_cadence",
    ];

    // --- 1. Modern stateless protocol (2026-07-28) ---
    let discover = send_mcp(mcp_request(1, "server/discover", json!({})));
    assert_eq!(discover["result"]["resultType"], "complete");
    assert_eq!(
        discover["result"]["supportedVersions"],
        json!([MODERN, LEGACY])
    );
    assert_eq!(
        discover["result"]["_meta"][SERVER_INFO_KEY]["name"],
        "cargo-horizon-mod"
    );

    let list_modern = send_mcp(mcp_request(2, "tools/list", with_modern_meta(json!({}))));
    let list_res = &list_modern["result"];
    assert_eq!(list_res["resultType"], "complete");
    assert_eq!(list_res["ttlMs"], json!(LIST_TTL_MS));
    assert_eq!(list_res["cacheScope"], "public");
    assert_eq!(
        list_res["_meta"][SERVER_INFO_KEY]["name"],
        "cargo-horizon-mod"
    );
    let modern_names: Vec<&str> = list_res["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for tool in expected_tools {
        assert!(
            modern_names.contains(&tool),
            "missing {tool} in {modern_names:?}"
        );
    }

    // Call all 5 tools on 2026-07-28 and verify framing, untrusted notice, and truncation.
    let analyze_modern = send_mcp(mcp_request(
        3,
        "tools/call",
        with_modern_meta(json!({
            "name": "mod_wcet_analyze",
            "arguments": { "path": ws_s, "no_mca": true }
        })),
    ));
    let res = &analyze_modern["result"];
    assert_eq!(res["resultType"], "complete");
    assert_eq!(res["isError"], false);
    assert!(
        has_untrusted_notice(res),
        "mod_wcet_analyze must carry UNTRUSTED_NOTICE"
    );
    assert_eq!(res["structuredContent"]["advisory_only"], true);

    let analyze_trimmed = send_mcp(mcp_request(
        4,
        "tools/call",
        with_modern_meta(json!({
            "name": "mod_wcet_analyze",
            "arguments": { "path": ws_s, "no_mca": true, "budget_tokens": 200 }
        })),
    ));
    let trimmed_res = &analyze_trimmed["result"];
    assert_eq!(trimmed_res["resultType"], "complete");
    assert!(has_untrusted_notice(trimmed_res));
    assert_eq!(
        trimmed_res["structuredContent"]["truncated"],
        json!(true),
        "small budget_tokens must set truncated: true: {}",
        trimmed_res["structuredContent"]
    );

    let diff_modern = send_mcp(mcp_request(
        5,
        "tools/call",
        with_modern_meta(json!({
            "name": "mod_wcet_diff",
            "arguments": { "base": baseline_s, "head": ws_s }
        })),
    ));
    let diff_res = &diff_modern["result"];
    assert_eq!(diff_res["resultType"], "complete");
    assert!(
        has_untrusted_notice(diff_res),
        "mod_wcet_diff must carry UNTRUSTED_NOTICE"
    );
    assert_eq!(diff_res["structuredContent"]["advisory_only"], true);
    assert!(
        !diff_res["structuredContent"]["new_findings"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let asm_modern = send_mcp(mcp_request(
        6,
        "tools/call",
        with_modern_meta(json!({
            "name": "mod_asm_mca",
            "arguments": {
                "asm": sample_asm,
                "hook": "server_tick_post",
                "cpus": ["znver2", "skylake"],
                "show_asm": true
            }
        })),
    ));
    let asm_res = &asm_modern["result"];
    assert_eq!(asm_res["resultType"], "complete");
    assert!(
        has_untrusted_notice(asm_res),
        "mod_asm_mca must carry UNTRUSTED_NOTICE"
    );
    assert_eq!(asm_res["structuredContent"]["advisory_only"], true);
    let asm_findings = asm_res["structuredContent"]["loops"][0]["asm_findings"]
        .as_array()
        .unwrap();
    assert!(
        asm_findings
            .iter()
            .any(|v| v.as_str() == Some("HW1501:int_div_in_loop")),
        "expected HW1501 in {asm_findings:?}"
    );

    let explain_modern = send_mcp(mcp_request(
        7,
        "tools/call",
        with_modern_meta(json!({
            "name": "mod_wcet_explain",
            "arguments": { "code": "HW1002" }
        })),
    ));
    let explain_res = &explain_modern["result"];
    assert_eq!(explain_res["resultType"], "complete");
    assert!(
        !has_untrusted_notice(explain_res),
        "built-in rule catalog does not contain mod-provided text"
    );
    assert_eq!(explain_res["structuredContent"]["code"], "HW1002");

    let cadence_modern = send_mcp(mcp_request(
        8,
        "tools/call",
        with_modern_meta(json!({
            "name": "mod_hook_cadence",
            "arguments": { "hooks": ["block_entity_tick", "block_entity_ticks"] }
        })),
    ));
    let cadence_res = &cadence_modern["result"];
    assert_eq!(cadence_res["resultType"], "complete");
    assert!(!has_untrusted_notice(cadence_res));
    let rows = cadence_res["structuredContent"]["hooks"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["cadence"], "per_block_entity_tick");
    assert_eq!(rows[0]["hot"], true);
    assert_eq!(rows[1]["cadence"], "world_open");
    assert_eq!(rows[1]["hot"], false);

    // --- 2. Legacy handshake protocol (2025-06-18) ---
    let init = send_mcp(mcp_request(
        10,
        "initialize",
        json!({ "protocolVersion": LEGACY }),
    ));
    assert_eq!(init["result"]["protocolVersion"], LEGACY);
    assert_eq!(init["result"]["serverInfo"]["name"], "cargo-horizon-mod");
    assert!(init["result"].get("resultType").is_none());

    let list_legacy = send_mcp(mcp_request(11, "tools/list", json!({})));
    assert!(list_legacy["result"].get("resultType").is_none());
    assert!(list_legacy["result"].get("ttlMs").is_none());
    assert_eq!(list_legacy["result"]["tools"].as_array().unwrap().len(), 5);

    for (req_id, tool_name, arguments, expect_untrusted) in [
        (
            12,
            "mod_wcet_analyze",
            json!({ "path": ws_s, "no_mca": true, "budget_tokens": 200 }),
            true,
        ),
        (
            13,
            "mod_wcet_diff",
            json!({ "base": baseline_s, "head": ws_s }),
            true,
        ),
        (
            14,
            "mod_asm_mca",
            json!({ "asm": sample_asm, "cpus": ["znver2"] }),
            true,
        ),
        (15, "mod_wcet_explain", json!({ "code": "HW1801" }), false),
        (16, "mod_hook_cadence", json!({ "text": "tick" }), false),
    ] {
        let reply = send_mcp(mcp_request(
            req_id,
            "tools/call",
            json!({ "name": tool_name, "arguments": arguments }),
        ));
        let res = &reply["result"];
        assert!(
            res.get("resultType").is_none(),
            "legacy 2025-06-18 must omit resultType for {tool_name}"
        );
        assert_eq!(res["isError"], false, "{tool_name}: {reply}");
        assert_eq!(
            has_untrusted_notice(res),
            expect_untrusted,
            "unexpected UNTRUSTED_NOTICE presence for {tool_name}"
        );
        if tool_name == "mod_wcet_analyze" {
            assert_eq!(res["structuredContent"]["truncated"], json!(true));
        }
    }
}

#[test]
fn hmod_content_corrupt_and_missing_asm_never_fallback_or_block() {
    let tmp = tempdir().unwrap();
    // Put a noisy hot hook in the parent directory to verify `.hmod` NEVER falls back to parent!
    fs::create_dir_all(tmp.path().join("src")).unwrap();
    fs::write(
        tmp.path().join("src/lib.rs"),
        "pub fn server_tick_post() { std::thread::sleep(std::time::Duration::from_millis(5)); }\n",
    )
    .unwrap();

    // 1. Content-only `.hmod` -> clean `Ok`, `kind == "content"`, 0 hooks, 0 findings.
    let content_hmod = write_hmod(tmp.path(), "content_only.hmod", "content_only", None);
    let out = wcet::run_to_string(&args(&[
        content_hmod.to_str().unwrap(),
        "--format",
        "json",
        "--no-mca",
    ]))
    .expect("content-only .hmod must succeed");
    let rep: WcetReport = serde_json::from_str(&out).unwrap();
    assert_eq!(rep.status, ReportStatus::Ok);
    assert_eq!(rep.mod_info.id, "content_only");
    assert_eq!(rep.mod_info.kind, "content");
    assert!(
        rep.hooks.is_empty(),
        "must not scan parent dir: {:?}",
        rep.hooks
    );
    assert!(
        rep.findings.is_empty(),
        "must not emit parent findings: {:?}",
        rep.findings
    );

    // 2. Corrupt `.hmod` -> exit Ok, `ReportStatus::Degraded`, skipped layer `"hmod"`, 0 findings.
    let corrupt_hmod = tmp.path().join("corrupt.hmod");
    fs::write(&corrupt_hmod, b"not-a-valid-zip-archive").unwrap();
    let out_bad = wcet::run_to_string(&args(&[
        corrupt_hmod.to_str().unwrap(),
        "--format",
        "json",
        "--no-mca",
    ]))
    .expect("corrupt .hmod must still exit Ok");
    let bad_rep: WcetReport = serde_json::from_str(&out_bad).unwrap();
    assert_eq!(bad_rep.status, ReportStatus::Degraded);
    assert!(bad_rep.advisory_only);
    assert!(bad_rep.findings.is_empty());
    assert!(
        bad_rep.skipped.iter().any(|s| s.layer == "hmod"),
        "expected skipped layer `hmod`, got {:?}",
        bad_rep.skipped
    );

    // 3. Unreadable `--asm` file -> exit Ok, `ReportStatus::Degraded`, skipped layer `"asm"`,
    //    and NOT the misleading "no assembly input (--asm) provided" message.
    let missing_asm = tmp.path().join("missing.s");
    let out_asm = wcet::run_to_string(&args(&[
        content_hmod.to_str().unwrap(),
        "--format",
        "json",
        "--asm",
        missing_asm.to_str().unwrap(),
    ]))
    .expect("missing --asm must still exit Ok");
    let asm_rep: WcetReport = serde_json::from_str(&out_asm).unwrap();
    assert_eq!(asm_rep.status, ReportStatus::Degraded);
    assert!(
        asm_rep
            .skipped
            .iter()
            .any(|s| s.layer == "asm" && s.reason.contains("could not read")),
        "expected skipped layer `asm`, got {:?}",
        asm_rep.skipped
    );
    assert!(
        asm_rep
            .skipped
            .iter()
            .all(|s| !s.reason.contains("no assembly input")),
        "must not emit misleading no-asm message: {:?}",
        asm_rep.skipped
    );
}
