use super::*;
use crate::budgets::{Domain, resolve_targets};
use crate::cadence::{Cadence, classify_hook};
use crate::diff::{DiffVerdict, diff_reports};
use crate::schema::{Severity, WcetConfig};
use std::fs;
use tempfile::tempdir;

#[test]
fn cadence_distinguishes_world_open_block_entity_ticks_from_per_tick() {
    let open = classify_hook("block_entity_ticks", None, Some("server"));
    assert_eq!(open.cadence, Cadence::WorldOpen);
    assert!(!open.cadence.is_hot());
    assert_eq!(open.domain, Domain::None);

    let tick = classify_hook("block_entity_tick", None, Some("server"));
    assert_eq!(tick.cadence, Cadence::PerBlockEntityTick);
    assert!(tick.cadence.is_hot());
    assert_eq!(tick.domain, Domain::ServerTick);
    assert!(tick.has_unchanged_lever);

    let unknown = classify_hook("some_custom_one_off_hook", None, None);
    assert_eq!(unknown.cadence, Cadence::Unknown);
    assert!(!unknown.cadence.is_hot());
}

#[test]
fn wasm_scan_detects_alloc_host_call_div_and_scalar_f32_in_loops() {
    let wasm = wat::parse_str(
        r#"
        (module
          (import "std" "__rust_alloc" (func $alloc (param i32 i32) (result i32)))
          (import "horizon" "host_block_state" (func $block_state (param i32) (result i32)))
          (import "horizon" "read_data" (func $read_data (param i32) (result i32)))
          (func (export "horizon_hook") (param $n i32) (result f32)
            (local $i i32)
            (local $acc f32)
            (drop (call $block_state (i32.const 1)))
            (drop (call $block_state (i32.const 2)))
            (drop (call $block_state (i32.const 3)))
            (drop (call $read_data (i32.const 0)))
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
        )
        "#,
    )
    .expect("valid wat");

    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let report = analyze_wasm_bytes("demo_mod", "0.1.0", &wasm, &opts);
    assert!(report.advisory_only);
    assert_eq!(report.format, FORMAT);
    assert_eq!(report.schema_version, SCHEMA_VERSION);
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains(&"HW1002"), "missing HW1002 in {codes:?}");
    assert!(codes.contains(&"HW1101"), "missing HW1101 in {codes:?}");
    assert!(codes.contains(&"HW1102"), "missing HW1102 in {codes:?}");
    assert!(codes.contains(&"HW1201"), "missing HW1201 in {codes:?}");
    assert!(codes.contains(&"HW1501"), "missing HW1501 in {codes:?}");
    assert!(codes.contains(&"HW1601"), "missing HW1601 in {codes:?}");
    assert!(one_line_advisory(&report).is_some());
}

#[test]
fn source_scan_respects_cadence_gate_and_cargo_toml_suppressions() {
    let dir = tempdir().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("horizon-mod.toml"),
        "id = \"boiler_mod\"\nversion = \"0.2.0\"\n[wasm]\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("Cargo.toml"),
        r#"
[package]
name = "boiler_mod"
version = "0.2.0"

[package.metadata.horizon.wcet.workload.block_entity_tick]
typical = 50
heavy = 400

[[package.metadata.horizon.wcet.allow]]
code = "HW1701"
hook = "block_entity_tick"
reason = "boiler always updates temperature NBT every tick"
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("src/lib.rs"),
        r#"
pub struct Boiler;
impl Boiler {
    // World-open startup hook: blocking I/O allowed, never triggers hot-hook warnings.
    fn block_entity_ticks(&mut self) {
        let _ = std::fs::read_to_string("ok_at_startup.txt");
    }

    fn block_entity_tick(&mut self) {
        let _ = std::thread::sleep(std::time::Duration::from_millis(1));
        std::thread::spawn(|| {});
    }
}
"#,
    )
    .unwrap();

    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let report = analyze_mod_dir(dir.path(), &opts);
    assert_eq!(report.mod_info.id, "boiler_mod");
    assert_eq!(report.mod_info.kind, "wasm");

    // Workload override from Cargo.toml took effect.
    let be = report
        .hooks
        .iter()
        .find(|h| h.hook == "block_entity_tick")
        .expect("block_entity_tick discovered");
    assert_eq!(be.workload.calls_per_tick.typical, 50);
    assert_eq!(be.workload.calls_per_tick.heavy, 400);

    // Startup hook `block_entity_ticks` produced ZERO findings.
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.hook != "block_entity_ticks"),
        "world_open hook must never emit hot-path findings"
    );

    // HW1301 & HW1302 active on `block_entity_tick`; HW1701 suppressed with reason in JSON.
    let hw1301 = report
        .findings
        .iter()
        .find(|f| f.code == "HW1301")
        .expect("HW1301");
    assert!(!hw1301.suppressed);
    assert_eq!(hw1301.severity, Severity::Warn);

    let hw1701 = report
        .findings
        .iter()
        .find(|f| f.code == "HW1701")
        .expect("HW1701 preserved in JSON");
    assert!(hw1701.suppressed);
    assert!(
        hw1701
            .suppression_reason
            .as_deref()
            .unwrap_or("")
            .contains("temperature")
    );
    assert_eq!(report.summary.suppressed, 1);
}

#[test]
fn asm_extract_detects_stalls_and_runs_mca_when_available() {
    let asm = r#"
my_hot_loop:
.LBB0_1:
    movl (%rdi,%rcx,4), %eax
    xorl %edx, %edx
    divl %esi
    addl %eax, %r8d
    incq %rcx
    cmpq %r9, %rcx
    jne .LBB0_1
"#;
    let targets = resolve_targets(Some("znver2,skylake,znver5")).unwrap();
    let (loops, skipped, _ver) =
        asm_mca::analyze_asm(asm, "server_tick_post", "my_mod", &targets, true, true);
    assert_eq!(loops.len(), 1);
    assert!(
        loops[0]
            .asm_findings
            .contains(&"HW1501:int_div_in_loop".to_owned())
    );
    assert!(loops[0].asm.is_some());
    // Either llvm-mca ran on znver2/skylake or recorded skipped cleanly.
    assert!(!loops[0].mca.is_empty() || !skipped.is_empty());
}

#[test]
fn diff_reports_detects_new_and_resolved_findings_and_regressions() {
    let base_wasm =
        wat::parse_str(r#"(module (func (export "horizon_hook") (result i32) (i32.const 1)))"#)
            .unwrap();
    let head_wasm = wat::parse_str(
        r#"
        (module
          (import "std" "__rust_alloc" (func $alloc (param i32 i32) (result i32)))
          (func (export "horizon_hook") (param $n i32)
            (loop $l
              (drop (call $alloc (i32.const 32) (i32.const 8)))
              (br_if $l (local.get $n))
            )
          )
        )
        "#,
    )
    .unwrap();
    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let base = analyze_wasm_bytes("m", "1.0", &base_wasm, &opts);
    let head = analyze_wasm_bytes("m", "1.0", &head_wasm, &opts);
    let d = diff_reports(&base, &head);
    assert!(d.advisory_only);
    assert!(d.new_findings.iter().any(|f| f.code == "HW1002"));
    assert!(d.resolved_findings.is_empty());
    assert!(
        d.regressions
            .iter()
            .any(|r| r.verdict == DiffVerdict::Regression && r.cpu == "cortex-a55")
    );
}

#[test]
fn cargo_toml_metadata_rejects_empty_suppression_reason() {
    let cfg = WcetConfig::from_cargo_toml(
        r#"
[package]
name = "m"
[[package.metadata.horizon.wcet.allow]]
code = "HW1002"
reason = "   "
"#,
    )
    .unwrap();
    assert!(
        cfg.suppression_reason("HW1002", "block_entity_tick")
            .is_none()
    );
}

#[test]
fn hw1102_ignores_non_host_imports_and_only_tracks_host_or_data_reads() {
    let wasm = wat::parse_str(
        r#"
        (module
          (import "std" "memcpy" (func $memcpy (param i32)))
          (import "env" "dylink_helper" (func $dylink (param i32)))
          (import "horizon" "host_day_time" (func $day_time (result i32)))
          (func (export "horizon_hook")
            (call $memcpy (i32.const 1))
            (call $memcpy (i32.const 2))
            (call $memcpy (i32.const 3))
            (call $memcpy (i32.const 4))
            (call $dylink (i32.const 1))
            (call $dylink (i32.const 2))
            (call $dylink (i32.const 3))
            (drop (call $day_time))
            (drop (call $day_time))
            (drop (call $day_time))
          )
        )
        "#,
    )
    .expect("valid wat");
    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let report = analyze_wasm_bytes("imp_mod", "0.1.0", &wasm, &opts);
    let hw1102: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| f.code == "HW1102")
        .filter_map(|f| f.evidence.get("import").and_then(|v| v.as_str()))
        .collect();
    assert_eq!(hw1102, vec!["horizon::host_day_time"]);
    let by_imp = &report.hooks[0].static_metrics.by_import;
    assert!(!by_imp.contains_key("std::memcpy"));
    assert!(!by_imp.contains_key("env::dylink_helper"));
    assert_eq!(by_imp.get("horizon::host_day_time"), Some(&3));
}

#[test]
fn reachable_summary_does_not_double_count_helper_called_outside_and_inside_loop() {
    let wasm = wat::parse_str(
        r#"
        (module
          (import "std" "__rust_alloc" (func $alloc (param i32 i32) (result i32)))
          (import "horizon" "host_q" (func $host_q (result i32)))
          (func $helper
            (drop (call $alloc (i32.const 16) (i32.const 8)))
            (drop (call $host_q))
          )
          (func (export "outside_then_inside") (param $n i32)
            (call $helper)
            (loop $l
              (call $helper)
              (br_if $l (local.get $n))
            )
          )
          (func (export "inside_then_outside") (param $n i32)
            (loop $l
              (call $helper)
              (br_if $l (local.get $n))
            )
            (call $helper)
          )
        )
        "#,
    )
    .expect("valid wat");

    let analysis = wasm_scan::analyze_wasm(&wasm).expect("analyze");
    for exp_name in ["outside_then_inside", "inside_then_outside"] {
        let root = analysis.exports[exp_name];
        let s = wasm_scan::reachable_summary(&analysis, Some(root));
        assert_eq!(s.metrics.alloc_sites, 1, "{exp_name}: alloc_sites doubled");
        assert_eq!(
            s.metrics.alloc_sites_in_loops, 1,
            "{exp_name}: alloc_in_loops"
        );
        assert_eq!(
            s.metrics.host_call_sites, 1,
            "{exp_name}: host_call_sites doubled"
        );
        assert_eq!(
            s.metrics.host_calls_in_loops, 1,
            "{exp_name}: host_in_loops"
        );
        assert_eq!(
            s.metrics.by_import.get("horizon::host_q"),
            Some(&1),
            "{exp_name}: by_import doubled"
        );
    }
}

#[test]
fn wasm_scan_handles_try_table_inside_loop_without_breaking_loop_depth() {
    let wasm = wat::parse_str(
        r#"
        (module
          (import "std" "__rust_alloc" (func $alloc (param i32 i32) (result i32)))
          (func (export "horizon_hook") (param $n i32)
            (loop $l
              (try_table
                (nop)
              )
              (drop (call $alloc (i32.const 16) (i32.const 8)))
              (br_if $l (local.get $n))
            )
          )
        )
        "#,
    )
    .expect("valid try_table wat");
    let analysis = wasm_scan::analyze_wasm(&wasm).expect("analyze");
    let s = wasm_scan::reachable_summary(&analysis, Some(analysis.exports["horizon_hook"]));
    assert_eq!(s.metrics.alloc_sites, 1);
    assert_eq!(s.metrics.alloc_sites_in_loops, 1);
}

#[test]
fn wasm_symbol_boundary_matching_and_stripped_multi_hook_no_overcount() {
    // Boundary matching never matches `block_entity_ticks` for `block_entity_tick`.
    assert!(!wasm_symbol_matches_hook(
        "block_entity_ticks",
        "block_entity_tick"
    ));
    assert!(!wasm_symbol_matches_hook(
        "my_mod::block_entity_ticks",
        "block_entity_tick"
    ));
    assert!(!wasm_symbol_matches_hook(
        "_ZN6my_mod18block_entity_ticks17h0123456789abcdefE",
        "block_entity_tick"
    ));
    assert!(wasm_symbol_matches_hook(
        "block_entity_tick",
        "block_entity_tick"
    ));
    assert!(wasm_symbol_matches_hook(
        "my_mod::block_entity_tick",
        "block_entity_tick"
    ));
    assert!(wasm_symbol_matches_hook(
        "my_mod::block_entity_tick::h0123",
        "block_entity_tick"
    ));
    assert!(wasm_symbol_matches_hook(
        "_ZN6my_mod17block_entity_tick17h0123456789abcdefE",
        "block_entity_tick"
    ));

    // Stripped WASM (only `horizon_hook`) + 3 source hooks must NOT 3x attribute WASM metrics.
    let dir = tempdir().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("horizon-mod.toml"),
        "id = \"stripped_mod\"\nversion = \"0.1.0\"\n[wasm]\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("src/lib.rs"),
        r#"
        fn server_tick_pre() { let _ = 1; }
        fn server_tick_post() { let _ = 2; }
        fn block_entity_tick() { *reply = BlockEntityTickReply::Unchanged; }
        "#,
    )
    .unwrap();
    let stripped_wasm = wat::parse_str(
        r#"
        (module
          (import "horizon" "host_q" (func $q (result i32)))
          (func (export "horizon_hook")
            (drop (call $q)) (drop (call $q)) (drop (call $q)) (drop (call $q))
          )
        )
        "#,
    )
    .unwrap();
    let opts = AnalyzeOptions {
        wasm_bytes: Some(&stripped_wasm),
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let report = analyze_mod_dir(dir.path(), &opts);
    // Source hooks keep source-only metrics (0 WASM host calls); synthesized horizon_hook owns the 4 host calls once.
    let wasm_hooks: Vec<&HookReport> = report
        .hooks
        .iter()
        .filter(|h| h.static_metrics.host_call_sites == 4)
        .collect();
    assert_eq!(wasm_hooks.len(), 1);
    assert_eq!(wasm_hooks[0].hook, "horizon_hook");
    assert_eq!(
        report
            .findings
            .iter()
            .filter(|f| f.code == "HW1102")
            .count(),
        1
    );
}

#[test]
fn source_scan_handles_cfg_test_forms_comments_strings_and_cyclic_symlinks() {
    let dir = tempdir().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("horizon-mod.toml"),
        "id = \"lex_mod\"\nversion = \"0.1.0\"\n[native]\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("src/lib.rs"),
        r##"
#[cfg(test)]
mod tests;

#[cfg(test)]
use std::fs;

#[cfg(test)] mod inline_empty {}

pub fn server_tick_post() {
    let _url = "https://example.com/std::thread::sleep(1)";
    let _raw = r#"std::fs::read_to_string("x");"#;
    /* std::thread::sleep(d);
       /* nested { */
    */
    let _c = '{';
    let _q = '\'';
    let _ = std::thread::sleep(std::time::Duration::from_millis(1));
}

pub fn block_entity_tick<'a>(_s: &'a str) {
    let _u = "https://example.com";
    let _fake = "std::fs::read_to_string";
    // BlockEntityTickReply::Unchanged
}
"##,
    )
    .unwrap();

    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(dir.path().join("src"), dir.path().join("src/loop_dir"));
    }

    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let report = analyze_mod_dir(dir.path(), &opts);
    // Both real hooks after `#[cfg(test)] mod tests;` / `use` / `{}` were discovered.
    assert!(report.hooks.iter().any(|h| h.hook == "server_tick_post"));
    assert!(report.hooks.iter().any(|h| h.hook == "block_entity_tick"));
    // Only the real `thread::sleep` in `server_tick_post` fires HW1301 (none from strings/comments in block_entity_tick).
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "HW1301" && f.hook == "server_tick_post")
    );
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "HW1301" && f.hook == "block_entity_tick")
    );
    // Commented-out `// BlockEntityTickReply::Unchanged` does NOT suppress HW1701.
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "HW1701" && f.hook == "block_entity_tick")
    );
}

#[test]
fn asm_objdump_hex_bytes_and_aarch64_detection() {
    let x86_objdump = r#"
0000000000001000 <my_x86_loop>:
    1004: 8b 04 8f                      movl    (%rdi,%rcx,4), %eax
    1007: 31 d2                         xorl    %edx, %edx
    1009: f7 f6                         divl    %esi
    100b: 01 c0                         addl    %eax, %eax
    100d: 75 f5                         jne     0x1004 <my_x86_loop+0x4>
"#;
    assert_eq!(
        asm_mca::detect_asm_arch(x86_objdump),
        budgets::CpuArch::X86_64
    );
    let x86_loops = asm_mca::extract_inner_loops(x86_objdump, "hook");
    assert_eq!(x86_loops.len(), 1);
    assert_eq!(x86_loops[0].0, "my_x86_loop");
    assert!(
        asm_mca::detect_asm_stalls(&x86_loops[0].1).contains(&"HW1501:int_div_in_loop".to_owned())
    );

    let arm_objdump = r#"
0000000000002000 <my_arm_loop>:
    2004: b8617800      ldr     w0, [x0, x1, lsl #2]
    2008: 1ac20800      udiv    w0, w0, w2
    200c: 71000421      subs    w1, w1, #1
    2010: 54ffffa1      b.ne    0x2004 <my_arm_loop+0x4>
"#;
    assert_eq!(
        asm_mca::detect_asm_arch(arm_objdump),
        budgets::CpuArch::Aarch64
    );
    let arm_loops = asm_mca::extract_inner_loops(arm_objdump, "hook");
    assert_eq!(arm_loops.len(), 1);
    assert!(
        asm_mca::detect_asm_stalls(&arm_loops[0].1).contains(&"HW1501:int_div_in_loop".to_owned())
    );

    // Additional AArch64 cues without x0/w0/ldr.
    let arm_cues = "stp x29, x30, [sp, #-16]!\nsubs x8, x8, #1\neor x9, x9, x10\nb.eq .L1\nldp x29, x30, [sp], #16\n";
    assert_eq!(
        asm_mca::detect_asm_arch(arm_cues),
        budgets::CpuArch::Aarch64
    );
}

#[test]
fn distinct_findings_in_same_hook_have_distinct_stable_ids() {
    // Two distinct HW1102 imports in one hook.
    let wasm = wat::parse_str(
        r#"
        (module
          (import "horizon" "host_a" (func $a (result i32)))
          (import "horizon" "host_b" (func $b (result i32)))
          (func (export "horizon_hook")
            (drop (call $a)) (drop (call $a)) (drop (call $a))
            (drop (call $b)) (drop (call $b)) (drop (call $b))
          )
        )
        "#,
    )
    .unwrap();
    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let rep = analyze_wasm_bytes("multi_f", "0.1.0", &wasm, &opts);
    let hw1102: Vec<&Finding> = rep.findings.iter().filter(|f| f.code == "HW1102").collect();
    assert_eq!(
        hw1102.len(),
        2,
        "both distinct HW1102 imports must be reported"
    );
    assert_ne!(hw1102[0].id, hw1102[1].id);

    // Two distinct HW1501 stalls in one assembly loop.
    let asm = ".L0:\n  divl %esi\n  lock addl $1, (%rdi)\n  jne .L0\n";
    let asm_opts = AnalyzeOptions {
        asm_text: Some(asm),
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let rep_asm = analyze_content_mod("asm_m", "0.1.0", &asm_opts);
    let hw1501: Vec<&Finding> = rep_asm
        .findings
        .iter()
        .filter(|f| f.code == "HW1501")
        .collect();
    assert_eq!(
        hw1501.len(),
        2,
        "both distinct HW1501 stalls must be reported"
    );
    assert_ne!(hw1501[0].id, hw1501[1].id);
}

#[test]
fn trim_for_token_budget_measures_pretty_json_accurately() {
    let wasm = wat::parse_str(
        r#"
        (module
          (import "horizon" "host_a" (func $a (result i32)))
          (import "horizon" "host_b" (func $b (result i32)))
          (import "horizon" "host_c" (func $c (result i32)))
          (func (export "horizon_hook")
            (drop (call $a)) (drop (call $a)) (drop (call $a))
            (drop (call $b)) (drop (call $b)) (drop (call $b))
            (drop (call $c)) (drop (call $c)) (drop (call $c))
          )
        )
        "#,
    )
    .unwrap();
    let opts = AnalyzeOptions {
        run_mca: false,
        ..AnalyzeOptions::default()
    };
    let mut rep = analyze_wasm_bytes("trim_m", "0.1.0", &wasm, &opts);
    let pretty_before = serde_json::to_string_pretty(&rep).unwrap().len();
    let compact_before = serde_json::to_string(&rep).unwrap().len();
    assert!(pretty_before > compact_before);
    // Pick a token budget between compact and pretty sizes so pretty=true triggers trimming.
    let mid_tokens = ((compact_before + pretty_before) / 2) / 4;
    trim_for_token_budget(&mut rep, mid_tokens, true);
    assert!(rep.truncated);
}
