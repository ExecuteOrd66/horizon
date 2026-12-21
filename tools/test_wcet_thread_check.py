#!/usr/bin/env python3
"""Unit tests for tools/wcet_thread_check.py and tools/wcet_manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import wcet_thread_check as wtc


SAMPLE_X86_CLEAN_OBJDUMP = """\
unpack_bench:	file format elf64-x86-64

Disassembly of section .text:

000000000001e440 <horizon_simd::unpack::unpack_u4_to_u16_avx2>:
   1e440:      	xorl	%r10d, %r10d
   1e480:      	vmovdqu	(%rdi,%r10), %ymm1
   1e486:      	vpsrlw	$0x4, %ymm1, %ymm2
   1e48b:      	vpand	%ymm0, %ymm1, %ymm1
   1e4d6:      	addq	$0x20, %r10
   1e4da:      	cmpq	%r10, %r9
   1e4dd:      	jne	0x1e480 <horizon_simd::unpack::unpack_u4_to_u16_avx2+0x40>
   1e4fc:      	vzeroupper
   1e4ff:      	retq
"""

SAMPLE_X86_STALLS_OBJDUMP = """\
bad_kernel:	file format elf64-x86-64

Disassembly of section .text:

0000000000001000 <horizon_core::noise::perlin::add_volume_full::h0123456789abcdef>:
    1000:      	popcntq	%rdi, %rax
    1004:      	lzcntl	%esi, %ecx
    1010:      	vfmadd213pd	%ymm1, %ymm2, %ymm0
    1015:      	vmaskmovps	%ymm4, %ymm3, (%rdi)
    1018:      	vmaskmovps	(%rsi), %ymm3, %ymm5
    101a:      	vzeroupper
    101d:      	callq	0x2000 <floorf@plt>
    1020:      	callq	0x2100 <horizon_core::math::round_up>
    1022:      	divl	%ecx
    1024:      	lock incq	(%rdx)
    1028:      	xchgq	%rax, (%rbx)
    102b:      	mfence
    102e:      	pdepq	%rcx, %rdx, %rax
    1032:      	vpgatherdd	%ymm2, (%rdi,%ymm1,4), %ymm0
    1037:      	addq	$0x1, %r8
    103b:      	cmpq	%r9, %r8
    103e:      	jne	0x1010 <horizon_core::noise::perlin::add_volume_full+0x10>
    1040:      	vzeroupper
    1043:      	retq
"""

# Cold panic block placed physically inside a loop span + a tiny CAS retry loop.
SAMPLE_X86_COLD_PANIC_AND_CAS_OBJDUMP = """\
edge_cases:	file format elf64-x86-64

Disassembly of section .text:

0000000000002000 <horizon_world::chunk::compact_demo>:
    2000:      	movl	(%rdi), %eax
    2002:      	movl	%eax, %ecx
    2004:      	incl	%ecx
    2006:      	lock cmpxchgl	%ecx, (%rdi)
    200a:      	jne	0x2002 <horizon_world::chunk::compact_demo+0x2>
    2010:      	vmovdqu	(%rsi,%r8), %ymm0
    2015:      	cmpq	%rdx, %r8
    2018:      	jae	0x2020 <horizon_world::chunk::compact_demo+0x20>
    201a:      	jmp	0x2030 <horizon_world::chunk::compact_demo+0x30>
    2020:      	vzeroupper
    2023:      	callq	0x9000 <core::panicking::panic_bounds_check>
    2028:      	ud2
    2030:      	addq	$0x20, %r8
    2034:      	cmpq	%r9, %r8
    2037:      	jb	0x2010 <horizon_world::chunk::compact_demo+0x10>
    2039:      	vzeroupper
    203c:      	retq
"""

# Real captured llvm-objdump AArch64 NEON disassembly from horizon-simd.
SAMPLE_ARM64_REAL_OBJDUMP = """\
libhorizon_simd.rlib(horizon_simd.o):	file format elf64-littleaarch64

Disassembly of section .text._RNvNtCs_12horizon_simd6unpack21unpack_u4_to_u16_neon:

0000000000000000 <horizon_simd::unpack::unpack_u4_to_u16_neon>:
      24:      	movi	v0.16b, #0xf
      28:      	add	x11, x2, #0x20
      34:      	ldr	q1, [x12], #0x10
      38:      	subs	x13, x13, #0x1
      3c:      	and	v2.16b, v1.16b, v0.16b
      40:      	ushr	v1.16b, v1.16b, #0x4
      44:      	zip1	v3.16b, v2.16b, v1.16b
      48:      	zip2	v1.16b, v2.16b, v1.16b
      4c:      	ushll	v2.8h, v3.8b, #0x0
      50:      	ushll2	v3.8h, v3.16b, #0x0
      54:      	ushll	v4.8h, v1.8b, #0x0
      58:      	ushll2	v1.8h, v1.16b, #0x0
      5c:      	stp	q2, q3, [x11, #-0x20]
      60:      	stp	q4, q1, [x11], #0x40
      64:      	b.ne	0x34 <horizon_simd::unpack::unpack_u4_to_u16_neon+0x34>
      90:      	adrp	x12, 0x0 <horizon_simd::unpack::unpack_u4_to_u16_neon>
      94:      	ret
"""

SAMPLE_ARM_STALLS_ASM = """\
horizon_world::block_collision_scan::step:
.Lloop:
    udiv x0, x1, x2
    ldaddal x3, x3, [x4]
    bl __aarch64_ldadd4_acq_rel
    fmla v0.4s, v1.4s, v2.4s
    bl floorf
    subs x5, x5, #1
    b.ne .Lloop
    ret
"""

SAMPLE_MCA_ZNVER4 = """\
Iterations:        100
Instructions:      1900
Total Cycles:      567
Total uOps:        1900

Dispatch Width:    6
uOps Per Cycle:    3.35
IPC:               3.35
Block RThroughput: 5.5


Cycles with backend pressure increase [ 94.36% ]
Throughput Bottlenecks:
  Resource Pressure       [ 89.42% ]
  - Zn4FP0  [ 2.82% ]
  - Zn4FP1  [ 89.24% ]
  - Zn4FP2  [ 89.24% ]
  Data Dependencies:      [ 85.71% ]
  - Register Dependencies [ 85.71% ]
  - Memory Dependencies   [ 0.00% ]

Instruction Info:
[1]    [2]    [3]    [4]    [5]    [6]    Instructions:
 1      8     0.33    *                   vmovdqu (%rdi,%r10), %ymm1
 1      1     1.00                        vpsrlw  $4, %ymm1, %ymm2

Resources:
[0]   - Zn4FP0
[1]   - Zn4FP1
[2]   - Zn4FP2

Resource pressure per iteration:
[0]    [1]    [2]
0.50   5.50   5.50
"""

SAMPLE_MCA_CORTEX_A55 = """\
Iterations:        100
Instructions:      1300
Total Cycles:      2201
Total uOps:        1500

Dispatch Width:    2
uOps Per Cycle:    0.68
IPC:               0.59
Block RThroughput: 7.0


Instruction Info:
[1]    [2]    [3]    [4]    [5]    [6]    Instructions:
 2      5     2.00    *                   ldr q1, [x12], #0x10
 1      4     1.00                        zip1 v3.16b, v2.16b, v1.16b

Resources:
[0.0] - CortexA55UnitALU
[0.1] - CortexA55UnitALU
[1]   - CortexA55UnitB
[3.0] - CortexA55UnitFPALU
[3.1] - CortexA55UnitFPALU
[6]   - CortexA55UnitLd

Resource pressure per iteration:
[0.0]  [0.1]  [1]    [3.0]  [3.1]  [6]
0.50   0.50   1.00   3.00   4.00   2.00
"""


class AsmStallDetectionTests(unittest.TestCase):
    def test_clean_avx2_loop_ignores_epilogue_vzeroupper(self):
        symbols = wtc.parse_objdump_lines(SAMPLE_X86_CLEAN_OBJDUMP.splitlines())
        self.assertEqual(len(symbols), 1)
        loops = wtc.find_inner_loops(symbols[0])
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].start_addr, 0x1E480)
        self.assertEqual(loops[0].end_addr, 0x1E4DD)
        self.assertEqual(wtc.scan_symbol_asm(symbols[0], strict_ieee=True), [])

    def test_detects_x86_stalls_atomics_zen2_bmi2_and_exact_libm(self):
        symbols = wtc.parse_objdump_lines(SAMPLE_X86_STALLS_OBJDUMP.splitlines())
        findings = wtc.scan_symbol_asm(symbols[0], strict_ieee=True)
        by_cat: dict[str, list[wtc.AsmFinding]] = {}
        for f in findings:
            by_cat.setdefault(f.category, []).append(f)

        self.assertEqual({f.mnemonic for f in by_cat["forbidden-isa"]}, {"popcntq", "lzcntl"})
        self.assertEqual(by_cat["fma-contraction"][0].severity, "error")
        # Masked store is error; masked load is warning.
        mm_sevs = {f.addr: f.severity for f in by_cat["masked-move"]}
        self.assertEqual(mm_sevs, {"0x1015": "error", "0x1018": "warning"})
        # Epilogue vzeroupper at 0x1040 is ignored; in-loop 0x101a is flagged.
        self.assertEqual([f.addr for f in by_cat["vzeroupper-in-loop"]], ["0x101a"])
        # Exact libm call `floorf@plt` is warning; Horizon helper `round_up` must NOT match!
        self.assertEqual(len(by_cat["libm-in-loop"]), 1)
        self.assertEqual(by_cat["libm-in-loop"][0].severity, "warning")
        self.assertIn("floorf", by_cat["libm-in-loop"][0].mnemonic)
        # Lock, implicit-lock xchg [mem], and mfence all caught.
        self.assertEqual({f.mnemonic for f in by_cat["lock-in-loop"]}, {"lock incq", "xchgq", "mfence"})
        # Zen 2 microcoded pdep and vector gather caught as warnings.
        self.assertEqual(by_cat["zen2-microcoded-bmi2"][0].severity, "warning")
        self.assertEqual(by_cat["gather-in-loop"][0].severity, "warning")

    def test_ignores_cold_panic_vzeroupper_and_tiny_cas_retry_loops(self):
        symbols = wtc.parse_objdump_lines(SAMPLE_X86_COLD_PANIC_AND_CAS_OBJDUMP.splitlines())
        findings = wtc.scan_symbol_asm(symbols[0], strict_ieee=True)
        # Neither the 4-insn CAS retry loop (2002..200a) nor the cold panic block's vzeroupper (2020) should trigger!
        self.assertEqual(findings, [])

    def test_detects_arm_asm_loop_stalls_including_outline_atomics(self):
        symbols = wtc.parse_asm_file_lines(SAMPLE_ARM_STALLS_ASM.splitlines())
        self.assertEqual(symbols[0].arch, "aarch64")
        findings = wtc.scan_symbol_asm(symbols[0], strict_ieee=True)
        cats = {f.category for f in findings}
        self.assertEqual(cats, {"div-in-loop", "lock-in-loop", "fma-contraction", "libm-in-loop"})
        locks = [f.mnemonic for f in findings if f.category == "lock-in-loop"]
        self.assertEqual(len(locks), 2)
        self.assertTrue(any("__aarch64_ldadd4_acq_rel" in m for m in locks))

    def test_report_only_and_require_kernel_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            asm_path = Path(tmp) / "arm_bad.s"
            asm_path.write_text(SAMPLE_ARM_STALLS_ASM, encoding="utf-8")
            md_path = Path(tmp) / "out.md"
            rc_fail = wtc.main(["asm", "--all-symbols", "--strict-ieee", "--markdown", str(md_path), str(asm_path)])
            self.assertEqual(rc_fail, 1)
            rc_ok = wtc.main(
                ["asm", "--all-symbols", "--strict-ieee", "--report-only", "--markdown", str(md_path), str(asm_path)]
            )
            self.assertEqual(rc_ok, 0)
            rc_missing_req = wtc.main(
                ["asm", "--require-kernel", "server.simd_unpack", "--markdown", str(md_path), str(asm_path)]
            )
            self.assertEqual(rc_missing_req, 1)


class McaParsingExtractionAndDiffTests(unittest.TestCase):
    def test_arm64_objdump_preserves_hash_immediates_and_strips_annotations(self):
        symbols = wtc.parse_objdump_lines(SAMPLE_ARM64_REAL_OBJDUMP.splitlines())
        self.assertEqual(len(symbols), 1)
        self.assertEqual(symbols[0].arch, "aarch64")
        loops = wtc.find_inner_loops(symbols[0])
        self.assertEqual(len(loops), 1)
        asm = wtc.extract_mca_asm(loops[0])
        # Critical B2 checks: `#0x10`, `#0x1`, `#0x4`, `#-0x20`, `#0x40` MUST stay intact!
        self.assertIn("ldr\tq1, [x12], #0x10", asm)
        self.assertIn("subs\tx13, x13, #0x1", asm)
        self.assertIn("stp\tq2, q3, [x11, #-0x20]", asm)
        self.assertIn("stp\tq4, q1, [x11], #0x40", asm)
        self.assertIn("b.ne\t.Lloop_34", asm)
        self.assertNotIn("<horizon_simd::", asm)

        # Also verify non-branch `<sym>` annotations (e.g. `adrp`) are stripped cleanly.
        full_block = wtc.LoopBlock(
            symbol=symbols[0].name,
            arch="aarch64",
            loop_id="block",
            start_addr=0x24,
            end_addr=0x94,
            start_idx=0,
            end_idx=len(symbols[0].instructions) - 1,
            instructions=symbols[0].instructions,
        )
        full_asm = wtc.extract_mca_asm(full_block)
        self.assertNotIn("<horizon_simd::", full_asm)

    def test_parse_znver4_and_cortex_a55_a55_budget_only_on_arm(self):
        zn4 = wtc.parse_mca_output(SAMPLE_MCA_ZNVER4, cpu="znver4", single_iter_cycles=18.0)
        wtc.enrich_budget_metrics(zn4, 2048, domain="server_tick")
        self.assertIsNone(zn4["pct_a55_1500mhz_budget"])
        self.assertIsNone(zn4["pct_a55_1800mhz_budget"])
        self.assertIsNotNone(zn4["pct_cpu_budget"])

        a55 = wtc.parse_mca_output(SAMPLE_MCA_CORTEX_A55, cpu="cortex-a55", single_iter_cycles=24.0)
        wtc.enrich_budget_metrics(a55, 2048, domain="server_tick")
        self.assertEqual(a55["arch"], "aarch64")
        self.assertAlmostEqual(a55["cycles_per_iter"], 22.01)
        self.assertIsNotNone(a55["pct_a55_1500mhz_budget"])
        self.assertGreater(a55["pct_a55_1500mhz_budget"], a55["pct_a55_1800mhz_budget"])

    def test_diff_mca_survives_address_and_hash_shifts_and_flags_missing_rows(self):
        # Simulate unrelated code edit shifting addresses (+0x400) and changing Rust legacy hash!
        base = {
            "results": [
                {
                    "kernel_id": "server.simd_unpack",
                    "symbol": "horizon_simd::unpack::unpack_u4_to_u16_neon::h1111111111111111",
                    "canonical_symbol": "horizon_simd::unpack::unpack_u4_to_u16_neon",
                    "loop_id": "L34_64",
                    "loop_rank": 0,
                    "cpu": "cortex-a55",
                    "cycles_per_iter": 20.0,
                    "block_rthroughput": 7.0,
                    "block_latency": 22.0,
                    "ipc": 0.65,
                    "primary_bottleneck": "CortexA55UnitFPALU (4.00 cyc)",
                },
                {
                    "kernel_id": "server.simd_unpack",
                    "symbol": "horizon_simd::unpack::unpack_u4_to_u16_avx2::h1111111111111111",
                    "canonical_symbol": "horizon_simd::unpack::unpack_u4_to_u16_avx2",
                    "loop_id": "L1e480_1e4dd",
                    "loop_rank": 0,
                    "cpu": "znver2",
                    "cycles_per_iter": 6.0,
                    "block_rthroughput": 5.5,
                    "block_latency": 20.0,
                    "ipc": 3.1,
                    "has_vperm2i128": True,
                    "primary_bottleneck": "Zn2FPU1 (1.01 cyc)",
                },
            ]
        }
        head = {
            "results": [
                {
                    "kernel_id": "server.simd_unpack",
                    "symbol": "horizon_simd::unpack::unpack_u4_to_u16_neon::h2222222222222222",
                    "canonical_symbol": "horizon_simd::unpack::unpack_u4_to_u16_neon",
                    "loop_id": "L434_464",  # shifted by +0x400
                    "loop_rank": 0,
                    "cpu": "cortex-a55",
                    "cycles_per_iter": 22.0,  # +10% regression on ARM!
                    "block_rthroughput": 7.7,
                    "block_latency": 24.0,
                    "ipc": 0.59,
                    "primary_bottleneck": "CortexA55UnitLd (3.00 cyc)",
                },
                {
                    "kernel_id": "server.simd_unpack",
                    "symbol": "horizon_simd::unpack::unpack_u4_to_u16_avx2::h2222222222222222",
                    "canonical_symbol": "horizon_simd::unpack::unpack_u4_to_u16_avx2",
                    "loop_id": "L1e880_1e8dd",  # shifted by +0x400
                    "loop_rank": 0,
                    "cpu": "znver2",
                    "cycles_per_iter": 6.6,  # +10% on znver2 with vperm2i128 -> CAVEAT, not hard failure
                    "block_rthroughput": 6.0,
                    "block_latency": 21.0,
                    "ipc": 2.9,
                    "has_vperm2i128": True,
                    "primary_bottleneck": "Zn2FPU1 (1.20 cyc)",
                },
            ]
        }
        diff = wtc.diff_mca_reports(base, head, threshold_pct=5.0)
        self.assertEqual(diff["matched"], 2)
        self.assertEqual(diff["missing_from_head_count"], 0)
        self.assertEqual(diff["regression_count"], 1)
        self.assertEqual(diff["regressions"][0]["cpu"], "cortex-a55")
        by_cpu = {c["cpu"]: c for c in diff["comparisons"]}
        self.assertEqual(by_cpu["znver2"]["status"], "CAVEAT")

        # Empty head must fail closed via CLI exit code 1.
        with tempfile.TemporaryDirectory() as tmp:
            bpath = Path(tmp) / "base.json"
            hpath = Path(tmp) / "head.json"
            bpath.write_text(json.dumps(base), encoding="utf-8")
            hpath.write_text(json.dumps({"results": []}), encoding="utf-8")
            self.assertEqual(wtc.main(["diff-mca", str(bpath), str(hpath), "--markdown", str(Path(tmp) / "d.md")]), 1)

    def test_domain_rollup_uses_max_worst_case_loop_and_tracks_totals(self):
        results = [
            {"domain": "server_tick", "kernel_id": "server.simd_unpack", "symbol": "fast", "cpu": "cortex-a55", "est_cycles": 100_000},
            {"domain": "server_tick", "kernel_id": "server.simd_unpack", "symbol": "slow", "cpu": "cortex-a55", "est_cycles": 400_000},
            {"domain": "worldgen", "kernel_id": "worldgen.perlin_noise", "symbol": "perlin", "cpu": "znver4", "est_cycles": 500_000},
        ]
        rollup = wtc.build_domain_budget_rollup(results, domain_totals={"server_tick": 12, "worldgen": 5})
        by_dom = {r["domain"]: r for r in rollup}
        # Conservative max (400_000), NOT min (100_000)!
        self.assertEqual(by_dom["server_tick"]["total_est_cycles"], 400_000)
        self.assertEqual(by_dom["server_tick"]["kernels_total"], 12)
        self.assertIsNotNone(by_dom["server_tick"]["pct_a55_1500mhz_budget"])
        # x86 znver4 row must NOT compute bogus ARM A55 percentages.
        self.assertIsNone(by_dom["worldgen"]["pct_a55_1500mhz_budget"])


class ManifestCoverageAndBudgetTests(unittest.TestCase):
    def test_manifest_budget_constants_agree_with_script_constants(self):
        raw, kernels = wtc.load_manifest(TOOLS_DIR / "wcet_manifest.json")
        self.assertEqual(raw["format"], "horizon-wcet-manifest")
        self.assertEqual(raw["budgets"]["server_tick"]["a55_1500mhz_cycles"], wtc.A55_1500MHZ_BUDGET_CYCLES)
        self.assertEqual(raw["budgets"]["server_tick"]["a55_1800mhz_cycles"], wtc.A55_1800MHZ_BUDGET_CYCLES)
        self.assertEqual(raw["budgets"]["client_frame"]["a55_1500mhz_cycles"], wtc.CLIENT_A55_1500MHZ_BUDGET_CYCLES)
        self.assertEqual(raw["budgets"]["client_frame"]["a55_1800mhz_cycles"], wtc.CLIENT_A55_1800MHZ_BUDGET_CYCLES)
        domains = {k.domain for k in kernels}
        self.assertEqual(domains, {"server_tick", "worldgen", "client_frame"})

    def test_manifest_matches_both_v0_and_legacy_rust_mangling(self):
        _raw, kernels = wtc.load_manifest(TOOLS_DIR / "wcet_manifest.json")
        samples = [
            # v0 mangling forms
            ("<horizon_core::biome::BiomeZoom>::quart_at_block", "server.biome_zoom"),
            ("<horizon_core::ticks::LevelTicks>::begin_tick", "server.level_ticks"),
            ("<horizon_core::noise::perlin::PerlinNoise>::get3", "worldgen.perlin_noise"),
            ("<horizon_client_render::gfx::view_frustum::Frustum>::intersects", "client.frustum_intersects"),
            # legacy mangling forms (with ::h<16hex> hash and no angle brackets)
            ("horizon_core::biome::BiomeZoom::quart_at_block::h0123456789abcdef", "server.biome_zoom"),
            ("horizon_core::ticks::LevelTicks::begin_tick::hfedcba9876543210", "server.level_ticks"),
            ("horizon_core::noise::perlin::PerlinNoise::get3::haabbccdd00112233", "worldgen.perlin_noise"),
            ("horizon_client_render::gfx::view_frustum::Frustum::intersects::h1234567890abcdef", "client.frustum_intersects"),
            ("horizon_client_render::mesher::packed::emit_faces::h0011223344556677", "client.block_mesher"),
            ("horizon_client::mobs::path_heap::PathHeap::pop::h8899aabbccddeeff", "server.mob_pathfinding"),
        ]
        for sym_name, expected_id in samples:
            with self.subTest(symbol=sym_name):
                matched = wtc.match_manifest_kernel(sym_name, kernels)
                self.assertIsNotNone(matched, sym_name)
                self.assertEqual(matched.id, expected_id)


class ThreadHygieneTests(unittest.TestCase):
    def test_catches_bare_imports_rayon_tokio_single_line_cfg_test_and_bitset_exemption(self):
        source = """\
use std::thread::{self, Builder, spawn};

// std::thread::spawn(|| {}) in comment ignored
const NOTE: &str = "rayon::ThreadPoolBuilder::new()";

pub struct Shards {
    raw_atomics: Box<[AtomicU64]>,
    fixed_atomics: [AtomicUsize; 8],
    vec_locks: Vec<Mutex<u32>>,
    rwlocks: [RwLock<u32>; 4],
    dense_bitset: Box<[AtomicU8]>,
    dense_flags: Box<[AtomicBool]>,
    #[repr(align(64))]
    padded_locks: [Mutex<u32>; 8],
}

pub fn launch() {
    let _ = spawn(|| {});
    let _ = Builder::new().spawn(|| {});
    let _ = rayon::spawn(|| {});
    let _ = tokio::runtime::Builder::new_multi_thread();
}

#[cfg(any(test, feature = "bench-helpers"))]
pub fn compiled_in_non_test_feature_too() {
    let _ = std::thread::spawn(|| {});
}

#[cfg(test)] mod tests {
    #[test]
    fn single_line_cfg_test_is_skipped() {
        let _ = std::thread::spawn(|| {});
        let _ = rayon::ThreadPoolBuilder::new().build();
    }
}
"""
        hits = wtc.scan_rust_source_threads(source, "crates/horizon-world/src/demo.rs")
        kinds = [(h.kind, h.severity) for h in hits]
        # spawn, Builder::new, tokio new_multi_thread, and cfg(any(test, feature=...)) spawn -> 4 thread_spawn errors
        self.assertEqual(kinds.count(("thread_spawn", "error")), 4)
        # rayon::spawn -> 1 rayon_pool error
        self.assertEqual(kinds.count(("rayon_pool", "error")), 1)
        # Box<[AtomicU64]>, [AtomicUsize; 8], Vec<Mutex<u32>>, [RwLock<u32>; 4] -> 4 warnings (AtomicU8/AtomicBool exempted!)
        self.assertEqual(kinds.count(("unpadded_shared_array", "warning")), 4)

    def test_compact_baseline_roundtrip_and_check_stale(self):
        existing = [
            wtc.ThreadViolation("crates/a/src/lib.rs", 10, "thread_spawn", "error", "std::thread::spawn", "use horizon-threads"),
        ]
        baseline = wtc.build_thread_baseline(existing)
        self.assertNotIn("severity", baseline["entries"][0])
        text = wtc.format_thread_baseline_json(baseline)
        # Each entry is one compact line to minimize merge conflicts.
        self.assertIn('{"path": "crates/a/src/lib.rs", "kind": "thread_spawn", "max_count": 1}', text)
        parsed = json.loads(text)
        res_ratchet = wtc.evaluate_thread_violations([], parsed)
        self.assertEqual(len(res_ratchet["ratchet_candidates"]), 1)


class ReviewRegressionTests(unittest.TestCase):
    def test_not_test_cfg_and_renamed_thread_imports_are_scanned(self):
        source = (
            "use std::thread::{spawn as start};\n"
            "#[cfg(all(unix, not(test)))]\nfn run() {\n    start(|| {});\n}\n"
            "#[cfg(all(unix, test))]\nfn check() {\n    start(|| {});\n}\n"
        )
        found = wtc.scan_rust_source_threads(source, "crates/horizon-core/src/x.rs")
        self.assertEqual([v.line for v in found], [4])

    def test_masked_store_with_indexed_address_is_a_store(self):
        self.assertTrue(wtc._is_masked_store("%ymm4, %ymm3, (%rdi,%rax,4)", False))
        self.assertFalse(wtc._is_masked_store("(%rdi,%rax,4), %ymm3, %ymm4", False))

    def test_missing_explicit_manifest_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            wtc.load_manifest("no-such-manifest.json")

    def test_tail_diff_without_shared_metrics_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "empty.json"
            report.write_text(json.dumps({"kind": "horizon-server-benchmark", "runs": []}))
            args = ["tail-diff", str(report), str(report), "--json", str(Path(tmp) / "out.json")]
            self.assertEqual(wtc.main(args), 1)
            self.assertEqual(wtc.main(args + ["--allow-empty"]), 0)


class TailDiffTests(unittest.TestCase):
    def test_perf_schema_detects_tail_regression_and_wcet_breach(self):
        base = {
            "format": "horizon-benchmark-report",
            "version": 1,
            "frames": [
                {"phase": "village", "repeat": 0, "p50_ms": 1.0, "p95_ms": 1.5, "p99_ms": 2.0, "p999_ms": 4.0, "max_ms": 10.0},
                {"phase": "ocean", "repeat": 0, "p50_ms": 1.2, "p95_ms": 2.0, "p99_ms": 5.0, "p999_ms": 10.0, "max_ms": 20.0},
            ],
        }
        head = {
            "format": "horizon-benchmark-report",
            "version": 1,
            "frames": [
                {"phase": "village", "repeat": 0, "p50_ms": 1.0, "p95_ms": 1.5, "p99_ms": 2.05, "p999_ms": 4.1, "max_ms": 10.2},
                {"phase": "ocean", "repeat": 0, "p50_ms": 1.2, "p95_ms": 2.2, "p99_ms": 6.5, "p999_ms": 14.0, "max_ms": 42.5},
            ],
        }
        diff = wtc.diff_tail_reports(base, head, threshold_pct=10.0, wcet_budget_ms=38.46)
        self.assertEqual(diff["tail_regression_count"], 1)
        self.assertEqual(diff["wcet_breach_count"], 1)
        by_scene = {r["scenario"]: r for r in diff["rows"]}
        self.assertEqual(by_scene["village"]["status"], "PASS")
        self.assertEqual(by_scene["ocean"]["status"], "REGRESSION + WCET BREACH")

    def test_horizon_server_benchmark_schema_reads_horizon_runs_only(self):
        base = {
            "kind": "horizon-server-benchmark",
            "runs": [
                {"server": "horizon", "bots": 25, "behaviour": "mixed", "mspt": {"average": 16.0, "p50": 15.0, "p95": 22.0, "p99": 25.0}, "mspt_worst_p99": 30.0},
                {"server": "baseline_ref", "bots": 25, "behaviour": "mixed", "mspt": {"average": 45.0, "p50": 44.0, "p95": 55.0, "p99": 60.0}, "mspt_worst_p99": 70.0},
            ],
        }
        head = {
            "kind": "horizon-server-benchmark",
            "runs": [
                {"server": "horizon", "bots": 25, "behaviour": "mixed", "mspt": {"average": 18.0, "p50": 17.0, "p95": 26.0, "p99": 32.0}, "mspt_worst_p99": 41.0},
                {"server": "baseline_ref", "bots": 25, "behaviour": "mixed", "mspt": {"average": 45.0, "p50": 44.0, "p95": 55.0, "p99": 60.0}, "mspt_worst_p99": 70.0},
            ],
        }
        diff = wtc.diff_tail_reports(base, head, threshold_pct=10.0, wcet_budget_ms=38.46)
        self.assertEqual(diff["scenarios_compared"], 1)
        self.assertEqual(diff["rows"][0]["scenario"], "horizon:25bots:mixed")
        self.assertEqual(diff["tail_regression_count"], 1)
        self.assertEqual(diff["wcet_breach_count"], 1)


if __name__ == "__main__":
    unittest.main()
