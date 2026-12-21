#!/usr/bin/env python3
"""WCET, stutter, and thread-hygiene regression gate for Horizon pull requests.

Provides five composable subcommands built solely on the Python 3 standard library:

- ``asm``: Disassembles compiled binaries/objects/rlibs (or parses ``.s`` files) with
  ``llvm-objdump`` and scans baseline x86-64 ISA requirements (shared with
  ``tools/check_cpu_baseline.py``) plus hot-loop microarchitectural stalls (FMA
  contractions in strict IEEE-754 parity crates, ``vmaskmov*``/``vpmaskmov*``,
  in-loop ``vzeroupper``, baseline ``libm`` rounding calls, Zen 2 ``pdep``/``pext``
  and ``vgather*``, integer divisions, and ``lock``/``xchg``/``mfence``/outline
  AArch64 atomics inside tight loops).
- ``mca``: Extracts hot inner loops from x86-64 and AArch64 binaries/objects/rlibs or
  ``.s`` files and runs ``llvm-mca`` across entry-level ARM (``cortex-a55``,
  ``cortex-a53``) and desktop x86-64 (``znver2``, ``znver4``, ``znver5`` with
  ``znver4`` fallback on LLVM <19, ``skylake``, ``alderlake``), outputting JSON and a
  Markdown throughput lower-bound report against Horizon's 20 TPS x 1.3x = 38.46 ms
  ARM Cortex-A55 tick budget (57.69M cyc @ 1.5 GHz / 69.23M cyc @ 1.8 GHz) and
  RD 32 60 FPS x 1.3x = 12.82 ms client-frame budget.
- ``diff-mca``: Compares two ``mca`` JSON reports (``base.json`` vs ``head.json``)
  using address- and hash-independent keys ``(kernel_id|canonical_symbol, loop_rank, cpu)``
  and flags >5% regressions on any target CPU (failing closed on 0 matches or missing
  base rows).
- ``threads``: Static thread-boundary and cache-line hygiene scanner across ``crates/``
  backed by a compact allowlist (``tools/wcet_thread_baseline.json``). New unallowlisted
  OS thread spawns, ad-hoc rayon pools/spawns, or multi-thread tokio builders fail the
  gate; unpadded atomic/lock arrays emit advisory warnings (or fail with
  ``--fail-on-warnings``).
- ``tail-diff``: Compares two Horizon benchmark JSON reports (``horizon-benchmark-report``
  or ``horizon-server-benchmark``) and emits a Markdown PR summary flagging >10%
  p99/p99.9/max tail regressions or single-tick WCET breaches (>38.46 ms).

Hot-loop coverage and per-domain budgets are configured declaratively in
``tools/wcet_manifest.json``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import glob
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from typing import Any, Iterable, Sequence

# Share baseline forbidden ISA list with tools/check_cpu_baseline.py.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
try:
    import check_cpu_baseline as _cpu_baseline

    FORBIDDEN_BASELINE_ISA = frozenset(_cpu_baseline.FORBIDDEN)
except Exception:  # pragma: no cover - defensive fallback if run standalone
    FORBIDDEN_BASELINE_ISA = frozenset({"popcnt", "lzcnt"})

# ---------------------------------------------------------------------------
# WCET tick & frame budget constants (verified against tools/wcet_manifest.json)
# ---------------------------------------------------------------------------

TICK_PERIOD_MS = 50.0
WCET_HEADROOM_FACTOR = 1.3
WCET_TICK_BUDGET_MS = TICK_PERIOD_MS / WCET_HEADROOM_FACTOR  # 38.461538... ms
CLIENT_FRAME_BUDGET_MS = (1000.0 / 60.0) / WCET_HEADROOM_FACTOR  # 12.820512... ms

A55_1500MHZ_BUDGET_CYCLES = int(round(WCET_TICK_BUDGET_MS * 1_500_000.0))  # 57,692,308
A55_1800MHZ_BUDGET_CYCLES = int(round(WCET_TICK_BUDGET_MS * 1_800_000.0))  # 69,230,769
CLIENT_A55_1500MHZ_BUDGET_CYCLES = int(round(CLIENT_FRAME_BUDGET_MS * 1_500_000.0))  # 19,230,769
CLIENT_A55_1800MHZ_BUDGET_CYCLES = int(round(CLIENT_FRAME_BUDGET_MS * 1_800_000.0))  # 23,076,923

DEFAULT_MANIFEST_PATH = _TOOLS_DIR / "wcet_manifest.json"
VALID_DOMAINS = ("all", "server_tick", "worldgen", "client_frame")

# Default target microarchitectures: entry-level ARM + desktop x86-64.
CPU_PROFILES: dict[str, dict[str, Any]] = {
    "cortex-a55": {
        "arch": "aarch64",
        "triple": "aarch64-unknown-linux-gnu",
        "label": "ARM Cortex-A55 (entry, in-order)",
        "in_order": True,
        "ghz": 1.5,
    },
    "cortex-a53": {
        "arch": "aarch64",
        "triple": "aarch64-unknown-linux-gnu",
        "label": "ARM Cortex-A53 (entry, in-order)",
        "in_order": True,
        "ghz": 1.5,
    },
    "znver2": {
        "arch": "x86_64",
        "triple": "x86_64-unknown-linux-gnu",
        "label": "AMD Zen 2 (Ryzen 3 3100)",
        "in_order": False,
        "ghz": 3.6,
    },
    "znver4": {
        "arch": "x86_64",
        "triple": "x86_64-unknown-linux-gnu",
        "label": "AMD Zen 4 (ref)",
        "in_order": False,
        "ghz": 4.5,
    },
    "znver5": {
        "arch": "x86_64",
        "triple": "x86_64-unknown-linux-gnu",
        "label": "AMD Zen 5 (Ryzen 7 9800X3D)",
        "in_order": False,
        "ghz": 5.2,
        "fallback_cpu": "znver4",
    },
    "skylake": {
        "arch": "x86_64",
        "triple": "x86_64-unknown-linux-gnu",
        "label": "Intel Skylake (ref)",
        "in_order": False,
        "ghz": 3.5,
    },
    "alderlake": {
        "arch": "x86_64",
        "triple": "x86_64-unknown-linux-gnu",
        "label": "Intel Alder Lake (P-core Golden Cove)",
        "in_order": False,
        "ghz": 4.0,
    },
}

DEFAULT_ARM_CPUS = ("cortex-a55", "cortex-a53")
DEFAULT_X86_CPUS = ("znver2", "znver4", "znver5", "skylake", "alderlake")
ALL_DEFAULT_CPUS = DEFAULT_ARM_CPUS + DEFAULT_X86_CPUS

DEFAULT_HOT_SYMBOL_REGEX = (
    r"horizon_simd::|horizon_core::noise::|horizon_world::|horizon_client_render::"
    r"|unpack_u4|unpack_u8|perlin|add_volume|add_surface|light_chunk|NibbleRows"
    r"|Frustum>?::intersects|reduce_spans_into|tick_particle|tesselate|BiomeZoom"
)
DEFAULT_STRICT_IEEE_REGEX = r"horizon_core::|horizon_world::"

# Ignore Rust compiler glue / formatting / panic helpers when selecting manifest hot kernels.
NOISE_SYMBOL_RE = re.compile(
    r"core::ptr::drop_glue|drop_in_place|core::ops::drop::Drop|core::fmt::|PartialDrop|__rust_std_internal_init_fn"
)

# Masked move instructions: stores trigger severe microcoded stalls on AMD/Intel; loads are milder warnings.
MASKED_MOVE_INSNS = frozenset({"vmaskmovps", "vmaskmovpd", "vpmaskmovd", "vpmaskmovq"})

# Zen 1/2 microcoded BMI2 bit-deposit/extract and vector gather instructions.
ZEN2_MICROCODED_BMI2 = frozenset({"pdep", "pdepl", "pdepq", "pext", "pextl", "pextq"})
VGATHER_RE = re.compile(r"^v(?:p)?gather(?:d|q)(?:ps|pd|d|q)$")

# FMA contraction mnemonics (checked for strict IEEE-754 parity crates).
FMA_RE = re.compile(
    r"^(?:v?fn?(?:madd|msub|maddsub|msubadd)\d*(?:ps|pd|ss|sd|ph|sh)?|fn?(?:madd|msub)|fml[as])$"
)

# Exact baseline libm rounding/math symbols (prevents false positives on Horizon helpers named `round`).
LIBM_HOT_CALL_RE = re.compile(
    r"<(?:floor|ceil|round|trunc|rint|nearbyint|fmod|pow|__powidf2)f?(?:@plt|@PLT)?>"
    r"|^(?:floor|ceil|round|trunc|rint|nearbyint|fmod|pow|__powidf2)f?(?:@plt|@PLT)?$"
)

# Noreturn panic / bounds-failure helpers (cold blocks inside loop address spans are excluded).
NORETURN_CALL_RE = re.compile(
    r"panic|begin_panic|slice_end_index_len_fail|slice_start_index_len_fail|slice_index_order_fail"
    r"|expect_failed|unwrap_failed|trigger_.*_oob_panic|abort|__assert_fail"
)

# Integer division mnemonics inside tight loops.
INT_DIV_INSNS = frozenset(
    {"div", "divb", "divw", "divl", "divq", "idiv", "idivb", "idivw", "idivl", "idivq", "udiv", "sdiv"}
)

# Atomic RMW / fence / outline AArch64 LSE helpers inside tight loops.
LOCK_RMW_BASES = frozenset(
    {"inc", "dec", "add", "sub", "xadd", "cmpxchg", "cmpxchg8b", "cmpxchg16b", "or", "and", "xor", "bts", "btr", "btc", "xchg"}
)
X86_XCHG_MNEMS = frozenset({"xchg", "xchgb", "xchgw", "xchgl", "xchgq"})
FENCE_INSNS = frozenset({"mfence", "dmb", "dsb"})
ARM_ATOMIC_LOOP_RE = re.compile(r"^(?:ld(?:a)?xr|st(?:l)?xr|ldadd|ldclr|ldeor|ldset|swp|cas)[a-z0-9]*$")
ARM_OUTLINE_ATOMIC_RE = re.compile(r"(?:<|^)__aarch64_(?:ldadd|ldclr|ldeor|ldset|swp|cas)[a-z0-9_]*(?:@plt|@PLT|>|$)")
CAS_RETRY_INSN_RE = re.compile(r"^(?:cmpxchg[a-z0-9]*|ld(?:a)?xr[a-z0-9]*|st(?:l)?xr[a-z0-9]*)$")

# Branch & call mnemonics for loop detection.
X86_BRANCH_RE = re.compile(r"^(?:j[a-z]{1,4}|loop(?:e|ne|z|nz)?)$")
ARM_BRANCH_RE = re.compile(r"^(?:b(?:\.[a-z]{2})?|cbn?z|tbn?z)$")
X86_CALL_RE = re.compile(r"^(?:call|callq|jmp|jmpq)$")
ARM_CALL_RE = re.compile(r"^(?:bl|blr|b)$")

# Symbol canonicalization (strips legacy `::h<16hex>` hashes and LLVM `.llvm.<id>` suffixes).
LEGACY_HASH_RE = re.compile(r"::h[0-9a-f]{16}$")
LLVM_SUFFIX_RE = re.compile(r"\s*\(\.llvm\.\d+\)$")

# Objdump / assembly parsing regexes.
OBJDUMP_FILE_FORMAT_RE = re.compile(r"file format\s+(\S+)")
OBJDUMP_LABEL_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.*)>:$")
OBJDUMP_INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.+?)\s*$")
HEX_TARGET_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]+)\s+<([^>]+)>")
HEX_BARE_RE = re.compile(r"\b0x([0-9a-fA-F]+)\b")
ANGLE_ANNOT_RE = re.compile(r"\s*<[^>]+>")
ASM_LABEL_RE = re.compile(r"^([A-Za-z_.$@?][A-Za-z0-9_.$@?:<>]*):(?:\s*(?:#|//|;).*)?$")
ASM_LOCAL_TARGET_RE = re.compile(r"(\.[A-Za-z0-9_.$]+|[A-Za-z_][A-Za-z0-9_.$]*)\s*$")


# ---------------------------------------------------------------------------
# Manifest loading & kernel matching
# ---------------------------------------------------------------------------


@dataclass
class KernelSpec:
    id: str
    domain: str
    phase: str
    crate: str
    source_hint: str
    bench_example: str | None
    symbol_regex: str
    strict_ieee: bool
    iters_per_tick: int
    workload_basis: str
    rationale: str
    compiled_re: re.Pattern[str] = field(repr=False)


def canonical_symbol(name: str) -> str:
    """Normalize a demangled Rust symbol by stripping thin-LTO and legacy hash suffixes."""
    cleaned = LLVM_SUFFIX_RE.sub("", name.strip())
    cleaned = LEGACY_HASH_RE.sub("", cleaned)
    return cleaned


def load_manifest(path: str | Path | None = None, *, domain: str = "all") -> tuple[dict[str, Any], list[KernelSpec]]:
    """Load declarative WCET manifest JSON and compile kernel matchers."""
    manifest_path = Path(path) if path else DEFAULT_MANIFEST_PATH
    if not manifest_path.exists():
        if path:
            raise FileNotFoundError(f"manifest not found: {manifest_path}")
        return {}, []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs: list[KernelSpec] = []
    for item in raw.get("kernels", []):
        if domain != "all" and item.get("domain") != domain:
            continue
        specs.append(
            KernelSpec(
                id=str(item["id"]),
                domain=str(item.get("domain", "server_tick")),
                phase=str(item.get("phase", "general")),
                crate=str(item.get("crate", "")),
                source_hint=str(item.get("source_hint", "")),
                bench_example=item.get("bench_example"),
                symbol_regex=str(item["symbol_regex"]),
                strict_ieee=bool(item.get("strict_ieee", False)),
                iters_per_tick=int(item.get("iters_per_tick", 4096)),
                workload_basis=str(item.get("workload_basis", "")),
                rationale=str(item.get("rationale", "")),
                compiled_re=re.compile(str(item["symbol_regex"])),
            )
        )
    return raw, specs


def match_manifest_kernel(symbol_name: str, kernels: Sequence[KernelSpec]) -> KernelSpec | None:
    """Return the first manifest kernel matching ``symbol_name`` (ignoring Rust drop/fmt glue)."""
    if NOISE_SYMBOL_RE.search(symbol_name):
        return None
    canon = canonical_symbol(symbol_name)
    for spec in kernels:
        if spec.compiled_re.search(canon) or spec.compiled_re.search(symbol_name):
            return spec
    return None


# ---------------------------------------------------------------------------
# Tool discovery, version reporting & output utilities
# ---------------------------------------------------------------------------


def find_llvm_tool(tool_name: str, env_var: str | None = None, override: str | None = None) -> str | None:
    """Locate an LLVM binary via CLI override, env var, PATH, versioned binaries, or rustc sysroot."""
    if override:
        return override
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    found = shutil.which(tool_name)
    if found:
        return found
    for ver in (20, 19, 18, 17, 16, 15):
        candidate = shutil.which(f"{tool_name}-{ver}")
        if candidate:
            return candidate
        usr_bin = f"/usr/lib/llvm-{ver}/bin/{tool_name}"
        if os.path.isfile(usr_bin) and os.access(usr_bin, os.X_OK):
            return usr_bin
    try:
        sysroot = subprocess.run(
            ["rustc", "--print", "sysroot"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        matches = sorted(glob.glob(os.path.join(sysroot, "lib", "rustlib", "*", "bin", f"{tool_name}*")))
        if matches:
            return matches[0]
    except (OSError, subprocess.CalledProcessError):
        pass
    return None


def probe_tool_version(binary: str | None) -> str | None:
    """Return the first version line printed by ``binary --version``."""
    if not binary:
        return None
    try:
        proc = subprocess.run([binary, "--version"], capture_output=True, text=True, errors="replace", check=False)
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s:
                return s
    except OSError:
        return None
    return None


def write_optional_outputs(
    *,
    json_path: str | None = None,
    json_data: Any = None,
    markdown_path: str | None = None,
    markdown_text: str | None = None,
    github_summary: bool = False,
) -> None:
    """Write JSON, Markdown, and/or $GITHUB_STEP_SUMMARY outputs."""
    if json_path and json_data is not None:
        encoded = json.dumps(json_data, indent=2, sort_keys=False) + "\n"
        if json_path == "-":
            sys.stdout.write(encoded)
        else:
            Path(json_path).parent.mkdir(parents=True, exist_ok=True)
            Path(json_path).write_text(encoded, encoding="utf-8")

    if markdown_text is not None:
        if markdown_path:
            if markdown_path == "-":
                sys.stdout.write(markdown_text)
                if not markdown_text.endswith("\n"):
                    sys.stdout.write("\n")
            else:
                Path(markdown_path).parent.mkdir(parents=True, exist_ok=True)
                Path(markdown_path).write_text(markdown_text, encoding="utf-8")
        if github_summary:
            summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary_file:
                with open(summary_file, "a", encoding="utf-8") as handle:
                    handle.write(markdown_text)
                    if not markdown_text.endswith("\n"):
                        handle.write("\n")


def format_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def pct_delta(base: float, head: float) -> float:
    if base == 0.0:
        return 0.0 if head == 0.0 else 100.0
    return ((head - base) / abs(base)) * 100.0


# ---------------------------------------------------------------------------
# Disassembly & loop extraction (shared by `asm` and `mca`)
# ---------------------------------------------------------------------------


@dataclass
class Instruction:
    addr: int
    mnemonic: str
    operands: str
    raw_line: str
    lock_prefixed: bool = False


@dataclass
class SymbolDisasm:
    name: str
    arch: str
    instructions: list[Instruction] = field(default_factory=list)
    label_addrs: dict[str, int] = field(default_factory=dict)
    intel_syntax: bool = False


@dataclass
class LoopBlock:
    symbol: str
    arch: str
    loop_id: str
    start_addr: int
    end_addr: int
    start_idx: int
    end_idx: int
    instructions: list[Instruction]
    kernel_id: str | None = None
    domain: str = "server_tick"
    phase: str = "custom"
    iters_per_tick: int = 4096
    loop_rank: int = 0
    intel_syntax: bool = False


def detect_arch_from_format(fmt: str) -> str:
    low = fmt.lower()
    if "aarch64" in low or "arm64" in low:
        return "aarch64"
    if "x86-64" in low or "x86_64" in low or "amd64" in low or "coff-x86-64" in low:
        return "x86_64"
    return "unknown"


def detect_arch_from_asm_text(lines: Sequence[str]) -> tuple[str, bool]:
    """Heuristically classify assembly text as (arch, intel_syntax)."""
    arm_score = 0
    x86_att_score = 0
    x86_intel_score = 0
    explicit_intel = False
    for line in lines[:200]:
        s = line.strip()
        if ".intel_syntax" in s:
            explicit_intel = True
            x86_intel_score += 5
            continue
        if not s or s.startswith(("#", "//", ";", ".")):
            continue
        if re.search(r"%(?:r[a-z0-9]+|e[a-z]{2}|[xyz]mm\d+)", s):
            x86_att_score += 2
        if re.search(r"\b(?:[re]ax|[re]bx|[re]cx|[re]dx|[re]si|[re]di|r[89]|r1[0-5]|[xyz]mm\d+)\b", s) and "%" not in s:
            x86_intel_score += 2
        if re.search(r"\b(?:[xw](?:[0-9]|[12][0-9]|30|zr)|q\d+|v\d+\.(?:16b|8h|4s|2d|4h|2s))\b", s):
            arm_score += 2
        if re.match(r"^(?:ld[1234]|st[1234]|ldr|str|stp|ldp|subs|ushr|ushll2?|zip[12]|fmla|b\.[a-z]{2}|cbn?z)\b", s):
            arm_score += 1
        if re.match(r"^(?:mov[qlwb]?|vmov|vp|addq|subq|cmpq|jne|jb|retq)\b", s):
            x86_att_score += 1
    if arm_score > max(x86_att_score, x86_intel_score):
        return "aarch64", False
    intel = explicit_intel or (x86_intel_score > x86_att_score)
    return "x86_64", intel


def _strip_comment_for_arch(text: str, arch: str) -> str:
    """Strip inline assembly comments without mangling ARM64 `#imm` immediates."""
    code = text.split("//", 1)[0]
    if arch != "aarch64":
        code = code.split("#", 1)[0]
    return code.strip()


def _split_mnemonic_and_operands(body: str, *, arch: str = "x86_64") -> tuple[str, str, bool]:
    """Parse instruction text (without address) into (mnemonic, operands, lock_prefixed)."""
    code = _strip_comment_for_arch(body, arch)
    if not code:
        return "", "", False
    parts = code.split(None, 1)
    first = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    lock_prefixed = False
    if first == "lock" and rest:
        lock_prefixed = True
        sub = rest.split(None, 1)
        first = sub[0].lower()
        rest = sub[1].strip() if len(sub) > 1 else ""
    elif first in ("rep", "repz", "repe", "repne", "repnz", "data16", "bnd") and rest:
        sub = rest.split(None, 1)
        first = f"{first} {sub[0].lower()}"
        rest = sub[1].strip() if len(sub) > 1 else ""
    return first, rest, lock_prefixed


def parse_objdump_lines(lines: Iterable[str], arch_hint: str | None = None) -> list[SymbolDisasm]:
    """Parse ``llvm-objdump -d --demangle --no-show-raw-insn`` output into symbols."""
    arch = arch_hint or "x86_64"
    symbols: list[SymbolDisasm] = []
    current: SymbolDisasm | None = None

    for raw in lines:
        line = raw.rstrip("\r\n")
        fmt_match = OBJDUMP_FILE_FORMAT_RE.search(line)
        if fmt_match and arch_hint is None:
            detected = detect_arch_from_format(fmt_match.group(1))
            if detected != "unknown":
                arch = detected
            continue

        label_match = OBJDUMP_LABEL_RE.match(line)
        if label_match:
            current = SymbolDisasm(name=label_match.group(2), arch=arch)
            symbols.append(current)
            continue

        if current is None:
            continue

        insn_match = OBJDUMP_INSN_RE.match(line)
        if not insn_match:
            continue

        addr = int(insn_match.group(1), 16)
        body = insn_match.group(2)
        mnemonic, _clean_ops, lock_prefixed = _split_mnemonic_and_operands(body, arch=current.arch)
        if not mnemonic:
            continue
        # Preserve original operand annotation (including <sym> target hints) for branch/libm checks.
        raw_operands = body.split(None, 1)[1].strip() if len(body.split(None, 1)) > 1 else ""
        if lock_prefixed and raw_operands:
            raw_parts = raw_operands.split(None, 1)
            raw_operands = raw_parts[1].strip() if len(raw_parts) > 1 else ""
        current.instructions.append(
            Instruction(
                addr=addr,
                mnemonic=mnemonic,
                operands=raw_operands,
                raw_line=body,
                lock_prefixed=lock_prefixed,
            )
        )

    return symbols


def parse_asm_file_lines(
    lines: Sequence[str],
    default_symbol: str = "asm_block",
    arch_hint: str | None = None,
) -> list[SymbolDisasm]:
    """Parse a raw ``.s`` / ``.asm`` file into ``SymbolDisasm`` entries."""
    detected_arch, intel_syntax = detect_arch_from_asm_text(lines)
    arch = arch_hint or detected_arch
    symbols: list[SymbolDisasm] = []
    current: SymbolDisasm | None = None
    synth_addr = 0x1000

    for raw in lines:
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", ";")) or (arch != "aarch64" and stripped.startswith("#")):
            continue

        label_match = ASM_LABEL_RE.match(stripped)
        if label_match:
            label = label_match.group(1)
            is_local = label.startswith(".")
            if not is_local:
                current = SymbolDisasm(name=label, arch=arch, intel_syntax=intel_syntax)
                symbols.append(current)
                current.label_addrs[label] = synth_addr
            else:
                if current is None:
                    current = SymbolDisasm(name=default_symbol, arch=arch, intel_syntax=intel_syntax)
                    symbols.append(current)
                current.label_addrs[label] = synth_addr
            continue

        if stripped.startswith("."):
            continue

        if current is None:
            current = SymbolDisasm(name=default_symbol, arch=arch, intel_syntax=intel_syntax)
            symbols.append(current)

        mnemonic, operands, lock_prefixed = _split_mnemonic_and_operands(stripped, arch=arch)
        if not mnemonic:
            continue
        current.instructions.append(
            Instruction(
                addr=synth_addr,
                mnemonic=mnemonic,
                operands=operands,
                raw_line=stripped,
                lock_prefixed=lock_prefixed,
            )
        )
        synth_addr += 4

    return [sym for sym in symbols if sym.instructions]


def load_disassembly(
    path: str | Path,
    *,
    objdump_bin: str | None = None,
    arch_hint: str | None = None,
) -> tuple[list[SymbolDisasm], str | None]:
    """Load symbols from a ``.s``/``.asm`` file or disassemble a binary/object/rlib via ``llvm-objdump``."""
    p = Path(path)
    if p.suffix.lower() in (".s", ".asm"):
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return parse_asm_file_lines(lines, default_symbol=p.stem, arch_hint=arch_hint), None

    objdump = find_llvm_tool("llvm-objdump", env_var="LLVM_OBJDUMP", override=objdump_bin)
    if not objdump:
        raise RuntimeError(
            "llvm-objdump not found: install llvm-18 or run `rustup component add llvm-tools`, or set LLVM_OBJDUMP"
        )
    proc = subprocess.run(
        [objdump, "-d", "--demangle", "--no-show-raw-insn", str(p)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"llvm-objdump failed on {p}: {proc.stderr.strip()}")
    return parse_objdump_lines(proc.stdout.splitlines(), arch_hint=arch_hint), objdump


def _resolve_branch_target(insn: Instruction, sym: SymbolDisasm) -> int | None:
    """Resolve the target address of a branch instruction within ``sym``."""
    is_branch = (
        ARM_BRANCH_RE.match(insn.mnemonic)
        if sym.arch == "aarch64"
        else X86_BRANCH_RE.match(insn.mnemonic)
    )
    if not is_branch:
        return None
    m = HEX_TARGET_RE.search(insn.operands)
    if m:
        return int(m.group(1), 16)
    m_hex = HEX_BARE_RE.search(insn.operands)
    if m_hex:
        return int(m_hex.group(1), 16)
    code_ops = _strip_comment_for_arch(insn.operands, sym.arch)
    m_lbl = ASM_LOCAL_TARGET_RE.search(code_ops)
    if m_lbl and m_lbl.group(1) in sym.label_addrs:
        return sym.label_addrs[m_lbl.group(1)]
    return None


def _is_cas_retry_loop(loop: LoopBlock) -> bool:
    """Return True for tiny <=8-instruction CAS / LL-SC retry sequences (not compute loops)."""
    if len(loop.instructions) > 8:
        return False
    has_cas = any(CAS_RETRY_INSN_RE.match(i.mnemonic) for i in loop.instructions)
    if not has_cas:
        return False
    # Check there are no SIMD/FP/loop-induction compute instructions beyond the retry itself.
    compute_ops = sum(
        1
        for i in loop.instructions
        if i.mnemonic.startswith(("v", "fmul", "fadd", "mul", "imul", "ld1", "st1"))
    )
    return compute_ops == 0


def _cold_noreturn_indices(sym: SymbolDisasm) -> set[int]:
    """Identify instruction indices belonging to cold noreturn/panic blocks inside a symbol."""
    insns = sym.instructions
    n = len(insns)
    if n == 0:
        return set()

    # Basic block leaders: instruction 0, branch targets, and instructions right after control transfers.
    addr_to_idx = {insn.addr: i for i, insn in enumerate(insns)}
    leaders: set[int] = {0}
    for i, insn in enumerate(insns):
        tgt = _resolve_branch_target(insn, sym)
        if tgt is not None and tgt in addr_to_idx:
            leaders.add(addr_to_idx[tgt])
        if (
            insn.mnemonic in ("ret", "retq", "ud2", "int3", "brk", "jmp", "jmpq", "b")
            or (sym.arch == "x86_64" and X86_BRANCH_RE.match(insn.mnemonic))
            or (sym.arch == "aarch64" and ARM_BRANCH_RE.match(insn.mnemonic))
        ):
            if i + 1 < n:
                leaders.add(i + 1)

    sorted_leaders = sorted(leaders)
    cold: set[int] = set()
    for bi, start in enumerate(sorted_leaders):
        end = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else n
        block = insns[start:end]
        if not block:
            continue
        is_noreturn = any(
            i.mnemonic in ("ud2", "int3", "brk")
            or (
                (ARM_CALL_RE.match(i.mnemonic) if sym.arch == "aarch64" else X86_CALL_RE.match(i.mnemonic))
                and NORETURN_CALL_RE.search(i.operands)
            )
            for i in block
        )
        # Also exclude epilogue return blocks (`vzeroupper; retq`) placed physically inside a loop span.
        ends_with_ret = block[-1].mnemonic in ("ret", "retq")
        if is_noreturn or ends_with_ret:
            cold.update(range(start, end))
    return cold


def find_inner_loops(sym: SymbolDisasm, *, include_cas_retries: bool = False) -> list[LoopBlock]:
    """Detect inner loops inside ``sym`` via backward branches within the same symbol."""
    addr_to_idx = {insn.addr: i for i, insn in enumerate(sym.instructions)}
    loops: list[LoopBlock] = []
    seen_spans: set[tuple[int, int]] = set()

    for idx, insn in enumerate(sym.instructions):
        target = _resolve_branch_target(insn, sym)
        if target is None or target > insn.addr:
            continue
        start_idx = addr_to_idx.get(target)
        if start_idx is None:
            continue
        span = (start_idx, idx)
        if span in seen_spans:
            continue
        seen_spans.add(span)
        loop_insns = sym.instructions[start_idx : idx + 1]
        lp = LoopBlock(
            symbol=sym.name,
            arch=sym.arch,
            loop_id=f"L{target:x}_{insn.addr:x}",
            start_addr=target,
            end_addr=insn.addr,
            start_idx=start_idx,
            end_idx=idx,
            instructions=loop_insns,
            intel_syntax=sym.intel_syntax,
        )
        if not include_cas_retries and _is_cas_retry_loop(lp):
            continue
        loops.append(lp)

    loops.sort(key=lambda lp: (len(lp.instructions), lp.start_addr))
    return loops


# ---------------------------------------------------------------------------
# Subcommand 1: `asm` — Baseline ISA & hot-loop stall scanner
# ---------------------------------------------------------------------------


@dataclass
class AsmFinding:
    input_file: str
    symbol: str
    addr: str
    category: str
    severity: str  # "error" or "warning"
    mnemonic: str
    detail: str
    in_loop: bool
    kernel_id: str | None = None
    domain: str | None = None
    phase: str | None = None


def _base_x86_mnemonic(mnemonic: str) -> str:
    if len(mnemonic) > 1 and mnemonic[-1] in "bwlq" and mnemonic[:-1] in FORBIDDEN_BASELINE_ISA:
        return mnemonic[:-1]
    return mnemonic


def _base_lock_mnemonic(mnemonic: str) -> str:
    if mnemonic in LOCK_RMW_BASES:
        return mnemonic
    if len(mnemonic) > 1 and mnemonic[-1] in "bwlq" and mnemonic[:-1] in LOCK_RMW_BASES:
        return mnemonic[:-1]
    return mnemonic


def _is_masked_store(operands: str, intel_syntax: bool) -> bool:
    """In AT&T syntax `vmaskmovps %ymm_src, %ymm_mask, (%mem)` has memory as the final operand."""
    # Split on operand commas only, not those inside `(%rdi,%rax,4)` / `[..]`.
    ops = [part.strip() for part in re.split(r",(?![^()\[\]]*[)\]])", operands)]
    if not ops:
        return True
    if intel_syntax:
        return "[" in ops[0]
    return "(" in ops[-1]


def scan_symbol_asm(
    sym: SymbolDisasm,
    *,
    input_file: str = "<input>",
    strict_ieee: bool = False,
    check_forbidden: bool = True,
    check_stalls: bool = True,
    kernel_spec: KernelSpec | None = None,
    dispatched_allow_re: re.Pattern[str] | None = None,
) -> list[AsmFinding]:
    """Scan a single disassembled symbol for baseline ISA violations and hot-loop stalls."""
    findings: list[AsmFinding] = []
    loops = find_inner_loops(sym) if check_stalls else []
    cold_indices = _cold_noreturn_indices(sym) if check_stalls else set()
    loop_indices: set[int] = set()
    for lp in loops:
        loop_indices.update(i for i in range(lp.start_idx, lp.end_idx + 1) if i not in cold_indices)

    kid = kernel_spec.id if kernel_spec else None
    dom = kernel_spec.domain if kernel_spec else None
    ph = kernel_spec.phase if kernel_spec else None
    allow_dispatched = bool(dispatched_allow_re and dispatched_allow_re.search(sym.name))

    for idx, insn in enumerate(sym.instructions):
        in_loop = idx in loop_indices
        addr_hex = f"0x{insn.addr:x}"
        mnem = insn.mnemonic

        # 1. Baseline x86-64 forbidden ISA (popcnt / lzcnt), shared with check_cpu_baseline.py.
        if check_forbidden and not allow_dispatched and sym.arch == "x86_64":
            base = _base_x86_mnemonic(mnem)
            if base in FORBIDDEN_BASELINE_ISA:
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="forbidden-isa",
                        severity="error",
                        mnemonic=mnem,
                        detail=f"baseline x86-64 CPUs lack `{base}` (requires CPUID dispatch)",
                        in_loop=in_loop,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )

        if not check_stalls:
            continue

        # 2. FMA contractions (breaks strict IEEE-754 bit-exact parity when contracted).
        if FMA_RE.match(mnem):
            findings.append(
                AsmFinding(
                    input_file=input_file,
                    symbol=sym.name,
                    addr=addr_hex,
                    category="fma-contraction",
                    severity="error" if strict_ieee else "warning",
                    mnemonic=mnem,
                    detail=(
                        "FMA contraction breaks strict IEEE-754 parity"
                        if strict_ieee
                        else "FMA contraction emitted (audit if strict IEEE-754 parity is required)"
                    ),
                    in_loop=in_loop,
                    kernel_id=kid,
                    domain=dom,
                    phase=ph,
                )
            )

        # 3. Masked vector moves (stores are error due to severe microcode stall; loads are warning).
        if mnem in MASKED_MOVE_INSNS:
            is_store = _is_masked_store(insn.operands, sym.intel_syntax)
            findings.append(
                AsmFinding(
                    input_file=input_file,
                    symbol=sym.name,
                    addr=addr_hex,
                    category="masked-move",
                    severity="error" if is_store else "warning",
                    mnemonic=mnem,
                    detail=(
                        f"`{mnem}` masked store triggers severe microcoded stall on Zen / Intel"
                        if is_store
                        else f"`{mnem}` masked load can stall on cross-page faults; prefer scalar/padded tail"
                    ),
                    in_loop=in_loop,
                    kernel_id=kid,
                    domain=dom,
                    phase=ph,
                )
            )

        # 4. Unexpected vzeroupper inside an inner loop (cold panic/return blocks excluded).
        if mnem == "vzeroupper" and in_loop:
            findings.append(
                AsmFinding(
                    input_file=input_file,
                    symbol=sym.name,
                    addr=addr_hex,
                    category="vzeroupper-in-loop",
                    severity="error",
                    mnemonic=mnem,
                    detail="`vzeroupper` inside hot inner loop causes repeated AVX-to-SSE state transitions",
                    in_loop=True,
                    kernel_id=kid,
                    domain=dom,
                    phase=ph,
                )
            )

        # 5. Zen 1/2 microcoded BMI2 pdep/pext and vector gathers inside hot loops.
        if in_loop and sym.arch == "x86_64":
            if mnem in ZEN2_MICROCODED_BMI2:
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="zen2-microcoded-bmi2",
                        severity="warning",
                        mnemonic=mnem,
                        detail=f"`{mnem}` is microcoded (~18 cyc latency) on AMD Zen 1/2 (Ryzen 3 3100); prefer SWAR",
                        in_loop=True,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )
            elif VGATHER_RE.match(mnem):
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="gather-in-loop",
                        severity="warning",
                        mnemonic=mnem,
                        detail=f"`{mnem}` has high micro-op cost on Zen 2/4 and mitigated Intel cores; prefer table/shuffle",
                        in_loop=True,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )

        # 6. Baseline libm math/rounding calls inside hot loops (exact symbol match, warning severity).
        if in_loop:
            is_call = ARM_CALL_RE.match(mnem) if sym.arch == "aarch64" else X86_CALL_RE.match(mnem)
            if is_call:
                clean_ops = _strip_comment_for_arch(insn.operands, sym.arch)
                if LIBM_HOT_CALL_RE.search(clean_ops):
                    findings.append(
                        AsmFinding(
                            input_file=input_file,
                            symbol=sym.name,
                            addr=addr_hex,
                            category="libm-in-loop",
                            severity="warning",
                            mnemonic=f"{mnem} {clean_ops}",
                            detail="baseline libm call in hot loop (consider branchless int-floor trick or SSE4.1/NEON dispatch)",
                            in_loop=True,
                            kernel_id=kid,
                            domain=dom,
                            phase=ph,
                        )
                    )
                elif sym.arch == "aarch64" and ARM_OUTLINE_ATOMIC_RE.search(clean_ops):
                    findings.append(
                        AsmFinding(
                            input_file=input_file,
                            symbol=sym.name,
                            addr=addr_hex,
                            category="lock-in-loop",
                            severity="error",
                            mnemonic=f"{mnem} {clean_ops}",
                            detail="outline AArch64 LSE atomic helper inside tight loop causes cache-line contention",
                            in_loop=True,
                            kernel_id=kid,
                            domain=dom,
                            phase=ph,
                        )
                    )

        # 7. Integer division inside tight loops.
        if in_loop and mnem in INT_DIV_INSNS:
            findings.append(
                AsmFinding(
                    input_file=input_file,
                    symbol=sym.name,
                    addr=addr_hex,
                    category="div-in-loop",
                    severity="warning",
                    mnemonic=mnem,
                    detail=f"integer division `{mnem}` inside tight loop (non-pipelined divider)",
                    in_loop=True,
                    kernel_id=kid,
                    domain=dom,
                    phase=ph,
                )
            )

        # 8. Atomic lock, implicit-lock xchg [mem], mfence/dmb/dsb, and ARM LL-SC/LSE inside tight loops.
        if in_loop:
            if insn.lock_prefixed and _base_lock_mnemonic(mnem) in LOCK_RMW_BASES:
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="lock-in-loop",
                        severity="error",
                        mnemonic=f"lock {mnem}",
                        detail=f"`lock {mnem}` inside tight loop serializes pipeline and causes cache-line bouncing",
                        in_loop=True,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )
            elif sym.arch == "x86_64" and mnem in X86_XCHG_MNEMS and ("(" in insn.operands or "[" in insn.operands):
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="lock-in-loop",
                        severity="error",
                        mnemonic=mnem,
                        detail=f"`{mnem}` with memory operand asserts implicit bus LOCK inside tight loop",
                        in_loop=True,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )
            elif mnem in FENCE_INSNS:
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="lock-in-loop",
                        severity="error",
                        mnemonic=mnem,
                        detail=f"memory barrier `{mnem}` inside tight loop drains store buffer every iteration",
                        in_loop=True,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )
            elif sym.arch == "aarch64" and ARM_ATOMIC_LOOP_RE.match(mnem):
                findings.append(
                    AsmFinding(
                        input_file=input_file,
                        symbol=sym.name,
                        addr=addr_hex,
                        category="lock-in-loop",
                        severity="error",
                        mnemonic=mnem,
                        detail=f"atomic RMW `{mnem}` inside tight loop causes cache-line contention",
                        in_loop=True,
                        kernel_id=kid,
                        domain=dom,
                        phase=ph,
                    )
                )

    return findings


def _build_manifest_coverage(kernels: Sequence[KernelSpec], matched_ids: set[str]) -> dict[str, Any] | None:
    if not kernels:
        return None
    by_domain: dict[str, dict[str, int]] = {}
    for dom in ("server_tick", "worldgen", "client_frame"):
        dom_all = [k for k in kernels if k.domain == dom]
        if dom_all:
            by_domain[dom] = {
                "total": len(dom_all),
                "matched": sum(1 for k in dom_all if k.id in matched_ids),
            }
    return {
        "total_kernels": len(kernels),
        "matched_kernels": sorted(matched_ids),
        "unmatched_kernels": [
            {"id": k.id, "domain": k.domain, "phase": k.phase, "bench_example": k.bench_example}
            for k in kernels
            if k.id not in matched_ids
        ],
        "domains": by_domain,
    }


def render_asm_markdown(report: dict[str, Any]) -> str:
    lines = [
        "### Assembly & Hot-Loop Stall Check (`asm`)",
        "",
        f"- Inputs scanned: **{len(report['inputs'])}**",
        f"- Hot symbols scanned: **{report['hot_symbols_scanned']}** / **{report['total_symbols']}** total",
        f"- Errors: **{report['error_count']}** | Warnings: **{report['warning_count']}**",
    ]
    if report.get("llvm_objdump_version"):
        lines.append(f"- Disassembler: `{report['llvm_objdump_version']}`")
    cov = report.get("manifest_coverage")
    if cov:
        dom_parts = ", ".join(f"{d}: **{v['matched']}/{v['total']}**" for d, v in cov["domains"].items())
        lines.append(
            f"- Manifest coverage: **{len(cov['matched_kernels'])}/{cov['total_kernels']}** registered kernels ({dom_parts})"
        )
    if report.get("missing_required_kernels"):
        lines.append(
            "- **MISSING REQUIRED KERNELS**: " + ", ".join(f"`{k}`" for k in report["missing_required_kernels"])
        )
    lines.append("")

    findings = report["findings"]
    if not findings and not report.get("missing_required_kernels") and not report.get("empty_manifest_match"):
        lines.append("PASS: No forbidden baseline ISA instructions or hot-loop stalls detected.")
        return "\n".join(lines) + "\n"
    if report.get("empty_manifest_match"):
        lines.append("FAIL: 0 manifest kernels matched the provided binaries (gate failed closed; check symbol mangling or `--symbol-regex`).")
        return "\n".join(lines) + "\n"

    if findings:
        lines.append("| Severity | Category | Kernel | Input | Symbol | Addr | Instruction | Detail |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for item in findings[:100]:
            sym_short = item["symbol"]
            if len(sym_short) > 54:
                sym_short = sym_short[:51] + "..."
            kernel_col = f"`{item['kernel_id']}`" if item.get("kernel_id") else "-"
            lines.append(
                f"| {item['severity'].upper()} | `{item['category']}` | {kernel_col} | `{Path(item['input_file']).name}` "
                f"| `{sym_short}` | `{item['addr']}` | `{item['mnemonic']}` | {item['detail']} |"
            )
        if len(findings) > 100:
            lines.append(f"\n_... and {len(findings) - 100} additional findings._")
    return "\n".join(lines) + "\n"


def cmd_asm(args: argparse.Namespace) -> int:
    kernels: list[KernelSpec] = []
    if not args.no_manifest:
        _raw, kernels = load_manifest(args.manifest, domain=args.domain)

    compiled_custom = [re.compile(pat) for pat in (args.symbol_regex or [])]
    fallback_re = re.compile(DEFAULT_HOT_SYMBOL_REGEX)
    strict_ieee_re = re.compile(args.strict_ieee_regex)
    dispatched_allow_re = re.compile(args.allow_dispatched_regex) if args.allow_dispatched_regex else None

    all_findings: list[AsmFinding] = []
    total_symbols = 0
    hot_symbols_scanned = 0
    matched_kernel_ids: set[str] = set()
    used_objdump: str | None = None
    has_compiled_input = any(Path(p).suffix.lower() not in (".s", ".asm") for p in args.inputs)

    for input_path in args.inputs:
        symbols, objdump_used = load_disassembly(input_path, objdump_bin=args.objdump, arch_hint=args.arch)
        if objdump_used and not used_objdump:
            used_objdump = objdump_used
        total_symbols += len(symbols)
        for sym in symbols:
            spec = match_manifest_kernel(sym.name, kernels) if kernels else None
            if spec is not None:
                matched_kernel_ids.add(spec.id)

            if args.all_symbols:
                is_hot = True
            elif compiled_custom:
                is_hot = any(rx.search(sym.name) for rx in compiled_custom)
            elif kernels:
                is_hot = spec is not None
            else:
                is_hot = bool(fallback_re.search(sym.name)) and not NOISE_SYMBOL_RE.search(sym.name)

            check_forbidden = (not args.no_baseline_full_scan) or is_hot
            if not is_hot and not check_forbidden:
                continue
            if is_hot:
                hot_symbols_scanned += 1

            strict_ieee = (
                args.strict_ieee
                or (spec.strict_ieee if spec is not None else False)
                or bool(strict_ieee_re.search(sym.name))
            )
            findings = scan_symbol_asm(
                sym,
                input_file=str(input_path),
                strict_ieee=strict_ieee,
                check_forbidden=check_forbidden,
                check_stalls=is_hot,
                kernel_spec=spec,
                dispatched_allow_re=dispatched_allow_re,
            )
            all_findings.extend(findings)

    required = set(args.require_kernel or [])
    missing_required = sorted(required - matched_kernel_ids)
    empty_manifest_match = bool(
        kernels and not compiled_custom and not args.all_symbols and has_compiled_input and not matched_kernel_ids and not args.allow_empty
    )

    error_count = sum(1 for f in all_findings if f.severity == "error")
    warning_count = sum(1 for f in all_findings if f.severity == "warning")
    report = {
        "kind": "horizon-wcet-asm",
        "version": 2,
        "inputs": list(args.inputs),
        "llvm_objdump_version": probe_tool_version(used_objdump),
        "total_symbols": total_symbols,
        "hot_symbols_scanned": hot_symbols_scanned,
        "error_count": error_count,
        "warning_count": warning_count,
        "manifest_coverage": _build_manifest_coverage(kernels, matched_kernel_ids),
        "missing_required_kernels": missing_required,
        "empty_manifest_match": empty_manifest_match,
        "findings": [asdict(f) for f in all_findings],
    }
    md = render_asm_markdown(report)
    write_optional_outputs(
        json_path=args.json,
        json_data=report,
        markdown_path=args.markdown or ("-" if args.json != "-" else None),
        markdown_text=md,
        github_summary=args.github_summary,
    )
    if args.report_only:
        return 0
    if missing_required or empty_manifest_match:
        return 1
    if error_count > 0 or (args.fail_on_warnings and warning_count > 0):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: `mca` & `diff-mca` — Cross-architecture llvm-mca analysis
# ---------------------------------------------------------------------------


def extract_mca_asm(loop: LoopBlock) -> str:
    """Convert an extracted ``LoopBlock`` into clean assembly accepted by ``llvm-mca``."""
    loop_addrs = {insn.addr for insn in loop.instructions}
    target_labels: dict[int, str] = {}
    need_exit = False

    for insn in loop.instructions:
        is_branch = (
            ARM_BRANCH_RE.match(insn.mnemonic)
            if loop.arch == "aarch64"
            else X86_BRANCH_RE.match(insn.mnemonic)
        )
        if not is_branch:
            continue
        m = HEX_TARGET_RE.search(insn.operands)
        tgt_addr = int(m.group(1), 16) if m else None
        if tgt_addr is None:
            m_hex = HEX_BARE_RE.search(insn.operands)
            tgt_addr = int(m_hex.group(1), 16) if m_hex else None
        if tgt_addr is not None:
            if tgt_addr in loop_addrs:
                target_labels.setdefault(tgt_addr, f".Lloop_{tgt_addr:x}")
            else:
                need_exit = True

    lines: list[str] = []
    if loop.arch == "x86_64" and loop.intel_syntax:
        lines.append(".intel_syntax noprefix")

    top_addr = loop.instructions[0].addr
    top_label = target_labels.setdefault(top_addr, f".Lloop_{top_addr:x}")

    for insn in loop.instructions:
        if insn.addr in target_labels:
            lines.append(f"{target_labels[insn.addr]}:")
        code = _strip_comment_for_arch(insn.raw_line, loop.arch)
        if not code:
            continue
        is_branch = (
            ARM_BRANCH_RE.match(insn.mnemonic)
            if loop.arch == "aarch64"
            else X86_BRANCH_RE.match(insn.mnemonic)
        )
        if is_branch:
            m = HEX_TARGET_RE.search(code)
            if m:
                tgt_addr = int(m.group(1), 16)
                lbl = target_labels.get(tgt_addr, ".Lexit")
                code = HEX_TARGET_RE.sub(lbl, code, count=1)
            else:
                m_hex = HEX_BARE_RE.search(code)
                if m_hex:
                    tgt_addr = int(m_hex.group(1), 16)
                    lbl = target_labels.get(tgt_addr, ".Lexit")
                    code = HEX_BARE_RE.sub(lbl, code, count=1)
        else:
            # Strip `<symbol+0x...>` annotations on non-branch operands (e.g. ARM `adrp`, literal `ldr`).
            code = ANGLE_ANNOT_RE.sub("", code).strip()
            if loop.arch == "aarch64" and insn.mnemonic == "adrp":
                code = HEX_BARE_RE.sub(top_label, code, count=1)
        if insn.mnemonic in ("int3", "ud2", "brk"):
            continue
        lines.append(f"\t{code}")

    if need_exit:
        lines.append(".Lexit:")
    if not lines:
        lines.append(f"{top_label}:")
    return "\n".join(lines) + "\n"


def parse_mca_output(
    text: str,
    *,
    cpu: str = "",
    effective_cpu: str | None = None,
    arch: str = "",
    single_iter_cycles: float | None = None,
    has_vperm2i128: bool = False,
) -> dict[str, Any]:
    """Parse ``llvm-mca`` text output into structured microarchitectural metrics."""
    def _grab_float(pattern: str) -> float | None:
        m = re.search(pattern, text, re.M)
        return float(m.group(1)) if m else None

    def _grab_int(pattern: str) -> int | None:
        m = re.search(pattern, text, re.M)
        return int(m.group(1)) if m else None

    iterations = _grab_int(r"^Iterations:\s+(\d+)") or 100
    instructions = _grab_int(r"^Instructions:\s+(\d+)") or 0
    total_cycles = _grab_int(r"^Total Cycles:\s+(\d+)") or 0
    total_uops = _grab_int(r"^Total uOps:\s+(\d+)") or 0
    dispatch_width = _grab_int(r"^Dispatch Width:\s+(\d+)")
    uops_per_cycle = _grab_float(r"^uOps Per Cycle:\s+([0-9.]+)")
    ipc = _grab_float(r"^IPC:\s+([0-9.]+)")
    block_rthroughput = _grab_float(r"^Block RThroughput:\s+([0-9.]+)")

    cycles_per_iter = round(total_cycles / iterations, 3) if iterations > 0 else 0.0
    insns_per_iter = round(instructions / iterations) if iterations > 0 else 0

    insn_latencies: list[int] = []
    in_insn_info = False
    for line in text.splitlines():
        if line.strip().startswith("[1]") and "Instructions:" in line:
            in_insn_info = True
            continue
        if in_insn_info:
            if not line.strip():
                in_insn_info = False
                continue
            m = re.match(r"^\s*\d+\s+(\d+)\s+[0-9.]+", line)
            if m:
                insn_latencies.append(int(m.group(1)))

    block_latency = round(float(single_iter_cycles), 2) if single_iter_cycles is not None else round(cycles_per_iter, 2)

    bottleneck_pressure_pct = _grab_float(r"^\s*Resource Pressure\s+\[\s*([0-9.]+)%\s*\]")
    data_dep_pct = _grab_float(r"^\s*Data Dependencies:\s+\[\s*([0-9.]+)%\s*\]")
    reg_dep_pct = _grab_float(r"^\s*-\s*Register Dependencies\s+\[\s*([0-9.]+)%\s*\]")
    mem_dep_pct = _grab_float(r"^\s*-\s*Memory Dependencies\s+\[\s*([0-9.]+)%\s*\]")

    unit_bottlenecks: list[tuple[float, str]] = []
    in_res_bn = False
    for line in text.splitlines():
        if "Resource Pressure" in line and "[" in line:
            in_res_bn = True
            continue
        if in_res_bn:
            m_unit = re.match(r"^\s*-\s+([A-Za-z0-9_.-]+)\s+\[\s*([0-9.]+)%\s*\]", line)
            if m_unit:
                unit_bottlenecks.append((float(m_unit.group(2)), m_unit.group(1)))
            elif line.strip().startswith("Data Dependencies") or not line.strip():
                in_res_bn = False

    resource_names: list[str] = []
    in_resources = False
    for line in text.splitlines():
        if line.strip() == "Resources:":
            in_resources = True
            continue
        if in_resources:
            m_res = re.match(r"^\s*\[[^\]]+\]\s*-\s*(\S+)", line)
            if m_res:
                resource_names.append(m_res.group(1))
            elif not line.strip() and resource_names:
                in_resources = False

    pressure_values: list[float] = []
    lines_list = text.splitlines()
    for i, line in enumerate(lines_list):
        if line.strip().startswith("Resource pressure per iteration:"):
            for j in range(i + 1, min(i + 5, len(lines_list))):
                row = lines_list[j].strip()
                if not row or row.startswith("["):
                    continue
                for tok in row.split():
                    if tok == "-":
                        pressure_values.append(0.0)
                    else:
                        try:
                            pressure_values.append(float(tok))
                        except ValueError:
                            pressure_values.append(0.0)
                break
            break

    top_resource = None
    top_resource_pressure = 0.0
    if resource_names and len(pressure_values) >= len(resource_names):
        paired = list(zip(pressure_values, resource_names))
        top_resource_pressure, top_resource = max(paired, key=lambda x: x[0])

    primary_bottleneck = "Balanced"
    if unit_bottlenecks or data_dep_pct is not None:
        unit_bottlenecks.sort(reverse=True)
        res_pct = bottleneck_pressure_pct or 0.0
        dep_pct = data_dep_pct or 0.0
        if dep_pct > res_pct and dep_pct >= 20.0:
            kind = "MemDep" if (mem_dep_pct or 0.0) > (reg_dep_pct or 0.0) else "RegDep"
            primary_bottleneck = f"{kind} ({dep_pct:.1f}%)"
        elif unit_bottlenecks and unit_bottlenecks[0][0] >= 15.0:
            pct, unit = unit_bottlenecks[0]
            primary_bottleneck = f"{unit} ({pct:.1f}%)"
        elif res_pct >= 15.0:
            primary_bottleneck = f"Resource ({res_pct:.1f}%)"
        elif top_resource and top_resource_pressure > 0:
            primary_bottleneck = f"{top_resource} ({top_resource_pressure:.2f} cyc)"
    elif top_resource and top_resource_pressure > 0:
        if block_rthroughput and cycles_per_iter > block_rthroughput * 1.35:
            primary_bottleneck = f"Latency/Dep ({cycles_per_iter:.1f} vs {block_rthroughput:.1f} RThr; {top_resource})"
        else:
            primary_bottleneck = f"{top_resource} ({top_resource_pressure:.2f} cyc)"

    notes: list[str] = []
    eff = effective_cpu or cpu
    if eff != cpu:
        notes.append(f"fallback:{eff}")
    if cpu == "znver2" and has_vperm2i128:
        notes.append("vperm2i128 Zen2 cost-model caveat")

    profile = CPU_PROFILES.get(cpu, {})
    return {
        "cpu": cpu,
        "effective_cpu": eff,
        "arch": arch or profile.get("arch", "unknown"),
        "label": profile.get("label", cpu),
        "iterations": iterations,
        "instructions_per_iter": insns_per_iter,
        "total_cycles": total_cycles,
        "total_uops": total_uops,
        "dispatch_width": dispatch_width,
        "uops_per_cycle": uops_per_cycle,
        "ipc": ipc,
        "block_latency": block_latency,
        "cycles_per_iter": cycles_per_iter,
        "block_rthroughput": block_rthroughput,
        "max_insn_latency": max(insn_latencies) if insn_latencies else None,
        "primary_bottleneck": primary_bottleneck,
        "top_resource": top_resource,
        "top_resource_pressure": round(top_resource_pressure, 3) if top_resource else None,
        "bottleneck_pressure_pct": bottleneck_pressure_pct,
        "data_dep_pct": data_dep_pct,
        "has_vperm2i128": has_vperm2i128,
        "notes": notes,
    }


def resolve_effective_mca_cpu(cpu: str, mca_bin: str, triple: str, cache: dict[tuple[str, str], str]) -> str:
    """Resolve ``cpu`` to itself if supported by ``mca_bin``, else its configured fallback (e.g. znver5 -> znver4)."""
    key = (mca_bin, cpu)
    if key in cache:
        return cache[key]
    profile = CPU_PROFILES.get(cpu, {})
    fallback = profile.get("fallback_cpu")
    if not fallback:
        cache[key] = cpu
        return cpu
    probe = subprocess.run(
        [mca_bin, f"-mtriple={triple}", f"-mcpu={cpu}"],
        input="nop\n",
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if probe.returncode != 0 or "is not a recognized processor" in probe.stderr:
        cache[key] = str(fallback)
    else:
        cache[key] = cpu
    return cache[key]


def run_llvm_mca(
    asm_text: str,
    cpu: str,
    *,
    mca_bin: str,
    iterations: int = 100,
    triple: str | None = None,
    cpu_cache: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Run ``llvm-mca`` on ``asm_text`` for ``cpu`` and return parsed metrics."""
    profile = CPU_PROFILES.get(cpu)
    target_triple = triple or (profile["triple"] if profile else "x86_64-unknown-linux-gnu")
    in_order = profile["in_order"] if profile else cpu.startswith(("cortex-a53", "cortex-a55"))
    effective_cpu = resolve_effective_mca_cpu(cpu, mca_bin, target_triple, cpu_cache if cpu_cache is not None else {})
    has_vperm2i128 = "vperm2i128" in asm_text.lower()

    cmd = [mca_bin, f"-mtriple={target_triple}", f"-mcpu={effective_cpu}", f"-iterations={iterations}"]
    if not in_order:
        cmd.append("--bottleneck-analysis")
    proc = subprocess.run(cmd, input=asm_text, capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"llvm-mca failed for cpu={cpu} (effective={effective_cpu}): {proc.stderr.strip()}")

    single_cycles: float | None = None
    proc1 = subprocess.run(
        [mca_bin, f"-mtriple={target_triple}", f"-mcpu={effective_cpu}", "-iterations=1"],
        input=asm_text,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc1.returncode == 0:
        m = re.search(r"^Total Cycles:\s+(\d+)", proc1.stdout, re.M)
        if m:
            single_cycles = float(m.group(1))

    return parse_mca_output(
        proc.stdout,
        cpu=cpu,
        effective_cpu=effective_cpu,
        arch=profile["arch"] if profile else ("aarch64" if "aarch64" in target_triple else "x86_64"),
        single_iter_cycles=single_cycles,
        has_vperm2i128=has_vperm2i128,
    )


def _loop_is_mca_clean(loop: LoopBlock) -> bool:
    """Prefer self-contained compute inner loops (avoid cold panic/call loops)."""
    if len(loop.instructions) < 2 or len(loop.instructions) > 250:
        return False
    for insn in loop.instructions:
        if loop.arch == "x86_64" and insn.mnemonic in ("call", "callq", "syscall", "int3", "ud2"):
            return False
        if loop.arch == "aarch64" and insn.mnemonic in ("bl", "blr", "svc", "brk"):
            return False
    return True


def _loop_hotness_score(loop: LoopBlock) -> tuple[int, int, int]:
    """Rank candidate loops so vector/compute inner loops outrank 2-instruction scalar tails."""
    n = len(loop.instructions)
    simd_ops = sum(
        1
        for insn in loop.instructions
        if insn.mnemonic.startswith(("v", "p", "mul", "addps", "addpd", "fadd", "fmul", "ld1", "st1", "zip", "uzp", "ushr", "ushll", "stp"))
        or "%xmm" in insn.operands
        or "%ymm" in insn.operands
        or "%zmm" in insn.operands
        or ".16b" in insn.operands
        or ".8h" in insn.operands
        or ".4s" in insn.operands
        or "q0" in insn.operands
        or "q1" in insn.operands
    )
    substantial = 1 if 6 <= n <= 160 else 0
    return (substantial, simd_ops, min(n, 80))


def _is_cortex_a5x(cpu: str) -> bool:
    return cpu in ("cortex-a55", "cortex-a53") or cpu.startswith("cortex-a5")


def enrich_budget_metrics(entry: dict[str, Any], iters_per_tick: int, domain: str = "server_tick") -> dict[str, Any]:
    """Attach throughput lower-bound cycle estimates; A55 budget % is emitted ONLY for ARM Cortex-A5x rows."""
    cpi = entry.get("cycles_per_iter") or 0.0
    est_cycles = round(cpi * iters_per_tick)
    budget_ms = CLIENT_FRAME_BUDGET_MS if domain == "client_frame" else WCET_TICK_BUDGET_MS
    cpu = str(entry.get("cpu", ""))
    cpu_ghz = CPU_PROFILES.get(cpu, {}).get("ghz", 1.5)
    est_cpu_ms = est_cycles / (cpu_ghz * 1e6)

    entry["iters_per_tick"] = iters_per_tick
    entry["est_cycles"] = est_cycles
    entry["est_cpu_ms"] = round(est_cpu_ms, 4)
    entry["pct_cpu_budget"] = round((est_cpu_ms / budget_ms) * 100.0, 3)

    if _is_cortex_a5x(cpu):
        a55_15 = CLIENT_A55_1500MHZ_BUDGET_CYCLES if domain == "client_frame" else A55_1500MHZ_BUDGET_CYCLES
        a55_18 = CLIENT_A55_1800MHZ_BUDGET_CYCLES if domain == "client_frame" else A55_1800MHZ_BUDGET_CYCLES
        entry["pct_a55_1500mhz_budget"] = round((est_cycles / a55_15) * 100.0, 3)
        entry["pct_a55_1800mhz_budget"] = round((est_cycles / a55_18) * 100.0, 3)
    else:
        entry["pct_a55_1500mhz_budget"] = None
        entry["pct_a55_1800mhz_budget"] = None
    return entry


def build_domain_budget_rollup(
    results: Sequence[dict[str, Any]],
    *,
    domain_totals: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate conservative (max/worst-case loop per kernel) throughput lower-bound totals per (domain, cpu)."""
    worst_per_kernel: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in results:
        domain = str(row.get("domain", "server_tick"))
        kernel_key = str(row.get("kernel_id") or canonical_symbol(str(row.get("symbol", ""))))
        cpu = str(row.get("cpu"))
        k = (domain, kernel_key, cpu)
        prev = worst_per_kernel.get(k)
        # Conservative rollup: keep the highest-cycle (worst-case) loop per kernel, never min.
        if prev is None or (int(row.get("est_cycles", 0)) > int(prev.get("est_cycles", 0))):
            worst_per_kernel[k] = row

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (domain, _kernel_key, cpu), row in worst_per_kernel.items():
        grouped.setdefault((domain, cpu), []).append(row)

    rollup: list[dict[str, Any]] = []
    for (domain, cpu), rows in sorted(grouped.items()):
        total_cycles = sum(int(r.get("est_cycles", 0)) for r in rows)
        budget_ms = CLIENT_FRAME_BUDGET_MS if domain == "client_frame" else WCET_TICK_BUDGET_MS
        cpu_ghz = CPU_PROFILES.get(cpu, {}).get("ghz", 1.5)
        est_ms = total_cycles / (cpu_ghz * 1e6)
        is_a5x = _is_cortex_a5x(cpu)
        a55_15 = CLIENT_A55_1500MHZ_BUDGET_CYCLES if domain == "client_frame" else A55_1500MHZ_BUDGET_CYCLES
        a55_18 = CLIENT_A55_1800MHZ_BUDGET_CYCLES if domain == "client_frame" else A55_1800MHZ_BUDGET_CYCLES
        rollup.append(
            {
                "domain": domain,
                "cpu": cpu,
                "cpu_ghz": cpu_ghz,
                "kernels_measured": len(rows),
                "kernels_total": (domain_totals or {}).get(domain),
                "total_est_cycles": total_cycles,
                "est_ms_at_cpu_clock": round(est_ms, 3),
                "budget_ms": round(budget_ms, 2),
                "pct_cpu_budget": round((est_ms / budget_ms) * 100.0, 2),
                "pct_a55_1500mhz_budget": round((total_cycles / a55_15) * 100.0, 2) if is_a5x else None,
                "pct_a55_1800mhz_budget": round((total_cycles / a55_18) * 100.0, 2) if is_a5x else None,
            }
        )
    return rollup


def render_mca_markdown(report: dict[str, Any]) -> str:
    lines = [
        "### Microarchitectural Loop Throughput Lower-Bound (`llvm-mca`)",
        "",
        f"Throughput lower-bound model (assumes L1 cache hits and ideal branch prediction — not hard WCET). "
        f"Budget references: `server_tick` & `worldgen` = **{WCET_TICK_BUDGET_MS:.2f} ms** "
        f"(20 TPS x 1.3x headroom; ARM Cortex-A55 **{A55_1500MHZ_BUDGET_CYCLES / 1e6:.2f}M cyc @ 1.5 GHz** / "
        f"**{A55_1800MHZ_BUDGET_CYCLES / 1e6:.2f}M cyc @ 1.8 GHz**); "
        f"`client_frame` (RD 32) = **{CLIENT_FRAME_BUDGET_MS:.2f} ms** (60 FPS x 1.3x).",
        "",
    ]
    if report.get("llvm_mca_version") or report.get("llvm_objdump_version"):
        lines.append(
            f"- Toolchain: `llvm-mca`: `{report.get('llvm_mca_version') or 'unknown'}` | "
            f"`llvm-objdump`: `{report.get('llvm_objdump_version') or 'n/a'}`"
        )
    cov = report.get("manifest_coverage")
    if cov:
        dom_parts = ", ".join(f"`{d}`: **{v['matched']}/{v['total']}**" for d, v in cov["domains"].items())
        lines.append(
            f"- Manifest coverage: **{len(cov['matched_kernels'])}/{cov['total_kernels']}** kernels ({dom_parts})"
        )
    lines.append("")

    rollup = report.get("domain_rollup", [])
    if rollup:
        lines.append("#### Domain Throughput Lower-Bound Rollup (max/worst loop per measured kernel)")
        lines.append("")
        lines.append(
            "| Domain | Target CPU | Measured / Total | Summed Cycles (Lower-Bound Est.) | Est. Time @ Ref Clock | "
            "Domain Budget | % Ref CPU Budget | % A55 1.5GHz | % A55 1.8GHz |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rollup:
            tot = r.get("kernels_total")
            cov_col = f"{r['kernels_measured']}/{tot}" if tot else str(r["kernels_measured"])
            a55_15 = f"{r['pct_a55_1500mhz_budget']:.2f}%" if r["pct_a55_1500mhz_budget"] is not None else "-"
            a55_18 = f"{r['pct_a55_1800mhz_budget']:.2f}%" if r["pct_a55_1800mhz_budget"] is not None else "-"
            lines.append(
                f"| `{r['domain']}` | `{r['cpu']}` ({r['cpu_ghz']:.1f} GHz) | {cov_col} "
                f"| {r['total_est_cycles']:,} | {r['est_ms_at_cpu_clock']:.3f} ms "
                f"| {r['budget_ms']:.2f} ms | {r['pct_cpu_budget']:.2f}% | {a55_15} | {a55_18} |"
            )
        lines.append("")

    entries = report["results"]
    if not entries:
        lines.append("_No hot loops analyzed._")
        return "\n".join(lines) + "\n"

    lines.append("#### Per-Loop Microarchitectural Breakdown")
    lines.append("")
    lines.append(
        "| Kernel | Symbol (rank) | Target CPU | IPC | Block Latency | Cycles/Iter | RThroughput "
        "| Primary Bottleneck | Est. Cycles (Lower-Bound) | % Ref CPU | % A55 1.5G/1.8G | Notes |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |")
    for row in entries:
        sym = row.get("canonical_symbol") or row["symbol"]
        if len(sym) > 38:
            sym = sym[:35] + "..."
        kernel_lbl = f"`{row['kernel_id']}`" if row.get("kernel_id") else f"`{row.get('phase', 'custom')}`"
        a55_col = (
            f"{row['pct_a55_1500mhz_budget']:.2f}% / {row['pct_a55_1800mhz_budget']:.2f}%"
            if row.get("pct_a55_1500mhz_budget") is not None
            else "-"
        )
        note_str = "; ".join(row.get("notes") or []) or "-"
        lines.append(
            f"| {kernel_lbl} | `{sym}` (#{row.get('loop_rank', 0)}) | `{row['cpu']}` | {format_number(row.get('ipc'))} "
            f"| {format_number(row.get('block_latency'))} | {format_number(row.get('cycles_per_iter'))} "
            f"| {format_number(row.get('block_rthroughput'))} | {row.get('primary_bottleneck', '-')} "
            f"| {row['est_cycles']:,} | {row['pct_cpu_budget']:.2f}% | {a55_col} | {note_str} |"
        )
    if report.get("skipped_cpus"):
        lines.append("")
        lines.append(
            "_Note: Target CPUs whose ISA did not match any provided input binary/assembly were skipped: "
            + ", ".join(f"`{c}`" for c in report["skipped_cpus"])
            + "._"
        )
    return "\n".join(lines) + "\n"


def cmd_mca(args: argparse.Namespace) -> int:
    mca_bin = find_llvm_tool("llvm-mca", env_var="LLVM_MCA", override=args.mca)
    if not mca_bin:
        print("llvm-mca not found: install llvm-18 (e.g. `sudo apt-get install llvm-18`) or set LLVM_MCA", file=sys.stderr)
        return 1

    kernels: list[KernelSpec] = []
    if not args.no_manifest:
        _raw, kernels = load_manifest(args.manifest, domain=args.domain)

    requested_cpus = [c.strip() for c in args.cpus.split(",") if c.strip()] if args.cpus else list(ALL_DEFAULT_CPUS)
    compiled_custom = [re.compile(pat) for pat in (args.symbol_regex or [])]
    fallback_re = re.compile(DEFAULT_HOT_SYMBOL_REGEX)

    results: list[dict[str, Any]] = []
    seen_arches: set[str] = set()
    matched_kernel_ids: set[str] = set()
    measured_cpus: set[str] = set()
    measured_kernel_ids: set[str] = set()
    cpu_cache: dict[tuple[str, str], str] = {}
    used_objdump: str | None = None
    mca_attempts = 0
    mca_errors = 0
    has_compiled_input = any(Path(p).suffix.lower() not in (".s", ".asm") for p in args.inputs)
    # Address-independent loop_rank per (arch, kernel_id|canonical_symbol), shared by all inputs
    # so two symbols of one kernel never get the same diff-mca key.
    rank_counters: dict[tuple[str, str], int] = {}

    for input_path in args.inputs:
        p = Path(input_path)
        is_asm_file = p.suffix.lower() in (".s", ".asm")
        symbols, objdump_used = load_disassembly(p, objdump_bin=args.objdump, arch_hint=args.arch)
        if objdump_used and not used_objdump:
            used_objdump = objdump_used
        if symbols:
            seen_arches.add(symbols[0].arch)
        candidate_loops: list[LoopBlock] = []

        for sym in symbols:
            spec = match_manifest_kernel(sym.name, kernels) if kernels else None
            if spec is not None:
                matched_kernel_ids.add(spec.id)

            if not args.all_symbols and (compiled_custom or not is_asm_file):
                if compiled_custom:
                    if not any(rx.search(sym.name) for rx in compiled_custom):
                        continue
                elif kernels:
                    if spec is None:
                        continue
                else:
                    if not fallback_re.search(sym.name) or NOISE_SYMBOL_RE.search(sym.name):
                        continue

            loops = find_inner_loops(sym)
            clean_loops = [lp for lp in loops if _loop_is_mca_clean(lp)]
            chosen: list[LoopBlock] = []
            if clean_loops:
                clean_loops.sort(key=lambda lp: (_loop_hotness_score(lp), -lp.start_addr), reverse=True)
                chosen = clean_loops[:2]
            elif is_asm_file and sym.instructions:
                chosen = [
                    LoopBlock(
                        symbol=sym.name,
                        arch=sym.arch,
                        loop_id="block",
                        start_addr=sym.instructions[0].addr,
                        end_addr=sym.instructions[-1].addr,
                        start_idx=0,
                        end_idx=len(sym.instructions) - 1,
                        instructions=sym.instructions,
                        intel_syntax=sym.intel_syntax,
                    )
                ]

            for lp in chosen:
                if spec is not None:
                    lp.kernel_id = spec.id
                    lp.domain = spec.domain
                    lp.phase = spec.phase
                    lp.iters_per_tick = args.iters_per_tick if args.iters_per_tick is not None else spec.iters_per_tick
                else:
                    lp.iters_per_tick = args.iters_per_tick if args.iters_per_tick is not None else 4096
                candidate_loops.append(lp)

        candidate_loops.sort(
            key=lambda lp: (lp.kernel_id is not None, _loop_hotness_score(lp), canonical_symbol(lp.symbol)),
            reverse=True,
        )
        selected = candidate_loops[: args.max_loops]

        for lp in selected:
            seen_arches.add(lp.arch)
            canon_sym = canonical_symbol(lp.symbol)
            rank_key = (lp.arch, lp.kernel_id or canon_sym)
            lp.loop_rank = rank_counters.get(rank_key, 0)
            rank_counters[rank_key] = lp.loop_rank + 1

            asm_text = extract_mca_asm(lp)
            matching_cpus = [
                cpu for cpu in requested_cpus
                if CPU_PROFILES.get(cpu, {}).get("arch", lp.arch) == lp.arch
            ]
            for cpu in matching_cpus:
                mca_attempts += 1
                try:
                    metrics = run_llvm_mca(
                        asm_text,
                        cpu,
                        mca_bin=mca_bin,
                        iterations=args.iterations,
                        cpu_cache=cpu_cache,
                    )
                except RuntimeError as exc:
                    mca_errors += 1
                    print(f"::warning::skipping {canon_sym} (#{lp.loop_rank}) on {cpu}: {exc}", file=sys.stderr)
                    continue
                metrics["input_file"] = str(input_path)
                metrics["symbol"] = lp.symbol
                metrics["canonical_symbol"] = canon_sym
                metrics["loop_id"] = lp.loop_id
                metrics["loop_rank"] = lp.loop_rank
                metrics["loop_insns"] = len(lp.instructions)
                metrics["kernel_id"] = lp.kernel_id
                metrics["domain"] = lp.domain
                metrics["phase"] = lp.phase
                enrich_budget_metrics(metrics, lp.iters_per_tick, domain=lp.domain)
                measured_cpus.add(cpu)
                if lp.kernel_id:
                    measured_kernel_ids.add(lp.kernel_id)
                results.append(metrics)

    skipped_cpus = [
        cpu for cpu in requested_cpus
        if CPU_PROFILES.get(cpu, {}).get("arch") not in seen_arches
    ]
    unmeasured_compatible_cpus = [
        cpu for cpu in requested_cpus
        if CPU_PROFILES.get(cpu, {}).get("arch") in seen_arches and cpu not in measured_cpus
    ]
    cov = _build_manifest_coverage(kernels, measured_kernel_ids)
    domain_totals = {d: v["total"] for d, v in cov["domains"].items()} if cov else None
    required = set(args.require_kernel or [])
    missing_required = sorted(required - measured_kernel_ids)
    empty_manifest_match = bool(
        kernels and not compiled_custom and not args.all_symbols and has_compiled_input and not measured_kernel_ids and not args.allow_empty
    )

    report = {
        "kind": "horizon-wcet-mca",
        "version": 2,
        "inputs": list(args.inputs),
        "llvm_mca_version": probe_tool_version(mca_bin),
        "llvm_objdump_version": probe_tool_version(used_objdump),
        "wcet_budget_ms": round(WCET_TICK_BUDGET_MS, 2),
        "client_frame_budget_ms": round(CLIENT_FRAME_BUDGET_MS, 2),
        "a55_1500mhz_budget_cycles": A55_1500MHZ_BUDGET_CYCLES,
        "a55_1800mhz_budget_cycles": A55_1800MHZ_BUDGET_CYCLES,
        "requested_cpus": requested_cpus,
        "skipped_cpus": skipped_cpus,
        "unmeasured_compatible_cpus": unmeasured_compatible_cpus,
        "mca_attempts": mca_attempts,
        "mca_errors": mca_errors,
        "missing_required_kernels": missing_required,
        "empty_manifest_match": empty_manifest_match,
        "manifest_coverage": cov,
        "domain_rollup": build_domain_budget_rollup(results, domain_totals=domain_totals),
        "results": results,
    }
    md = render_mca_markdown(report)
    write_optional_outputs(
        json_path=args.json,
        json_data=report,
        markdown_path=args.markdown or ("-" if args.json != "-" else None),
        markdown_text=md,
        github_summary=args.github_summary,
    )
    if args.advisory:
        return 0
    if missing_required or empty_manifest_match:
        return 1
    if unmeasured_compatible_cpus and (mca_attempts > 0 or not args.allow_empty):
        return 1
    if mca_attempts > 0 and not results:
        return 1
    return 0


def mca_stable_key(row: dict[str, Any]) -> tuple[str, int, str]:
    """Address- and hash-independent identity key for diff-mca: (kernel_id|canonical_symbol, loop_rank, cpu)."""
    ident = str(row.get("kernel_id") or row.get("canonical_symbol") or canonical_symbol(str(row.get("symbol", ""))))
    rank = int(row.get("loop_rank", 0))
    cpu = str(row.get("cpu", ""))
    return (ident, rank, cpu)


def diff_mca_reports(
    base_data: dict[str, Any],
    head_data: dict[str, Any],
    *,
    threshold_pct: float = 5.0,
) -> dict[str, Any]:
    """Compare two ``mca`` JSON reports using stable keys and flag >threshold_pct regressions on ANY target CPU."""
    base_map = {mca_stable_key(r): r for r in base_data.get("results", [])}
    head_map = {mca_stable_key(r): r for r in head_data.get("results", [])}

    comparisons: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    missing_from_head = [
        {"key": key[0], "loop_rank": key[1], "cpu": key[2]}
        for key in sorted(set(base_map) - set(head_map))
    ]

    for key in sorted(set(base_map) & set(head_map)):
        b = base_map[key]
        h = head_map[key]
        b_cpi = float(b.get("cycles_per_iter") or 0.0)
        h_cpi = float(h.get("cycles_per_iter") or 0.0)
        cpi_delta = pct_delta(b_cpi, h_cpi)

        b_rthr = float(b.get("block_rthroughput") or 0.0)
        h_rthr = float(h.get("block_rthroughput") or 0.0)
        rthr_delta = pct_delta(b_rthr, h_rthr)

        b_lat = float(b.get("block_latency") or 0.0)
        h_lat = float(h.get("block_latency") or 0.0)
        lat_delta = pct_delta(b_lat, h_lat)

        b_ipc = float(b.get("ipc") or 0.0)
        h_ipc = float(h.get("ipc") or 0.0)
        ipc_delta = pct_delta(b_ipc, h_ipc)

        reasons: list[str] = []
        if cpi_delta > threshold_pct:
            reasons.append(f"Cycles/Iter +{cpi_delta:.2f}%")
        if rthr_delta > threshold_pct:
            reasons.append(f"RThroughput +{rthr_delta:.2f}%")

        # Zen 2 llvm-mca cost model for vperm2i128 is known to be noisy; mark caveat instead of hard failing.
        zen2_vperm_caveat = key[2] == "znver2" and bool(h.get("has_vperm2i128") or b.get("has_vperm2i128"))

        if reasons and zen2_vperm_caveat:
            status = "CAVEAT"
        elif reasons:
            status = "REGRESSION"
        elif cpi_delta < -threshold_pct or rthr_delta < -threshold_pct:
            status = "IMPROVED"
        else:
            status = "PASS"

        row = {
            "key": key[0],
            "symbol": h.get("canonical_symbol") or canonical_symbol(str(h.get("symbol", key[0]))),
            "loop_rank": key[1],
            "loop_id": h.get("loop_id", f"#{key[1]}"),
            "cpu": key[2],
            "kernel_id": h.get("kernel_id") or b.get("kernel_id"),
            "base_cycles_per_iter": b_cpi,
            "head_cycles_per_iter": h_cpi,
            "cycles_per_iter_delta_pct": round(cpi_delta, 2),
            "base_block_rthroughput": b_rthr,
            "head_block_rthroughput": h_rthr,
            "block_rthroughput_delta_pct": round(rthr_delta, 2),
            "base_block_latency": b_lat,
            "head_block_latency": h_lat,
            "block_latency_delta_pct": round(lat_delta, 2),
            "base_ipc": b_ipc,
            "head_ipc": h_ipc,
            "ipc_delta_pct": round(ipc_delta, 2),
            "head_bottleneck": h.get("primary_bottleneck", "-"),
            "zen2_vperm2i128_caveat": zen2_vperm_caveat,
            "status": status,
            "reasons": reasons,
        }
        comparisons.append(row)
        if status == "REGRESSION":
            regressions.append(row)

    return {
        "kind": "horizon-wcet-mca-diff",
        "version": 2,
        "threshold_pct": threshold_pct,
        "matched": len(comparisons),
        "missing_from_head_count": len(missing_from_head),
        "missing_from_head": missing_from_head,
        "regression_count": len(regressions),
        "regressions": regressions,
        "comparisons": comparisons,
    }


def render_diff_mca_markdown(diff: dict[str, Any]) -> str:
    lines = [
        f"### `llvm-mca` Regression Diff (threshold: >{diff['threshold_pct']:.1f}% on any target CPU)",
        "",
        f"- Matched loop/CPU pairs: **{diff['matched']}** | Missing from head: **{diff['missing_from_head_count']}**",
        f"- Regressions flagged: **{diff['regression_count']}**",
        "",
    ]
    if diff["missing_from_head"]:
        lines.append(
            "- **Missing base entries in head**: "
            + ", ".join(f"`{m['key']}#{m['loop_rank']}@{m['cpu']}`" for m in diff["missing_from_head"][:10])
        )
        lines.append("")

    if not diff["comparisons"]:
        lines.append("FAIL: No overlapping `(kernel/symbol, loop_rank, cpu)` entries found between base and head reports.")
        return "\n".join(lines) + "\n"

    lines.append(
        "| Status | Kernel / Symbol (#rank) | Target CPU | Cycles/Iter (Base -> Head) | Delta | "
        "RThroughput (Base -> Head) | Delta | IPC | Head Bottleneck |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in diff["comparisons"]:
        lbl = row["key"]
        if len(lbl) > 40:
            lbl = lbl[:37] + "..."
        lines.append(
            f"| **{row['status']}** | `{lbl}` (#{row['loop_rank']}) | `{row['cpu']}` "
            f"| {row['base_cycles_per_iter']:.2f} -> {row['head_cycles_per_iter']:.2f} "
            f"| {row['cycles_per_iter_delta_pct']:+.2f}% "
            f"| {row['base_block_rthroughput']:.2f} -> {row['head_block_rthroughput']:.2f} "
            f"| {row['block_rthroughput_delta_pct']:+.2f}% "
            f"| {row['base_ipc']:.2f} -> {row['head_ipc']:.2f} "
            f"| {row['head_bottleneck']} |"
        )
    return "\n".join(lines) + "\n"


def cmd_diff_mca(args: argparse.Namespace) -> int:
    base_data = json.loads(Path(args.base).read_text(encoding="utf-8"))
    head_data = json.loads(Path(args.head).read_text(encoding="utf-8"))
    diff = diff_mca_reports(base_data, head_data, threshold_pct=args.threshold)
    md = render_diff_mca_markdown(diff)
    write_optional_outputs(
        json_path=args.json,
        json_data=diff,
        markdown_path=args.markdown or ("-" if args.json != "-" else None),
        markdown_text=md,
        github_summary=args.github_summary,
    )
    if diff["matched"] == 0:
        return 1
    if diff["missing_from_head_count"] > 0 and not args.allow_missing_base:
        return 1
    return 1 if diff["regression_count"] > 0 else 0


# ---------------------------------------------------------------------------
# Subcommand 3: `threads` — Static thread-boundary & cache-line hygiene gate
# ---------------------------------------------------------------------------

THREAD_SPAWN_RE = re.compile(
    r"\b(?:std::)?thread::(?:spawn|scope)\b"
    r"|\b(?:std::)?thread::Builder::new\b"
    r"|\btokio::runtime::Builder::new_multi_thread\b"
)
THREAD_BUILDER_IMPORT_RE = re.compile(r"\buse\s+std::thread::(?:Builder|\{[^}]*\bBuilder\b)")
THREAD_SPAWN_IMPORT_RE = re.compile(r"\buse\s+std::thread::(?:spawn|\{[^}]*\bspawn\b)")
THREAD_SCOPE_IMPORT_RE = re.compile(r"\buse\s+std::thread::(?:scope|\{[^}]*\bscope\b)")
THREAD_USE_RE = re.compile(r"\buse\s+std::thread::([^;]*);")
THREAD_ALIAS_RE = re.compile(r"\b(spawn|scope|Builder)\s+as\s+(\w+)")
THREAD_BUILDER_BARE_RE = re.compile(r"\bBuilder::new\s*\(")
THREAD_SPAWN_BARE_RE = re.compile(r"(?<![A-Za-z0-9_.:])spawn\s*\(")
THREAD_SCOPE_BARE_RE = re.compile(r"(?<![A-Za-z0-9_.:])scope\s*\(")
RAYON_POOL_RE = re.compile(r"\b(?:rayon::)?ThreadPoolBuilder::new\b|\brayon::(?:spawn|scope|scope_fifo)\b")

# Unpadded concurrent arrays (excludes dense byte/bool bitsets AtomicU8 / AtomicI8 / AtomicBool).
_CONCURRENT_ATOMIC = r"(?:(?:std|core)::sync::atomic::)?Atomic(?:I16|I32|I64|Isize|U16|U32|U64|Usize|Ptr)\b"
_CONCURRENT_LOCK = r"(?:(?:std::sync|parking_lot)::)?(?:Mutex|RwLock)\s*<"
UNPADDED_ARRAY_RE = re.compile(
    rf"(?:Box|Arc)\s*<\s*\[\s*{_CONCURRENT_ATOMIC}"
    rf"|\bVec\s*<\s*{_CONCURRENT_ATOMIC}"
    rf"|\[\s*{_CONCURRENT_ATOMIC}\s*;"
    rf"|\[\s*{_CONCURRENT_LOCK}"
    rf"|\bVec\s*<\s*{_CONCURRENT_LOCK}"
)
PADDED_HINT_RE = re.compile(r"\b(?:Cache)?Padded\s*<|#\s*\[\s*repr\s*\([^)]*align\s*\(\s*(?:64|128)\s*\)")

# Only skip pure `#[cfg(test)]` or `#[cfg(all(test, ...))]` (NOT `cfg(any(test, feature = ...))`).
# `test` must be a direct conjunct, so `all(unix, not(test))` is production code.
CFG_TEST_ATTR_RE = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*(?:test|all\s*\(\s*(?:[\w\s=,]*,)?\s*test\s*(?:,[^\]]*)?\))\s*\)"
)

# C-speed regexes for stripping Rust comments, strings, and char literals while preserving newlines.
_RUST_LEX_FAST_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'"
)
_RUST_LEX_RAW_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r'|(?<![A-Za-z0-9_])b?r(#*)"[\s\S]*?"\1'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'"
)

SKIP_DIRS = frozenset({"target", ".git", "tests", "examples", "benches", "fixtures", "node_modules"})
SKIP_FILES = frozenset({"tests.rs", "test_support.rs"})


@dataclass
class ThreadViolation:
    path: str
    line: int
    kind: str  # "thread_spawn", "rayon_pool", "unpadded_shared_array"
    severity: str  # "error" or "warning"
    snippet: str
    suggestion: str


def _blank_preserve_newlines(match: re.Match[str]) -> str:
    text = match.group(0)
    if "\n" in text:
        return "\n" * text.count("\n")
    return " "


def strip_rust_comments_and_strings(source: str) -> list[str]:
    """Return source lines with comments and string/char literals blanked out (preserving line count)."""
    has_raw = 'r"' in source or 'r#"' in source or 'r##"' in source
    pattern = _RUST_LEX_RAW_RE if has_raw else _RUST_LEX_FAST_RE
    cleaned = pattern.sub(_blank_preserve_newlines, source)
    return cleaned.splitlines()


def _is_test_path(rel_posix: str) -> bool:
    parts = Path(rel_posix).parts
    if any(part in SKIP_DIRS or part.endswith("_tests") for part in parts[:-1]):
        return True
    name = parts[-1]
    if name in SKIP_FILES or name.endswith(("_tests.rs", "_test.rs")):
        return True
    return False


def _is_horizon_threads_path(rel_posix: str) -> bool:
    return rel_posix.startswith("crates/horizon-threads/") or "/horizon-threads/" in rel_posix


def _is_rayon_allowed_path(rel_posix: str) -> bool:
    return (
        _is_horizon_threads_path(rel_posix)
        or rel_posix == "crates/horizon-client/src/parallel.rs"
        or rel_posix.endswith("/horizon-client/src/parallel.rs")
    )


def scan_rust_source_threads(source: str, rel_posix: str) -> list[ThreadViolation]:
    """Scan a single Rust source string for thread-boundary and cache-line hygiene violations."""
    if _is_test_path(rel_posix):
        return []

    raw_lines = source.splitlines()
    clean_lines = strip_rust_comments_and_strings(source)
    clean_full = "\n".join(clean_lines)
    has_bare_builder_import = bool(THREAD_BUILDER_IMPORT_RE.search(clean_full))
    has_bare_spawn_import = bool(THREAD_SPAWN_IMPORT_RE.search(clean_full))
    has_bare_scope_import = bool(THREAD_SCOPE_IMPORT_RE.search(clean_full))
    alias_res = [
        re.compile(rf"\b{alias}::new\s*\(" if item == "Builder" else rf"(?<![A-Za-z0-9_.:]){alias}\s*\(")
        for use in THREAD_USE_RE.findall(clean_full)
        for item, alias in THREAD_ALIAS_RE.findall(use)
    ]
    allow_thread = _is_horizon_threads_path(rel_posix)
    allow_rayon = _is_rayon_allowed_path(rel_posix)

    violations: list[ThreadViolation] = []
    pending_cfg_test = False
    skip_brace_depth: int | None = None
    brace_depth = 0

    for idx, clean in enumerate(clean_lines):
        lineno = idx + 1
        opens = clean.count("{")
        closes = clean.count("}")

        if skip_brace_depth is not None:
            brace_depth += opens - closes
            if brace_depth <= skip_brace_depth:
                skip_brace_depth = None
            continue

        cfg_match = CFG_TEST_ATTR_RE.search(clean)
        if cfg_match:
            after_attr = clean[cfg_match.end() :].strip()
            if "{" in after_attr:
                # Single-line `#[cfg(test)] mod tests { ...`
                skip_brace_depth = brace_depth
                brace_depth += opens - closes
                if brace_depth <= skip_brace_depth:
                    skip_brace_depth = None
                pending_cfg_test = False
                continue
            if ";" in after_attr:
                # Single-line `#[cfg(test)] mod tests;`
                brace_depth += opens - closes
                pending_cfg_test = False
                continue
            pending_cfg_test = True
            brace_depth += opens - closes
            continue

        if pending_cfg_test:
            stripped = clean.strip()
            if not stripped or stripped.startswith("#["):
                brace_depth += opens - closes
                continue
            if opens > 0:
                skip_brace_depth = brace_depth
                brace_depth += opens - closes
                if brace_depth <= skip_brace_depth:
                    skip_brace_depth = None
                pending_cfg_test = False
                continue
            if ";" in stripped:
                pending_cfg_test = False
                brace_depth += opens - closes
                continue
            brace_depth += opens - closes
            continue

        brace_depth += opens - closes
        raw_snippet = raw_lines[idx].strip() if idx < len(raw_lines) else clean.strip()

        if not allow_thread and (
            THREAD_SPAWN_RE.search(clean)
            or (has_bare_builder_import and THREAD_BUILDER_BARE_RE.search(clean))
            or (has_bare_spawn_import and THREAD_SPAWN_BARE_RE.search(clean))
            or (has_bare_scope_import and THREAD_SCOPE_BARE_RE.search(clean))
            or any(rx.search(clean) for rx in alias_res)
        ):
            violations.append(
                ThreadViolation(
                    path=rel_posix,
                    line=lineno,
                    kind="thread_spawn",
                    severity="error",
                    snippet=raw_snippet[:120],
                    suggestion="Route thread creation through `horizon-threads` so priority, naming, and core budgets stay centralized.",
                )
            )

        if not allow_rayon and RAYON_POOL_RE.search(clean):
            violations.append(
                ThreadViolation(
                    path=rel_posix,
                    line=lineno,
                    kind="rayon_pool",
                    severity="error",
                    snippet=raw_snippet[:120],
                    suggestion="Reuse the shared pool in `horizon-threads` / `crates/horizon-client/src/parallel.rs` instead of ad-hoc rayon pools/spawns.",
                )
            )

        if UNPADDED_ARRAY_RE.search(clean):
            window = "\n".join(clean_lines[max(0, idx - 3) : idx + 1])
            if not PADDED_HINT_RE.search(window):
                violations.append(
                    ThreadViolation(
                        path=rel_posix,
                        line=lineno,
                        kind="unpadded_shared_array",
                        severity="warning",
                        snippet=raw_snippet[:120],
                        suggestion="Pad per-slot atomics/locks with `#[repr(align(64))]` or `horizon_threads::Padded` to prevent false sharing (advisory warning; fail with --fail-on-warnings).",
                    )
                )

    return violations


def _scan_one_rust_file(path: Path, repo_root: Path) -> list[ThreadViolation]:
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    # Fast C-level memmem pre-filter keeps full-workspace scans fast while catching imported bare calls.
    if not (
        b"std::thread" in raw
        or b"thread::spawn" in raw
        or b"thread::scope" in raw
        or b"thread::Builder" in raw
        or b"ThreadPoolBuilder" in raw
        or b"rayon::spawn" in raw
        or b"rayon::scope" in raw
        or b"new_multi_thread" in raw
        or (b"Atomic" in raw and (b"Box<" in raw or b"Arc<" in raw or b"Vec<" in raw or b"[Atomic" in raw))
        or ((b"Mutex<" in raw or b"RwLock<" in raw) and (b"[" in raw or b"Vec<" in raw))
    ):
        return []
    rel_posix = path.relative_to(repo_root).as_posix()
    return scan_rust_source_threads(raw.decode("utf-8", errors="replace"), rel_posix)


def scan_crates_threads(scan_root: Path, repo_root: Path | None = None) -> list[ThreadViolation]:
    """Scan all non-test Rust files under ``scan_root``."""
    root = scan_root.resolve()
    base = repo_root.resolve() if repo_root else root.parent
    violations: list[ThreadViolation] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS and not d.endswith("_tests")
        ]
        for fn in filenames:
            if not fn.endswith(".rs") or fn in SKIP_FILES or fn.endswith(("_tests.rs", "_test.rs")):
                continue
            file_hits = _scan_one_rust_file(Path(dirpath) / fn, base)
            if file_hits:
                violations.extend(file_hits)

    violations.sort(key=lambda v: (v.path, v.kind, v.line))
    return violations


def build_thread_baseline(violations: Sequence[ThreadViolation]) -> dict[str, Any]:
    """Build deterministic allowlist JSON keyed by ``(path, kind)`` with allowed counts."""
    grouped: dict[tuple[str, str], list[ThreadViolation]] = {}
    for v in violations:
        grouped.setdefault((v.path, v.kind), []).append(v)

    entries = [
        {"path": path, "kind": kind, "max_count": len(items)}
        for (path, kind), items in sorted(grouped.items())
    ]
    return {
        "format": "horizon-wcet-thread-baseline",
        "version": 2,
        "generated_by": "python3 tools/wcet_thread_check.py threads --update-baseline",
        "entries": entries,
    }


def format_thread_baseline_json(baseline: dict[str, Any]) -> str:
    """Serialize baseline with one compact JSON object per line to minimize merge conflicts."""
    header = [
        "{",
        f'  "format": {json.dumps(baseline["format"])},',
        f'  "version": {json.dumps(baseline["version"])},',
        f'  "generated_by": {json.dumps(baseline["generated_by"])},',
        '  "entries": [',
    ]
    entries = baseline.get("entries", [])
    for i, entry in enumerate(entries):
        comma = "," if i + 1 < len(entries) else ""
        header.append(f"    {json.dumps(entry, separators=(', ', ': '))}{comma}")
    header.append("  ]")
    header.append("}")
    return "\n".join(header) + "\n"


def evaluate_thread_violations(
    violations: Sequence[ThreadViolation],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare live ``violations`` against ``baseline`` allowlist."""
    allowed: dict[tuple[str, str], int] = {}
    if baseline:
        for entry in baseline.get("entries", []):
            allowed[(entry["path"], entry["kind"])] = int(entry["max_count"])

    grouped: dict[tuple[str, str], list[ThreadViolation]] = {}
    for v in violations:
        grouped.setdefault((v.path, v.kind), []).append(v)

    new_errors: list[dict[str, Any]] = []
    new_warnings: list[dict[str, Any]] = []
    ratchet_candidates: list[dict[str, Any]] = []

    for key, items in sorted(grouped.items()):
        path, kind = key
        allow_n = allowed.get(key, 0)
        if len(items) > allow_n:
            delta = len(items) - allow_n
            record = {
                "path": path,
                "kind": kind,
                "severity": items[0].severity,
                "count": len(items),
                "allowed": allow_n,
                "excess": delta,
                "lines": [it.line for it in items],
                "samples": [it.snippet for it in items[:3]],
                "suggestion": items[0].suggestion,
            }
            if items[0].severity == "error":
                new_errors.append(record)
            else:
                new_warnings.append(record)

    for key, allow_n in sorted(allowed.items()):
        actual_n = len(grouped.get(key, []))
        if actual_n < allow_n:
            ratchet_candidates.append(
                {"path": key[0], "kind": key[1], "allowed": allow_n, "actual": actual_n}
            )

    return {
        "kind": "horizon-wcet-threads",
        "version": 2,
        "total_scanned_violations": len(violations),
        "baseline_entries": len(allowed),
        "new_error_count": sum(r["excess"] for r in new_errors),
        "new_warning_count": sum(r["excess"] for r in new_warnings),
        "new_errors": new_errors,
        "new_warnings": new_warnings,
        "ratchet_candidates": ratchet_candidates,
    }


def render_threads_markdown(result: dict[str, Any]) -> str:
    lines = [
        "### Thread-Boundary & Cache-Line Hygiene Check (`threads`)",
        "",
        f"- Allowlisted baseline entries: **{result['baseline_entries']}**",
        f"- New unallowlisted errors: **{result['new_error_count']}** | "
        f"New advisory cache-line warnings: **{result['new_warning_count']}**",
        "",
    ]
    if not result["new_errors"] and not result["new_warnings"]:
        lines.append("PASS: No new unallowlisted thread spawns, ad-hoc rayon pools, or unpadded shared arrays.")
    else:
        lines.append("| Severity | Rule | File | Lines | Count (Allowed) | Guidance |")
        lines.append("| --- | --- | --- | --- | ---: | --- |")
        for rec in result["new_errors"] + result["new_warnings"]:
            line_str = ", ".join(f"L{n}" for n in rec["lines"][:5])
            if len(rec["lines"]) > 5:
                line_str += ", ..."
            lines.append(
                f"| **{rec['severity'].upper()}** | `{rec['kind']}` | `{rec['path']}` | {line_str} "
                f"| {rec['count']} ({rec['allowed']}) | {rec['suggestion']} |"
            )
    if result["ratchet_candidates"]:
        lines.append("")
        lines.append(
            f"_Debt reduced in {len(result['ratchet_candidates'])} file/rule pairs! "
            "Run `python3 tools/wcet_thread_check.py threads --update-baseline` to tighten the allowlist._"
        )
    return "\n".join(lines) + "\n"


def cmd_threads(args: argparse.Namespace) -> int:
    scan_root = Path(args.root).resolve()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else scan_root.parent
    baseline_path = Path(args.baseline)

    violations = scan_crates_threads(scan_root, repo_root=repo_root)

    if args.update_baseline:
        baseline = build_thread_baseline(violations)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(format_thread_baseline_json(baseline), encoding="utf-8")
        print(
            f"Updated {baseline_path} with {len(baseline['entries'])} allowlist entries "
            f"({len(violations)} total occurrences)."
        )
        return 0

    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    result = evaluate_thread_violations(violations, baseline)
    md = render_threads_markdown(result)
    write_optional_outputs(
        json_path=args.json,
        json_data=result,
        markdown_path=args.markdown or ("-" if args.json != "-" else None),
        markdown_text=md,
        github_summary=args.github_summary,
    )
    if result["new_error_count"] > 0 or (args.fail_on_warnings and result["new_warning_count"] > 0):
        return 1
    if args.check_stale and result["ratchet_candidates"]:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Subcommand 4: `tail-diff` — Horizon benchmark p99/p99.9/max & WCET diff
# ---------------------------------------------------------------------------


def extract_tail_series(data: dict[str, Any]) -> tuple[str, dict[str, dict[str, float]]]:
    """Normalize Horizon benchmark JSON schemas into ``{scenario: {p50, p95, p99, p999, max}}`` (ms)."""
    # Schema 1: `horizon-benchmark-report` (benchmarks/perf/*.json)
    if data.get("format") == "horizon-benchmark-report" or ("frames" in data and isinstance(data["frames"], list)):
        by_phase: dict[str, list[dict[str, Any]]] = {}
        for frame in data.get("frames", []):
            if not isinstance(frame, dict) or "phase" not in frame:
                continue
            by_phase.setdefault(str(frame["phase"]), []).append(frame)

        series: dict[str, dict[str, float]] = {}
        for phase, rows in sorted(by_phase.items()):
            def _mean(key: str) -> float | None:
                vals = [float(r[key]) for r in rows if r.get(key) is not None]
                return round(statistics.mean(vals), 3) if vals else None

            def _max(key: str) -> float | None:
                vals = [float(r[key]) for r in rows if r.get(key) is not None]
                return round(max(vals), 3) if vals else None

            entry: dict[str, float] = {}
            for dst, src, agg in (
                ("p50_ms", "p50_ms", _mean),
                ("p95_ms", "p95_ms", _mean),
                ("p99_ms", "p99_ms", _mean),
                ("p999_ms", "p999_ms", _mean),
                ("max_ms", "max_ms", _max),
            ):
                val = agg(src)
                if val is not None:
                    entry[dst] = val
            if entry:
                series[phase] = entry

        if not series and isinstance(data.get("metrics"), dict):
            phases: dict[str, dict[str, float]] = {}
            for key, metric in data["metrics"].items():
                if not isinstance(metric, dict) or metric.get("mean") is None:
                    continue
                m = re.match(r"^fps\.([^.]+)\.(low_1pct_fps|low_01pct_fps)$", key)
                if not m:
                    continue
                phase, kind = m.group(1), m.group(2)
                fps = float(metric["mean"])
                if fps > 0:
                    dst = "p99_ms" if kind == "low_1pct_fps" else "p999_ms"
                    phases.setdefault(phase, {})[dst] = round(1000.0 / fps, 3)
            series = phases

        return "horizon-benchmark-report", series

    # Schema 2: `horizon-server-benchmark` JSON (Horizon runs only)
    if data.get("kind") == "horizon-server-benchmark" or ("runs" in data and isinstance(data["runs"], list)):
        runs = [
            r for r in data.get("runs", [])
            if isinstance(r, dict) and isinstance(r.get("mspt"), dict) and str(r.get("server", "horizon")) == "horizon"
        ]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for run in runs:
            bots = run.get("bots", 0)
            behav = run.get("behaviour", "default")
            label = f"horizon:{bots}bots:{behav}"
            grouped.setdefault(label, []).append(run)

        series = {}
        for label, rows in sorted(grouped.items()):
            entry = {}
            for dst, key in (("p50_ms", "p50"), ("p95_ms", "p95"), ("p99_ms", "p99")):
                vals = [float(r["mspt"][key]) for r in rows if r["mspt"].get(key) is not None]
                if vals:
                    entry[dst] = round(statistics.mean(vals), 3)
            p999_vals = [float(r["mspt"]["p999"]) for r in rows if r["mspt"].get("p999") is not None]
            if p999_vals:
                entry["p999_ms"] = round(statistics.mean(p999_vals), 3)
            worst_vals = [float(r["mspt_worst_p99"]) for r in rows if r.get("mspt_worst_p99") is not None]
            max_vals = [float(r["mspt"]["max"]) for r in rows if r["mspt"].get("max") is not None]
            if max_vals:
                entry["max_ms"] = round(max(max_vals), 3)
            elif worst_vals:
                entry["max_ms"] = round(max(worst_vals), 3)
            if entry:
                series[label] = entry
        return "horizon-server-benchmark", series

    # Schema 3: Generic Horizon latency dict (`{"benchmarks": {name: {p99_ms, p999_ms, max_ms}}}`).
    raw_map = data.get("benchmarks", data)
    series = {}
    if isinstance(raw_map, dict):
        for name, val in sorted(raw_map.items()):
            if isinstance(val, dict) and any(k in val for k in ("p50_ms", "p99_ms", "p999_ms", "max_ms")):
                series[str(name)] = {
                    k: round(float(val[k]), 3)
                    for k in ("p50_ms", "p95_ms", "p99_ms", "p999_ms", "max_ms")
                    if val.get(k) is not None
                }
    return "generic-latency", series


def diff_tail_reports(
    base_data: dict[str, Any],
    head_data: dict[str, Any],
    *,
    threshold_pct: float = 10.0,
    wcet_budget_ms: float = WCET_TICK_BUDGET_MS,
    min_delta_ms: float = 0.1,
) -> dict[str, Any]:
    """Compare two Horizon benchmark JSON payloads for tail-latency regressions and WCET breaches."""
    base_schema, base_series = extract_tail_series(base_data)
    head_schema, head_series = extract_tail_series(head_data)

    rows: list[dict[str, Any]] = []
    tail_regressions: list[dict[str, Any]] = []
    wcet_breaches: list[dict[str, Any]] = []

    for scenario in sorted(set(base_series) & set(head_series)):
        b = base_series[scenario]
        h = head_series[scenario]

        metrics_diff: dict[str, dict[str, float]] = {}
        reg_reasons: list[str] = []
        breach_reasons: list[str] = []

        for metric in ("p50_ms", "p95_ms", "p99_ms", "p999_ms", "max_ms"):
            if metric not in b or metric not in h:
                continue
            bv, hv = b[metric], h[metric]
            dpct = round(pct_delta(bv, hv), 2)
            dms = round(hv - bv, 3)
            metrics_diff[metric] = {"base": bv, "head": hv, "delta_ms": dms, "delta_pct": dpct}

            if metric in ("p99_ms", "p999_ms", "max_ms"):
                if dpct > threshold_pct and dms >= min_delta_ms:
                    reg_reasons.append(f"{metric} +{dpct:.1f}% (+{dms:.2f} ms)")
                if hv > wcet_budget_ms:
                    breach_reasons.append(f"{metric} {hv:.2f} ms > {wcet_budget_ms:.2f} ms")

        if reg_reasons and breach_reasons:
            status = "REGRESSION + WCET BREACH"
        elif breach_reasons:
            status = "WCET BREACH"
        elif reg_reasons:
            status = "REGRESSION"
        else:
            status = "PASS"

        row = {
            "scenario": scenario,
            "status": status,
            "metrics": metrics_diff,
            "regression_reasons": reg_reasons,
            "wcet_breach_reasons": breach_reasons,
        }
        rows.append(row)
        if reg_reasons:
            tail_regressions.append(row)
        if breach_reasons:
            wcet_breaches.append(row)

    return {
        "kind": "horizon-wcet-tail-diff",
        "version": 2,
        "base_schema": base_schema,
        "head_schema": head_schema,
        "threshold_pct": threshold_pct,
        "wcet_budget_ms": round(wcet_budget_ms, 2),
        "scenarios_compared": len(rows),
        "tail_regression_count": len(tail_regressions),
        "wcet_breach_count": len(wcet_breaches),
        "rows": rows,
    }


def render_tail_diff_markdown(diff: dict[str, Any]) -> str:
    lines = [
        "### Tail Latency & Single-Tick WCET Diff (`tail-diff`)",
        "",
        f"- Schema: `{diff['base_schema']}` vs `{diff['head_schema']}` | Scenarios compared: **{diff['scenarios_compared']}**",
        f"- Tail regression threshold: **>{diff['threshold_pct']:.1f}%** (p99 / p99.9 / max) "
        f"| Single-tick WCET budget: **{diff['wcet_budget_ms']:.2f} ms** (20 TPS x 1.3x headroom)",
        f"- Tail regressions: **{diff['tail_regression_count']}** | WCET breaches: **{diff['wcet_breach_count']}**",
        "",
    ]
    if not diff["rows"]:
        lines.append("_No overlapping Horizon benchmark scenarios found between base and head files._")
        return "\n".join(lines) + "\n"

    lines.append("| Status | Scenario | p50 (ms) | p99 (ms) | p99.9 (ms) | Max / Worst (ms) | Notes |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in diff["rows"]:
        m = row["metrics"]

        def _cell(key: str) -> str:
            if key not in m:
                return "-"
            d = m[key]
            return f"{d['base']:.2f} -> {d['head']:.2f} ({d['delta_pct']:+.1f}%)"

        notes = "; ".join(row["regression_reasons"] + row["wcet_breach_reasons"]) or "within budget"
        lines.append(
            f"| **{row['status']}** | `{row['scenario']}` | {_cell('p50_ms')} | {_cell('p99_ms')} "
            f"| {_cell('p999_ms')} | {_cell('max_ms')} | {notes} |"
        )
    return "\n".join(lines) + "\n"


def cmd_tail_diff(args: argparse.Namespace) -> int:
    base_data = json.loads(Path(args.base).read_text(encoding="utf-8"))
    head_data = json.loads(Path(args.head).read_text(encoding="utf-8"))
    diff = diff_tail_reports(
        base_data,
        head_data,
        threshold_pct=args.threshold,
        wcet_budget_ms=args.wcet_budget_ms,
        min_delta_ms=args.min_delta_ms,
    )
    md = render_tail_diff_markdown(diff)
    write_optional_outputs(
        json_path=args.json,
        json_data=diff,
        markdown_path=args.markdown or ("-" if args.json != "-" else None),
        markdown_text=md,
        github_summary=args.github_summary,
    )
    if diff["tail_regression_count"] > 0 or diff["wcet_breach_count"] > 0:
        return 1
    if not args.allow_empty and not any(row["metrics"] for row in diff["rows"]):
        print("::error::tail-diff: base and head share no tail metrics (--allow-empty to accept)", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wcet_thread_check.py",
        description="Horizon WCET, stutter, and thread-hygiene regression gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # asm
    p_asm = sub.add_parser("asm", help="Scan disassembly for baseline ISA violations and hot-loop stalls.")
    p_asm.add_argument("inputs", nargs="+", help="Compiled binaries/objects/rlibs or .s/.asm files.")
    p_asm.add_argument("--manifest", default=None, help="Declarative WCET manifest JSON (default: tools/wcet_manifest.json).")
    p_asm.add_argument("--no-manifest", action="store_true", help="Ignore tools/wcet_manifest.json.")
    p_asm.add_argument("--domain", choices=VALID_DOMAINS, default="all", help="Filter manifest kernels by domain.")
    p_asm.add_argument("--symbol-regex", action="append", help="Regex selecting hot symbols (repeatable; overrides manifest selection).")
    p_asm.add_argument("--require-kernel", action="append", help="Manifest kernel ID that must match at least one symbol (repeatable).")
    p_asm.add_argument("--allow-empty", action="store_true", help="Allow 0 matched manifest kernels without failing.")
    p_asm.add_argument("--all-symbols", action="store_true", help="Scan all symbols for stalls, not just manifest/hot symbols.")
    p_asm.add_argument("--strict-ieee", action="store_true", help="Fail on FMA contractions in every matched symbol.")
    p_asm.add_argument(
        "--strict-ieee-regex",
        default=DEFAULT_STRICT_IEEE_REGEX,
        help="Symbol regex where FMA contractions are errors (default: horizon_core::|horizon_world::).",
    )
    p_asm.add_argument(
        "--allow-dispatched-regex",
        default=None,
        help="Optional symbol regex for CPUID-dispatched variants allowed to use non-baseline ISA.",
    )
    p_asm.add_argument(
        "--no-baseline-full-scan",
        action="store_true",
        help="Only check selected hot symbols for popcnt/lzcnt rather than the entire binary.",
    )
    p_asm.add_argument("--arch", choices=("x86_64", "aarch64"), default=None, help="Override detected architecture.")
    p_asm.add_argument("--objdump", default=None, help="Path to llvm-objdump.")
    p_asm.add_argument("--fail-on-warnings", action="store_true", help="Exit 1 on warnings as well as errors.")
    p_asm.add_argument("--report-only", action="store_true", help="Emit report without failing the process exit code.")
    p_asm.add_argument("--json", default=None, help="Write JSON report to path (or '-' for stdout).")
    p_asm.add_argument("--markdown", default=None, help="Write Markdown report to path (or '-' for stdout).")
    p_asm.add_argument("--github-summary", action="store_true", help="Append Markdown report to $GITHUB_STEP_SUMMARY.")
    p_asm.set_defaults(func=cmd_asm)

    # mca
    p_mca = sub.add_parser("mca", help="Run llvm-mca on hot loops across ARM and x86-64 target CPUs.")
    p_mca.add_argument("inputs", nargs="+", help="Compiled binaries/objects/rlibs or .s/.asm files.")
    p_mca.add_argument("--manifest", default=None, help="Declarative WCET manifest JSON (default: tools/wcet_manifest.json).")
    p_mca.add_argument("--no-manifest", action="store_true", help="Ignore tools/wcet_manifest.json.")
    p_mca.add_argument("--domain", choices=VALID_DOMAINS, default="all", help="Filter manifest kernels by domain.")
    p_mca.add_argument("--symbol-regex", action="append", help="Regex selecting hot symbols (repeatable; overrides manifest selection).")
    p_mca.add_argument("--require-kernel", action="append", help="Manifest kernel ID that must match at least one symbol (repeatable).")
    p_mca.add_argument("--allow-empty", action="store_true", help="Allow 0 matched manifest kernels without failing.")
    p_mca.add_argument("--all-symbols", action="store_true", help="Consider loops from all symbols.")
    p_mca.add_argument(
        "--cpus",
        default=None,
        help="Comma-separated CPU list (default: cortex-a55,cortex-a53,znver2,znver4,znver5,skylake,alderlake).",
    )
    p_mca.add_argument("--max-loops", type=int, default=8, help="Max hot loops per input (default: 8).")
    p_mca.add_argument("--iterations", type=int, default=100, help="llvm-mca simulation iterations (default: 100).")
    p_mca.add_argument("--iters-per-tick", type=int, default=None, help="Override per-kernel iters_per_tick from manifest.")
    p_mca.add_argument("--arch", choices=("x86_64", "aarch64"), default=None, help="Override detected architecture.")
    p_mca.add_argument("--mca", default=None, help="Path to llvm-mca.")
    p_mca.add_argument("--objdump", default=None, help="Path to llvm-objdump.")
    p_mca.add_argument("--advisory", action="store_true", help="Exit 0 even if llvm-mca fails on all loops or kernels are missing.")
    p_mca.add_argument("--json", default=None, help="Write JSON report to path (or '-' for stdout).")
    p_mca.add_argument("--markdown", default=None, help="Write Markdown report to path (or '-' for stdout).")
    p_mca.add_argument("--github-summary", action="store_true", help="Append Markdown report to $GITHUB_STEP_SUMMARY.")
    p_mca.set_defaults(func=cmd_mca)

    # diff-mca
    p_dmca = sub.add_parser("diff-mca", help="Compare two mca JSON reports and flag >5%% regressions on any CPU.")
    p_dmca.add_argument("base", help="Base mca JSON report.")
    p_dmca.add_argument("head", help="Head mca JSON report.")
    p_dmca.add_argument("--threshold", type=float, default=5.0, help="Regression threshold percent (default: 5.0).")
    p_dmca.add_argument("--allow-missing-base", action="store_true", help="Do not fail when a base loop/CPU row is absent in head.")
    p_dmca.add_argument("--json", default=None, help="Write JSON diff to path (or '-' for stdout).")
    p_dmca.add_argument("--markdown", default=None, help="Write Markdown diff to path (or '-' for stdout).")
    p_dmca.add_argument("--github-summary", action="store_true", help="Append Markdown diff to $GITHUB_STEP_SUMMARY.")
    p_dmca.set_defaults(func=cmd_diff_mca)

    # threads
    p_thr = sub.add_parser("threads", help="Static thread-boundary and cache-line hygiene scanner across crates/.")
    p_thr.add_argument("--root", default="crates", help="Directory to scan (default: crates).")
    p_thr.add_argument("--repo-root", default=None, help="Repository root for relative paths (default: parent of --root).")
    p_thr.add_argument(
        "--baseline",
        default="tools/wcet_thread_baseline.json",
        help="Baseline allowlist JSON path (default: tools/wcet_thread_baseline.json).",
    )
    p_thr.add_argument("--update-baseline", action="store_true", help="Regenerate the baseline allowlist from current tree.")
    p_thr.add_argument("--fail-on-warnings", action="store_true", help="Exit 1 on new advisory unpadded shared-array warnings too.")
    p_thr.add_argument("--check-stale", action="store_true", help="Exit 1 if baseline entries can be ratcheted down.")
    p_thr.add_argument("--json", default=None, help="Write JSON report to path (or '-' for stdout).")
    p_thr.add_argument("--markdown", default=None, help="Write Markdown report to path (or '-' for stdout).")
    p_thr.add_argument("--github-summary", action="store_true", help="Append Markdown report to $GITHUB_STEP_SUMMARY.")
    p_thr.set_defaults(func=cmd_threads)

    # tail-diff
    p_tail = sub.add_parser("tail-diff", help="Compare two Horizon benchmark JSON reports for tail regressions and WCET breaches.")
    p_tail.add_argument("base", help="Base Horizon benchmark JSON report.")
    p_tail.add_argument("head", help="Head Horizon benchmark JSON report.")
    p_tail.add_argument("--threshold", type=float, default=10.0, help="Tail regression threshold percent (default: 10.0).")
    p_tail.add_argument(
        "--wcet-budget-ms",
        type=float,
        default=round(WCET_TICK_BUDGET_MS, 2),
        help="Single-tick WCET budget in ms (default: 38.46).",
    )
    p_tail.add_argument("--allow-empty", action="store_true", help="Accept reports with no shared tail metrics.")
    p_tail.add_argument("--min-delta-ms", type=float, default=0.1, help="Minimum absolute ms increase to flag (default: 0.1).")
    p_tail.add_argument("--json", default=None, help="Write JSON diff to path (or '-' for stdout).")
    p_tail.add_argument("--markdown", default=None, help="Write Markdown diff to path (or '-' for stdout).")
    p_tail.add_argument("--github-summary", action="store_true", help="Append Markdown diff to $GITHUB_STEP_SUMMARY.")
    p_tail.set_defaults(func=cmd_tail_diff)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
