//! Shared budgets, CPU profiles, and default mod workloads for advisory WCET analysis.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SERVER_TICK_HZ: f64 = 20.0;
pub const CLIENT_FRAME_HZ: f64 = 60.0;
pub const HEADROOM_FACTOR: f64 = 1.3;
pub const SERVER_TICK_BUDGET_MS: f64 = 38.46;
pub const CLIENT_FRAME_BUDGET_MS: f64 = 12.82;
pub const WORLDGEN_BUDGET_MS: f64 = 38.46;
pub const A55_1500MHZ_TICK_CYCLES: u64 = 57_692_308;
pub const A55_1800MHZ_TICK_CYCLES: u64 = 69_230_769;
pub const SHARE_NOTICE_PCT: f64 = 2.5;
pub const SHARE_WARN_PCT: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    ServerTick,
    ClientFrame,
    Worldgen,
    None,
}

impl Domain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ServerTick => "server_tick",
            Self::ClientFrame => "client_frame",
            Self::Worldgen => "worldgen",
            Self::None => "none",
        }
    }
    pub const fn budget_ms(self) -> Option<f64> {
        match self {
            Self::ServerTick => Some(SERVER_TICK_BUDGET_MS),
            Self::ClientFrame => Some(CLIENT_FRAME_BUDGET_MS),
            Self::Worldgen => Some(WORLDGEN_BUDGET_MS),
            Self::None => None,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "server_tick" | "server" => Some(Self::ServerTick),
            "client_frame" | "client" => Some(Self::ClientFrame),
            "worldgen" => Some(Self::Worldgen),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuArch {
    Aarch64,
    X86_64,
}

impl CpuArch {
    pub const fn triple(self) -> &'static str {
        match self {
            Self::Aarch64 => "aarch64-unknown-linux-gnu",
            Self::X86_64 => "x86_64-unknown-linux-gnu",
        }
    }
}

macro_rules! cpu_types {
    ($($n:expr, $a:expr, $l:expr => $arch:ident, $io:expr, $g:expr, $ipc:expr, $hc:expr, $al:expr, $mv:expr;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct CpuProfile {
            pub name: &'static str, pub alias: &'static str, pub label: &'static str,
            pub arch: CpuArch, pub in_order: bool, pub ghz: f64, pub est_ipc: f64,
            pub host_call_fixed_cycles: f64, pub alloc_cycles: f64, pub llvm_mca_min_version: u32,
        }
        pub const CPU_PROFILES: &[CpuProfile] = &[$(CpuProfile {
            name: $n, alias: $a, label: $l, arch: CpuArch::$arch, in_order: $io,
            ghz: $g, est_ipc: $ipc, host_call_fixed_cycles: $hc, alloc_cycles: $al,
            llvm_mca_min_version: $mv,
        }),*];
    };
}

cpu_types! {
    "cortex-a55", "a55", "ARM Cortex-A55 (in-order, 1.5 GHz)" => Aarch64, true, 1.5, 0.75, 480.0, 360.0, 14;
    "cortex-a53", "a53", "ARM Cortex-A53 (in-order, 1.4 GHz)" => Aarch64, true, 1.4, 0.65, 560.0, 420.0, 14;
    "neoverse-n2", "n2", "ARM Neoverse N2 (OOO, 2.8 GHz)" => Aarch64, false, 2.8, 2.5, 180.0, 140.0, 15;
    "znver2", "znver2", "AMD Zen 2 (Ryzen 3 3100, 3.6 GHz)" => X86_64, false, 3.6, 2.6, 160.0, 130.0, 14;
    "znver4", "znver4", "AMD Zen 4 (desktop, 4.5 GHz)" => X86_64, false, 4.5, 3.2, 130.0, 110.0, 16;
    "znver5", "znver5", "AMD Zen 5 (9800X3D, 4.7 GHz)" => X86_64, false, 4.7, 3.5, 120.0, 100.0, 19;
    "skylake", "skylake", "Intel Skylake (desktop, 3.6 GHz)" => X86_64, false, 3.6, 2.7, 155.0, 125.0, 14;
    "alderlake", "alderlake", "Intel Alder Lake P-core (4.4 GHz)" => X86_64, false, 4.4, 3.3, 130.0, 110.0, 15;
}

pub const DEFAULT_TARGETS: &[&str] = &[
    "cortex-a55",
    "cortex-a53",
    "znver2",
    "znver4",
    "znver5",
    "skylake",
    "alderlake",
];

pub fn find_cpu(name: &str) -> Option<&'static CpuProfile> {
    let q = name.trim().to_ascii_lowercase();
    CPU_PROFILES.iter().find(|p| p.name == q || p.alias == q)
}

pub fn resolve_targets(spec: Option<&str>) -> Result<Vec<&'static CpuProfile>, String> {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_TARGETS.iter().filter_map(|n| find_cpu(n)).collect());
    };
    if raw.eq_ignore_ascii_case("all") {
        return Ok(CPU_PROFILES.iter().collect());
    }
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let Some(p) = find_cpu(tok) else {
            let valid: Vec<&str> = CPU_PROFILES.iter().map(|c| c.name).collect();
            return Err(format!(
                "unknown CPU target `{tok}` (valid: {}, or `all`)",
                valid.join(", ")
            ));
        };
        if !out.iter().any(|c: &&CpuProfile| c.name == p.name) {
            out.push(p);
        }
    }
    if out.is_empty() {
        Err("target list is empty".into())
    } else {
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainBudget {
    pub budget_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_rate_hz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headroom_factor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub a55_1500mhz_cycles: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub a55_1800mhz_cycles: Option<u64>,
}

pub fn default_budgets() -> BTreeMap<String, DomainBudget> {
    let mk = |budget_ms, target_rate_hz, a55_1500mhz_cycles, a55_1800mhz_cycles| DomainBudget {
        budget_ms,
        target_rate_hz,
        headroom_factor: Some(HEADROOM_FACTOR),
        a55_1500mhz_cycles,
        a55_1800mhz_cycles,
    };
    let s = mk(
        SERVER_TICK_BUDGET_MS,
        Some(SERVER_TICK_HZ),
        Some(A55_1500MHZ_TICK_CYCLES),
        Some(A55_1800MHZ_TICK_CYCLES),
    );
    let c = mk(CLIENT_FRAME_BUDGET_MS, Some(CLIENT_FRAME_HZ), None, None);
    let w = mk(WORLDGEN_BUDGET_MS, None, None, None);
    BTreeMap::from([
        ("server_tick".into(), s),
        ("client_frame".into(), c),
        ("worldgen".into(), w),
    ])
}
