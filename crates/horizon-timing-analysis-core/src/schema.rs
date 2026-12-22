//! Versioned JSON contract (`horizon-mod-wcet` v1) and `[package.metadata.horizon.wcet]` config.
//!
//! Hard invariant: severities are strictly `info | notice | warn` — no `error` level — and every
//! report sets `advisory_only: true`.

use crate::budgets::{Domain, DomainBudget};
use crate::cadence::{Cadence, HookThread};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const FORMAT: &str = "horizon-mod-wcet";
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Notice,
    Warn,
}

impl Severity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Notice => "notice",
            Self::Warn => "warn",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportStatus {
    Ok,
    Degraded,
}

macro_rules! dto {
    ($($(#[$meta:meta])* struct $name:ident { $($(#[$fm:meta])* $f:ident : $t:ty),* $(,)? };)*) => {
        $(
            #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
            $(#[$meta])*
            pub struct $name { $($(#[$fm])* pub $f: $t),* }
        )*
    };
}

dto! {
    #[derive(Copy)] struct Band { low: f64, typical: f64, high: f64 };
    #[derive(Copy)] struct RangeBand { low: f64, high: f64 };
    #[derive(Copy)] struct BudgetShareBand { typical: f64, high: f64 };
    #[derive(Eq)] struct ToolInfo { name: String, version: String, #[serde(skip_serializing_if = "Option::is_none")] llvm_mca: Option<String> };
    #[derive(Eq)] struct ModInfo { id: String, version: String, kind: String, #[serde(skip_serializing_if = "Option::is_none")] artifact_sha256: Option<String>, artifact_equivalence: String };
    #[derive(Eq)] struct SkippedItem { layer: String, #[serde(skip_serializing_if = "Option::is_none")] cpu: Option<String>, reason: String };
    #[derive(Eq)] struct HookEntry { symbol: String, #[serde(skip_serializing_if = "Option::is_none")] file: Option<String>, #[serde(skip_serializing_if = "Option::is_none")] line: Option<u32> };
    #[derive(Eq)] struct HookWorkload { calls_per_tick: CallsPerTick, source: String };
    #[derive(Copy, Eq)] struct CallsPerTick { typical: u64, heavy: u64 };
    #[derive(Default, Eq)] struct StaticMetrics {
        straight_line_instructions: u64, loops: u64, max_loop_depth: u32,
        host_call_sites: u64, host_calls_in_loops: u64,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] by_import: BTreeMap<String, u64>,
        alloc_sites: u64, alloc_sites_in_loops: u64, payload_class: String,
    };
    struct CpuEstimate {
        cpu: String, method: String, confidence: Confidence, per_call_ns: Band, per_tick_ms: Band,
        #[serde(skip_serializing_if = "Option::is_none")] pct_a55_1500mhz_budget: Option<BudgetShareBand>,
        #[serde(skip_serializing_if = "Option::is_none")] pct_a55_1800mhz_budget: Option<BudgetShareBand>,
        #[serde(skip_serializing_if = "Option::is_none")] est_cpu_ms: Option<f64>,
    };
    struct HookReport {
        hook: String, cadence: Cadence, domain: Domain, thread: HookThread,
        entry: HookEntry, workload: HookWorkload,
        #[serde(rename = "static")] static_metrics: StaticMetrics, estimates: Vec<CpuEstimate>,
    };
    struct LoopMcaEntry {
        cpu: String, cycles_per_iter: f64, ipc: f64,
        #[serde(skip_serializing_if = "Option::is_none")] rthroughput: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] bottleneck: Option<String>,
    };
    #[derive(Default)] struct LoopReport {
        id: String, hook: String,
        #[serde(skip_serializing_if = "Option::is_none")] symbol: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] file: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] line: Option<u32>,
        depth: u32, instruction_count: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] mca: Vec<LoopMcaEntry>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] asm_findings: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")] asm: Option<String>,
    };
    #[derive(Eq)] struct Remediation { pattern: String, doc: String, snippet_id: String };
    struct FindingImpact { cpu: String, per_tick_ms: RangeBand };
    struct Finding {
        code: String, id: String, severity: Severity, confidence: Confidence,
        hook: String, cadence: Cadence,
        #[serde(skip_serializing_if = "Option::is_none")] file: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] line: Option<u32>,
        title_id: String, message: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] evidence: BTreeMap<String, serde_json::Value>,
        #[serde(skip_serializing_if = "Option::is_none")] impact: Option<FindingImpact>,
        remediation: Remediation, suppressed: bool,
        #[serde(skip_serializing_if = "Option::is_none")] suppression_reason: Option<String>,
    };
    struct DomainRollup { domain: Domain, cpu: String, per_tick_ms: BudgetShareBand, pct_cpu_budget: BudgetShareBand };
    #[derive(Eq)] struct ReportSummary { info: usize, notice: usize, warn: usize, suppressed: usize, headline_id: String };
    struct WcetReport {
        format: String, schema_version: u32, tool: ToolInfo, status: ReportStatus, advisory_only: bool,
        #[serde(rename = "mod")] mod_info: ModInfo, budgets: BTreeMap<String, DomainBudget>, targets: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] skipped: Vec<SkippedItem>,
        #[serde(default)] hooks: Vec<HookReport>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] loops: Vec<LoopReport>,
        #[serde(default)] findings: Vec<Finding>,
        #[serde(default)] domain_rollup: Vec<DomainRollup>,
        summary: ReportSummary,
        #[serde(default, skip_serializing_if = "is_false")] truncated: bool,
    };
    #[derive(Default, Eq)] struct WcetConfig {
        #[serde(default)] workload: BTreeMap<String, WorkloadOverride>,
        #[serde(default)] allow: Vec<AllowEntry>,
    };
    #[derive(Copy, Eq)] struct WorkloadOverride { typical: u64, heavy: u64 };
    #[derive(Eq)] struct AllowEntry { code: String, #[serde(default)] hook: Option<String>, reason: String };
}

fn is_false(v: &bool) -> bool {
    !*v
}

impl SkippedItem {
    pub fn new(layer: &str, reason: impl Into<String>) -> Self {
        Self {
            layer: layer.into(),
            cpu: None,
            reason: reason.into(),
        }
    }
}

/// Stable hash id for a finding (`f:<6 hex chars>`) or loop (`l:<6 hex chars>`).
pub fn stable_id(prefix: char, parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update(b"\x1f");
    }
    let d = h.finalize();
    format!("{prefix}:{:02x}{:02x}{:02x}", d[0], d[1], d[2])
}

impl WcetConfig {
    pub fn from_cargo_toml(content: &str) -> Result<Self, String> {
        let val: toml::Value =
            toml::from_str(content).map_err(|e| format!("invalid Cargo.toml: {e}"))?;
        let wcet = val
            .get("package")
            .and_then(|p| p.get("metadata"))
            .and_then(|m| m.get("horizon"))
            .and_then(|h| h.get("wcet"));
        match wcet {
            Some(v) => v
                .clone()
                .try_into()
                .map_err(|e| format!("invalid [package.metadata.horizon.wcet]: {e}")),
            None => Ok(Self::default()),
        }
    }

    pub fn suppression_reason(&self, code: &str, hook: &str) -> Option<&str> {
        self.allow.iter().find_map(|a| {
            let ok = a.code.eq_ignore_ascii_case(code)
                && a.hook.as_deref().is_none_or(|h| h == hook || h == "*");
            let r = a.reason.trim();
            (ok && !r.is_empty()).then_some(r)
        })
    }
}
