//! Deterministic comparison between two `horizon-mod-wcet` v1 reports (`mod_wcet_diff`).

use crate::schema::{Finding, WcetReport};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const STATIC_DIFF_THRESHOLD_PCT: f64 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffVerdict {
    Regression,
    Improvement,
    Noise,
}

macro_rules! diff_dto {
    ($($name:ident { $($f:ident : $t:ty),* $(,)? };)*) => {
        $(#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)] pub struct $name { $(pub $f: $t),* })*
    };
}

diff_dto! {
    HookMetricDelta { hook: String, cpu: String, metric: String, base: f64, head: f64, delta_pct: f64, verdict: DiffVerdict };
    WcetDiffReport { format: String, schema_version: u32, advisory_only: bool, regressions: Vec<HookMetricDelta>, improvements: Vec<HookMetricDelta>, new_findings: Vec<Finding>, resolved_findings: Vec<Finding> };
}

pub fn diff_reports(base: &WcetReport, head: &WcetReport) -> WcetDiffReport {
    let base_ids: BTreeSet<&str> = base.findings.iter().map(|f| f.id.as_str()).collect();
    let head_ids: BTreeSet<&str> = head.findings.iter().map(|f| f.id.as_str()).collect();
    let new_findings = head
        .findings
        .iter()
        .filter(|f| !base_ids.contains(f.id.as_str()))
        .cloned()
        .collect();
    let resolved_findings = base
        .findings
        .iter()
        .filter(|f| !head_ids.contains(f.id.as_str()))
        .cloned()
        .collect();

    let base_est: BTreeMap<(&str, &str), f64> = base
        .hooks
        .iter()
        .flat_map(|h| {
            h.estimates
                .iter()
                .map(move |e| ((h.hook.as_str(), e.cpu.as_str()), e.per_tick_ms.typical))
        })
        .collect();

    let (mut regressions, mut improvements) = (Vec::new(), Vec::new());
    for hook in &head.hooks {
        for est in &hook.estimates {
            let Some(&b) = base_est.get(&(hook.hook.as_str(), est.cpu.as_str())) else {
                continue;
            };
            let h = est.per_tick_ms.typical;
            if b <= 0.0 && h <= 0.0 {
                continue;
            }
            let pct = if b > 0.0 { (h - b) / b * 100.0 } else { 100.0 };
            let delta_pct = (pct * 100.0).round() / 100.0;
            let verdict = if delta_pct >= STATIC_DIFF_THRESHOLD_PCT {
                DiffVerdict::Regression
            } else if delta_pct <= -STATIC_DIFF_THRESHOLD_PCT {
                DiffVerdict::Improvement
            } else {
                continue;
            };
            let row = HookMetricDelta {
                hook: hook.hook.clone(),
                cpu: est.cpu.clone(),
                metric: "per_tick_ms.typical".into(),
                base: b,
                head: h,
                delta_pct,
                verdict,
            };
            if verdict == DiffVerdict::Regression {
                regressions.push(row);
            } else {
                improvements.push(row);
            }
        }
    }
    WcetDiffReport {
        format: "horizon-mod-wcet-diff".into(),
        schema_version: 1,
        advisory_only: true,
        regressions,
        improvements,
        new_findings,
        resolved_findings,
    }
}
