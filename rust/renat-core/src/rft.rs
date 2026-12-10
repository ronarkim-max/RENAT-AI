//! FC-02 T1 data selection — port of `genesis.rft.select` and `genesis.plandsl.leak_check`.

use crate::canon::{py_compact, CanonError};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};

pub const RFT_VERSION: &str = "rft-v1";
pub const HELDOUT_FAMILIES: [&str; 6] = ["D03-ecology-image-leads-light", "D07-contagion-recovery-image", "D09-sync-sound-image",
    "D12-resonance-sound-only", "D17-contagion-and-wind", "D20-competition-and-morpho"];

fn score(r: &Value) -> f64 {
    r["grade"]["score"].as_f64().unwrap_or(0.0)
}

/// Best verified sample per case with score >= threshold, ordered by case id, as chat SFT rows.
pub fn select(rows: &[Value], threshold: f64, system: &str) -> Result<Vec<Value>, CanonError> {
    let mut best: BTreeMap<String, &Value> = BTreeMap::new();
    for r in rows {
        if HELDOUT_FAMILIES.contains(&r["family"].as_str().unwrap_or_default()) {
            continue;
        }
        if r["grade"]["valid"].as_bool() == Some(true) && score(r) >= threshold {
            let case = r["case"].as_str().unwrap_or_default().to_string();
            match best.get(&case) {
                Some(b) if score(r) <= score(b) => {}
                _ => {
                    best.insert(case, r);
                }
            }
        }
    }
    let mut out = Vec::new();
    for (cid, r) in best {
        // json.dumps(plan, ensure_ascii=False, separators=(",", ":")) keeps key order: serde_json preserve_order
        let plan = py_compact(&r["plan"])?;
        out.push(json!({
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": r["brief"]},
                         {"role": "assistant", "content": plan}],
            "provenance": {"source": "self-verified", "rft": RFT_VERSION, "experience": r["hash"], "case": cid,
                           "family": r["family"], "oracle": "bench.grade(dev case)", "score": r["grade"]["score"],
                           "curator": "execution-oracle"}
        }));
    }
    Ok(out)
}

fn grams(re: &Regex, s: &str, n: usize) -> HashSet<Vec<String>> {
    let lower = s.to_lowercase();
    let w: Vec<String> = re.find_iter(&lower).map(|m| m.as_str().to_string()).collect();
    if w.len() < n {
        return HashSet::new();
    }
    (0..=w.len() - n).map(|i| w[i..i + n].to_vec()).collect()
}

/// Texts that share a word n-gram with (or equal) a locked brief.
pub fn leak_hits(train: &[String], locked: &[String], n: usize) -> Vec<String> {
    let re = Regex::new(r"\w+").unwrap();
    let mut lk: HashSet<Vec<String>> = HashSet::new();
    for b in locked {
        lk.extend(grams(&re, b, n));
    }
    let lset: HashSet<&String> = locked.iter().collect();
    train
        .iter()
        .filter(|t| lset.contains(t) || !grams(&re, t, n).is_disjoint(&lk))
        .cloned()
        .collect()
}
