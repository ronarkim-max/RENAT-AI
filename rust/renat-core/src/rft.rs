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

/// Up to `per_case` distinct verified samples per case (highest score first; ties keep input order), score >=
/// threshold, ordered by case id, as chat SFT rows. Held-out families are never selected. Port of `genesis.rft.select`.
pub fn select(rows: &[Value], threshold: f64, system: &str, per_case: usize) -> Result<Vec<Value>, CanonError> {
    let mut pool: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in rows {
        if HELDOUT_FAMILIES.contains(&r["family"].as_str().unwrap_or_default()) {
            continue;
        }
        if r["grade"]["valid"].as_bool() == Some(true) && score(r) >= threshold {
            pool.entry(r["case"].as_str().unwrap_or_default().to_string()).or_default().push(r);
        }
    }
    let mut out = Vec::new();
    for (cid, mut v) in pool {
        v.sort_by(|a, b| score(b).partial_cmp(&score(a)).unwrap()); // stable
        let mut seen: Vec<String> = Vec::new();
        for r in v {
            let key = crate::canon::genesis(&r["plan"])?;
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            let plan = py_compact(&r["plan"])?;
            out.push(json!({
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": r["brief"]},
                             {"role": "assistant", "content": plan}],
                "provenance": {"source": "self-verified", "rft": RFT_VERSION, "experience": r["hash"], "case": cid,
                               "family": r["family"], "oracle": "bench.grade(dev case)", "score": r["grade"]["score"],
                               "curator": "execution-oracle"}
            }));
            if seen.len() == per_case {
                break;
            }
        }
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
