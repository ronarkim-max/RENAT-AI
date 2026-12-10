//! plan_v2 structural gate — Rust port of the checks in `genesis/compile.py::compile_plan` (+ the law-mode check of
//! `ir.validate`), same order and same messages, so it can pre-filter model output (sampling, constrained decoding)
//! without the Python executor. The locked grader still runs the Python compiler; this is not a replacement for it.
//! Specs come from `plan_spec.json`, exported from LAW_SPECS / MEDIA_SPECS (a parity test checks it is current).

use serde_json::Value;
use std::collections::{BTreeSet, HashMap, HashSet};

pub struct Spec {
    pub laws: HashMap<String, (Vec<String>, Vec<String>, Vec<String>)>, // in, out, params
    pub media: HashMap<String, (Vec<String>, Vec<String>)>,             // in, out
    pub shapes: Vec<String>,
    pub limits: Vec<(String, usize)>,
    pub source_keys: HashSet<String>,
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

impl Spec {
    pub fn from_json(v: &Value) -> Spec {
        let laws = v["laws"].as_object().unwrap().iter()
            .map(|(k, s)| (k.clone(), (strs(&s["in"]), strs(&s["out"]), strs(&s["params"])))).collect();
        let media = v["media"].as_object().unwrap().iter().map(|(k, s)| (k.clone(), (strs(&s["in"]), strs(&s["out"])))).collect();
        let limits = ["sources", "laws", "media", "routes"].iter()
            .map(|k| (k.to_string(), v["limits"][*k].as_u64().unwrap() as usize)).collect();
        Spec { laws, media, shapes: strs(&v["source_shapes"]), limits, source_keys: strs(&v["source_keys"]).into_iter().collect() }
    }
    pub fn builtin() -> Spec {
        Spec::from_json(&serde_json::from_str(include_str!("../plan_spec.json")).unwrap())
    }
}

/// Python repr() of a JSON value, enough for the gate's error messages.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) => crate::canon::genesis(&Value::Number(n.clone())).unwrap_or_default(),
        Value::String(s) => py_str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!("{{{}}}", m.iter().map(|(k, x)| format!("{}: {}", py_str_repr(k), py_repr(x))).collect::<Vec<_>>().join(", ")),
    }
}

pub fn py_str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::new();
    o.push(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => { o.push('\\'); o.push(c); }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

fn is_identifier(s: &str) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c == '_' || c.is_alphabetic() => it.all(|c| c == '_' || c.is_alphanumeric()),
        _ => false,
    }
}

/// Python str() of a JSON value as used by `str(x).partition(".")`.
fn py_str(v: &Value) -> String {
    match v { Value::String(s) => s.clone(), other => py_repr(other) }
}

#[derive(Debug, PartialEq)]
pub struct GateError { pub kind: &'static str, pub msg: String }

fn ce(msg: String) -> GateError { GateError { kind: "ContractError", msg } }
fn ke(key: &str) -> GateError { GateError { kind: "KeyError", msg: py_str_repr(key) } }

/// Ok(()) when `compile_plan` would accept the plan; otherwise the first error it would raise.
pub fn gate(plan: &Value, spec: &Spec) -> Result<(), GateError> {
    let obj = match plan.as_object() {
        Some(o) if o.keys().all(|k| ["sources", "laws", "media", "routes"].contains(&k.as_str())) => o,
        _ => return Err(ce("plan keys must be subset of sources/laws/media/routes".into())),
    };
    let list = |k: &str| -> Vec<Value> { obj.get(k).and_then(|v| v.as_array().cloned()).unwrap_or_default() };
    for (k, lim) in &spec.limits {
        if list(k).len() > *lim {
            return Err(ce(format!("plan.{k} exceeds limit {lim}")));
        }
    }
    let mut ids: HashSet<String> = HashSet::new();
    let mut claim = |v: &Value| -> Result<String, GateError> {
        match v.as_str() {
            Some(s) if is_identifier(s) && !ids.contains(s) => { ids.insert(s.to_string()); Ok(s.to_string()) }
            _ => Err(ce(format!("bad or duplicate id {}", py_repr(v)))),
        }
    };
    let mut ports: HashMap<String, (BTreeSet<String>, BTreeSet<String>)> = HashMap::new();
    for s in list("sources") {
        let id = s.get("id").ok_or_else(|| ke("id"))?;
        let sid = claim(id)?;
        let o = s.as_object().unwrap();
        let ok_keys = o.keys().filter(|k| *k != "id").all(|k| spec.source_keys.contains(k));
        let shape_ok = o.get("shape").and_then(|x| x.as_str()).map(|x| spec.shapes.iter().any(|y| y == x)).unwrap_or(false);
        if !ok_keys || !shape_ok {
            return Err(ce(format!("source {} invalid", py_str(id))));
        }
        ports.insert(sid, (BTreeSet::new(), ["out".to_string()].into()));
    }
    let mut modes: Vec<(String, Value)> = Vec::new();
    for lw in list("laws") {
        let id = lw.get("id").ok_or_else(|| ke("id"))?;
        let lid = claim(id)?;
        let kind = lw.get("kind").cloned().unwrap_or(Value::Null);
        let Some((lin, lout, lparams)) = kind.as_str().and_then(|k| spec.laws.get(k)) else {
            return Err(ce(format!("unknown law kind {}", py_repr(&kind))));
        };
        if let Some(p) = lw.get("params").filter(|p| !p.is_null()) {
            if let Some(po) = p.as_object() {
                for (k, v) in po {
                    if !lparams.contains(k) || !v.is_number() && !v.is_boolean() {
                        return Err(ce(format!("law {}: bad param {k}", py_str(id))));
                    }
                }
            }
        }
        modes.push((lid.clone(), lw.get("mode").cloned().unwrap_or(Value::String("artistic".into()))));
        ports.insert(lid, (lin.iter().cloned().collect(), lout.iter().cloned().collect()));
    }
    let mut media_need: Vec<(String, BTreeSet<String>)> = Vec::new();
    for m in list("media") {
        let id = m.get("id").ok_or_else(|| ke("id"))?;
        let mid = claim(id)?;
        let t = m.get("type").cloned().unwrap_or(Value::Null);
        let Some((min, mout)) = t.as_str().and_then(|k| spec.media.get(k)) else {
            return Err(ce(format!("unknown media type {}", py_repr(&t))));
        };
        media_need.push((mid.clone(), min.iter().cloned().collect()));
        ports.insert(mid, (min.iter().cloned().collect(), mout.iter().cloned().collect()));
    }
    let mut seen_dst: HashSet<String> = HashSet::new();
    let mut have: HashMap<String, BTreeSet<String>> = HashMap::new();
    for r in list("routes") {
        let pair = r.as_array().filter(|a| a.len() == 2);
        let Some(pair) = pair else { return Err(ce(format!("route {} malformed", py_repr(&r)))) };
        let (s0, s1) = (py_str(&pair[0]), py_str(&pair[1]));
        let split = |x: &str| -> (String, String) { match x.split_once('.') { Some((a, b)) => (a.into(), b.into()), None => (x.into(), String::new()) } };
        let ((sn, sp), (dn, dp)) = (split(&s0), split(&s1));
        if !ports.get(&sn).map(|p| p.1.contains(&sp)).unwrap_or(false) {
            return Err(ce(format!("route source {} unknown", py_repr(&pair[0]))));
        }
        if !ports.get(&dn).map(|p| p.0.contains(&dp)).unwrap_or(false) {
            return Err(ce(format!("route target {} unknown", py_repr(&pair[1]))));
        }
        if !seen_dst.insert(s1.clone()) {
            return Err(ce(format!("route target {} driven twice", py_repr(&pair[1]))));
        }
        have.entry(dn).or_default().insert(dp);
    }
    for (mid, need) in &media_need {
        let h = have.get(mid).cloned().unwrap_or_default();
        let miss: Vec<String> = need.difference(&h).cloned().collect();
        if !miss.is_empty() {
            let l = miss.iter().map(|x| py_str_repr(x)).collect::<Vec<_>>().join(", ");
            return Err(ce(format!("media {mid} inputs not connected: [{l}]")));
        }
    }
    if list("media").is_empty() {
        return Err(ce("plan produces no media".into()));
    }
    for (lid, mode) in modes {
        if mode.as_str() != Some("physical") && mode.as_str() != Some("artistic") {
            return Err(ce(format!("law {lid} mode must be one of ('physical', 'artistic')")));
        }
    }
    Ok(())
}
