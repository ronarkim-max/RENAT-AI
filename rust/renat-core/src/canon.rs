//! Canonical JSON encodings.
//!
//! * [`genesis`]: byte-identical to Python `genesis.util.canonical`
//!   (`json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)`),
//!   which every existing Genesis content hash uses.
//! * [`jcs`]: RFC 8785 (JSON Canonicalization Scheme), the LCE-01 shared-contract encoding.

use serde_json::{Map, Number, Value};
use std::fmt::Write;

#[derive(Debug, PartialEq)]
pub enum CanonError {
    NonFinite,
}

/// Shortest round-trip decimal digits and decimal exponent `n` such that value = 0.d1d2.. x 10^n.
fn shortest(f: f64) -> (String, i32) {
    let s = format!("{:e}", f.abs()); // Rust: shortest round-trip digits, e.g. "1.2345e-5"
    let (mant, exp) = s.split_once('e').expect("exp format");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let digits = digits.trim_end_matches('0').to_string();
    let digits = if digits.is_empty() { "0".to_string() } else { digits };
    (digits, exp.parse::<i32>().unwrap() + 1)
}

/// Python `float.__repr__` (shortest repr; scientific when exponent < -4 or >= 16).
pub fn py_float_repr(f: f64) -> Result<String, CanonError> {
    if !f.is_finite() {
        return Err(CanonError::NonFinite);
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    if f == 0.0 {
        return Ok(format!("{sign}0.0"));
    }
    let (d, n) = shortest(f);
    let e = n - 1; // exponent in d.ddd x 10^e
    let k = d.len() as i32;
    let body = if (-4..16).contains(&e) {
        if n <= 0 {
            format!("0.{}{}", "0".repeat((-n) as usize), d)
        } else if n >= k {
            format!("{}{}.0", d, "0".repeat((n - k) as usize))
        } else {
            format!("{}.{}", &d[..n as usize], &d[n as usize..])
        }
    } else {
        let m = if k == 1 { d.clone() } else { format!("{}.{}", &d[..1], &d[1..]) };
        format!("{}e{}{:02}", m, if e < 0 { '-' } else { '+' }, e.abs())
    };
    Ok(format!("{sign}{body}"))
}

/// ECMAScript Number::toString, as RFC 8785 requires.
pub fn es_number(f: f64) -> Result<String, CanonError> {
    if !f.is_finite() {
        return Err(CanonError::NonFinite);
    }
    if f == 0.0 {
        return Ok("0".into());
    }
    let sign = if f < 0.0 { "-" } else { "" };
    let (d, n) = shortest(f);
    let k = d.len() as i32;
    let body = if k <= n && n <= 21 {
        format!("{}{}", d, "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        format!("{}.{}", &d[..n as usize], &d[n as usize..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{}", "0".repeat((-n) as usize), d)
    } else {
        let e = n - 1;
        let m = if k == 1 { d.clone() } else { format!("{}.{}", &d[..1], &d[1..]) };
        format!("{}e{}{}", m, if e < 0 { '-' } else { '+' }, e.abs())
    };
    Ok(format!("{sign}{body}"))
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn number(n: &Number, py: bool) -> Result<String, CanonError> {
    if py {
        if let Some(i) = n.as_i64() {
            return Ok(i.to_string());
        }
        if let Some(u) = n.as_u64() {
            return Ok(u.to_string());
        }
        py_float_repr(n.as_f64().unwrap())
    } else {
        es_number(n.as_f64().unwrap())
    }
}

fn sorted<'a>(m: &'a Map<String, Value>, py: bool) -> Vec<(&'a String, &'a Value)> {
    let mut v: Vec<_> = m.iter().collect();
    if py {
        v.sort_by(|a, b| a.0.chars().cmp(b.0.chars())); // Python: code points
    } else {
        v.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16())); // RFC 8785: UTF-16 code units
    }
    v
}

fn enc(out: &mut String, v: &Value, py: bool) -> Result<(), CanonError> {
    enc2(out, v, py, true)
}

fn enc2(out: &mut String, v: &Value, py: bool, sort: bool) -> Result<(), CanonError> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n, py)?),
        Value::String(s) => write_str(out, s),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                enc2(out, x, py, sort)?;
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            let items: Vec<(&String, &Value)> = if sort { sorted(m, py) } else { m.iter().collect() };
            for (i, (k, x)) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(out, k);
                out.push(':');
                enc2(out, x, py, sort)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Python `genesis.util.canonical`.
pub fn genesis(v: &Value) -> Result<String, CanonError> {
    let mut s = String::new();
    enc(&mut s, v, true)?;
    Ok(s)
}

/// RFC 8785 JCS.
pub fn jcs(v: &Value) -> Result<String, CanonError> {
    let mut s = String::new();
    enc(&mut s, v, false)?;
    Ok(s)
}

/// Python `json.dumps(v, ensure_ascii=False, separators=(",", ":"))`: insertion order kept (needs serde_json preserve_order).
pub fn py_compact(v: &Value) -> Result<String, CanonError> {
    let mut s = String::new();
    enc2(&mut s, v, true, false)?;
    Ok(s)
}
