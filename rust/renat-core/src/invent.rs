//! Rust port of the `genesis.invent` law interpreter and simulator (the hot loop of law-invention search).
//! Same grammar, same explicit-Euler update, same NaN/overflow rejection; parity with Python is tested.

use serde_json::Value;

#[derive(Debug, Clone)]
pub enum E {
    Var(usize),
    U,
    C(f64),
    Un(&'static str, Box<E>),
    Bin(&'static str, Box<E>, Box<E>),
}

fn op1(s: &str) -> Option<&'static str> {
    // the last four are candidate extensions (semantics the closed grammar cannot express exactly); see genesis/invent.py
    ["sin", "tanh", "neg", "sq", "abs", "frac", "sign", "gauss", "step"].into_iter().find(|x| *x == s)
}
fn op2(s: &str) -> Option<&'static str> {
    ["add", "sub", "mul", "max", "min"].into_iter().find(|x| *x == s)
}

/// Operator-set versions understood by the interpreter (research branch rust-newops-2026-12-18).
/// * `LEGACY` (= v2/v3/v4): exactly the pre-existing `parse` above (9 unary, 5 binary ops). Grammar versions v2/v3/v4
///   differ only in which of these the *grammar check* (`lawcheck.rs`) admits; the interpreter is shared and unchanged.
/// * `V5`: LEGACY plus the class-(iii) candidate operators `plog` (unary) and `pdiv` (binary). Only reachable when a
///   caller asks for it explicitly (`renat law-sim --opset 5`); without that flag `plog`/`pdiv` are unknown ops and are
///   rejected exactly as before.
pub const OPSET_LEGACY: u8 = 4;
pub const OPSET_V5: u8 = 5;

fn op1_v5(s: &str) -> Option<&'static str> {
    op1(s).or_else(|| ["plog"].into_iter().find(|x| *x == s))
}
fn op2_v5(s: &str) -> Option<&'static str> {
    op2(s).or_else(|| ["pdiv"].into_iter().find(|x| *x == s))
}

/// Versioned parse. `opset <= 4` is the legacy `parse` (byte-for-byte the same code path, including its behaviour on
/// malformed input). `opset == 5` admits `plog`/`pdiv` and is total: malformed input is an `Err`, never a panic.
pub fn parse_with(v: &Value, opset: u8) -> Result<E, String> {
    match opset {
        0..=4 => parse(v),
        5 => parse_v5(v, 0),
        _ => Err(format!("unknown opset {opset}")),
    }
}

fn parse_v5(v: &Value, depth: usize) -> Result<E, String> {
    if depth > 64 {
        return Err("expr too deep".into());
    }
    let a = v.as_array().ok_or("expr must be an array")?;
    let t = a.first().and_then(|x| x.as_str()).ok_or("expr tag")?;
    let arg = |k: usize| a.get(k).ok_or_else(|| format!("{t}: missing argument {k}"));
    let arity = |n: usize| if a.len() == n { Ok(()) } else { Err(format!("{t}: expected {} arguments, got {}", n - 1, a.len() - 1)) };
    Ok(match t {
        "var" => {
            arity(2)?;
            E::Var(arg(1)?.as_u64().ok_or("var index")? as usize)
        }
        "u" => {
            arity(1)?;
            E::U
        }
        "c" => {
            arity(2)?;
            let c = arg(1)?.as_f64().ok_or("const")?;
            if !c.is_finite() {
                return Err("const must be finite".into());
            }
            E::C(c)
        }
        _ if op1_v5(t).is_some() => {
            arity(2)?;
            E::Un(op1_v5(t).unwrap(), Box::new(parse_v5(arg(1)?, depth + 1)?))
        }
        _ if op2_v5(t).is_some() => {
            arity(3)?;
            E::Bin(op2_v5(t).unwrap(), Box::new(parse_v5(arg(1)?, depth + 1)?), Box::new(parse_v5(arg(2)?, depth + 1)?))
        }
        _ => return Err(format!("unknown op {t}")),
    })
}

fn max_var(e: &E) -> Option<usize> {
    match e {
        E::Var(i) => Some(*i),
        E::U | E::C(_) => None,
        E::Un(_, a) => max_var(a),
        E::Bin(_, a, b) => max_var(a).max(max_var(b)),
    }
}

/// Parse the JSON form of a Python expression tuple, e.g. ["sub", ["var", 0], ["c", 0.4]].
pub fn parse(v: &Value) -> Result<E, String> {
    let a = v.as_array().ok_or("expr must be an array")?;
    let t = a.first().and_then(|x| x.as_str()).ok_or("expr tag")?;
    Ok(match t {
        "var" => E::Var(a[1].as_u64().ok_or("var index")? as usize),
        "u" => E::U,
        "c" => E::C(a[1].as_f64().ok_or("const")?),
        _ if op1(t).is_some() => E::Un(op1(t).unwrap(), Box::new(parse(&a[1])?)),
        _ if op2(t).is_some() => E::Bin(op2(t).unwrap(), Box::new(parse(&a[1])?), Box::new(parse(&a[2])?)),
        _ => return Err(format!("unknown op {t}")),
    })
}

pub fn ev(e: &E, s: &[f64], u: f64) -> f64 {
    match e {
        E::Var(i) => s[*i],
        E::U => u,
        E::C(c) => *c,
        E::Un(o, a) => {
            let x = ev(a, s, u);
            match *o {
                "sin" => x.sin(),
                "tanh" => x.tanh(),
                "neg" => -x,
                "sq" => x * x,
                "abs" => x.abs(),
                "frac" => x - x.floor(),
                // numpy sign: 0 at 0, NaN stays NaN
                "sign" => if x.is_nan() { f64::NAN } else if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
                "gauss" => (-x * x).exp(),
                // v5 (class iii candidate): protected log, ln(1 + |x|). Domain guard by construction (argument >= 1):
                // finite in -> finite out, +-inf -> +inf, NaN -> NaN (then rejected by `simulate`).
                "plog" => x.abs().ln_1p(),
                // (x > 0) as float: NaN -> 0 like numpy's comparison
                _ => if x > 0.0 { 1.0 } else { 0.0 },
            }
        }
        E::Bin(o, a, b) => {
            let (x, y) = (ev(a, s, u), ev(b, s, u));
            match *o {
                "add" => x + y,
                "sub" => x - y,
                "mul" => x * y,
                // numpy maximum/minimum propagate NaN
                "max" => if x.is_nan() || y.is_nan() { f64::NAN } else { x.max(y) },
                // v5 (class iii candidate): protected division a / (1 + |b|). Denominator >= 1, so no division by zero;
                // |result| <= |a|; only inf/inf (both inputs already infinite) gives NaN, which `simulate` rejects.
                "pdiv" => x / (1.0 + y.abs()),
                _ => if x.is_nan() || y.is_nan() { f64::NAN } else { x.min(y) },
            }
        }
    }
}

/// Versioned `law_from_json`; `opset <= 4` is exactly the legacy function. v5 additionally checks shape (n >= 1,
/// f has n entries, var indices < n, finite scale) so that a malformed law is an `Err` instead of a panic.
pub fn law_from_json_with(v: &Value, opset: u8) -> Result<Law, String> {
    if opset <= OPSET_LEGACY {
        return law_from_json(v);
    }
    let n = v["n"].as_u64().ok_or("n")? as usize;
    let fs = v["f"].as_array().ok_or("f")?;
    if n == 0 || n > 16 || fs.len() != n {
        return Err("n must be 1..16 and f must have n expressions".into());
    }
    let f = fs.iter().map(|x| parse_with(x, opset)).collect::<Result<Vec<_>, _>>()?;
    let out = parse_with(&v["out"], opset)?;
    if f.iter().chain(std::iter::once(&out)).filter_map(max_var).any(|i| i >= n) {
        return Err("var index out of range".into());
    }
    let scale = v["scale"].as_f64().ok_or("scale")?;
    if !scale.is_finite() {
        return Err("scale must be finite".into());
    }
    Ok(Law { n, f, out, scale })
}

pub struct Law { pub n: usize, pub f: Vec<E>, pub out: E, pub scale: f64 }

pub fn law_from_json(v: &Value) -> Result<Law, String> {
    let f = v["f"].as_array().ok_or("f")?.iter().map(parse).collect::<Result<Vec<_>, _>>()?;
    Ok(Law { n: v["n"].as_u64().ok_or("n")? as usize, f, out: parse(&v["out"])?, scale: v["scale"].as_f64().ok_or("scale")? })
}

/// Explicit Euler, dt = 0.01, initial state 0.1 + 0.01*i; None on non-finite or |s| > 1e6 (as in Python).
pub fn simulate(law: &Law, u: &[f64]) -> Option<Vec<f64>> {
    let dt = 0.01;
    let mut s: Vec<f64> = (0..law.n).map(|i| 0.1 + 0.01 * i as f64).collect();
    let mut y = Vec::with_capacity(u.len());
    let mut d = vec![0.0; law.n];
    for &uk in u {
        for (i, fi) in law.f.iter().enumerate() {
            d[i] = ev(fi, &s, uk) * law.scale;
        }
        for i in 0..law.n {
            s[i] += dt * d[i];
        }
        if s.iter().any(|x| !x.is_finite() || x.abs() > 1e6) {
            return None;
        }
        y.push(ev(&law.out, &s, uk));
    }
    if y.iter().all(|x| x.is_finite()) { Some(y) } else { None }
}
