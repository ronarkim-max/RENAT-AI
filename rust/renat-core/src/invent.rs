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
                _ => if x.is_nan() || y.is_nan() { f64::NAN } else { x.min(y) },
            }
        }
    }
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
