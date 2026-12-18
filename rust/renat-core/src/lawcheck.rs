//! Grammar check for T3 law-invention answers. Mirrors genesis/law_task.py::check_grammar exactly
//! (same error strings); total on any JSON value; booleans are not numbers.
use serde_json::Value;

const OPS1: [&str; 5] = ["sin", "tanh", "neg", "sq", "abs"];
/// grammar v3 (genesis/law_task.py OPS1_V3): adds the two operators adopted by experience
const OPS1_V3: [&str; 7] = ["sin", "tanh", "neg", "sq", "abs", "frac", "sign"];
/// grammar v4 (genesis/law_task.py OPS1_V4, class ii): opens gauss/step, which the interpreter already implements
const OPS1_V4: [&str; 9] = ["sin", "tanh", "neg", "sq", "abs", "frac", "sign", "gauss", "step"];
/// grammar v5 (research branch, class iii candidates): v4 + plog (unary) and pdiv (binary); needs `law-sim --opset 5`
const OPS1_V5: [&str; 10] = ["sin", "tanh", "neg", "sq", "abs", "frac", "sign", "gauss", "step", "plog"];
const OPS2: [&str; 5] = ["add", "sub", "mul", "max", "min"];
const OPS2_V5: [&str; 6] = ["add", "sub", "mul", "max", "min", "pdiv"];

fn num(v: &Value) -> Option<f64> {
    v.as_f64().filter(|_| v.is_number())
}

fn int(v: &Value) -> Option<i64> {
    if v.is_i64() || v.is_u64() { v.as_i64().or(Some(i64::MAX)) } else { None }
}

fn head<'a>(e: &'a Value, h: &str, n: usize) -> Option<&'a Vec<Value>> {
    let a = e.as_array()?;
    (a.len() == n && a[0].as_str() == Some(h)).then_some(a)
}

fn bounded(fi: &Value, i: usize) -> bool {
    (|| {
        let s = head(fi, "sub", 3)?;
        let m = head(&s[1], "mul", 3)?;
        head(&m[1], "c", 2)?;
        head(&m[2], "tanh", 2)?;
        let k = head(&s[2], "mul", 3)?;
        head(&k[1], "c", 2)?;
        let v = head(&k[2], "var", 2)?;
        (int(&v[1])? == i as i64).then_some(())
    })()
    .is_some()
}

fn ok(e: &Value, n: i64, depth: usize, ops1: &[&str], ops2: &[&str]) -> bool {
    let Some(a) = e.as_array() else { return false };
    if depth > 8 || a.is_empty() {
        return false;
    }
    match a[0].as_str() {
        Some("var") => a.len() == 2 && int(&a[1]).is_some_and(|x| (0..n).contains(&x)),
        Some("u") => a.len() == 1,
        Some("c") => a.len() == 2 && num(&a[1]).is_some_and(|x| x.abs() <= 100.0),
        Some(t) if ops1.contains(&t) => a.len() == 2 && ok(&a[1], n, depth + 1, ops1, ops2),
        Some(t) if ops2.contains(&t) => a.len() == 3 && ok(&a[1], n, depth + 1, ops1, ops2) && ok(&a[2], n, depth + 1, ops1, ops2),
        _ => false,
    }
}

pub fn check_grammar(law: &Value) -> Option<String> {
    check_grammar_ops(law, &OPS1, &OPS2)
}

pub fn check_grammar_v3(law: &Value) -> Option<String> {
    check_grammar_ops(law, &OPS1_V3, &OPS2)
}

pub fn check_grammar_v4(law: &Value) -> Option<String> {
    check_grammar_ops(law, &OPS1_V4, &OPS2)
}

pub fn check_grammar_v5(law: &Value) -> Option<String> {
    check_grammar_ops(law, &OPS1_V5, &OPS2_V5)
}

fn check_grammar_ops(law: &Value, ops1: &[&str], ops2: &[&str]) -> Option<String> {
    let Some(o) = law.as_object() else { return Some("keys must be n, f, out, scale".into()) };
    let mut keys: Vec<&str> = o.keys().map(|k| k.as_str()).collect();
    keys.sort();
    if keys != ["f", "n", "out", "scale"] {
        return Some("keys must be n, f, out, scale".into());
    }
    let n = num(&o["n"]).filter(|&x| x == 2.0 || x == 3.0);
    let f = o["f"].as_array();
    let (Some(n), Some(f)) = (n, f) else { return Some("n must be 2|3 and f must have n expressions".into()) };
    if f.len() as f64 != n {
        return Some("n must be 2|3 and f must have n expressions".into());
    }
    if !num(&o["scale"]).is_some_and(|x| [1.0, 3.0, 10.0, 30.0].contains(&x)) {
        return Some("scale must be 1|3|10|30".into());
    }
    let n = n as i64;
    for (i, fi) in f.iter().enumerate() {
        if !bounded(fi, i) || !ok(fi, n, 0, ops1, ops2) {
            return Some(format!("f[{i}] not in the bounded form"));
        }
    }
    if ok(&o["out"], n, 0, ops1, ops2) { None } else { Some("out is not a valid expression".into()) }
}
