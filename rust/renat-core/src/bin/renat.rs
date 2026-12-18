//! `renat` CLI — Rust side of the Python→Rust migration. Subcommands read JSON on stdin or from files.
//!   renat canon genesis|jcs        < obj.json
//!   renat hash-obj                 < obj.json
//!   renat rft-select --threshold T --system-file F SAMPLES.jsonl...   (JSONL to stdout)
//!   renat sandbox-run               < spec.json   (genesis.sandbox adapter)
//!   renat leak-check --locked FILE [--n 4]   < texts (one per line); exit 1 on overlap
use renat_core::{canon, rft, sha256_obj};
use serde_json::Value;
use std::io::{self, Read};
use std::{env, fs, process};

fn stdin_json() -> Value {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    serde_json::from_str(&s).unwrap_or_else(|e| die(&format!("bad json: {e}")))
}

fn die(m: &str) -> ! {
    eprintln!("renat: {m}");
    process::exit(2)
}

fn opt(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).map(|i| args.get(i + 1).cloned().unwrap_or_else(|| die(k)))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("canon") => {
            let v = stdin_json();
            let r = match args.get(1).map(String::as_str) {
                Some("genesis") => canon::genesis(&v),
                Some("jcs") => canon::jcs(&v),
                _ => die("canon genesis|jcs"),
            };
            print!("{}", r.unwrap_or_else(|e| die(&format!("{e:?}"))));
        }
        Some("hash-obj") => println!("{}", sha256_obj(&stdin_json()).unwrap_or_else(|e| die(&format!("{e:?}")))),
        Some("rft-select") => {
            let th: f64 = opt(&args, "--threshold").unwrap_or("0.6".into()).parse().unwrap();
            let pc: usize = opt(&args, "--per-case").unwrap_or("1".into()).parse().unwrap();
            let sys = fs::read_to_string(opt(&args, "--system-file").unwrap_or_else(|| die("--system-file"))).unwrap();
            let mut rows = Vec::new();
            let mut skip = false;
            for a in &args[1..] {
                if skip { skip = false; continue; }
                if a.starts_with("--") { skip = true; continue; }
                for l in fs::read_to_string(a).unwrap().lines().filter(|l| !l.trim().is_empty()) {
                    rows.push(serde_json::from_str::<Value>(l).unwrap());
                }
            }
            for r in rft::select(&rows, th, &sys, pc).unwrap_or_else(|e| die(&format!("{e:?}"))) {
                println!("{}", canon::py_compact(&r).unwrap());
            }
        }
        Some("leak-check") => {
            let n: usize = opt(&args, "--n").unwrap_or("4".into()).parse().unwrap();
            let locked: Vec<String> = serde_json::from_str(&fs::read_to_string(opt(&args, "--locked").unwrap_or_else(|| die("--locked"))).unwrap()).unwrap();
            let mut s = String::new();
            io::stdin().read_to_string(&mut s).unwrap();
            let texts: Vec<String> = s.lines().map(String::from).collect();
            let hits = rft::leak_hits(&texts, &locked, n);
            println!("{}", serde_json::json!({"checked": texts.len(), "ngram": n, "overlap": hits.len(), "hits": hits}));
            if !hits.is_empty() { process::exit(1) }
        }
        Some("plan-gate") => {
            // JSONL of plans on stdin -> one verdict per line: {"ok":true} | {"ok":false,"kind":..,"msg":..}
            let spec = renat_core::plan::Spec::builtin();
            let mut s = String::new();
            io::stdin().read_to_string(&mut s).unwrap();
            for l in s.lines().filter(|l| !l.trim().is_empty()) {
                let v: Value = serde_json::from_str(l).unwrap_or(Value::Null);
                match renat_core::plan::gate(&v, &spec) {
                    Ok(()) => println!("{{\"ok\":true}}"),
                    Err(e) => println!("{}", serde_json::json!({"ok": false, "kind": e.kind, "msg": e.msg})),
                }
            }
        }
        Some("law-sim") => {
            // JSONL on stdin: {"law": {...}, "u": [..]} -> {"y": [..]} | {"y": null}; streamed line by line so that a
            // caller can keep one process open (genesis/invent.py does).
            use std::io::{BufRead, Write};
            // research branch: `--opset 5` admits the class-(iii) candidate ops (plog, pdiv). Default = legacy table,
            // i.e. the pre-existing behaviour, bit for bit (unknown ops, including plog/pdiv, still abort with exit 2).
            let opset: u8 = opt(&args, "--opset").map(|s| s.parse().unwrap_or_else(|_| die("--opset"))).unwrap_or(renat_core::invent::OPSET_LEGACY);
            if opset != renat_core::invent::OPSET_LEGACY && opset != renat_core::invent::OPSET_V5 {
                die("--opset must be 4 (legacy) or 5");
            }
            let stdin = io::stdin();
            let mut out = io::stdout().lock();
            let mut drives: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
            for l in stdin.lock().lines() {
                let l = l.unwrap();
                if l.trim().is_empty() {
                    continue;
                }
                let v: Value = if opset == renat_core::invent::OPSET_V5 {
                    // v5 is total on malformed lines: one {"error": ..} reply instead of a panic
                    match serde_json::from_str(&l) {
                        Ok(v) => v,
                        Err(_) => {
                            writeln!(out, "{}", serde_json::json!({"error": "unparsable"})).unwrap();
                            out.flush().unwrap();
                            continue;
                        }
                    }
                } else {
                    serde_json::from_str(&l).unwrap()
                };
                // v2 (lightweight bridge): {"set_u": name, "u": [..]} stores a drive once; {"law":..,"u_refs":[names]}
                // simulates under each stored drive and answers one line {"yh": [hex f64 LE | null, ..]}, so the
                // fixed drives are never re-sent and outputs are bit-exact without float text encoding.
                let v5 = opset == renat_core::invent::OPSET_V5;
                let fvec = |x: &Value| -> Option<Vec<f64>> { x.as_array()?.iter().map(|y| y.as_f64()).collect() };
                if v5 {
                    // v5 totality: reject malformed drives / unknown drive refs with one {"error"} line
                    let bad = if v.get("set_u").is_some() {
                        (v["set_u"].as_str().is_none() || fvec(&v["u"]).is_none()).then_some("bad set_u")
                    } else if let Some(r) = v.get("u_refs") {
                        r.as_array().map_or(true, |rs| rs.iter().any(|x| x.as_str().is_none_or(|k| !drives.contains_key(k)))).then_some("bad u_refs")
                    } else {
                        fvec(&v["u"]).is_none().then_some("bad u")
                    };
                    if let Some(e) = bad {
                        writeln!(out, "{}", serde_json::json!({"error": e})).unwrap();
                        out.flush().unwrap();
                        continue;
                    }
                }
                if let Some(name) = v["set_u"].as_str() {
                    let u: Vec<f64> = v["u"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
                    drives.insert(name.to_string(), u);
                    writeln!(out, "{{\"ok\":true}}").unwrap();
                    out.flush().unwrap();
                    continue;
                }
                let law = if opset == renat_core::invent::OPSET_V5 {
                    match renat_core::invent::law_from_json_with(&v["law"], opset) {
                        Ok(law) => law,
                        Err(e) => {
                            writeln!(out, "{}", serde_json::json!({"error": e})).unwrap();
                            out.flush().unwrap();
                            continue;
                        }
                    }
                } else {
                    renat_core::invent::law_from_json(&v["law"]).unwrap_or_else(|e| die(&e))
                };
                if let Some(refs) = v["u_refs"].as_array() {
                    let mut parts = Vec::with_capacity(refs.len());
                    for r in refs {
                        let u = &drives[r.as_str().unwrap()];
                        parts.push(match renat_core::invent::simulate(&law, u) {
                            Some(y) => {
                                let mut h = String::with_capacity(y.len() * 16 + 2);
                                h.push('"');
                                for x in y {
                                    for b in x.to_le_bytes() {
                                        const HX: &[u8; 16] = b"0123456789abcdef";
                                        h.push(HX[(b >> 4) as usize] as char);
                                        h.push(HX[(b & 15) as usize] as char);
                                    }
                                }
                                h.push('"');
                                h
                            }
                            None => "null".to_string(),
                        });
                    }
                    writeln!(out, "{{\"yh\":[{}]}}", parts.join(",")).unwrap();
                    out.flush().unwrap();
                    continue;
                }
                let u: Vec<f64> = v["u"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
                writeln!(out, "{}", serde_json::json!({"y": renat_core::invent::simulate(&law, &u)})).unwrap();
                out.flush().unwrap();
            }
        }
        Some("law-check") => {
            // JSONL on stdin: one candidate law per line -> {"error": null | "..."}
            let mut s = String::new();
            io::stdin().read_to_string(&mut s).unwrap();
            for l in s.lines().filter(|l| !l.trim().is_empty()) {
                match serde_json::from_str::<Value>(l) {
                    Ok(v) => {
                        let e = if args.iter().any(|a| a == "--v5") {
                            renat_core::lawcheck::check_grammar_v5(&v)
                        } else if args.iter().any(|a| a == "--v4") {
                            renat_core::lawcheck::check_grammar_v4(&v)
                        } else if args.iter().any(|a| a == "--v3") {
                            renat_core::lawcheck::check_grammar_v3(&v)
                        } else {
                            renat_core::lawcheck::check_grammar(&v)
                        };
                        println!("{}", serde_json::json!({"error": e}))
                    }
                    Err(_) => println!("{}", serde_json::json!({"error": "unparsable"})),
                }
            }
        }
        Some("sandbox-run") => {
            let sp: renat_core::sandbox::Spec = serde_json::from_value(stdin_json()).unwrap_or_else(|e| die(&format!("bad spec: {e}")));
            println!("{}", serde_json::to_string(&renat_core::sandbox::run(&sp)).unwrap());
        }
        _ => die("usage: renat canon|hash-obj|rft-select|leak-check|plan-gate|law-sim|law-check|sandbox-run"),
    }
}
