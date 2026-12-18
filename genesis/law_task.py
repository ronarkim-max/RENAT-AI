"""T3 (planned): internalising law invention — the model proposes a NEW dynamical law for a behaviour target.

Task: system prompt states the closed grammar (bounded v2 form) as JSON; user gives a behaviour target in words
(`invent.describe_text`). The answer is one JSON law {"n", "f", "out", "scale"}. Verification is the same oracle the
invention search uses (alive, steerable, not a pass-through, stable over 4x horizon), then the behaviour categories
of the proposed law are compared with the target's, and novelty is measured against the built-in laws.
Reported separately: parse/grammar validity, oracle pass rate, category match given pass, novelty given pass.
Targets for evaluation are category combinations absent from the training rows (split fixed by hash).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import invent

SYSTEM = (
    "You invent control-rate dynamical laws for generative art. Answer with ONE JSON object only:\n"
    '{"n": 2|3, "f": [expr, ...n], "out": expr, "scale": 1|3|10|30}\n'
    "State update: s_i <- s_i + 0.01*scale*f_i(s,u). Output y = out(s,u). u is the control input in [0,1].\n"
    "Each f_i MUST be [\"sub\", [\"mul\", [\"c\", A], [\"tanh\", E]], [\"mul\", [\"c\", c], [\"var\", i]]] with A in [0.5,3], c in [0.2,2]"
    " (bounded form).\nexpr grammar: [\"var\", k] | [\"u\"] | [\"c\", number] | [op1, expr] | [op2, expr, expr];"
    " op1 in sin,tanh,neg,sq,abs; op2 in add,sub,mul,max,min."
)
# Grammar v3 (12-11): adds the two operators adopted by experience (TC operator selection): frac(x) = x - floor(x)
# (folds a value into [0,1)) and sign(x). v2 stays the T3 grammar; v3 is a separate, versioned task.
OPS1_V3 = ["sin", "tanh", "neg", "sq", "abs", "frac", "sign"]
SYSTEM_V3 = SYSTEM.replace("op1 in sin,tanh,neg,sq,abs;", "op1 in sin,tanh,neg,sq,abs,frac,sign (frac(x) = x - floor(x), sign(x) in -1,0,1);")


# Grammar v4 (12-18, P2 stage 1): opens the two operators the Rust executor already implements
# (rust/renat-core/src/invent.rs `ev`): gauss(x) = exp(-x^2) and step(x) = 1 if x > 0 else 0 (NaN -> 0).
# No executor change. Class (ii) in P2-REVIEW-BRIEF §2: NOT invention. (Same definition as branch
# research/p2-stage1-2026-12-18, repeated here so that this branch is self-contained.)
OPS1_V4 = OPS1_V3 + ["gauss", "step"]
SYSTEM_V4 = SYSTEM.replace("op1 in sin,tanh,neg,sq,abs;", "op1 in sin,tanh,neg,sq,abs,frac,sign,gauss,step (frac(x) = x - floor(x), "
                           "sign(x) in -1,0,1, gauss(x) = exp(-x^2), step(x) = 1 if x > 0 else 0);")
# Grammar v5 (12-18, research branch rust-newops-2026-12-18, class iii candidates, NOT adopted): v4 + plog, pdiv.
# Executing a v5 law needs invent.OPSET = 5 (Rust: `renat law-sim --opset 5`). Mirrored by `renat law-check --v5`.
OPS1_V5 = OPS1_V4 + ["plog"]
OPS2_V5 = list(invent.OPS2) + ["pdiv"]
SYSTEM_V5 = SYSTEM.replace("op1 in sin,tanh,neg,sq,abs; op2 in add,sub,mul,max,min.",
                           "op1 in sin,tanh,neg,sq,abs,frac,sign,gauss,step,plog (frac(x) = x - floor(x), sign(x) in -1,0,1, "
                           "gauss(x) = exp(-x^2), step(x) = 1 if x > 0 else 0, plog(x) = log(1+|x|)); "
                           "op2 in add,sub,mul,max,min,pdiv (pdiv(a,b) = a/(1+|b|)).")


def ops_for(version: int) -> list:
    return {3: OPS1_V3, 4: OPS1_V4, 5: OPS1_V5}.get(version, list(invent.OPS1))


def ops2_for(version: int) -> list:
    return OPS2_V5 if version == 5 else list(invent.OPS2)


def system_for(version: int) -> str:
    return {3: SYSTEM_V3, 4: SYSTEM_V4, 5: SYSTEM_V5}.get(version, SYSTEM)


def gbnf(ops1: list | None = None) -> str:
    """llama.cpp GBNF grammar that only admits laws in the bounded form (baseline: grammar-constrained decoding).
    It fixes the key order n, f, out, scale and the variable ranges per n; depth and |c| <= 100 stay with check_grammar."""
    num = 'num ::= "-"? [0-9]+ ("." [0-9]+)?'
    rules = ['root ::= law2 | law3', 'ws ::= [ \\t\\n]*', num, 'scale ::= "1" | "3" | "10" | "30"',
             'op1 ::= ' + ' | '.join('"\\"' + o + '\\""' for o in (ops1 or invent.OPS1)),
             'op2 ::= "\\"add\\"" | "\\"sub\\"" | "\\"mul\\"" | "\\"max\\"" | "\\"min\\""',
             'c ::= "[" ws "\\"c\\"" ws "," ws num ws "]"', 'u ::= "[" ws "\\"u\\"" ws "]"']
    for n in (2, 3):
        idx = " | ".join(f'"{i}"' for i in range(n))
        rules += [f'var{n} ::= "[" ws "\\"var\\"" ws "," ws ({idx}) ws "]"',
                  f'e{n} ::= var{n} | u | c | "[" ws op1 ws "," ws e{n} ws "]" | "[" ws op2 ws "," ws e{n} ws "," ws e{n} ws "]"']
        fs = []
        for i in range(n):
            rules.append(f'f{n}-{i} ::= "[" ws "\\"sub\\"" ws "," ws "[" ws "\\"mul\\"" ws "," ws c ws "," ws "[" ws "\\"tanh\\"" ws "," ws e{n} ws "]" ws "]" ws "," ws '
                         f'"[" ws "\\"mul\\"" ws "," ws c ws "," ws "[" ws "\\"var\\"" ws "," ws "{i}" ws "]" ws "]" ws "]"')
            fs.append(f"f{n}-{i}")
        flist = ' ws "," ws '.join(fs)
        rules.append(f'law{n} ::= "{{" ws "\\"n\\"" ws ":" ws "{n}" ws "," ws "\\"f\\"" ws ":" ws "[" ws {flist} ws "]" ws "," ws '
                     f'"\\"out\\"" ws ":" ws e{n} ws "," ws "\\"scale\\"" ws ":" ws scale ws "}}"')
    return "\n".join(rules) + "\n"


def categories(desc) -> dict:
    peak, ent, a5, a25, a100, gain, resp, lin, drift = desc
    return {"pace": "fast" if peak > 0.5 else "moderate" if peak > 0.15 else "slow",
            "regularity": "irregular" if ent > 0.75 else "somewhat" if ent > 0.4 else "regular",
            "memory": "long" if a100 > 0.5 else "short" if a25 < 0.2 else "medium",
            "gain": "up" if gain > 0.3 else "down" if gain < -0.3 else "loose",
            "step": "up" if resp > 0.3 else "down" if resp < -0.3 else "flat",
            "drift": "up" if drift > 0.3 else "down" if drift < -0.3 else "none"}


def combo_key(desc) -> str:
    return json.dumps(categories(desc), sort_keys=True)


def is_eval_combo(key: str, frac: float = 0.25) -> bool:
    """Fixed split by hash of the category combination: ~25% of combinations are evaluation-only."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 2**32 < frac


def _tup(x):
    return tuple(_tup(i) if isinstance(i, list) else i for i in x)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_bounded(fi, i: int) -> bool:
    """f_i == ["sub", ["mul", ["c", A], ["tanh", e]], ["mul", ["c", k], ["var", i]]] (structure only; e checked by ok())."""
    def head(e, h, n):
        return isinstance(e, list) and len(e) == n and e[0] == h
    return (head(fi, "sub", 3) and head(fi[1], "mul", 3) and head(fi[1][1], "c", 2) and head(fi[1][2], "tanh", 2)
            and head(fi[2], "mul", 3) and head(fi[2][1], "c", 2) and head(fi[2][2], "var", 2)
            and _int(fi[2][2][1]) and fi[2][2][1] == i)


def check_grammar(law, ops1: list | None = None, ops2: list | None = None) -> str | None:
    """Total (never raises) on any JSON value; booleans are not numbers. Mirrored by `renat law-check` (Rust)."""
    if not isinstance(law, dict) or set(law) != {"n", "f", "out", "scale"}:
        return "keys must be n, f, out, scale"
    if not _num(law["n"]) or law["n"] not in (2, 3) or not isinstance(law["f"], list) or len(law["f"]) != law["n"]:
        return "n must be 2|3 and f must have n expressions"
    if not _num(law["scale"]) or law["scale"] not in (1, 3, 10, 30):
        return "scale must be 1|3|10|30"
    n = int(law["n"])

    def ok(e, depth=0):
        if depth > 8 or not isinstance(e, list) or not e:
            return False
        t = e[0]
        if t == "var":
            return len(e) == 2 and _int(e[1]) and 0 <= e[1] < n
        if t == "u":
            return len(e) == 1
        if t == "c":
            return len(e) == 2 and _num(e[1]) and abs(e[1]) <= 100
        if t in (ops1 or invent.OPS1):
            return len(e) == 2 and ok(e[1], depth + 1)
        if t in (ops2 or invent.OPS2):
            return len(e) == 3 and ok(e[1], depth + 1) and ok(e[2], depth + 1)
        return False
    for i, fi in enumerate(law["f"]):
        if not _is_bounded(fi, i) or not ok(fi):
            return f"f[{i}] not in the bounded form"
    return None if ok(law["out"]) else "out is not a valid expression"


def verify(answer_text: str, target_desc, builtin: np.ndarray, ops1: list | None = None) -> dict:
    try:
        law = json.loads(answer_text)
    except Exception:  # noqa: BLE001
        return {"parsed": False}
    g = check_grammar(law, ops1)
    if g:
        return {"parsed": True, "grammar": False, "error": g}
    L = {"n": int(law["n"]), "f": [_tup(f) for f in law["f"]], "out": _tup(law["out"]), "scale": float(law["scale"])}
    r = invent.evaluate(L)
    if r is None:
        return {"parsed": True, "grammar": True, "oracle": False}
    want, got = categories(target_desc), categories(r["desc"])
    match = sum(want[k] == got[k] for k in want) / len(want)
    nov = float(np.min(np.linalg.norm(builtin - r["desc"], axis=1)))
    return {"parsed": True, "grammar": True, "oracle": True, "category_match": match, "novelty": nov, "steer": r["steer"]}


def rows_from_accepted(accepted: list[dict], seed: int = 0, version: int = 2) -> tuple[list[dict], list[dict]]:
    """Training rows (description -> law) for combinations outside the eval split; eval targets for the rest."""
    import random
    rng = random.Random(seed)
    train, ev = [], []
    for a in accepted:
        key = combo_key(a["desc"])
        lang = rng.choice([0, 1])
        prompt = invent.describe_text(a["desc"], lang)
        if is_eval_combo(key):
            ev.append({"target": prompt, "desc": a["desc"], "combo": key})
        else:
            train.append({"messages": [{"role": "system", "content": system_for(version)}, {"role": "user", "content": prompt},
                                       {"role": "assistant", "content": json.dumps(a["law"], separators=(",", ":"))}],
                          "provenance": {"source": "law-invention search (verified)", "combo": key, "novelty": a["novelty"],
                                         "curator": "execution-oracle"}})
    return train, ev


def _extract(txt: str) -> str:
    txt = txt.strip().strip("`")
    if txt.startswith("json"):
        txt = txt[4:]
    i, j = txt.find("{"), txt.rfind("}")
    return txt[i:j + 1] if i >= 0 else txt


def run_eval(backend, targets: list[dict], n: int, seed: int = 0, grammar: bool = False, version: int = 2, repair: int = 0) -> dict:
    """First attempt, then (repair > 0) up to `repair` revisions with the environment's observation (oracle stage
    and behaviour mismatch, genesis.repair.observe) — the same harness for every model. Round-0 metrics are the
    first-attempt result; final metrics include the repairs."""
    import random
    from . import repair as rep_mod
    rng = random.Random(seed)
    pick = rng.sample(targets, min(n, len(targets)))
    B = np.array(list(invent.builtin_descriptors().values()))
    ops = ops_for(version)
    rows = []
    for t in pick:
        msgs = [{"role": "system", "content": system_for(version)}, {"role": "user", "content": t["target"]}]
        hist = []
        for rnd in range(repair + 1):
            try:
                txt = _extract(backend.chat(msgs, max_tokens=600, temperature=0.0, extra={"grammar": gbnf(ops)} if grammar else None))
            except Exception as e:  # noqa: BLE001
                txt = f"error: {e}"
            v = verify(txt, t["desc"], B, ops)
            hist.append({"answer": txt[:600], **v})
            done = v.get("oracle") and v.get("category_match") == 1.0
            if done or rnd == repair:
                break
            if v.get("grammar"):
                L = json.loads(txt)
                L = {"n": int(L["n"]), "f": [_tup(f) for f in L["f"]], "out": _tup(L["out"]), "scale": float(L["scale"])}
                obs = rep_mod.observe(L, t["desc"])[1]
            elif v.get("parsed"):
                obs = f"Grammar check failed: {v.get('error')}. Answer with ONE JSON law in the bounded form."
            else:
                obs = "The answer was not a JSON object. Answer with ONE JSON law in the bounded form."
            msgs = msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": "Execution result. " + obs}]
        best = max(hist, key=lambda h: (bool(h.get("oracle")), h.get("category_match") or 0))
        rows.append({"combo": t["combo"], **{k: v for k, v in hist[0].items()}, "rounds": len(hist), "final": best,
                     "history": hist if repair else None})
    k = len(rows)
    passed = [r for r in rows if r.get("oracle")]
    fin = [r["final"] for r in rows]
    fpass = [f for f in fin if f.get("oracle")]
    return {"n": k, "parsed": sum(r.get("parsed", False) for r in rows) / k, "grammar": sum(bool(r.get("grammar")) for r in rows) / k,
            "oracle_pass": len(passed) / k,
            "category_match_given_pass": float(np.mean([r["category_match"] for r in passed])) if passed else None,
            "novelty_given_pass": float(np.mean([r["novelty"] for r in passed])) if passed else None,
            "distinct_answers": len({r.get("answer") for r in rows}),  # diversity (12-12 correction: passes can be one law)
            "distinct_passing": len({r.get("answer") for r in rows if r.get("oracle")}),
            "repair_rounds_max": repair,
            "final_oracle_pass": len(fpass) / k if repair else None,
            "final_category_match_given_pass": float(np.mean([f["category_match"] for f in fpass])) if (repair and fpass) else None,
            "recovered": sum(1 for r in rows if not r.get("oracle") and r["final"].get("oracle")) if repair else None,
            "rows": rows}


VS_SUFFIX = ("\n\nGive {k} DIFFERENT laws for this behaviour, sampled from the full range of laws you consider possible "
             "(include unusual ones, not only the most typical). Write each as one JSON object on its own line and add a field "
             "\"p\" with its estimated probability. No other text.")


def split_objects(txt: str) -> list[str]:
    """Top-level {...} objects in raw model text (brace matching outside strings)."""
    out, depth, start, instr, esc = [], 0, None, False, False
    for i, ch in enumerate(txt):
        if instr:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                out.append(txt[start:i + 1])
    return out


def sample_proposals(backend, prompts: list[str], n: int, seed: int, temperature: float, out_path: str, grammar: bool = False,
                     version: int = 2, vs: int = 0) -> dict:
    """Free proposals for seeding the invention search (model -> discovery). Prompts come from training-split
    behaviour combinations only, never the evaluation targets. Answers are stored raw; verification happens later.
    vs > 0: Verbalized Sampling (Zhang et al., ICML 2026) — one call asks for `vs` different laws with probabilities;
    each object becomes its own row (field "p" is ignored by the grammar check). Not combinable with grammar."""
    import random
    rng = random.Random(seed)
    k = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for _ in range(n):
            p = rng.choice(prompts)
            user = p + VS_SUFFIX.format(k=vs) if vs else p
            try:
                txt = backend.chat([{"role": "system", "content": system_for(version)}, {"role": "user", "content": user}],
                                   max_tokens=min(600 * max(vs, 1), 2400), temperature=temperature,
                                   extra={"grammar": gbnf(ops_for(version))} if (grammar and not vs) else None)
            except Exception as e:  # noqa: BLE001
                txt = f"error: {e}"
            if vs:
                for j, obj in enumerate(split_objects(txt)[:vs]):
                    f.write(json.dumps({"prompt": p, "answer": obj[:1500], "vs": vs, "call": k, "j": j}, ensure_ascii=False) + "\n")
            else:
                f.write(json.dumps({"prompt": p, "answer": txt[:1500]}, ensure_ascii=False) + "\n")
            k += 1
    return {"written": k}
