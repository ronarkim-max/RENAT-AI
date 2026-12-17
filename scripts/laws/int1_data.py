"""INT-1 (research/genesis/int1-2026-12-17/PREREG-INT1.md): law <-> text and the hindsight-relabelled training pairs.
A law is a 2-state ODE system (genesis.invent): f0, f1 drive states x0, x1 from input u; `out` reads them; `scale` is time.
Text form (one line):  scale=3.0 ; f0=(sub (mul 1.23 (tanh x1)) (mul 0.66 x0)) ; f1=... ; out=...
  python scripts/laws/int1_data.py export <out_dir>    -> pairs.jsonl, train_combos.json, dev_new.json, stats.json
  python scripts/laws/int1_data.py selftest             -> round-trip + execution parity on 300 laws
Only combinations already in E1's training data are exported. Those were filtered by E1 against every evaluation set,
the sealed final set included. No evaluation combination other than dev_new (not sealed) leaves the machine."""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

LEAF = {"var", "c", "u"}
UN = {"tanh", "frac", "sin", "sign", "abs", "sq", "neg"}
BIN = {"mul", "sub", "add", "min", "max"}


def fnum(v):
    s = f"{float(v):.4g}"
    return s


def ser_expr(t):
    if t[0] == "c":
        return fnum(t[1])
    if t[0] == "var":
        return f"x{t[1]}"
    if t[0] == "u":
        return "u"
    return "(" + t[0] + " " + " ".join(ser_expr(a) for a in t[1:]) + ")"


def ser(law):
    return f"scale={fnum(law['scale'])} ; f0={ser_expr(law['f'][0])} ; f1={ser_expr(law['f'][1])} ; out={ser_expr(law['out'])}"


def _tok(s):
    return s.replace("(", " ( ").replace(")", " ) ").split()


def parse_expr(s, depth_max=12):
    toks = _tok(s); pos = 0

    def rd(d):
        nonlocal pos
        if d > depth_max:
            raise ValueError("too deep")
        t = toks[pos]; pos += 1
        if t == "(":
            op = toks[pos]; pos += 1; args = []
            while toks[pos] != ")":
                args.append(rd(d + 1))
            pos += 1
            if op in UN and len(args) == 1 or op in BIN and len(args) == 2:
                return (op, *args)
            raise ValueError(f"bad arity {op}")
        if t == "u":
            return ("u",)
        if t in ("x0", "x1"):
            return ("var", int(t[1]))
        return ("c", round(float(t), 4))
    e = rd(0)
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return e


def parse(text):
    """text -> law dict, or raises ValueError. Same structural contract as genesis.compose output."""
    parts = dict(p.strip().split("=", 1) for p in text.strip().split(" ; "))
    if set(parts) != {"scale", "f0", "f1", "out"}:
        raise ValueError("fields")
    sc = float(parts["scale"])
    if not (0.05 <= sc <= 100):
        raise ValueError("scale")
    return {"n": 2, "f": [parse_expr(parts["f0"]), parse_expr(parts["f1"])], "out": parse_expr(parts["out"]), "scale": sc}


def prompt(combo):
    import e1_core as E
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(E.KEYS, combo)) + "\nlaw:"


def export(out_dir, per_combo=300, seed=0):
    import e1_core as E
    lib = E.Lib(); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); r = random.Random(seed)
    by = defaultdict(set)
    for line in open(E.OUTDIR / "data.jsonl"):
        row = json.loads(line)
        if row.get("inv") or not row["k"]:
            continue
        laws = E.build_chain(lib, [tuple(s) for s in row["s"]])
        for L, k in zip(laws, row["k"]):
            by[tuple(k)].add(ser(L))
    S = json.load(open(E.OUTDIR / "sets.json"))
    held = {tuple(k) for v in S.values() for k in v} | E.exclusions()
    assert not (set(by) & held), "an evaluation combination reached the training pairs"
    pairs = []
    for k in sorted(by):
        txt = sorted(by[k]); r.shuffle(txt)
        pairs += [{"combo": list(k), "law": t} for t in txt[:per_combo]]
    r.shuffle(pairs)
    with open(out / "pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    json.dump(sorted(list(k) for k in by), open(out / "train_combos.json", "w"))
    json.dump(S["dev_new"], open(out / "dev_new.json", "w"))
    st = {"combos": len(by), "pairs": len(pairs), "unique_laws_total": sum(len(v) for v in by.values()), "per_combo_cap": per_combo,
          "mean_chars": round(sum(len(p["law"]) for p in pairs) / len(pairs), 1)}
    json.dump(st, open(out / "stats.json", "w"), indent=1); print(st)


def selftest(n=300):
    import numpy as np
    import e1_core as E
    lib = E.Lib(); r = random.Random(1); bad = 0
    for _ in range(n):
        i, j = r.randrange(lib.n), r.randrange(lib.n); L = E.C.compose(lib.P, i, r.randrange(2), j, r.randrange(2), r.randrange(6), r.randrange(3))
        L2 = parse(ser(L)); s1, d1 = E.execute(L); s2, d2 = E.execute(L2)
        same = (d1 is None and d2 is None) or (d1 is not None and d2 is not None and np.allclose(d1, d2, atol=0.02))
        bad += not same
    print({"n": n, "mismatch": bad}); return bad


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if sys.argv[1] == "export":
        export(sys.argv[2])
    elif sys.argv[1] == "selftest":
        selftest()
