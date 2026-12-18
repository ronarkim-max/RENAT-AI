"""RUST-NEWOPS verification (research branch rust-newops-2026-12-18). CPU only, no training.

  python3 scripts/laws/rust_newops_check.py --base-bin /tmp/rustnewops/renat-base --n 500 --out research/genesis/p2-2026-12-18/rust-newops-results.json

1. Python<->Rust parity on random v2/v3/v4/v5 laws (fixed seeds, all four drives, N=600).
2. Bit identity of the new binary against the binary built from the base commit (1a3395e) for v2/v3/v4 laws:
   raw reply bytes of `law-sim` (bridge v2 hex and plain JSON), default opset AND --opset 5; `law-check` v2/v3 replies.
3. Determinism: same input twice -> same bytes (new binary, both opsets; Python reference).
4. Malformed input: legacy aborts exactly like the base binary; v5 answers {"error"} and keeps serving.
5. Speed: sims/s (one sim = one law under one drive, N=600) for v3 laws vs v5 laws.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from genesis import invent, law_task  # noqa: E402

NEW_BIN = REPO / "rust" / "renat-core" / "target" / "release" / "renat"
SEEDS = {2: 20261218, 3: 20261219, 4: 20261220, 5: 20261221, 6: 20261222}
DISCONT = ["frac", "sign", "step"]  # piecewise-constant / jump ops: a last-ulp difference can flip a branch


def js(x):
    return json.loads(json.dumps(x))


def set_version(v: int):
    """v = 2..5 grammar versions; v = 6 is the analysis set "v5c": v5 without the jump ops (frac, sign, step),
    to isolate the parity of plog/pdiv from branch flips (it is NOT a grammar version)."""
    if v == 6:
        invent.GEN_OPS1[:] = [o for o in law_task.ops_for(5) if o not in DISCONT]
        invent.GEN_OPS2[:] = law_task.ops2_for(5)
        invent.OPSET = 5
        return
    invent.GEN_OPS1[:] = law_task.ops_for(v)
    invent.GEN_OPS2[:] = law_task.ops2_for(v)
    invent.OPSET = 5 if v == 5 else 4


def gen_laws(v: int, n: int) -> list:
    set_version(v)
    r = random.Random(SEEDS[v])
    return [js(invent.random_law(r)) for _ in range(n)]


def uses(law, names) -> bool:
    s = json.dumps(law)
    return any(f'"{k}"' in s for k in names)


def drives(t):
    return {f"{k}/{len(t)}": f(t).tolist() for k, f in invent.DRIVES.items()}


def bridge_lines(laws, t) -> str:
    d = drives(t)
    lines = [json.dumps({"set_u": k, "u": u}) for k, u in d.items()]
    lines += [json.dumps({"law": L, "u_refs": list(d)}) for L in laws]
    return "\n".join(lines) + "\n"


def plain_lines(laws, t) -> str:
    us = [f(t).tolist() for f in invent.DRIVES.values()]
    return "\n".join(json.dumps({"law": L, "u": u}) for L in laws[:50] for u in us[:2]) + "\n"


def run(binary, args, stdin: str):
    p = subprocess.run(["nice", "-n", "19", str(binary), *args], input=stdin.encode(), capture_output=True)
    return p.returncode, p.stdout, p.stderr


def decode_bridge(out: bytes, n_drives=4):
    rows = [json.loads(l) for l in out.decode().splitlines()][n_drives:]
    return [[None if h is None else np.frombuffer(bytes.fromhex(h), "<f8") for h in r["yh"]] for r in rows]


def parity(v: int, laws, t) -> dict:
    set_version(v)
    args = ["law-sim"] + (["--opset", "5"] if v >= 5 else [])
    code, out, err = run(NEW_BIN, args, bridge_lines(laws, t))
    assert code == 0, err
    rs = decode_bridge(out)
    t0 = time.time()
    n_cmp = n_none_agree = n_none_mismatch = n_bitexact = 0
    maxdiff = 0.0
    maxrel = 0.0
    big = {"with_jump_ops": 0, "without_jump_ops": 0}
    max_wo = 0.0
    for L, rrow in zip(laws, rs):
        for (k, f), ry in zip(invent.DRIVES.items(), rrow):
            py = invent.simulate(L, f(t))
            if (py is None) != (ry is None):
                n_none_mismatch += 1
                continue
            if py is None:
                n_none_agree += 1
                continue
            n_cmp += 1
            d = float(np.max(np.abs(py - ry)))
            maxdiff = max(maxdiff, d)
            maxrel = max(maxrel, d / (1.0 + float(np.max(np.abs(py)))))
            jump = uses(L, DISCONT)
            if not jump:
                max_wo = max(max_wo, d)
            if d > 1e-9:
                big["with_jump_ops" if jump else "without_jump_ops"] += 1
            n_bitexact += int(py.tobytes() == ry.tobytes())
    return {"version": v, "laws": len(laws), "seed": SEEDS[v], "trajectories_compared": n_cmp, "both_rejected": n_none_agree,
            "accept_reject_mismatch": n_none_mismatch, "bit_exact": n_bitexact, "max_abs_diff": maxdiff, "max_rel_diff": maxrel,
            "traj_diff_gt_1e-9": big, "max_abs_diff_laws_without_jump_ops": max_wo,
            "laws_with_jump_ops": sum(uses(L, DISCONT) for L in laws),
            "laws_using_new_ops": sum(uses(L, ["plog", "pdiv"]) for L in laws),
            "laws_using_plog": sum(uses(L, ["plog"]) for L in laws), "laws_using_pdiv": sum(uses(L, ["pdiv"]) for L in laws),
            "python_seconds": round(time.time() - t0, 1)}


def grammar_ok(v, laws) -> dict:
    bad_py = sum(law_task.check_grammar(L, law_task.ops_for(v), law_task.ops2_for(v)) is not None for L in laws)
    flag = {2: [], 3: ["--v3"], 4: ["--v4"], 5: ["--v5"]}[v]
    code, out, _ = run(NEW_BIN, ["law-check", *flag], "\n".join(json.dumps(L) for L in laws) + "\n")
    rs = [json.loads(l)["error"] for l in out.decode().splitlines()]
    return {"python_rejects": bad_py, "rust_rejects": sum(e is not None for e in rs), "rust_python_agree": code == 0 and len(rs) == len(laws)
            and all((e is None) == (law_task.check_grammar(L, law_task.ops_for(v), law_task.ops2_for(v)) is None) for e, L in zip(rs, laws))}


def corrupt_cases(r, laws):
    """Python check_grammar vs Rust law-check (all 4 versions) on valid laws and random corruptions incl. new-op misuse."""
    cases = []
    for L in laws:
        cases.append(L)
        c = json.loads(json.dumps(L))
        k = r.randrange(8)
        if k == 0:
            c["out"] = ["pdiv", c["out"]]  # wrong arity
        elif k == 1:
            c["out"] = ["plog", c["out"], ["u"]]  # wrong arity
        elif k == 2:
            c["out"] = ["pdiv", c["out"], ["c", True]]  # bool is not a number
        elif k == 3:
            c["out"] = ["plog", ["var", 7]]  # var out of range
        elif k == 4:
            c["f"][0][1][2][1] = ["pdiv", ["u"], ["var", 0]]  # valid v5 inner op
        elif k == 5:
            c["out"] = ["cexp", ["u"]]  # not in any table
        elif k == 6:
            c["scale"] = 2
        else:
            c["out"] = ["plog", ["c", 101]]
        cases.append(c)
    return cases


def checkfuzz(laws_by_v) -> dict:
    r = random.Random(7)
    cases = corrupt_cases(r, [L for v in (2, 3, 4, 5) for L in laws_by_v[v][:100]])
    lines = "\n".join(json.dumps(c) for c in cases) + "\n"
    res = {}
    for v in (2, 3, 4, 5):
        flag = {2: [], 3: ["--v3"], 4: ["--v4"], 5: ["--v5"]}[v]
        _, out, _ = run(NEW_BIN, ["law-check", *flag], lines)
        got = [json.loads(l)["error"] for l in out.decode().splitlines()]
        want = [law_task.check_grammar(c, law_task.ops_for(v), law_task.ops2_for(v)) for c in cases]
        res[f"v{v}"] = {"cases": len(cases), "identical_error_strings": got == want, "accepted": sum(e is None for e in want)}
    return res


def bit_identity(base_bin, laws_by_v, t) -> dict:
    out = {}
    for v in (2, 3, 4):
        laws = laws_by_v[v]
        bl, pl = bridge_lines(laws, t), plain_lines(laws, t)
        b1 = run(base_bin, ["law-sim"], bl)
        n1 = run(NEW_BIN, ["law-sim"], bl)
        n5 = run(NEW_BIN, ["law-sim", "--opset", "5"], bl)
        b2 = run(base_bin, ["law-sim"], pl)
        n2 = run(NEW_BIN, ["law-sim"], pl)
        n52 = run(NEW_BIN, ["law-sim", "--opset", "5"], pl)
        out[f"v{v}"] = {"laws": len(laws), "bridge_bytes": len(b1[1]),
                        "bridge_new_default_identical": b1 == n1, "bridge_new_opset5_identical": b1[1] == n5[1] and n5[0] == 0,
                        "plain_new_default_identical": b2 == n2, "plain_new_opset5_identical": b2[1] == n52[1] and n52[0] == 0}
    # law-check: v2/v3 replies on valid + corrupted laws must be byte-identical to the base binary
    r = random.Random(11)
    cases = corrupt_cases(r, laws_by_v[2][:200] + laws_by_v[3][:200])
    lines = "\n".join(json.dumps(c) for c in cases) + "\n"
    for flag in ([], ["--v3"]):
        key = "law_check_" + ("v3" if flag else "v2")
        out[key] = {"cases": len(cases), "identical": run(base_bin, ["law-check", *flag], lines) == run(NEW_BIN, ["law-check", *flag], lines)}
    return out


def determinism(laws_by_v, t) -> dict:
    res = {}
    for v, args in ((3, ["law-sim"]), (4, ["law-sim", "--opset", "5"]), (5, ["law-sim", "--opset", "5"])):
        bl = bridge_lines(laws_by_v[v][:200], t)
        a, b = run(NEW_BIN, args, bl), run(NEW_BIN, args, bl)
        res[f"rust_v{v}_{'opset5' if '--opset' in args else 'legacy'}"] = a == b
    set_version(5)
    L = [L for L in laws_by_v[5] if uses(L, ["plog", "pdiv"])][:20]
    u = invent.DRIVES["sine"](t)
    p1 = [None if (y := invent.simulate(x, u)) is None else y.tobytes() for x in L]
    p2 = [None if (y := invent.simulate(x, u)) is None else y.tobytes() for x in L]
    res["python_v5"] = p1 == p2
    # regenerate from the same seed -> identical laws
    res["generator_v5_reproducible"] = gen_laws(5, 50) == laws_by_v[5][:50]
    return res


def malformed(base_bin, laws_by_v, t) -> dict:
    res = {}
    v5law = next(L for L in laws_by_v[5] if uses(L, ["pdiv"]))
    v5plog = next(L for L in laws_by_v[5] if uses(L, ["plog"]))
    for name, L in (("pdiv", v5law), ("plog", v5plog)):
        line = json.dumps({"law": L, "u": [0.5] * 10}) + "\n"
        b, n = run(base_bin, ["law-sim"], line), run(NEW_BIN, ["law-sim"], line)
        res[f"legacy_rejects_{name}"] = {"base_exit": b[0], "new_exit": n[0], "same_stderr": b[2] == n[2], "stderr": n[2].decode().strip()}
    good = json.dumps({"law": laws_by_v[3][0], "u": [0.5] * 10})
    bad = ["{not json", json.dumps({"law": {"n": 2, "f": [["u"]], "out": ["u"], "scale": 1}, "u": [0.5]}),
           json.dumps({"law": {**laws_by_v[3][0], "out": ["var", 9]}, "u": [0.5]}),
           json.dumps({"law": {**laws_by_v[3][0], "out": ["pdiv", ["u"]]}, "u": [0.5]}),
           json.dumps({"law": {**laws_by_v[3][0], "out": ["plog"]}, "u": [0.5]}),
           json.dumps({"law": {**laws_by_v[3][0], "out": ["cexp", ["u"]]}, "u": [0.5]}),
           json.dumps({"law": {**laws_by_v[3][0], "scale": "x"}, "u": [0.5]}),
           json.dumps({"law": laws_by_v[3][0], "u": ["a"]}),
           json.dumps({"law": laws_by_v[3][0], "u_refs": ["nope"]}),
           json.dumps({"set_u": 3, "u": [1]})]
    code, out, err = run(NEW_BIN, ["law-sim", "--opset", "5"], "\n".join(bad + [good]) + "\n")
    rows = [json.loads(l) for l in out.decode().splitlines()]
    res["v5_malformed"] = {"lines": len(bad), "errors": sum("error" in r for r in rows[:-1]), "exit": code,
                           "still_serves_after": "y" in rows[-1] and rows[-1]["y"] is not None,
                           "messages": [r.get("error") for r in rows[:-1]]}
    res["bad_opset_flag_exit"] = run(NEW_BIN, ["law-sim", "--opset", "6"], good + "\n")[0]
    # Python: OPSET 4 must reject v5 ops like before (KeyError), v4 grammar must reject them
    invent.OPSET = 4
    try:
        invent.simulate(v5law, np.full(invent.N, 0.5))
        res["python_opset4_rejects_pdiv"] = False
    except KeyError:
        res["python_opset4_rejects_pdiv"] = True
    res["v4_grammar_rejects_v5_law"] = law_task.check_grammar(v5law, law_task.OPS1_V4) is not None
    return res


def speed(base_bin, laws_by_v, t, reps=7) -> dict:
    res = {}
    for label, binary, args, v in (("base_legacy_v3", base_bin, ["law-sim"], 3), ("new_legacy_v3", NEW_BIN, ["law-sim"], 3),
                                   ("new_opset5_v3", NEW_BIN, ["law-sim", "--opset", "5"], 3),
                                   ("new_opset5_v5", NEW_BIN, ["law-sim", "--opset", "5"], 5)):
        bl = bridge_lines(laws_by_v[v], t)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            code, out, _ = run(binary, args, bl)
            ts.append(time.perf_counter() - t0)
            assert code == 0
        sims = 4 * len(laws_by_v[v])
        res[label] = {"sims": sims, "best_s": round(min(ts), 3), "sims_per_s_best": round(sims / min(ts)),
                      "median_s": round(sorted(ts)[len(ts) // 2], 3)}
    return res


def op_level() -> dict:
    """Elementwise: y = out(s,u) with out = plog(u) / pdiv(u, c) / pdiv(c, u) on 200k drive values incl. extremes.
    numpy (Python reference) vs Rust, bit for bit."""
    r = np.random.default_rng(5)
    u = np.concatenate([r.normal(0, 1, 50000), r.normal(0, 1e3, 50000), r.uniform(-1e-300, 1e-300, 20000),
                        10.0 ** r.uniform(-300, 300, 40000) * r.choice([-1, 1], 40000), r.uniform(-5, 5, 40000),
                        [0.0, -0.0, 1e308, -1e308, 5e-324, -5e-324, 1.0, -1.0]])
    st = {"n": 1, "f": [["mul", ["c", 0.0], ["var", 0]]], "scale": 1.0}
    res = {}
    for name, out, fn in (("plog(u)", ["plog", ["u"]], lambda x: np.log1p(np.abs(x))),
                          ("pdiv(u,0.7)", ["pdiv", ["u"], ["c", 0.7]], lambda x: np.divide(x, 1.0 + np.abs(0.7))),
                          ("pdiv(-1.3,u)", ["pdiv", ["c", -1.3], ["u"]], lambda x: np.divide(-1.3, 1.0 + np.abs(x))),
                          ("pdiv(u,u)", ["pdiv", ["u"], ["u"]], lambda x: np.divide(x, 1.0 + np.abs(x)))):
        line = json.dumps({"law": {**st, "out": out}, "u": u.tolist()}) + "\n"
        code, o, _ = run(NEW_BIN, ["law-sim", "--opset", "5"], line)
        y = np.array(json.loads(o)["y"], float)
        want = fn(u)
        res[name] = {"values": int(u.size), "bit_exact": int(np.sum(y.view(np.int64) == want.view(np.int64))),
                     "max_ulp": int(np.max(np.abs(y.view(np.int64) - want.view(np.int64))))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out")
    a = ap.parse_args()
    t = np.arange(invent.N) * invent.DT
    old1, old2 = list(invent.GEN_OPS1), list(invent.GEN_OPS2)
    laws = {v: gen_laws(v, a.n) for v in (2, 3, 4, 5, 6)}
    res = {"base_commit": "1a3395e", "n_per_version": a.n, "N": invent.N}
    res["grammar"] = {f"v{v}": grammar_ok(v, laws[v]) for v in (2, 3, 4, 5)}
    res["law_check_fuzz"] = checkfuzz(laws)
    res["bit_identity_vs_base"] = bit_identity(a.base_bin, laws, t)
    res["determinism"] = determinism(laws, t)
    res["malformed"] = malformed(a.base_bin, laws, t)
    res["speed"] = speed(a.base_bin, laws, t)
    res["op_level_parity"] = op_level()
    res["parity"] = {(f"v{v}" if v < 6 else "v5c_no_jump_ops"): parity(v, laws[v], t) for v in (2, 3, 4, 5, 6)}
    invent.GEN_OPS1[:], invent.GEN_OPS2[:], invent.OPSET = old1, old2, 4
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
