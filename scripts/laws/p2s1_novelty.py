"""P2 stage 1 structural novelty (PREREG-P2S1 §7 = EVAL-RESTRUCTURE §4 three gates) + ablations, post hoc, EXPLORATORY.

  nice -n 19 python scripts/laws/p2s1_novelty.py <out_json>

Objects: the f-terms f_i = A*tanh(E_i') - c*x_i of every hit law of arm R (residual inside), of every accepted R
distillate, and of every A(v4) hit, that are not exactly in the part vocabulary (canon string).
Vocabulary V (slot-oriented): 1,061-part f-terms (eval_restructure `voc`, both slots) + INT-1 training-law f-terms
(var/int1/data/pairs.jsonl; 457 skeletons, f1 read with x0<->x1 swapped for slot 0 orientation and vice versa).
Gate 1 (symbolic): SymPy build (auto-canonicalisation: like-term merge, numeric folding, Max/Min of numbers, --x),
  constants 4 s.f., skeleton = every Float -> C; fail if the skeleton equals a V skeleton (either mirror) or the exact
  canon equals a part term. (No full sympy.simplify on 100-250-node expressions: bounded time; stated in RESULTS.)
Gate 3a: rel. RMS on visited states (4 DRIVES, s0=(0.1,0.11), stride 5, Python sim) to the nearest V term
  (rms(v - y)/std(y)); pass if > 5th percentile of 1,000 random V-pair distances (seed 0, on a pooled state sample
  of the R hit laws, no Rust simulation).
Gate 3b (= PREREG ablation): replace the term by its nearest V term, one Rust law-sim; pass if D > 0 (hit lost).
Gate 2: trajectories x0, x1, y of the hit law vs the 3a-replaced law under 4 DRIVES x 3 initial states
  ((0.1,0.11), (-0.5,0.5), (0.8,-0.3)); normalised RMS = max over signals of rms(diff)/std(original); fail if < 0.05.
Extra ablation (R, R-distilled): residual removed (tanh(E_i + g) -> tanh(E_i), fitted constants kept), one sim each.
Topology signature (descriptive only): fixed points / stability at u in {0, .5, 1}, hit law vs replaced law.
"""
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_core as E  # noqa: E402
from int1_data import parse, ser_expr  # noqa: E402
from genesis import compose as C, invent, law_task  # noqa: E402
from p2_stage1 import D_of  # noqa: E402

ROOT = E.ROOT
S1 = ROOT / "var/p2/stage1/s1"
INITS = [(0.1, 0.11), (-0.5, 0.5), (0.8, -0.3)]
EPS2 = 0.05
V3 = set(law_task.ops_for(3)) | {"add", "sub", "mul", "max", "min"}


def tup(e):
    return tuple(tup(x) for x in e) if isinstance(e, list) else e


def law_of(j):
    j = j if isinstance(j, dict) else eval(j)  # noqa: S307 (own logged repr)
    return {"n": int(j["n"]), "f": [tup(f) for f in j["f"]], "out": tup(j["out"]), "scale": float(j["scale"])}


def swap(t):
    if not isinstance(t, tuple):
        return t
    if t[0] == "var":
        return ("var", 1 - t[1])
    return tuple(swap(a) if isinstance(a, tuple) else a for a in t)


# ---------- sympy ----------
X0, X1, U, CC = sp.symbols("x0 x1 u C")
FRAC = sp.Function("frac"); SQ = lambda a: a ** 2  # noqa: E731


def to_sym(e):
    t = e[0]
    if t == "var":
        return X0 if e[1] == 0 else X1
    if t == "u":
        return U
    if t == "c":
        return sp.Float(float(f"{float(e[1]):.4g}"), 15)
    if t in ("add", "sub", "mul", "max", "min"):
        a, b = to_sym(e[1]), to_sym(e[2])
        return {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "max": lambda: sp.Max(a, b), "min": lambda: sp.Min(a, b)}[t]()
    a = to_sym(e[1])
    return {"sin": sp.sin, "tanh": sp.tanh, "neg": lambda z: -z, "sq": SQ, "abs": sp.Abs, "frac": FRAC, "sign": sp.sign,
            "gauss": lambda z: sp.exp(-z ** 2), "step": sp.Heaviside}[t](a)


def skel(expr):
    fl = {a: CC for a in expr.atoms(sp.Float)}
    return sp.srepr(expr.xreplace(fl))


def sym_keys(e):
    s = to_sym(e); s2 = to_sym(swap(e))
    return {skel(s), skel(s2)}, {sp.srepr(s), sp.srepr(s2)}


# ---------- simulation helpers ----------
def visited(law):
    t = np.arange(invent.N) * invent.DT; X = []
    for dr in invent.DRIVES.values():
        u = dr(t); s = np.array([0.1, 0.11])
        with np.errstate(all="ignore"):
            for j in range(invent.N):
                s = s + invent.DT * law["scale"] * np.array([invent.ev(f, s, u[j]) for f in law["f"]], float)
                if j % 5 == 0:
                    X.append((s[0], s[1], u[j]))
    return np.array(X)


def traj(law):
    """12 trajectories (4 drives x 3 inits) vectorised -> (x0, x1, y) arrays [N, 12]."""
    t = np.arange(invent.N) * invent.DT
    Uall = np.stack([np.repeat(dr(t)[:, None], 3, 1) for dr in invent.DRIVES.values()], 1).reshape(invent.N, 12)
    s = [np.array([i[0] for i in INITS] * 4, float), np.array([i[1] for i in INITS] * 4, float)]
    out = np.zeros((3, invent.N, 12))
    with np.errstate(all="ignore"):
        for j in range(invent.N):
            u = Uall[j]
            ds = [np.asarray(invent.ev(f, s, u), float) * np.ones(12) for f in law["f"]]
            s = [s[i] + invent.DT * law["scale"] * ds[i] for i in range(2)]
            out[0, j], out[1, j] = s
            out[2, j] = np.asarray(invent.ev(law["out"], s, u), float) * np.ones(12)
    return out


def nrms(a, b):
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf")
    v = []
    for k in range(3):
        sd = np.std(a[k])
        v.append(np.sqrt(np.mean((a[k] - b[k]) ** 2)) / sd if sd > 1e-12 else (0.0 if np.allclose(a[k], b[k]) else float("inf")))
    return float(max(v))


def fixed_points(law, u):
    from scipy.optimize import fsolve
    F = lambda s: [float(invent.ev(f, list(s), u)) for f in law["f"]]  # noqa: E731
    pts = []
    for a in np.linspace(-2, 2, 4):
        for b in np.linspace(-2, 2, 4):
            with np.errstate(all="ignore"):
                try:
                    x, info, ier, _ = fsolve(F, [a, b], full_output=True)
                except Exception:  # noqa: BLE001
                    continue
            if ier == 1 and np.max(np.abs(F(x))) < 1e-7 and not any(np.allclose(x, p, atol=1e-4) for p, _ in pts):
                h = 1e-6; J = np.zeros((2, 2))
                for c in range(2):
                    d = np.zeros(2); d[c] = h; J[:, c] = (np.array(F(x + d)) - np.array(F(x - d))) / (2 * h)
                pts.append((x, bool(np.all(np.linalg.eigvals(J).real < 0))))
    return (len(pts), sum(st for _, st in pts))


def topo(law):
    return [fixed_points(law, u) for u in (0.0, 0.5, 1.0)]


def strip_residual(law):
    f = []
    for fi in law["f"]:
        inner = fi[1][2]  # ("tanh", arg)
        arg = inner[1]
        f.append(("sub", ("mul", fi[1][1], ("tanh", arg[1] if arg[0] == "add" else arg)), fi[2]))
    return {"n": 2, "f": f, "out": law["out"], "scale": law["scale"]}


def main(out):
    t0 = time.time()
    rows = [json.loads(l) for l in open(S1 / "rows.jsonl")]
    lib = E.Lib()

    def canon(e):
        return ser_expr(e)
    # vocabulary (slot-oriented)
    V = {0: {}, 1: {}}; part_exact = {0: set(), 1: set()}
    for A in lib.P.laws:
        for a in (0, 1):
            for slot in (0, 1):
                m = {a: slot, 1 - a: 1 - slot}; f = C.remap(A["f"][a], m); f = (f[0], f[1], ("mul", f[2][1], ("var", slot)))
                V[slot][canon(f)] = f; part_exact[slot].add(canon(f))
    n_part = {s: len(V[s]) for s in (0, 1)}
    int_sk = set()
    for line in open(ROOT / "var/int1/data/pairs.jsonl"):
        L = parse(json.loads(line)["law"])
        for i in (0, 1):
            f0 = L["f"][i] if i == 0 else swap(L["f"][i])  # slot-0 orientation
            for slot, f in ((0, f0), (1, swap(f0))):
                V[slot].setdefault(canon(f), f)
            int_sk.add(skel(to_sym(f0)))
    voc_sk = set(int_sk)
    for slot in (0, 1):
        for f in V[slot].values():
            voc_sk |= sym_keys(f)[0]
    part_sym = set()
    for slot in (0, 1):
        for c in part_exact[slot]:
            part_sym |= sym_keys(V[slot][c])[1]
    Vl = {s: list(V[s].values()) for s in (0, 1)}
    info = {"vocab_terms_slot0": len(Vl[0]), "vocab_terms_slot1": len(Vl[1]), "part_terms_per_slot": n_part,
            "int_training_f_skeletons(slot0 orientation)": len(int_sk), "setup_s": round(time.time() - t0, 1)}
    print(info, flush=True)

    # objects
    objs = []
    for r in rows:
        if not r["hit"] or r["arm"] not in ("R", "A(v4)"):
            continue
        objs.append({"src": r["arm"], "combo": r["combo"], "seed": r["seed"], "law": law_of(r["best_law_json"]), "row": r})
        if r["arm"] == "R" and r["distill"]["distilled_ok"]:
            objs.append({"src": "R-distilled", "combo": r["combo"], "seed": r["seed"], "law": law_of(r["distill"]["kept"]["law_json"]), "row": r})

    # random pair distribution (pooled states of R hit laws)
    pool = np.concatenate([visited(o["law"]) for o in objs if o["src"] == "R"])
    pool = pool[np.all(np.isfinite(pool), 1)]
    rs = np.random.default_rng(0); P = pool[rs.choice(len(pool), 2000, replace=False)]
    SP = [P[:, 0], P[:, 1]]; uP = P[:, 2]
    rnd = random.Random(0); dists = []
    while len(dists) < 1000:
        slot = rnd.randrange(2); a, b = rnd.sample(Vl[slot], 2)
        with np.errstate(all="ignore"):
            ya = np.asarray(invent.ev(a, SP, uP), float) * np.ones(len(uP)); yb = np.asarray(invent.ev(b, SP, uP), float) * np.ones(len(uP))
        sd = np.std(yb)
        if np.all(np.isfinite(ya)) and np.all(np.isfinite(yb)) and sd > 1e-9:
            dists.append(float(np.sqrt(np.mean((ya - yb) ** 2)) / sd))
    p5 = float(np.percentile(dists, 5)); info["random_pair_relrms_p5"] = round(p5, 4)
    info["random_pair_relrms_q"] = [round(float(np.percentile(dists, p)), 4) for p in (5, 25, 50, 75)]
    print(info, flush=True)

    sims = 0; res = []
    for o in objs:
        L = o["law"]; k = tuple(o["combo"]); X = visited(L); S_ = [X[:, 0], X[:, 1]]; u = X[:, 2]
        T0 = traj(L); ops = Counter()

        def walk(e):
            if isinstance(e, tuple) and e[0] not in ("c", "var", "u"):
                ops[e[0]] += 1
                for x in e[1:]:
                    walk(x)
        for e in list(L["f"]) + [L["out"]]:
            walk(e)
        cls = "(iii)" if set(ops) - V3 - {"gauss", "step"} else "(ii)" if {"gauss", "step"} & set(ops) else "(i)"
        rec = {"src": o["src"], "combo": "|".join(k), "seed": o["seed"], "class": cls, "ops": dict(ops), "slots": []}
        repl_all = list(L["f"])
        for i in (0, 1):
            f = L["f"][i]
            if canon(f) in part_exact[i]:
                rec["slots"].append({"slot": i, "in_part_vocab_exact": True}); continue
            sk, ex = sym_keys(f)
            g1 = not (sk & voc_sk) and not (ex & part_sym)
            y = np.asarray(invent.ev(f, S_, u), float) * np.ones(len(u)); sd = float(np.std(y))
            best = (float("inf"), None)
            with np.errstate(all="ignore"):
                for v in Vl[i]:
                    z = np.asarray(invent.ev(v, S_, u), float) * np.ones(len(u))
                    if np.all(np.isfinite(z)):
                        d = float(np.sqrt(np.mean((z - y) ** 2)))
                        if d < best[0]:
                            best = (d, v)
            rel = best[0] / sd if sd > 1e-12 else float("inf")
            g3a = rel > p5
            Lr = {"n": 2, "f": [best[1] if j == i else L["f"][j] for j in (0, 1)], "out": L["out"], "scale": L["scale"]}
            st, d = E.execute(Lr); sims += 1; Dr = None if d is None else D_of(d, k)
            g3b = Dr is None or Dr > 0
            n2 = nrms(T0, traj(Lr)); g2 = n2 >= EPS2
            repl_all[i] = best[1]
            rec["slots"].append({"slot": i, "in_part_vocab_exact": False, "gate1_symbolic_new": g1, "nearest_vocab": ser_expr(best[1]),
                                 "relrms_nearest": round(rel, 4), "gate3a": g3a, "replaced_D": None if Dr is None else round(Dr, 5),
                                 "replaced_stage": st, "gate3b_hit_lost": g3b, "gate2_nrms": round(n2, 4) if np.isfinite(n2) else "inf",
                                 "gate2": g2, "pass_all": bool(g1 and g2 and g3a and g3b)})
        new_slots = [s for s in rec["slots"] if not s["in_part_vocab_exact"]]
        if len(new_slots) == 2:
            Lr = {"n": 2, "f": repl_all, "out": L["out"], "scale": L["scale"]}; st, d = E.execute(Lr); sims += 1
            rec["both_replaced_D"] = None if d is None else round(D_of(d, k), 5)
            rec["topo_hit_vs_bothreplaced"] = [topo(L), topo(Lr)]
        if o["src"] in ("R", "R-distilled"):
            Ls = strip_residual(L); st, d = E.execute(Ls); sims += 1
            rec["residual_removed_D"] = None if d is None else round(D_of(d, k), 5); rec["residual_removed_stage"] = st
            rec["residual_removed_keeps_hit"] = d is not None and D_of(d, k) == 0.0
        if o["src"] == "R-distilled":
            tr = o["row"]["distill"]; kept = next(t for t in tr["tries"] if t["lambda"] == tr["kept"]["lambda"])
            incl = [v[1] for fi in kept["terms"].values() for v in fi.values() if v[0] != 0]
            rec["distilled_terms"] = len(incl); rec["distilled_terms_incl_ge_0.6"] = sum(x >= 0.6 for x in incl)
        rec["novel"] = any(s.get("pass_all") for s in rec["slots"])
        res.append(rec)
        print(rec["src"], rec["combo"], rec["seed"], rec["class"], [(s.get("gate1_symbolic_new"), s.get("gate2_nrms"), s.get("relrms_nearest"), s.get("replaced_D")) for s in rec["slots"]],
              rec.get("residual_removed_D"), rec["novel"], round(time.time() - t0), flush=True)

    summ = {}
    for src in ("R", "R-distilled", "A(v4)"):
        rr = [r for r in res if r["src"] == src]; sl = [s for r in rr for s in r["slots"] if not s["in_part_vocab_exact"]]
        summ[src] = {"hits": len(rr), "class": dict(Counter(r["class"] for r in rr)),
                     "new_slots": len(sl), "gate1": sum(s["gate1_symbolic_new"] for s in sl), "gate2": sum(s["gate2"] for s in sl),
                     "gate3a": sum(s["gate3a"] for s in sl), "gate3b(hit lost on replacement)": sum(s["gate3b_hit_lost"] for s in sl),
                     "pass_all_slots": sum(s["pass_all"] for s in sl), "novel_hits": sum(r["novel"] for r in rr),
                     "novel_targets": len({r["combo"] for r in rr if r["novel"]}),
                     "relrms_q": [round(float(np.percentile([s["relrms_nearest"] for s in sl], p)), 4) for p in (25, 50, 75)] if sl else None,
                     "gate2_nrms_q": [round(float(np.percentile([float(s["gate2_nrms"]) for s in sl], p)), 4) for p in (25, 50, 75)] if sl else None}
        if src != "A(v4)":
            summ[src]["residual_removed_keeps_hit"] = sum(r["residual_removed_keeps_hit"] for r in rr)
        if src == "R-distilled":
            summ[src]["novel_hits_all_terms_incl_ge_0.6"] = sum(r["novel"] and r["distilled_terms_incl_ge_0.6"] == r["distilled_terms"] for r in rr)
    out_ = {"info": info, "summary": summ, "rows": res, "rust_sims": sims, "seconds": round(time.time() - t0, 1)}
    Path(out).write_text(json.dumps(out_, indent=1, default=str))
    print(json.dumps({"summary": summ, "rust_sims": sims, "seconds": out_["seconds"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
