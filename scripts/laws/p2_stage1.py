"""P2 stage 1 (EXPLORATORY) harness — research/genesis/p2-2026-12-18/PREREG-P2S1.md. Six arms on the dev_new targets
missed by E1-A u INT-1 u INT-2 (48), equal search-simulation budget per (target, arm, seed), wall clock reported.

  python scripts/laws/p2_stage1.py targets                       write var/p2/stage1/targets.json (rule §2), print n + sha256
  python scripts/laws/p2_stage1.py lookup                        lookup baseline + archive costs (0 simulations)
  nice -n 19 python scripts/laws/p2_stage1.py run --tag T [--arms K,A+K,A(v4),R,Rrand,A+] [--seeds 0,1,2] [--budget 300]
        [--targets N] [--allow-missing-distiller]

Arms (PREREG §3):
  K      constants of a near-miss start law only, CMA-ES (pycma 4.6.0, Hansen; already installed system-wide)
  A+K    E1 arm A (dev3 models, grow, logged replica of e1_search.arm_A) for 100 sims, then K on A's 3 best near-misses
  A(v4)  A for 100 sims, then RENAT mutation search (invent.mutate) seeded by A's near-misses with grammar v4 ops
  R      start-law constants + residual g_theta inside each tanh: g_i = sum_k w_ik tanh(a_k x0 + b_k x1 + c_k u + d_k)
         (6 fixed random features, 12 weights; per-target black-box coefficient fit, no cross-target learning), CMA-ES
         over [constants, w]; on a hit, g is distilled with PySINDy STLSQ + E-SINDy bagging (scripts/laws/p2_distill.py
         in the isolated venv /home/claude/venvs/p2) into a v3-grammar term and re-confirmed
  Rrand  as R, but the 6 basis functions are random v3-grammar expressions (same number of weights)
  A+     E1 arm A with the whole budget (300)
  A(v3m) optional, NOT in the approved six (needs a user decision): A(v4) with v3 ops — isolates the operator effect
Near-miss start laws (K, R, Rrand): the 3 nearest (continuous hinge D) distinct laws in the E1 TRAINING archive
var/e1/data.jsonl (the archive arm A was trained on; it contains no dev_new combination exactly). 0 simulations.
Never reads var/p2/sealed (guard below).
"""
import argparse
import builtins
import hashlib
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_core as E  # noqa: E402
from eval_restructure import margin as er_margin, signed as er_signed  # noqa: E402
from int1_data import ser, ser_expr  # noqa: E402
from genesis import invent, law_task  # noqa: E402

ROOT = E.ROOT
OUT = ROOT / "var/p2/stage1"
DISTILL_PY = Path(os.environ.get("P2_VENV_PY", "/home/claude/venvs/p2/bin/python"))
ARMS6 = ["K", "A+K", "A(v4)", "R", "Rrand", "A+"]
CFG = {"budget": 300, "a_phase": 100, "starts": 3, "sigma0": 0.3, "invalid_D": 10.0, "nfeat": 6, "w_scale": 1.0,
       "mut_pool": 8, "tournament": 3, "perturb_n": 4, "perturb_rel": 0.01, "distill_lambdas": [0.4, 0.2, 0.1, 0.05],
       "distill_alpha": 1e-3, "distill_models": 20, "incl_min": 0.6, "state_stride": 2}

# ---------------- sealed-set guard ----------------
_open = builtins.open


def _guarded_open(file, *a, **k):
    if "p2/sealed" in str(file).replace("\\", "/"):
        raise PermissionError(f"P2 stage 1 must not read sealed sets: {file}")
    return _open(file, *a, **k)


builtins.open = _guarded_open


# ---------------- targets (PREREG §2) ----------------
def tup(c):
    return tuple(c) if isinstance(c, (list, tuple)) else tuple(json.loads(c.replace("'", '"')))


def hit_sets():
    hit = lambda r: r["hit"] in (True, "True")  # noqa: E731
    H = defaultdict(set)
    for r in map(json.loads, open(ROOT / "var/e1/dev3-eval.jsonl")):
        if r["set"] == "dev_new" and hit(r):
            H["E1-" + r["arm"]].add(tup(r["combo"]))
    for t in ("int1", "int2", "int3"):
        for r in map(json.loads, open(ROOT / f"var/{t}/full/rows.jsonl")):
            if hit(r):
                H[t.upper() + "-" + r["arm"]].add(tup(r["combo"]))
    return H


def make_targets():
    dev = sorted(tup(k) for k in json.load(open(ROOT / "var/e1/sets.json"))["dev_new"])
    H = hit_sets()
    excl = H["E1-A"] | set().union(*[v for k, v in H.items() if k.startswith(("INT1", "INT2"))])
    T = [k for k in dev if k not in excl]
    every = set().union(*H.values())
    out = {"rule": "dev_new minus targets hit (>=1 run) by E1-A (dev3-eval) or any INT-1 / INT-2 arm (full rows)",
           "targets": [list(k) for k in T], "never_hit_by_any_E1_or_INT_arm": [list(k) for k in T if k not in every],
           "hit_later_by": {"|".join(k): sorted(n for n, v in H.items() if k in v) for k in T if k in every}}
    blob = json.dumps(out, sort_keys=True, separators=(",", ":"))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "targets.json").write_text(blob)
    print(json.dumps({"n": len(T), "never_hit_subset": len(out["never_hit_by_any_E1_or_INT_arm"]),
                      "sha256": hashlib.sha256(blob.encode()).hexdigest()}))


def load_targets():
    return [tuple(k) for k in json.load(open(OUT / "targets.json"))["targets"]]


# ---------------- distance ----------------
def hinge_vec(D, k):
    peak, ent, a25, a100, gain, resp, drift = D[:, 0], D[:, 1], D[:, 3], D[:, 4], D[:, 5], D[:, 6], D[:, 8]
    w = dict(zip(E.KEYS, k)); h = np.zeros(len(D))
    iv = lambda x, lo, hi: np.maximum(0, lo - x) + np.maximum(0, x - hi)  # noqa: E731
    h += iv(peak, *{"slow": (-9, .15), "moderate": (.15, .5), "fast": (.5, 9)}[w["pace"]])
    h += iv(ent, *{"regular": (-9, .4), "somewhat": (.4, .75), "irregular": (.75, 9)}[w["regularity"]])
    for x, key in ((gain, "gain"), (resp, "step"), (drift, "drift")):
        h += iv(x, *{"down": (-9, -.3), "loose": (-.3, .3), "flat": (-.3, .3), "none": (-.3, .3), "up": (.3, 9)}[w[key]])
    if w["memory"] == "long":
        h += np.maximum(0, 0.5 - a100)
    else:
        h += np.maximum(0, a100 - 0.5) + (np.maximum(0, a25 - 0.2) if w["memory"] == "short" else np.maximum(0, 0.2 - a25))
    return h


def D_of(desc, k):
    return float(hinge_vec(np.asarray(desc, float)[None], k)[0])


# ---------------- expression utilities ----------------
def consts(law):
    """[(value, role)] in a fixed traversal order; role A / decay / free."""
    out = []

    def walk(e, role=None):
        if not isinstance(e, tuple):
            return
        if e[0] == "c":
            out.append((float(e[1]), role or "free")); return
        for x in e[1:]:
            walk(x)
    for fi in law["f"]:
        out.append((float(fi[1][1][1]), "A")); walk(fi[1][2]); out.append((float(fi[2][1][1]), "decay"))
    walk(law["out"])
    return out


def set_consts(law, vals):
    it = iter(vals)

    def walk(e):
        if not isinstance(e, tuple):
            return e
        if e[0] == "c":
            return ("c", float(next(it)))
        return (e[0],) + tuple(walk(x) for x in e[1:])
    f = []
    for fi in law["f"]:
        A = float(next(it)); inner = walk(fi[1][2]); dc = float(next(it))
        f.append(("sub", ("mul", ("c", A), inner), ("mul", ("c", dc), fi[2][2])))
    return {"n": law["n"], "f": f, "out": walk(law["out"]), "scale": law["scale"]}


BOUNDS = {"A": (0.5, 3.0), "decay": (0.2, 2.0), "free": (-100.0, 100.0)}


def param_map(law):
    cs = consts(law); v0 = np.array([c for c, _ in cs]); sc = 0.5 * np.maximum(np.abs(v0), 0.2)
    lo = np.array([BOUNDS[r][0] for _, r in cs]); hi = np.array([BOUNDS[r][1] for _, r in cs])
    return v0, sc, lo, hi


def size(e):
    return 1 + sum(size(x) for x in e[1:] if isinstance(x, tuple))


def depth(e):
    return 1 + max([depth(x) for x in e[1:] if isinstance(x, tuple)] or [0])


def ops_used(law):
    s = Counter()

    def walk(e):
        if isinstance(e, tuple):
            if e[0] not in ("c", "var", "u"):
                s[e[0]] += 1
            for x in e[1:]:
                walk(x)
    for e in list(law["f"]) + [law["out"]]:
        walk(e)
    return dict(s)


def complexity(law):
    nodes = sum(size(e) for e in law["f"]) + size(law["out"]); nc = len(consts(law))
    return {"nodes": nodes, "depth": max(depth(e) for e in list(law["f"]) + [law["out"]]), "n_consts": nc,
            "mdl_bits": round(nodes * math.log2(18) + 16 * nc, 1)}  # 18 symbols (9 op1, 5 op2, var0, var1, u, c); 16 bits/const


def badd(terms):
    while len(terms) > 1:
        terms = [("add", terms[i], terms[i + 1]) if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]


def with_residual(law, basis, w):
    """f_i inner tanh argument E_i -> E_i + sum_k w_ik basis_k (bounded form kept)."""
    f = []
    for i, fi in enumerate(law["f"]):
        g = badd([("mul", ("c", float(w[i, k])), b) for k, b in enumerate(basis)])
        f.append(("sub", ("mul", fi[1][1], ("tanh", ("add", fi[1][2][1], g))), fi[2]))
    return {"n": law["n"], "f": f, "out": law["out"], "scale": law["scale"]}


def r_basis(rng, n):
    r = lambda s: round(rng.gauss(0, s), 2)  # noqa: E731
    return [("tanh", ("add", ("add", ("mul", ("c", r(1.5)), ("var", 0)), ("mul", ("c", r(1.5)), ("var", 1))),
                      ("add", ("mul", ("c", r(1.5)), ("u",)), ("c", round(rng.uniform(-1, 1), 2))))) for _ in range(n)]


def rand_basis(rng, n):
    old = list(invent.GEN_OPS1); invent.GEN_OPS1[:] = law_task.ops_for(3); out = []
    try:
        while len(out) < n:
            e = invent.rand_expr(rng, 2, 3)
            if e[0] != "c" and any(t in json.dumps(e) for t in ('"var"', '"u"')):
                out.append(e)
    finally:
        invent.GEN_OPS1[:] = old
    return out


# ---------------- one run (target, arm, seed): equal search budget, full logging ----------------
class Run:
    def __init__(self, target, budget):
        self.k = target; self.budget = budget; self.sims = 0; self.stream = []; self.tstamp = []; self.best = None; self.hit = None
        self.t0 = time.time(); self.c0 = time.process_time()

    def left(self):
        return self.budget - self.sims

    def eval(self, law, tag=""):
        st, d = E.execute(law); self.sims += 1
        D = CFG["invalid_D"] if d is None else D_of(d, self.k)
        self.stream.append(D); self.tstamp.append(time.time() - self.t0)
        if d is not None and (self.best is None or D < self.best["D"]):
            self.best = {"D": D, "desc": d.tolist(), "law": law, "sim": self.sims, "via": tag}
        if d is not None and D == 0.0 and self.hit is None:
            self.hit = {"sim": self.sims, "law": law, "desc": d.tolist(), "via": tag}
        return D, d, st


def cma_fit(run, make, dim, scales, seed, sims_cap, stats):
    """Minimise D(make(x)) with pycma from x = 0 (the start law); stops at a hit, at es.stop() or at sims_cap."""
    import cma
    es = cma.CMAEvolutionStrategy(np.zeros(dim), CFG["sigma0"], {"seed": seed + 1, "verbose": -9, "CMA_stds": scales})
    used0 = run.sims
    while not es.stop() and run.left() > 0 and run.sims - used0 < sims_cap and run.hit is None:
        X = es.ask(); fs = []
        for x in X:
            if run.left() <= 0 or run.sims - used0 >= sims_cap:
                break
            fs.append(run.eval(make(x), "cma")[0])
            if run.hit is not None:
                break
        stats["gens"] += 1
        if len(fs) < len(X):
            break
        es.tell(X, fs)
    stats["restarts"] += 1


def const_maker(law):
    v0, sc, lo, hi = param_map(law)
    return (lambda x: set_consts(law, np.clip(v0 + sc * x[:len(v0)], lo, hi))), len(v0)


def _cycle(run, starts, fit_one):
    """Starts in order; start j gets left // (starts not yet tried); after one pass, restarts cycle through the starts
    again (new CMA seed) until the search budget is used or a hit (equal budget across arms, PREREG §4)."""
    j = 0
    while starts and run.left() > 0 and run.hit is None:
        rem = len(starts) - j if j < len(starts) else 1
        fit_one(j, starts[j % len(starts)], max(1, run.left() // rem)); j += 1


def arm_K(run, starts, seed, stats):
    def one(j, L0, cap):
        mk, n = const_maker(L0); cma_fit(run, mk, n, np.ones(n), seed * 100 + j, cap, stats)
    _cycle(run, starts, one)


def arm_R(run, starts, seed, stats, random_terms):
    rng = random.Random(seed * 7919 + (1 if random_terms else 0))
    basis = rand_basis(rng, CFG["nfeat"]) if random_terms else r_basis(rng, CFG["nfeat"])
    stats["basis"] = [ser_expr(b) for b in basis]; nw = 2 * CFG["nfeat"]

    def one(j, L0, cap):
        mk, n = const_maker(L0)

        def make(x):
            return with_residual(mk(x[:n]), basis, CFG["w_scale"] * x[n:].reshape(2, CFG["nfeat"]))
        cma_fit(run, make, n + nw, np.ones(n + nw), seed * 100 + j, cap, stats)
        if run.hit:
            stats["hit_start"] = j % len(starts)
    _cycle(run, starts, one)
    stats["basis_obj"] = basis
    return basis


# ---------------- arm A (logged replica of e1_search.arm_A, grow, execution path) ----------------
_AM = {}


def load_A(lib, seed):
    if seed not in _AM:
        import torch
        import e1_search as S  # noqa: F401
        import inv4 as I4
        torch.set_num_threads(1)
        M = pickle.load(open(ROOT / f"var/e1/models/dev3/A-s{seed}.pkl", "rb"))
        net = I4.make_net(lib.n); net.load_state_dict(M["net_sd"]); net.eval(); M["net"] = net; M["D"] = torch.tensor(M["N"](lib.P.desc))
        _AM[seed] = M
    return _AM[seed]


def arm_A(run, lib, seed, sims_cap, valid_out):
    import torch
    import e1_search as S
    M = load_A(lib, seed); want = dict(zip(E.KEYS, run.k)); P = lib.P
    g = torch.Generator().manual_seed(random.Random(seed).randrange(1 << 30)); grown = []; tried = set(); used0 = run.sims
    while run.left() > 0 and run.sims - used0 < sims_cap and run.hit is None:
        C_ = [c for c in S.a_propose(M, lib, want, grown, S.SAMPLES, g) if c not in tried][:S.CFG["a_pool"]]
        if not C_:
            break
        X, laws, depths = [], [], []
        for c in C_:
            i, a, j, b, o, s = c
            if i < lib.n:
                L = E.C.compose(P, i, a, j, b, o, s); X.append(E.C.features(P, (i, a, j, b, o, s))); depths.append(1)
            else:
                gr = grown[i - lib.n]; L = E.compose_law(gr["law"], a, P.laws[j], b, o, s); X.append(S.feat2(gr["law"], gr["d"], P.laws[j], P.desc[j], a, b, o, s)); depths.append(gr["depth"] + 1)
            laws.append(L)
        pv, pc = M["rr"].predict(np.array(X, np.float32), want); order = np.argsort(-(pv * pc))
        for kk in order[:S.CFG["a_round"]]:
            if run.left() <= 0 or run.sims - used0 >= sims_cap:
                break
            tried.add(C_[kk]); D, d, st = run.eval(laws[kk], "A")
            if d is not None:
                valid_out.append((D, laws[kk]))
                if run.hit:
                    return
                if depths[kk] < 3:
                    grown.append({"law": laws[kk], "d": d, "depth": depths[kk]})


def nearest_distinct(cands, m):
    out, seen = [], set()
    for D, L in sorted(cands, key=lambda x: x[0]):
        s_ = ser(L)
        if s_ not in seen:
            seen.add(s_); out.append(L)
        if len(out) >= m:
            break
    return out


def arm_mut(run, pool, seed, ops, stats):
    """RENAT mutation search (invent.mutate) from the pool of (D, law), tournament parent selection, n kept at 2."""
    rng = random.Random(seed * 31 + len(ops)); pool = sorted(pool, key=lambda x: x[0])[:CFG["mut_pool"]]
    if not pool:
        stats["mut_pool_empty"] = True; return
    old = list(invent.GEN_OPS1); invent.GEN_OPS1[:] = ops
    try:
        while run.left() > 0 and run.hit is None:
            par = min(rng.sample(pool, min(CFG["tournament"], len(pool))), key=lambda x: x[0])[1]
            ch = invent.mutate(par, rng)
            if int(ch["n"]) != 2:
                continue
            D, d, st = run.eval(ch, "mut")
            if d is not None:
                pool.append((D, ch))
    finally:
        invent.GEN_OPS1[:] = old


# ---------------- near-miss starts from the training archive (0 sims) ----------------
class StartArchive:
    def __init__(self, lib):
        self.lib = lib; D, ref = [], []
        for n, line in enumerate(open(ROOT / "var/e1/data.jsonl")):
            r = json.loads(line)
            for t, d in enumerate(r["d"]):
                D.append(d); ref.append((n, t))
        self.D = np.array(D); self.ref = ref; self.rows = None

    def starts(self, k, m):
        h = hinge_vec(self.D, k); order = np.argsort(h, kind="stable")
        if self.rows is None:
            self.rows = [json.loads(l) for l in open(ROOT / "var/e1/data.jsonl")]
        out, seen = [], set()
        for idx in order:
            n, t = self.ref[idx]; s = self.rows[n]["s"][: t + 1]
            L = E.build_chain(self.lib, [tuple(x) for x in s])[-1]; key = ser(L)
            if key in seen:
                continue
            seen.add(key); out.append((float(h[idx]), L))
            if len(out) >= m:
                break
        return out


# ---------------- verification (same for every arm's hit; counted separately) ----------------
def verify(law, k, seed):
    rng = random.Random(seed); keep = 0; sims = 0; v0 = np.array([c for c, _ in consts(law)])
    for _ in range(CFG["perturb_n"]):
        v = v0 * (1 + CFG["perturb_rel"] * np.array([rng.choice([-1, 1]) for _ in v0]))
        st, d = E.execute(set_consts(law, v)); sims += 1
        keep += d is not None and D_of(d, k) == 0.0
    return {"perturb_keep_6of6": keep / CFG["perturb_n"], "verify_sims": sims}


# ---------------- distillation (R) ----------------
LIB_V3 = [("1", ("c", 1.0)), ("x0", ("var", 0)), ("x1", ("var", 1)), ("u", ("u",)),
          ("x0*x1", ("mul", ("var", 0), ("var", 1))), ("x0*u", ("mul", ("var", 0), ("u",))), ("x1*u", ("mul", ("var", 1), ("u",))),
          ("sq x0", ("sq", ("var", 0))), ("sq x1", ("sq", ("var", 1))), ("sq u", ("sq", ("u",))),
          ("tanh x0", ("tanh", ("var", 0))), ("tanh x1", ("tanh", ("var", 1))), ("tanh u", ("tanh", ("u",))),
          ("sin x0", ("sin", ("var", 0))), ("sin x1", ("sin", ("var", 1))), ("sin u", ("sin", ("u",))),
          ("abs x0", ("abs", ("var", 0))), ("abs x1", ("abs", ("var", 1))),
          ("sign x0", ("sign", ("var", 0))), ("sign x1", ("sign", ("var", 1))),
          ("frac x0", ("frac", ("var", 0))), ("frac x1", ("frac", ("var", 1))),
          ("max x0 x1", ("max", ("var", 0), ("var", 1))), ("min x0 x1", ("min", ("var", 0), ("var", 1)))]


def visited_states(law):
    t = np.arange(invent.N) * invent.DT; X = []
    for dr in invent.DRIVES.values():
        u = dr(t); s = np.full(law["n"], 0.1) + 0.01 * np.arange(law["n"])
        with np.errstate(all="ignore"):
            for j in range(invent.N):
                s = s + invent.DT * law["scale"] * np.array([invent.ev(f, s, u[j]) for f in law["f"]], float)
                if j % CFG["state_stride"] == 0:
                    X.append((s[0], s[1], u[j]))
    return np.array(X)


def _sindy(Th, Y, lam, seed):
    req = {"Theta": Th.tolist(), "Y": Y.tolist(), "threshold": lam, "alpha": CFG["distill_alpha"], "n_models": CFG["distill_models"], "seed": seed}
    p = subprocess.run([str(DISTILL_PY), str(Path(__file__).resolve().parent / "p2_distill.py")], input=json.dumps(req),
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError("distiller failed (PySINDy not importable in the isolated venv?): " + p.stderr[-800:])
    return json.loads(p.stdout)


def distill(law_R, basis, _unused, k, seed):
    """g_i on visited states -> PySINDy STLSQ over LIB_V3 (+ E-SINDy bagging inclusion). Threshold rule (PREREG §4):
    lambda from CFG["distill_lambdas"] (sparsest first); the first distilled law that re-confirms 6/6 is kept (one
    reconfirm simulation per lambda, counted as distillation simulations). None re-confirms -> distilled_ok False."""
    c0 = time.process_time()
    if not DISTILL_PY.exists():
        raise RuntimeError(f"distiller unavailable: {DISTILL_PY} missing (PySINDy venv). Install is another agent's task.")
    X = visited_states(law_R); S_ = [X[:, 0], X[:, 1]]; u = X[:, 2]; ones = np.ones(len(u))
    Y = np.stack([np.asarray(invent.ev(law_R["f"][i][1][2][1][2], S_, u), float) * ones for i in range(2)], 1)
    Th = np.stack([np.asarray(invent.ev(e, S_, u), float) * ones for _, e in LIB_V3], 1)
    tries = []; keep = None; py_cpu = 0.0
    for lam in CFG["distill_lambdas"]:
        res = _sindy(Th, Y, lam, seed); py_cpu += res["cpu_s"]; coef = np.array(res["coef"]); incl = np.array(res["incl_prob"])
        f = []
        for i, fi in enumerate(law_R["f"]):
            Ei = fi[1][2][1][1]
            terms = [("mul", ("c", float(f"{coef[i, j]:.4g}")), e) for j, (_, e) in enumerate(LIB_V3) if coef[i, j] != 0]
            f.append(("sub", ("mul", fi[1][1], ("tanh", ("add", Ei, badd(terms)) if terms else Ei)), fi[2]))
        LD = {"n": 2, "f": f, "out": law_R["out"], "scale": law_R["scale"]}; jl = json.loads(json.dumps(LD))
        st, d = E.execute(LD); ok = d is not None and D_of(d, k) == 0.0
        tries.append({"lambda": lam, "n_terms": int((coef != 0).sum()), "r2": [round(x, 4) for x in res["r2"]], "reconfirm_stage": st,
                      "reconfirm_D": None if d is None else round(D_of(d, k), 5), "reconfirm_6of6": ok,
                      "grammar_v3": law_task.check_grammar(jl, law_task.ops_for(3)), "depth": max(depth(e) for e in f),
                      "terms": {f"f{i}": {LIB_V3[j][0]: [round(float(coef[i, j]), 5), round(float(incl[i, j]), 3)]
                                          for j in range(len(LIB_V3)) if coef[i, j] != 0 or incl[i, j] > 0} for i in range(2)},
                      "stable_terms(incl>=0.6)": int((incl >= CFG["incl_min"]).sum())})
        if ok:
            keep = {"lambda": lam, "law": ser(LD), "law_json": jl, "verify": verify(LD, k, seed), "complexity": complexity(LD)}
            break
    return {"distilled_ok": keep is not None, "kept": keep, "tries": tries, "reconfirm_sims": len(tries), "state_sample_python_sims": 1,
            "distill_cpu_s": round(time.process_time() - c0, 3), "pysindy_cpu_s": round(py_cpu, 3), "pysindy": res["pysindy"],
            "library": "v3", "library_size": len(LIB_V3), "residual_r2_note": "r2 = fit of g_theta by the sparse library on visited states"}


# ---------------- driver ----------------
def run_one(arm, k, seed, lib, SA, budget, allow_missing_distiller):
    run = Run(k, budget); stats = {"gens": 0, "restarts": 0}; extra = {}
    starts = []
    if arm in ("K", "R", "Rrand"):
        st_ = SA.starts(k, CFG["starts"]); starts = [L for _, L in st_]; extra["start_D"] = [round(D, 4) for D, _ in st_]
    if arm == "K":
        arm_K(run, starts, seed, stats)
    elif arm in ("R", "Rrand"):
        arm_R(run, starts, seed, stats, random_terms=arm == "Rrand")
    elif arm == "A+":
        arm_A(run, lib, seed, budget, [])
    else:
        valid = []; arm_A(run, lib, seed, round(budget * CFG["a_phase"] / CFG["budget"]), valid); extra["a_phase_sims"] = run.sims
        if run.hit is None:
            if arm == "A+K":
                arm_K(run, nearest_distinct(valid, CFG["starts"]), seed, stats)
            elif arm in ("A(v4)", "A(v3m)"):
                arm_mut(run, valid, seed, law_task.ops_for(4 if arm == "A(v4)" else 3), stats)
    # the budget left over (a phase ended early, e.g. CMA stop) is not spent elsewhere; it is logged
    row = {"combo": list(k), "arm": arm, "seed": seed, "budget": budget, "hit": run.hit is not None, "sims": run.sims,
           "sims_to_hit": run.hit["sim"] if run.hit else None, "wall_s": round(time.time() - run.t0, 3),
           "cpu_s": round(time.process_time() - run.c0, 3), "opt": {kk: v for kk, v in stats.items() if kk != "basis_obj"}, **extra}
    b = run.hit or run.best
    if b:
        L = b["law"]; jl = json.loads(json.dumps(L))
        row.update({"best_law": ser(L), "best_law_json": jl, "best_desc": [round(x, 6) for x in b["desc"]], "best_D": round(D_of(b["desc"], k), 6),
                    "best_margin": round(er_margin(b["desc"], k), 6), "best_signed": {a: round(v, 5) for a, v in er_signed(b["desc"], k).items()},
                    "best_sim": b["sim"], "best_via": b["via"], "complexity": complexity(L), "ops": ops_used(L),
                    "grammar": {"v2": law_task.check_grammar(jl) is None, "v3": law_task.check_grammar(jl, law_task.ops_for(3)) is None,
                                "v4": law_task.check_grammar(jl, law_task.ops_for(4)) is None}})
    if run.hit:
        row["verify"] = verify(run.hit["law"], k, seed)
        if arm == "R":
            try:
                row["distill"] = distill(run.hit["law"], stats.get("basis_obj"), None, k, seed)
            except RuntimeError as e:
                if not allow_missing_distiller:
                    raise
                row["distill"] = {"error": str(e)}
    return row, (np.array(run.stream, np.float32), np.array(run.tstamp, np.float32))


def main_run(a):
    tag_dir = OUT / a.tag; tag_dir.mkdir(parents=True, exist_ok=True); (tag_dir / "streams").mkdir(exist_ok=True)
    rows_p = tag_dir / "rows.jsonl"; done = set()
    if rows_p.exists():
        for line in open(rows_p):
            r = json.loads(line); done.add((tuple(r["combo"]), r["arm"], r["seed"]))
    T = load_targets()[: a.targets] if a.targets else load_targets()
    arms = a.arms.split(","); seeds = [int(s) for s in a.seeds.split(",")]
    for arm in arms:
        assert arm in ARMS6 + ["A(v3m)"], arm
    if "R" in arms and not a.allow_missing_distiller and not DISTILL_PY.exists():
        sys.exit(f"R arm needs the PySINDy venv at {DISTILL_PY}; stop (or --allow-missing-distiller for a dry run)")
    ts = time.time(); lib = E.Lib(); SA = StartArchive(lib); SA.rows = [json.loads(l) for l in open(ROOT / "var/e1/data.jsonl")]
    if any(x.startswith("A") for x in arms):
        for sd in seeds:
            load_A(lib, sd)
    meta = {"setup_s_outside_runs(lib, start archive, A models)": round(time.time() - ts, 2),"cfg": CFG, "arms": arms, "seeds": seeds, "targets": len(T), "python": sys.version.split()[0], "pid": os.getpid(),
            "nice": os.nice(0), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import cma
        meta["cma"] = cma.__version__
    except Exception:  # noqa: BLE001
        pass
    (tag_dir / f"meta-{int(time.time())}.json").write_text(json.dumps(meta, indent=1))
    with open(rows_p, "a") as f:
        for k in T:
            for seed in seeds:
                for arm in arms:
                    if (k, arm, seed) in done:
                        continue
                    row, stream = run_one(arm, k, seed, lib, SA, a.budget, a.allow_missing_distiller)
                    name = hashlib.sha1(f"{k}|{arm}|{seed}".encode()).hexdigest()[:12]
                    np.savez_compressed(tag_dir / "streams" / f"{name}.npz", D=stream[0], t=stream[1], combo=np.array(k), arm=arm, seed=seed)
                    row["stream"] = f"streams/{name}.npz"; f.write(json.dumps(row) + "\n"); f.flush()
                    print(json.dumps({kk: row.get(kk) for kk in ("arm", "seed", "hit", "sims", "sims_to_hit", "best_D", "wall_s")}), flush=True)


def distill_selftest():
    """Pipeline check of the R distillation path (not a result): a near-miss start law + a random residual -> PySINDy."""
    lib = E.Lib(); SA = StartArchive(lib); k = load_targets()[0]; rng = random.Random(0)
    L0 = SA.starts(k, 1)[0][1]; basis = r_basis(rng, CFG["nfeat"]); w = np.array([[rng.gauss(0, 0.5) for _ in basis] for _ in range(2)])
    LR = with_residual(L0, basis, w); t0 = time.time(); out = distill(LR, basis, None, k, 0)
    print(json.dumps({"selftest": "distill", "wall_s": round(time.time() - t0, 2), "tries": [{kk: t[kk] for kk in ("lambda", "n_terms", "r2",
                      "reconfirm_stage", "reconfirm_D", "grammar_v3", "depth", "stable_terms(incl>=0.6)")} for t in out["tries"]],
                      **{kk: out[kk] for kk in ("distill_cpu_s", "pysindy_cpu_s", "pysindy")}}))


def lookup():
    """Lookup baseline (0 search sims) for the exploratory targets, with archive build cost, storage, reuse count."""
    T = load_targets(); probe = Counter(); data = Counter()
    for line in open(ROOT / "var/e1/probe.jsonl"):
        probe[tuple(json.loads(line)["k"])] += 1
    for line in open(ROOT / "var/e1/data.jsonl"):
        for kk in json.loads(line)["k"]:
            data[tuple(kk)] += 1
    st = json.load(open(ROOT / "var/e1/probe-stats.json")) if (ROOT / "var/e1/probe-stats.json").exists() else {}
    res = {"targets": len(T), "probe_archive_hits": sum(probe[k] > 0 for k in T), "data_archive_hits": sum(data[k] > 0 for k in T),
           "probe_build_sims": 600000, "probe_build_s_recorded": st.get("seconds"), "probe_bytes": (ROOT / "var/e1/probe.jsonl").stat().st_size,
           "data_build_sims_approx": 400000, "data_bytes": (ROOT / "var/e1/data.jsonl").stat().st_size,
           "probe_reuse_target_evaluations": {"E1 seal (sets)": 225, "E1 dev_new": 105, "E1 final": 114, "EVAL-RESTRUCTURE": 263,
                                              "INT-3 pool (indirect)": None, "P2 stage-1 lookup": len(T)},
           "note": "dev_new combos were selected from the probe (>=2 observations), so probe lookup is 100% by construction"}
    n_reuse = sum(v for v in res["probe_reuse_target_evaluations"].values() if v)
    res["probe_amortised_sims_per_target_evaluation"] = round(600000 / n_reuse, 1)
    (OUT / "lookup.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--tag"); ap.add_argument("--arms", default=",".join(ARMS6))
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--budget", type=int, default=CFG["budget"]); ap.add_argument("--targets", type=int, default=0)
    ap.add_argument("--allow-missing-distiller", action="store_true"); a = ap.parse_args()
    {"targets": make_targets, "lookup": lookup, "distill-selftest": distill_selftest}.get(a.cmd, lambda: main_run(a))()
