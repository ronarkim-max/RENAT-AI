"""INV-P / I1 harness (research/genesis/inv-2026-12-18/PREREG-INVP.md). One file: T_train, box targets, starts,
K with an inserted operator, invention fit (outer CMA over phi), raw-reuse control, selection/freeze, REUSE on S_ext.

  python scripts/laws/i1.py ttrain                         build var/inv/ttrain.json (new salt, training-combo anchors)
  nice -n 19 python scripts/laws/i1.py fit --family PL8 --fit-seed 0        outer CMA (resumable per generation)
  nice -n 19 python scripts/laws/i1.py raw                                  C4 raw-hit archive (resumable)
  nice -n 19 python scripts/laws/i1.py select                               val-shard selection rows (resumable)
  python scripts/laws/i1.py freeze                                          ops.jsonl create/freeze rows + frozen copy
  nice -n 19 python scripts/laws/i1.py reuse --set sext --arms B0,B1,C1,C2,C4 --seeds 0,1,2,3,4   (S_ext opening)
  nice -n 19 python scripts/laws/i1.py reuse --set sext --arms C3 --v5 --seeds 0..9                (v5 binary process)
  nice -n 19 python scripts/laws/i1.py reuse --set pilot ...                                       (T_train pilot shard)

Guards: never reads var/p2/sealed/p2-sets.json (S_new / S_inv); reads var/p2/sealed/s-ext-v1.json only inside
open_sext() after the frozen-head assert and sha256 check; guarded files' sha256 are compared before/after fit runs.
"""
import argparse
import builtins
import hashlib
import itertools
import json
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_stage1 as P  # noqa: E402  (installs a guard; replaced below)
from p2_stage1 import E, CFG, consts, set_consts, param_map, hinge_vec, D_of, _cycle  # noqa: E402
import p2_ext as X  # noqa: E402
import i1_phi as F  # noqa: E402
import inv_log  # noqa: E402
from genesis import invent, law_task  # noqa: E402

ROOT = E.ROOT
OUT = Path(os.environ.get("INV_OUT", str(ROOT / "var/inv")))  # INV_OUT only for smoke tests
SEXT = ROOT / "var/p2/sealed/s-ext-v1.json"
SEXT_SHA = "a99cd226fbbf811cb48737d3bbab232041f2bc098a3f628f64dec39a62ea60b6"
SEXT_TARGETS_SHA = "c693e6dc6afcc3dd61b8061ae219f76e634ab797ae2ade124f80e05da655fa5d"
V5_BIN = ROOT / "var/inv/bin/renat-v5-ef3cbe8"
V5_SHA = "bc9a57fa1eea09b2e8d2e5c87eecaa07c313df131b793dbd75fdd628dd0eed9a"
LEGACY_SHA = "24dd54d47644fe9f8cc26351439a7f59eca29e34d8470d54931a13a1c5fd3b35"
TT_SALT = "I1-TTRAIN-2026-12-18"
DEV_SALT = "I1-DEVBOX-2026-12-18"  # dev box targets on the 48 P2-S1 exploratory anchors (dev only; never S_ext anchors)
CFG_I1 = {"reuse_budget": 300, "inner_budget": 60, "fit_evals": 150, "fit_popsize": 10, "fit_sigma0": 0.5, "fit_bounds": [-2.0, 2.0],
          "n_fit": 30, "n_val": 10, "n_pilot": 10, "val_seeds": [0, 1, 2], "n_rand": 20, "x3_budget": 30, "x4_draws": 5,
          "rand_seed_base": 20261218, "x4_seed": 777, "perturb": [0.005, 0.01, 0.02], "starts": 3}
ARMS = ["B0", "B1", "C1", "C2", "C3", "C4"]
GUARDED = ["scripts/laws/p2_ext.py", "scripts/laws/p2_sets.py", "scripts/laws/invp_score.py", "scripts/laws/eval_restructure.py",
           "genesis/law_task.py", "genesis/invent.py", "rust/renat-core/target/release/renat"]

# ---------------- sealed-set guard ----------------
_open0 = P._open
_allow = {"sext": False}


def _guard(file, *a, **k):
    f = str(file).replace("\\", "/")
    if "p2/sealed" in f:
        if not (_allow["sext"] and f.endswith("p2/sealed/s-ext-v1.json")):
            raise PermissionError(f"INV-P guard: sealed read refused: {file}")
    return _open0(file, *a, **k)


builtins.open = _guard


CPU_CAP_H = 10.0  # PREREG §8: total CPU-h (Python + Rust child, all INV-P processes incl. step A) -> stop and report
CPU_LOG = OUT / "cpu.jsonl"
INVENTION_CAP_H = 7.6  # PREREG §8: fits / raw / selection stop at a generation (row) boundary beyond this cumulative CPU
CPU_PRE_S = 0.0  # CPU spent before heartbeats existed (step A rows), set from var/inv/cpu-pre.json when present


def beat(tag):
    pid, rc = rust_cpu()
    with _open0(CPU_LOG, "a") as f:
        f.write(json.dumps({"pid": os.getpid(), "tag": tag, "py": round(time.process_time(), 3), "rust_pid": pid, "rust": rc, "t": time.time()}) + "\n")


def cpu_total_h():
    pre = json.loads(_open0(OUT / "cpu-pre.json").read())["cpu_s"] if (OUT / "cpu-pre.json").exists() else CPU_PRE_S
    last = {}; rust = {}
    if CPU_LOG.exists():
        for l in _open0(CPU_LOG):
            r = json.loads(l); last[r["pid"]] = max(last.get(r["pid"], 0), r["py"])
            if r["rust_pid"] is not None and r["rust"] is not None:
                rust[r["rust_pid"]] = max(rust.get(r["rust_pid"], 0), r["rust"])
    return (pre + sum(last.values()) + sum(rust.values())) / 3600


def cap_check(tag):
    beat(tag); tot = cpu_total_h()
    if tot > CPU_CAP_H:
        (OUT / "STOPPED-CPU-CAP.json").write_text(json.dumps({"cpu_h": tot, "tag": tag, "t": time.strftime("%Y-%m-%d %H:%M:%S")}))
        sys.exit(f"CPU cap {CPU_CAP_H} h exceeded ({tot:.2f} h): stop and report")
    return tot


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def guarded_hashes():
    return {g: sha_file(ROOT / g) for g in GUARDED}


# ---------------- box targets ----------------
def box_D(desc, t):
    """continuous error = 6-category hinge (P2-S1 D_of) + interval hinge of the box constraints."""
    d = np.asarray(desc, float); h = D_of(d, t["anchor"])
    for dim, (lo, hi) in t["box"].items():
        x = d[int(dim)]
        if lo is not None and x < lo:
            h += lo - x
        if hi is not None and x > hi:
            h += x - hi
    return float(h)


def box_hit(desc, t):
    d = np.asarray(desc, float)
    return D_of(d, t["anchor"]) == 0.0 and X.inside(d, {int(k): v for k, v in t["box"].items()})


def box_hinge_mat(D, t):
    h = hinge_vec(D, t["anchor"])
    for dim, (lo, hi) in t["box"].items():
        x = D[:, int(dim)]
        if lo is not None:
            h = h + np.maximum(0, lo - x)
        if hi is not None:
            h = h + np.maximum(0, x - hi)
    return h


def norm_target(t):
    out = {"anchor": tuple(t["anchor"]), "box": {str(k): (v[0], v[1]) for k, v in t["box"].items()}}
    if t.get("r_excl") is not None:
        out["r_excl"] = float(t["r_excl"])
    return out


def tkey(t):
    return hashlib.sha256(json.dumps([list(t["anchor"]), sorted(t["box"].items())], sort_keys=True).encode()).hexdigest()[:16]


# ---------------- T_train (new salt, training-combination anchors) ----------------
def h(*parts):
    return hashlib.sha256((TT_SALT + "|" + "|".join(parts)).encode()).hexdigest()


def ttrain_anchors():
    tc = {tuple(k) for k in json.load(open(ROOT / "var/int1/data/train_combos.json"))}
    sets = json.load(open(ROOT / "var/e1/sets.json")); used = {tuple(k) for n in sets for k in sets[n]}
    p2s1 = {tuple(k) for k in json.load(open(ROOT / "var/p2/stage1/targets.json"))["targets"]}
    ex = E.exclusions(); out = []
    for k in sorted(tc):
        assert k not in used and k not in p2s1, "training anchor overlaps an E1 set"
        if E.is_excluded(dict(zip(E.KEYS, k)), ex):
            raise AssertionError("training anchor overlaps an exclusion / is_eval")
        out.append(k)
    return out


def boxes(lib, A, salt):
    """p2_ext box rule with another salt: one witnessed box per anchor, anchors ordered by sha256(salt|anchor)."""
    hh = lambda *p: hashlib.sha256((salt + "|" + "|".join(p)).encode()).hexdigest()  # noqa: E731
    W, sims = X.witnesses(lib, A); C = X.cuts(A, W); T = []
    for k in sorted(A, key=lambda k: hh(*k)):
        cands = []
        for lin_bit in ("clean", "rich"):
            for pair in itertools.combinations(sorted(X.IVAL), 2):
                for halves in itertools.product(("lower", "upper"), repeat=2):
                    con = X.box_of(k, lin_bit, pair, halves, C); nw = sum(X.inside(d, con) for d in W[k])
                    if nw:
                        cands.append((hh(*k, lin_bit, *pair, *halves), lin_bit, pair, halves, nw))
        if cands:
            _, lin_bit, pair, halves, nw = min(cands)
            T.append({"anchor": list(k), "lin": lin_bit, "pair": list(pair), "halves": list(halves),
                      "box": {str(d): v for d, v in X.box_of(k, lin_bit, pair, halves, C).items()}, "witnesses_inside": nw})
    return T, C, sims


def make_devbox():
    """Dev proxy of S_ext difficulty: the 48 P2-S1 exploratory dev_new anchors (excluded from S_ext anchors by rule)."""
    lib = E.Lib(); A = sorted(tuple(k) for k in json.load(open(ROOT / "var/p2/stage1/targets.json"))["targets"])
    T, C, sims = boxes(lib, A, DEV_SALT); S = Starts(lib)
    for t in T:
        st, _ = S.get(norm_target(t)); t["start_minD"] = st[0]["D"]
    out = {"salt": DEV_SALT, "cuts": C, "targets": T, "witness_sims": sims}
    blob = json.dumps(out, sort_keys=True, separators=(",", ":")); OUT.mkdir(parents=True, exist_ok=True); (OUT / "devbox.json").write_text(blob)
    print(json.dumps({"n": len(T), "witness_sims": sims, "sha256": hashlib.sha256(blob.encode()).hexdigest()}))


def make_ttrain():
    """Training-region box targets. Start difficulty matched to the dev proxy (PREREG §5.1): target i excludes archive
    entries with box hinge < r_i, r_i = devbox start-minD empirical quantile at u_i = sha256(salt|anchor|r)/2^256."""
    lib = E.Lib(); A = ttrain_anchors(); W, sims = X.witnesses(lib, A); C = X.cuts(A, W)
    radii = sorted(t["start_minD"] for t in json.load(open(OUT / "devbox.json"))["targets"])
    order = sorted(A, key=lambda k: h(*k)); T = []
    for k in order:
        cands = []
        for lin_bit in ("clean", "rich"):
            for pair in itertools.combinations(sorted(X.IVAL), 2):
                for halves in itertools.product(("lower", "upper"), repeat=2):
                    con = X.box_of(k, lin_bit, pair, halves, C); nw = sum(X.inside(d, con) for d in W[k])
                    if nw:
                        cands.append((h(*k, lin_bit, *pair, *halves), lin_bit, pair, halves, nw))
        if cands:
            _, lin_bit, pair, halves, nw = min(cands)
            u = int(h(*k, "r"), 16) / 2 ** 256
            T.append({"anchor": list(k), "lin": lin_bit, "pair": list(pair), "halves": list(halves),
                      "box": {str(d): v for d, v in X.box_of(k, lin_bit, pair, halves, C).items()}, "witnesses_inside": nw,
                      "r_excl": radii[min(len(radii) - 1, int(u * len(radii)))]})
    n1, n2, n3 = CFG_I1["n_fit"], CFG_I1["n_val"], CFG_I1["n_pilot"]
    assert len(T) >= n1 + n2 + n3, len(T)
    out = {"salt": TT_SALT, "cuts": C, "fit": T[:n1], "val": T[n1:n1 + n2], "pilot": T[n1 + n2:n1 + n2 + n3], "spare": T[n1 + n2 + n3:],
           "witness_sims": sims, "anchors": len(A), "anchors_with_target": len(T)}
    blob = json.dumps(out, sort_keys=True, separators=(",", ":")); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ttrain.json").write_text(blob)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in out.items() if k != "cuts"} | {"sha256": hashlib.sha256(blob.encode()).hexdigest()}))


def load_ttrain(part):
    if part == "devbox":
        return [norm_target(t) for t in json.load(open(OUT / "devbox.json"))["targets"]]
    return [norm_target(t) for t in json.load(open(OUT / "ttrain.json"))[part]]


def ttrain_sha():
    return sha_file(OUT / "ttrain.json")


# ---------------- starts: nearest box hinge in the E1 training archive, anchor region excluded ----------------
class Starts:
    def __init__(self, lib, extra=None):
        self.lib = lib; D, ref = [], []
        self.rows = [json.loads(l) for l in open(ROOT / "var/e1/data.jsonl")]
        for n, r in enumerate(self.rows):
            for t, d in enumerate(r["d"]):
                D.append(d); ref.append(("a", n, t))
        self.extra = []
        for L, d in (extra or []):
            D.append(d); ref.append(("x", len(self.extra), 0)); self.extra.append(L)
        self.D = np.array(D); self.ref = ref; self.cache = {}

    def get(self, t, m=CFG_I1["starts"]):
        key = tkey(t)
        if key in self.cache:
            return self.cache[key]
        hb = box_hinge_mat(self.D, t); region = hinge_vec(self.D, t["anchor"]) == 0.0
        if t.get("r_excl"):
            region = region | (hb < t["r_excl"])
        hb = np.where(region, np.inf, hb); order = np.argsort(hb, kind="stable"); out, seen = [], set()
        for idx in order:
            src, n, s = self.ref[idx]
            L = E.build_chain(self.lib, [tuple(x) for x in self.rows[n]["s"][: s + 1]])[-1] if src == "a" else self.extra[n]
            kk = json.dumps(L)
            if kk in seen:
                continue
            seen.add(kk); out.append({"D": float(hb[idx]), "law": L, "src": src})
            if len(out) >= m:
                break
        self.cache[key] = (out, int(region.sum()))
        return self.cache[key]


# ---------------- one search run on a box target ----------------
class BoxRun:
    def __init__(self, t, budget):
        self.t = t; self.budget = budget; self.sims = 0; self.best = None; self.hit = None; self.stream = []; self.cur = None
        self.t0 = time.time(); self.c0 = time.process_time()

    def left(self):
        return self.budget - self.sims

    def eval(self, law, tag=""):
        st, d = E.execute(law); self.sims += 1
        D = CFG["invalid_D"] if d is None else box_D(d, self.t)
        self.stream.append(D)
        rec = {"D": D, "sim": self.sims, "via": tag, "cur": self.cur}
        if d is not None and (self.best is None or D < self.best["D"]):
            self.best = rec | {"desc": d.tolist()}
        if d is not None and self.hit is None and box_hit(d, self.t):
            self.hit = rec | {"desc": d.tolist(), "wall": time.time() - self.t0}
        return D, d, st


def op_maker(run, L0, spec):
    """x -> law. Base constants as P2-S1 K (param_map scaling/bounds); spec None = K (B0/C4); else + n gates (one per f_i)."""
    if spec is not None and spec["family"] == "H":
        assert str(invent._RUST) == str(V5_BIN), "H ops (plog/pdiv) need the pinned v5 binary (--v5)"
    v0, sc, lo, hi = param_map(L0); n = len(v0); ng = 0 if spec is None else L0["n"]

    def mk(x):
        x = np.asarray(x, float); vals = np.clip(v0 + sc * x[:n], lo, hi)
        g = np.clip(F.GATE_SCALE * x[n:n + ng], *F.GATE_BOUNDS) if ng else np.zeros(0)
        run.cur = {"vals": vals.tolist(), "gates": g.tolist(), "L0": L0}
        base = set_consts(L0, vals)
        return base if spec is None else F.wrap(base, spec, g)
    return mk, n + ng


def build_law(cur, spec):
    base = set_consts(cur["L0"], cur["vals"])
    return base if spec is None else F.wrap(base, spec, cur["gates"])


def search(run, starts, spec, seed, stats, seed_base=None):
    """K (P2-S1 arm_K cycling: 3 starts, then restarts) with optional operator; CMA seed = seed*100 + j as in K."""
    sb = seed * 100 if seed_base is None else seed_base

    def one(j, L0, cap):
        mk, dim = op_maker(run, L0, spec); P.cma_fit(run, mk, dim, np.ones(dim), sb + j, cap, stats)
    _cycle(run, [s["law"] for s in starts], one)


def perturb_check(t, cur, spec, rel, rng, n=4, op_too=False):
    """+-rel sign-random perturbation of base constants and gates (operator frozen); op_too: also phi coefficients."""
    keep = 0; sims = 0; vals = np.array(cur["vals"]); g = np.array(cur["gates"])
    for _ in range(n):
        v = vals * (1 + rel * np.array([rng.choice([-1, 1]) for _ in vals]))
        gg = g * (1 + rel * np.array([rng.choice([-1, 1]) for _ in g])) if len(g) else g
        sp = spec
        if op_too and spec is not None and spec["family"] in F.FAMILIES:
            th = np.array(spec["theta"]) * (1 + rel * np.array([rng.choice([-1, 1]) for _ in spec["theta"]]))
            sp = {"family": spec["family"], "theta": th.tolist()}
        law = build_law({"L0": cur["L0"], "vals": v, "gates": gg}, sp)
        st, d = E.execute(law); sims += 1; keep += d is not None and box_hit(d, t)
    return keep, sims


def robust(t, cur, spec, seed, profile=True):
    out = {}; sims = 0
    for rel in (CFG_I1["perturb"] if profile else [0.01]):
        rng = random.Random(seed) if rel == 0.01 else random.Random(seed * 1000 + int(rel * 1e4))
        k, s = perturb_check(t, cur, spec, rel, rng); out[str(rel)] = k; sims += s
    if profile and spec is not None and spec["family"] in F.FAMILIES:
        k, s = perturb_check(t, cur, spec, 0.01, random.Random(seed * 7 + 3), op_too=True); out["0.01+op"] = k; sims += s
    return {"keep_of_4": out, "robust_1pct": out["0.01"] == 4, "verify_sims": sims}


def law_meta(cur, spec):
    L = build_law(cur, spec); jl = json.loads(json.dumps(L))
    return {"base_law": json.loads(json.dumps(set_consts(cur["L0"], cur["vals"]))), "gates": [round(x, 8) for x in cur["gates"]],
            "nodes": sum(P.size(e) for e in L["f"]) + P.size(L["out"]), "depth": max(P.depth(e) for e in list(L["f"]) + [L["out"]]),
            "grammar_v3": law_task.check_grammar(jl, law_task.ops_for(3)) is None}


# ---------------- inner evaluation of an operator on a target set (fit / selection) ----------------
def inner_eval(spec, targets, starts, seed, budget, stats_out=None):
    """Fit / selection objective (PREREG §5.2): f = mean_g c_g, c_g = 0 robust; 0.5*(4 - keep)/4 raw hit with keep of 4
    at +-1%; 0.5 + 0.5*min(best D, 1) miss. Lower is better. Common random numbers: CMA seeds depend on (seed, target)."""
    R = raw = 0; Dsum = 0.0; sims = vs = 0; c = []
    for i, t in enumerate(targets):
        st, _ = starts.get(t); run = BoxRun(t, budget); stats = {"gens": 0, "restarts": 0}
        search(run, st, spec, 0, stats, seed_base=seed * 100000 + i * 100)
        sims += run.sims
        if run.hit:
            raw += 1; rb = robust(t, run.hit["cur"], spec, seed, profile=False); vs += rb["verify_sims"]; k = rb["keep_of_4"]["0.01"]
            R += rb["robust_1pct"]; c.append(0.5 * (4 - k) / 4)
        else:
            dm = min(run.best["D"] if run.best else 1.0, 1.0); Dsum += dm; c.append(0.5 + 0.5 * dm)
    return {"f": float(np.mean(c)), "robust": R, "raw": raw, "Dsum_miss": round(Dsum, 5), "search_sims": sims, "verify_sims": vs}


def spec_of(family, x):
    return {"family": family, "theta": [float(v) for v in x]}


def fit(a):
    """Outer CMA-ES over theta (PREREG §5.2). Resumable: es pickled after every generation."""
    import cma
    fam = a.family; d = OUT / "fit"; d.mkdir(parents=True, exist_ok=True); tag = f"{fam}-s{a.fit_seed}"
    log_p = d / f"{tag}.jsonl"; pk = d / f"{tag}.es.pkl"; g0 = guarded_hashes()
    lib = E.Lib(); S = Starts(lib); T = load_ttrain("fit")
    if pk.exists():
        es, nev = pickle.load(open(pk, "rb"))
    else:
        x0 = [0.0, 1.0] + [0.0] * (F.FAMILIES[fam] - 2)
        es = cma.CMAEvolutionStrategy(x0, CFG_I1["fit_sigma0"], {"seed": 1000 + a.fit_seed, "verbose": -9, "bounds": CFG_I1["fit_bounds"], "popsize": CFG_I1["fit_popsize"]})
        nev = 0
        (d / f"{tag}.meta.json").write_text(json.dumps({"cfg": CFG_I1, "family": fam, "fit_seed": a.fit_seed, "ttrain_sha256": ttrain_sha(),
                                                         "guarded": g0, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()}, indent=1))
    max_ev = a.max_evals or CFG_I1["fit_evals"]; trunc = False
    while nev < max_ev:
        if cpu_total_h() >= INVENTION_CAP_H:
            trunc = True; break
        Xs = es.ask(); fs = []
        for x in Xs:
            cap_check(f"fit:{tag}"); c0 = time.process_time(); t0 = time.time(); r = inner_eval(spec_of(fam, x), T, S, 0, CFG_I1["inner_budget"])
            nev += 1; fs.append(r["f"])
            with open(log_p, "a") as f:
                f.write(json.dumps({"ev": nev, "theta": [float(v) for v in x], **r, "cpu_py_s": round(time.process_time() - c0, 2),
                                    "wall_s": round(time.time() - t0, 2), "loadavg": os.getloadavg()[0]}) + "\n")
        es.tell(Xs, fs); pickle.dump((es, nev), open(pk, "wb"))
        print(json.dumps({"tag": tag, "ev": nev, "best_f": round(min(fs), 4), "cpu_h": round(cpu_total_h(), 3)}), flush=True)
    g1 = guarded_hashes()
    (d / f"{tag}.done.json").write_text(json.dumps({"evals": nev, "truncated_by_invention_cap": trunc, "guarded_unchanged": g0 == g1, "guarded_after": g1, "ended": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    if g0 != g1:
        sys.exit("guarded files changed during the fit: run invalid")


def fit_best(tag):
    rows = [json.loads(l) for l in open(OUT / "fit" / f"{tag}.jsonl")]
    b = min(rows, key=lambda r: (r["f"], r["ev"])); return b


def fit_sims(prefix):
    tot = 0
    for p in (OUT / "fit").glob(f"{prefix}-s*.jsonl"):
        for l in open(p):
            r = json.loads(l); tot += r["search_sims"] + r["verify_sims"]
    return tot


# ---------------- C4 raw reuse: K on the fit targets, every hit law kept verbatim ----------------
def raw(a):
    budget = a.raw_budget or fit_sims("PL8"); d = OUT / (a.raw_dir or "raw"); d.mkdir(parents=True, exist_ok=True); rp = d / "rows.jsonl"
    done = {}; used = 0
    if rp.exists():
        for l in open(rp):
            r = json.loads(l); done[(r["r"], r["t"])] = r; used += r["sims"]
    lib = E.Lib(); S = Starts(lib); T = load_ttrain("fit"); r_ = 0
    print(json.dumps({"raw_budget_sims": budget, "used": used}), flush=True)
    while used < budget and cpu_total_h() < INVENTION_CAP_H:
        for i, t in enumerate(T):
            if (r_, i) in done:
                continue
            if used >= budget or cpu_total_h() >= INVENTION_CAP_H:
                break
            cap_check("raw"); st, _ = S.get(t); run = BoxRun(t, min(CFG_I1["reuse_budget"], budget - used)); stats = {"gens": 0, "restarts": 0}
            search(run, st, None, 0, stats, seed_base=900000 + r_ * 1000 + i * 10); used += run.sims
            row = {"r": r_, "t": i, "sims": run.sims, "hit": run.hit is not None}
            if run.hit:
                row["law"] = json.loads(json.dumps(build_law(run.hit["cur"], None))); row["desc"] = run.hit["desc"]
            with open(rp, "a") as f:
                f.write(json.dumps(row) + "\n")
        r_ += 1
    print(json.dumps({"raw_done_sims": used}), flush=True)


def raw_laws(dirname="raw"):
    out, seen = [], set()
    for l in open(OUT / dirname / "rows.jsonl"):
        r = json.loads(l)
        if r.get("hit"):
            L = P_from_json(r["law"]); k = json.dumps(L)
            if k not in seen:
                seen.add(k); out.append((L, r["desc"]))
    return out


def tupl(x):
    return tuple(tupl(i) for i in x) if isinstance(x, list) else x


def P_from_json(jl):
    return {"n": jl["n"], "f": [tupl(f) for f in jl["f"]], "out": tupl(jl["out"]), "scale": jl["scale"]}


# ---------------- selection on the val shard ----------------
def candidates():
    C = {}
    for fam, arm in (("PL8", "B1"), ("POLY3", "C2")):
        for p in sorted((OUT / "fit").glob(f"{fam}-s*.jsonl")):
            tag = p.stem; b = fit_best(tag); C[f"{arm}:{tag}"] = spec_of(fam, b["theta"])
    C["C3:plog"] = {"family": "H", "name": "plog"}; C["C3:softsign"] = {"family": "H", "name": "softsign"}
    for j, s in enumerate(F.random_specs("PL8", CFG_I1["n_rand"], CFG_I1["rand_seed_base"])):
        C[f"C1:rand{j:02d}"] = s
    return C


def select(a):
    if a.v5:
        use_v5()
    d = OUT / "select"; d.mkdir(parents=True, exist_ok=True); rp = d / ("rows-v5.jsonl" if a.v5 else "rows.jsonl"); done = set()
    for p in d.glob("rows*.jsonl"):
        for l in open(p):
            r = json.loads(l); done.add((r["cand"], r["seed"]))
    lib = E.Lib(); S = Starts(lib); T = load_ttrain("val")
    for name, spec in candidates().items():
        if name.startswith("C3") != bool(a.v5):
            continue
        for sd in CFG_I1["val_seeds"]:
            if (name, sd) in done:
                continue
            cap_check("select"); r = inner_eval(spec, T, S, sd, CFG_I1["inner_budget"])
            with open(rp, "a") as f:
                f.write(json.dumps({"cand": name, "seed": sd, "spec": spec, **r}) + "\n")
            print(json.dumps({"cand": name, "seed": sd, "R": r["robust"], "raw": r["raw"]}), flush=True)


def selection_table():
    agg = {}
    for p in (OUT / "select").glob("rows*.jsonl"):
        for l in open(p):
            r = json.loads(l); a = agg.setdefault(r["cand"], {"robust": 0, "raw": 0, "Dsum": 0.0, "n": 0, "spec": r["spec"]})
            a["robust"] += r["robust"]; a["raw"] += r["raw"]; a["Dsum"] += r["Dsum_miss"]; a["n"] += 1
    return agg


def chosen():
    """Rule (PREREG §5.3): per arm, max val robust, then max raw, then min Dsum, then name order."""
    agg = selection_table(); out = {}
    for arm in ("B1", "C2", "C3"):
        c = sorted([(-v["robust"], -v["raw"], v["Dsum"], k) for k, v in agg.items() if k.startswith(arm + ":")])
        if c:
            out[arm] = {"cand": c[0][3], "spec": agg[c[0][3]]["spec"], "val": agg[c[0][3]]}
    return out, agg


# ---------------- freeze ----------------
def freeze(a):
    prereg = a.prereg_sha; assert prereg, "--prereg-sha required"
    ch, agg = chosen(); log = OUT / "ops.jsonl"; assert not log.exists(), "ops.jsonl exists; freeze once"
    tts = ttrain_sha(); gen = lambda extra: {"script": "scripts/laws/i1.py", "git": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(), **extra}  # noqa: E731
    budget = {"PL8_fit_sims": fit_sims("PL8"), "POLY3_fit_sims": fit_sims("POLY3")}
    nk = {}
    for k, s in [("B1", ch["B1"]["spec"]), ("C2", ch["C2"]["spec"])]:
        nk[k] = F.nearest_known(s)
    for name, spec in candidates().items():
        arm = name.split(":")[0]
        grade = {"B1": "N", "C2": "N", "C1": "N-rand(unfitted)", "C3": "H"}[arm]
        fam = {"PL8": "PL8 knots fixed linspace(-3,3,8), human-chosen", "POLY3": "cubic polynomial, human-chosen",
               "H": "v5 op (rust-newops ef3cbe8, human-added, not merged)"}[spec["family"]]
        expr = "E2 (RUST-NEWOPS §3 proof, human)" if spec["family"] == "H" else "E0 (exact expansion into add/sub/mul/max/sq/c)"
        inv_log.append("create", name, prereg, path=log, grade=grade, expr_grade=expr, family=fam, **{"def": spec}, def_sha256=F.def_sha(spec),
                       generator=gen({"seed": name}), created_on={"ttrain_sha256": tts, "part": "fit" if arm in ("B1", "C2") else None},
                       parents=[], fingerprint=F.fingerprint(spec), mdl_bits=F.mdl_bits(spec),
                       nearest_known=nk.get(arm) if ch.get(arm, {}).get("cand") == name else None,
                       budget=budget.get({"B1": "PL8_fit_sims", "C2": "POLY3_fit_sims"}.get(arm, ""), 0), val=agg.get(name))
    rl = raw_laws()
    inv_log.append("create", "C4:raw", prereg, path=log, grade="C (raw hit laws, verbatim)", expr_grade="E0 (v3 laws)", family="K hit laws on T_train fit",
                   **{"def": {"n_laws": len(rl)}}, def_sha256=hashlib.sha256(json.dumps([json.dumps(L) for L, _ in rl]).encode()).hexdigest(),
                   generator=gen({}), created_on={"ttrain_sha256": tts, "part": "fit"}, parents=[], budget=sum(json.loads(l)["sims"] for l in open(OUT / "raw/rows.jsonl")))
    for arm in ("B1", "C2", "C3"):
        inv_log.append("freeze", ch[arm]["cand"], prereg, path=log, arm=arm, def_sha256=F.def_sha(ch[arm]["spec"]), **{"def": ch[arm]["spec"]})
    inv_log.append("freeze", "C4:raw", prereg, path=log, arm="C4")
    v = inv_log.verify(log, prereg); (OUT / "ops-verify.json").write_text(json.dumps(v, indent=1)); print(json.dumps(v, indent=1))


def frozen_specs(prereg):
    v = inv_log.verify(OUT / "ops.jsonl", prereg); rows = inv_log.read(OUT / "ops.jsonl"); fz = {}
    for r in rows:
        if r["event"] == "freeze" and r.get("arm") in ("B1", "C2", "C3"):
            fz[r["arm"]] = r["def"]
    return fz, v


# ---------------- REUSE ----------------
def open_sext(tag, prereg, expect_head):
    rec_p = OUT / "OPENED-S_ext.json"
    v = inv_log.verify(OUT / "ops.jsonl", prereg)
    assert v["head"] == expect_head, f"frozen head mismatch {v['head']} != {expect_head}"
    if rec_p.exists():
        rec = json.loads(rec_p.read_text())
        if rec["tag"] != tag:
            sys.exit(f"S_ext already opened for tag {rec['tag']}; refusing ({tag})")
    vv = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "p2_ext.py"), "verify"], capture_output=True, text=True, cwd=ROOT)
    ver = json.loads(vv.stdout.strip().splitlines()[-1])
    assert ver["recomputed_sha256"] == SEXT_SHA and ver["file_sha256"] == SEXT_SHA, ver
    _allow["sext"] = True
    try:
        S = json.loads(open(SEXT).read())
    finally:
        _allow["sext"] = False
    tsha = hashlib.sha256(json.dumps(S["targets"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert tsha == SEXT_TARGETS_SHA, tsha
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    if not rec_p.exists():
        rec_p.write_text(json.dumps({"tag": tag, "opened": now, "verify": ver, "targets_sha256": tsha, "n": len(S["targets"]),
                                     "ops_head": v["head"], "ops_rows": v["rows"], "prereg_sha": prereg, "pid": os.getpid()}, indent=1))
    else:
        rec = json.loads(rec_p.read_text()); rec.setdefault("resumed", []).append({"t": now, "pid": os.getpid(), "ops_head": v["head"]})
        rec_p.write_text(json.dumps(rec, indent=1))
    return [norm_target(t) for t in S["targets"]]


def ablate(t, cur, spec, seed):
    """X1 removal, X2 nearest executable substitute, X3 X2 + K 30 sims, X4 5 random PL8 draws (descriptive)."""
    out = {}; sims = 0
    st, d = E.execute(set_consts(cur["L0"], cur["vals"])); sims += 1; out["X1_lost"] = not (d is not None and box_hit(d, t))
    sub = F.nearest_exec(spec); out["X2_sub"] = {k: v for k, v in sub.items() if k != "family"}
    L2 = F.wrap_x2(set_consts(cur["L0"], cur["vals"]), sub, cur["gates"]); st, d = E.execute(L2); sims += 1
    out["X2_lost"] = not (d is not None and box_hit(d, t))
    run = BoxRun(t, CFG_I1["x3_budget"]); v0, sc, lo, hi = param_map(cur["L0"]); n = len(v0); ng = len(cur["gates"])
    vals0 = np.array(cur["vals"]); g0 = np.array(cur["gates"])

    def mk(x):
        vals = np.clip(vals0 + sc * x[:n], lo, hi); g = np.clip(g0 + F.GATE_SCALE * x[n:], *F.GATE_BOUNDS)
        return F.wrap_x2(set_consts(cur["L0"], vals), sub, g)
    P.cma_fit(run, mk, n + ng, np.ones(n + ng), seed * 100 + 77, CFG_I1["x3_budget"], {"gens": 0, "restarts": 0})
    sims += run.sims; out["X3_lost"] = run.hit is None; out["X3_sims"] = run.sims
    k4 = 0
    for s4 in F.random_specs("PL8", CFG_I1["x4_draws"], CFG_I1["x4_seed"]):
        st, d = E.execute(F.wrap(set_consts(cur["L0"], cur["vals"]), s4, cur["gates"])); sims += 1; k4 += d is not None and box_hit(d, t)
    out["X4_kept_of_5"] = k4; out["X4_lost_all"] = k4 == 0; out["ablation_sims"] = sims
    return out


def rust_cpu():
    p = invent._PROC
    if p is None or p.poll() is not None:
        return None, None
    try:
        f = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()
        return p.pid, (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except OSError:
        return None, None


def use_v5():
    assert sha_file(V5_BIN) == V5_SHA, "v5 binary sha mismatch"
    invent._RUST = V5_BIN

    def proc():
        import subprocess as sp
        if invent._PROC is None or invent._PROC.poll() is not None:
            invent._SENT.clear()
            invent._PROC = sp.Popen([str(V5_BIN), "law-sim", "--opset", "5"], stdin=sp.PIPE, stdout=sp.PIPE, text=True, bufsize=1)
        return invent._PROC
    invent._rust_proc = proc


def reuse(a):
    if a.v5:
        use_v5()
    arms = a.arms.split(","); assert all(x in ARMS for x in arms)
    assert ("C3" in arms) == bool(a.v5) and (not a.v5 or arms == ["C3"]), "C3 runs alone in a --v5 process"
    seeds = [int(s) for s in a.seeds.split(",")]
    fz, v = frozen_specs(a.prereg_sha) if a.set == "sext" or (OUT / "ops.jsonl").exists() else ({}, None)
    if a.set == "sext":
        T = open_sext(a.tag, a.prereg_sha, a.expect_head)
    else:
        T = load_ttrain(a.set)
    specs = {"B0": None, "C4": None, "B1": fz.get("B1"), "C2": fz.get("C2"), "C3": fz.get("C3")}
    if a.set != "sext" and a.spec_json:  # pilot only: explicit specs
        specs.update(json.loads(a.spec_json))
    rand = F.random_specs("PL8", CFG_I1["n_rand"], CFG_I1["rand_seed_base"])
    tag_dir = OUT / "reuse" / a.tag; tag_dir.mkdir(parents=True, exist_ok=True)
    rows_p = tag_dir / f"rows-{a.arms.replace(',', '_')}-s{seeds[0]}.jsonl"; done = set()
    for fp in tag_dir.glob("rows*.jsonl"):
        for line in open(fp):
            r = json.loads(line); done.add((r["tkey"], r["arm"], r["seed"]))
    lib = E.Lib(); S = Starts(lib); S4 = Starts(lib, raw_laws()) if "C4" in arms else None
    meta = {"cfg": CFG_I1, "arms": arms, "seeds": seeds, "set": a.set, "n_targets": len(T), "pid": os.getpid(), "nice": os.nice(0),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "v5": bool(a.v5), "rust_bin_sha256": sha_file(invent._RUST if a.v5 else ROOT / "rust/renat-core/target/release/renat"),
            "ops_verify": v, "specs": {k: (F.def_sha(s) if s else None) for k, s in specs.items()}}
    (tag_dir / f"meta-{int(time.time())}-{os.getpid()}.json").write_text(json.dumps(meta, indent=1, default=str))
    with open(rows_p, "a") as f:
        for ti, t in enumerate(T):
            for seed in seeds:
                for arm in arms:
                    key = tkey(t)
                    if (key, arm, seed) in done:
                        continue
                    spec = rand[seed % CFG_I1["n_rand"]] if arm == "C1" else specs[arm]
                    if arm in ("B1", "C2", "C3"):
                        assert spec is not None, f"no frozen spec for {arm}"
                    cap_check(f"reuse:{a.tag}"); la0 = os.getloadavg()[0]; pid0, rc0 = rust_cpu(); c0 = time.process_time(); t0 = time.time()
                    st, nreg = (S4 if arm == "C4" else S).get(t); run = BoxRun(t, a.budget); stats = {"gens": 0, "restarts": 0}
                    search(run, st, spec, seed, stats)
                    row = {"tkey": key, "ti": ti, "arm": arm, "seed": seed, "hit": run.hit is not None, "sims": run.sims,
                           "sims_to_hit": run.hit["sim"] if run.hit else None, "wall_to_hit": round(run.hit["wall"], 4) if run.hit else None, "start_D": [round(s["D"], 5) for s in st],
                           "start_src": [s["src"] for s in st], "anchor_region_excluded": nreg, "best_D": round(run.best["D"], 6) if run.best else None,
                           "spec_sha": F.def_sha(spec) if spec else None, "opt": stats, "loadavg_start": round(la0, 2)}
                    if run.hit:
                        rb = robust(t, run.hit["cur"], spec, seed); row["verify"] = rb; row["robust_hit"] = rb["robust_1pct"]
                        row["law"] = law_meta(run.hit["cur"], spec); row["margin_desc"] = [round(x, 6) for x in run.hit["desc"]]
                        if arm == "B1" and rb["robust_1pct"]:
                            row["ablation"] = ablate(t, run.hit["cur"], spec, seed)
                    else:
                        row["robust_hit"] = False
                    pid1, rc1 = rust_cpu(); cpu_py = time.process_time() - c0
                    rs = (rc1 - rc0) if (pid0 is not None and pid0 == pid1) else (rc1 if pid1 is not None else None)
                    row.update({"wall_s": round(time.time() - t0, 3), "cpu_py_s": round(cpu_py, 3), "cpu_rust_s": None if rs is None else round(rs, 3),
                                "cpu_total_s": None if rs is None else round(cpu_py + rs, 3)})
                    f.write(json.dumps(row) + "\n"); f.flush()
                    print(json.dumps({k: row.get(k) for k in ("ti", "arm", "seed", "hit", "robust_hit", "sims", "wall_s", "cpu_total_s")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--family", default="PL8"); ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--tag", default="pilot"); ap.add_argument("--set", default="pilot"); ap.add_argument("--arms", default="B0")
    ap.add_argument("--seeds", default="0"); ap.add_argument("--budget", type=int, default=CFG_I1["reuse_budget"]); ap.add_argument("--v5", action="store_true")
    ap.add_argument("--prereg-sha", default=None); ap.add_argument("--expect-head", default=None); ap.add_argument("--spec-json", default=None)
    ap.add_argument("--raw-budget", type=int, default=0); ap.add_argument("--max-evals", type=int, default=0); ap.add_argument("--raw-dir", default=None)
    a = ap.parse_args()
    {"ttrain": lambda: make_ttrain(), "devbox": lambda: make_devbox(), "fit": lambda: fit(a), "raw": lambda: raw(a), "select": lambda: select(a), "freeze": lambda: freeze(a),
     "reuse": lambda: reuse(a)}[a.cmd]()
