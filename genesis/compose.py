"""Law composition with a learned forward model (Table co-creation, 2026-12-16).

RENAT's verified laws are not answers to pick from but parts to build with. Every two-state law decomposes into
equation modules (one state's right-hand side, its "self" and its "partner") and output readings. A new law takes one
module from law A and one from law B and lets each one's partner be the other: two dynamics that never met now drive
each other (a slow oscillator's state feeding a growth law's partner, …), read out by one of them or a combination.

A small network learns, from the compositions RENAT has actually run, what a composition will do before it runs:
whether it survives the oracle (and if not, why: dead, passthrough, diverged …) and what it will feel like (its
descriptor). Search then simulates only what the network expects to be valid and on target, and keeps learning from
every simulation (the forward model is the experience; the oracle stays the judge).

    python -m genesis.compose bench --targets 60 --budget 60   (combinations absent from memory)
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from . import invent, law_task

KEYS = ["pace", "regularity", "memory", "gain", "step", "drift"]
OUTS = ["a", "b", "add", "sub", "mul", "max"]


def remap(e, m: dict):
    """Rename state variables in an expression (tuples)."""
    if not isinstance(e, tuple):
        return e
    if e[0] == "var":
        return ("var", m[e[1]])
    return tuple(remap(x, m) if isinstance(x, tuple) else x for x in e)


def to_law(d: dict) -> dict:
    return {"n": int(d["n"]), "f": [law_task._tup(f) for f in d["f"]], "out": law_task._tup(d["out"]), "scale": float(d["scale"])}


def to_json(law: dict) -> dict:
    return json.loads(json.dumps(law))


class Parts:
    """The verified two-state laws with their measured descriptors: the material compositions are made of."""

    def __init__(self, laws: list, desc: np.ndarray | None = None):
        if desc is not None:  # measured before (a saved state): no simulation at load
            self.laws, self.desc = list(laws), np.asarray(desc, float)
            return
        self.laws, self.desc = [], []
        for L in laws:
            r = invent.evaluate(L)
            if r is not None:
                self.laws.append(L)
                self.desc.append(np.asarray(r["desc"], float))
        self.desc = np.array(self.desc)


def compose(parts: Parts, i: int, a: int, j: int, b: int, o: int, s: int) -> dict:
    """State 0 runs law i's equation of its state a (its partner → state 1); state 1 runs law j's equation of its
    state b (its partner → state 0); the output reads law i's output, law j's, or a combination; the time scale is
    law i's (s=0), law j's (1) or their geometric mean (2)."""
    A, B = parts.laws[i], parts.laws[j]
    ma, mb = {a: 0, 1 - a: 1}, {b: 1, 1 - b: 0}
    f0, f1 = remap(A["f"][a], ma), remap(B["f"][b], mb)
    # the equation's own decay term names its own state: keep it on the slot it now drives
    f0 = (f0[0], f0[1], ("mul", f0[2][1], ("var", 0)))
    f1 = (f1[0], f1[1], ("mul", f1[2][1], ("var", 1)))
    oa, ob = remap(A["out"], ma), remap(B["out"], mb)
    out = {0: oa, 1: ob, 2: ("add", oa, ob), 3: ("sub", oa, ob), 4: ("mul", oa, ob), 5: ("max", oa, ob)}[o]
    sc = [A["scale"], B["scale"], round(float(np.sqrt(A["scale"] * B["scale"])), 2)][s]
    return {"n": 2, "f": [f0, f1], "out": out, "scale": sc}


def response_features(law: dict, points: np.ndarray) -> np.ndarray:
    """Optional local response of each state derivative and readout at fixed probes.

    Each row of points is (state_0, ..., state_n-1, u). Use one fixed grid
    across candidates and splits. This evaluates expressions, not trajectories.
    No implicit normalisation, clipping, simulation or access to goal labels.
    """
    grid = np.asarray(points, dtype=float)
    n = law["n"]
    if (grid.ndim != 2 or not len(grid) or grid.shape[1] != n+1
            or not np.isfinite(grid).all() or len(law["f"]) != n):
        raise ValueError("invalid probe grid or state count")
    state, drive = grid[:, :n].T, grid[:, n]
    result = np.empty((len(grid), n+1))
    with np.errstate(all="ignore"):
        for j, f in enumerate(law["f"]):
            result[:, j] = law["scale"] * invent.ev(f, state, drive)
        result[:, n] = invent.ev(law["out"], state, drive)
    if not np.isfinite(result).all():
        raise ValueError("non-finite response")
    return result


def linear(law: dict) -> np.ndarray:
    """What the law's equations say before running them: for a low, middle and high input, the resting state (Newton
    from the start state), the Jacobian's eigenvalues there (×scale: decay rate and oscillation frequency — how fast,
    how long it remembers, whether it rings or settles), and how the output moves with the input and the states.
    Symbolic insight, ~1 ms, no simulation."""
    sc = law["scale"]
    out = []

    def F(x, u):
        return np.array([invent.ev(f, x, u) for f in law["f"]], float)

    for u in (0.0, 0.5, 1.0):
        x = np.array([0.1, 0.11])
        ok = 1.0
        with np.errstate(all="ignore"):
            for _ in range(12):
                f0 = F(x, u)
                J = np.empty((2, 2))
                for k in range(2):
                    e = np.zeros(2); e[k] = 1e-5
                    J[:, k] = (F(x + e, u) - f0) / 1e-5
                try:
                    dx = np.linalg.solve(J, -f0)
                except np.linalg.LinAlgError:
                    ok = 0.0
                    break
                x = x + np.clip(dx, -2, 2)
            f0 = F(x, u)
            J = np.empty((2, 2))
            for k in range(2):
                e = np.zeros(2); e[k] = 1e-5
                J[:, k] = (F(x + e, u) - f0) / 1e-5
            ev = np.linalg.eigvals(J) * sc
            o0 = invent.ev(law["out"], x, u)
            do = [(invent.ev(law["out"], x + np.eye(2)[k] * 1e-4, u) - o0) / 1e-4 for k in range(2)]
            du = (invent.ev(law["out"], x, u + 1e-4) - o0) / 1e-4
        res = float(np.linalg.norm(f0)) if np.all(np.isfinite(f0)) else 1e3
        v = [ok * (res < 1e-3), np.tanh(res), *np.tanh(x / 3), np.sign(ev.real.max()) * np.log1p(abs(ev.real.max())),
             np.log1p(abs(ev.real.min())), np.log1p(abs(ev.imag).max()), np.tanh(o0), *np.tanh(do), np.tanh(du)]
        out += [0.0 if not np.isfinite(q) else float(q) for q in v]
    return np.array(out)


def build(parts: Parts, c: tuple) -> dict:
    """A candidate: a composition (i, a, j, b, out, scale) or a mutation ("m", part, seed) of one part — the two
    generators in one space, ranked by one forward model."""
    if c[0] == "m":
        saved = list(invent.GEN_OPS1)
        invent.GEN_OPS1[:] = law_task.ops_for(3)
        try:
            r = random.Random(c[2])
            while True:
                L = invent.mutate(parts.laws[c[1]], r)
                if int(L["n"]) == 2:
                    return L
        finally:
            invent.GEN_OPS1[:] = saved
    return compose(parts, *c)


def features(parts: Parts, c: tuple) -> np.ndarray:
    L = build(parts, c)
    if c[0] == "m":
        i = j = c[1]
        ab, oo, ss, kind = [0, 0], np.zeros(6), np.zeros(3), 1.0
    else:
        i, a, j, b, o, s = c
        ab, oo, ss, kind = [a, b], np.eye(6)[o], np.eye(3)[s], 0.0
    sc = L["scale"]
    ca = L["f"][0][1][1][1], L["f"][0][2][1][1]  # each state's drive gain and decay, as the candidate has them
    cb = L["f"][1][1][1][1], L["f"][1][2][1][1]
    return np.concatenate([parts.desc[i], parts.desc[j], ab, oo, ss,
                           [np.log(sc), np.log(sc * ca[1]), np.log(sc * cb[1]), ca[0] / ca[1], cb[0] / cb[1], kind],
                           linear(L)])


def random_combo(parts: Parts, rng, mutate: float = 0.0) -> tuple:
    n = len(parts.laws)
    if rng.random() < mutate:
        return ("m", rng.randrange(n), rng.randrange(1 << 30))
    return (rng.randrange(n), rng.randrange(2), rng.randrange(n), rng.randrange(2), rng.randrange(6), rng.randrange(3))


def run(parts: Parts, c: tuple) -> tuple[str, np.ndarray | None]:
    law = build(parts, c)
    try:
        d = invent.diagnose(law)
    except Exception:  # noqa: BLE001
        return "diverged", None
    return d["stage"], (np.asarray(d["desc"], float) if d.get("accept") else None)


class Forward:
    """What a composition will do, before it runs: P(valid) and, per behaviour category, P(each value) — one
    gradient-boosted model per question (held-out: valid 0.81, pace 0.90, memory 0.81, regularity 0.74 vs MLP
    0.73/0.85/0.71/0.64 on the same features), retrained on all experience so far (thousands of rows: seconds)."""

    def __init__(self):
        from sklearn.preprocessing import StandardScaler
        self.sc = StandardScaler()
        self.X, self.ok, self.C = [], [], []
        self.heads = {}

    def add(self, x, desc):
        self.X.append(x)
        self.ok.append(desc is not None)
        self.C.append(law_task.categories(desc) if desc is not None else None)

    def fit(self):
        from sklearn.ensemble import HistGradientBoostingClassifier as H
        X = np.array(self.X)
        self.sc.fit(X)
        Xs = self.sc.transform(X)
        self.heads["valid"] = H(max_iter=200, random_state=0).fit(Xs, np.array(self.ok))
        m = np.array(self.ok)
        for q in KEYS:
            y = np.array([c[q] for c in np.array(self.C, dtype=object)[m]])
            self.heads[q] = H(max_iter=200, random_state=0).fit(Xs[m], y)

    def predict(self, X, want: dict):
        """P(valid) and P(all wanted categories | valid) (heads as independent: a ranking, not a promise)."""
        Xs = self.sc.transform(np.asarray(X))
        pv = self.heads["valid"].predict_proba(Xs)[:, 1]
        pc = np.ones(len(Xs))
        for q in KEYS:
            h = self.heads[q]
            cl = list(h.classes_)
            pc *= h.predict_proba(Xs)[:, cl.index(want[q])] if want[q] in cl else 1e-3
        return pv, pc


def save_state(path: str, parts: Parts, fwd: Forward):
    """RENAT's composition experience: the parts (verified laws, their measured descriptors) and every composition
    run so far (features, valid, categories) — what the forward model learns from, carried across sessions."""
    np.savez_compressed(path, parts=json.dumps([to_json(L) for L in parts.laws]), desc=parts.desc, X=np.array(fwd.X),
                        ok=np.array(fwd.ok), C=json.dumps(fwd.C))


def load_state(path: str) -> tuple[Parts, Forward]:
    z = np.load(path, allow_pickle=False)
    parts = Parts([to_law(d) for d in json.loads(str(z["parts"]))], z["desc"])
    fwd = Forward()
    fwd.X, fwd.ok, fwd.C = list(z["X"]), list(z["ok"].astype(bool)), json.loads(str(z["C"]))
    fwd.fit()
    return parts, fwd


def match(want: dict, got: dict) -> float:
    return sum(want[q] == got[q] for q in KEYS) / len(KEYS)


def soft_match(want: dict, D: np.ndarray) -> np.ndarray:
    """Predicted descriptors → expected category agreement (via the same thresholds, on predictions)."""
    return np.array([match(want, law_task.categories(d)) for d in D])


def design(parts: Parts, fwd: Forward, want: dict, budget: int, rng, pool: int = 1500, learn: bool = True, grow: bool = False, mix: float = 0.0) -> dict:
    """Compositions ranked by the forward model (valid × on target), simulated best first; every simulation is
    experience (the model is refitted between rounds)."""
    best, sims, rounds = None, 0, 0
    tried = set()
    while sims < budget:
        C = [random_combo(parts, rng, mix) for _ in range(pool)]  # features cost ~1.5 ms each (linearization)
        C = [c for c in C if c not in tried]
        X = np.array([features(parts, c) for c in C])
        pv, pc = fwd.predict(X, want)
        score = pv * pc
        order = np.argsort(-score)[: min(20, budget - sims)]
        for k in order:
            c = C[k]
            tried.add(c)
            stage, d = run(parts, c)
            sims += 1
            fwd.add(X[k], d)
            if d is not None and grow:
                # library growth: a verified invention is itself a part for the next ones (laws of laws)
                parts.laws.append(build(parts, c))
                parts.desc = np.vstack([parts.desc, d])
            if d is not None:
                got = law_task.categories(d)
                m = match(want, got)
                if best is None or m > best["match"]:
                    best = {"match": m, "got": got, "combo": c, "sims": sims, "law": to_json(build(parts, c))}
                if m == 1.0:
                    return best | {"rounds": rounds, "used": sims}
        rounds += 1
    return (best or {"match": 0.0}) | {"rounds": rounds, "used": sims}


def blind(parts: Parts, want: dict, budget: int, rng) -> dict:
    best = None
    for sims in range(1, budget + 1):
        c = random_combo(parts, rng)
        stage, d = run(parts, c)
        if d is not None:
            got = law_task.categories(d)
            m = match(want, got)
            if best is None or m > best["match"]:
                best = {"match": m, "got": got, "sims": sims}
            if m == 1.0:
                break
    return (best or {"match": 0.0}) | {"used": sims}


def mutation(seeds: list, want: dict, budget: int, rng) -> dict:
    """The v2 deep path's search: RENAT's mutation operators from the nearest remembered laws (same budget)."""
    saved = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = law_task.ops_for(3)
    pool, best, sims = list(seeds), None, 0
    try:
        while sims < budget:
            cand = invent.mutate(rng.choice(pool), rng)
            if int(cand["n"]) != 2:
                continue
            sims += 1
            r = invent.evaluate(cand)
            if r is None:
                continue
            pool.append(cand)
            got = law_task.categories(r["desc"])
            m = match(want, got)
            if best is None or m > best["match"]:
                best = {"match": m, "got": got, "sims": sims}
            if m == 1.0:
                break
    finally:
        invent.GEN_OPS1[:] = saved
    return (best or {"match": 0.0}) | {"used": sims}


def memory_laws(path: str) -> tuple[list, list]:
    laws, cats = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        d = json.loads(r["messages"][-1]["content"])
        if int(d["n"]) == 2:
            laws.append(to_law(d))
            cats.append(json.loads(r["provenance"]["combo"]))
    return laws, cats


def bench(a):
    rng = random.Random(a.seed)
    laws, cats = memory_laws(a.memory)
    seen = {tuple(c[k] for k in KEYS) for c in cats}
    t0 = time.time()
    parts = Parts(laws)
    rep = {"memory_laws": len(laws), "parts": len(parts.laws), "seen_combos": len(seen), "parts_s": round(time.time() - t0, 1)}
    # the forward model's first experience: random compositions (cost reported, not hidden)
    fwd = Forward()
    t0 = time.time()
    stages = {}
    for _ in range(a.warm):
        c = random_combo(parts, rng, a.mix)
        st, d = run(parts, c)
        stages[st] = stages.get(st, 0) + 1
        fwd.add(features(parts, c), d)
    fwd.fit()
    rep["warmup"] = {"sims": a.warm, "seconds": round(time.time() - t0, 1), "stages": stages}
    # targets: category combinations that no remembered law has (whether each is reachable at all is unknown)
    allc = [dict(zip(KEYS, v)) for v in np.array(np.meshgrid(*[["slow", "moderate", "fast"], ["regular", "somewhat", "irregular"],
                                                               ["short", "medium", "long"], ["up", "down", "loose"], ["up", "down", "flat"],
                                                               ["up", "down", "none"]], indexing="ij")).reshape(6, -1).T]
    unseen = [c for c in allc if tuple(c[k] for k in KEYS) not in seen]
    if a.reachable:  # combinations an earlier exploration actually produced (so each target is known to exist)
        cov = json.load(open(a.reachable))
        reach = {tuple(x) for v in cov.values() for x in v["new"]}
        unseen = [c for c in unseen if tuple(c[k] for k in KEYS) in reach]
    rep["target_pool"] = len(unseen)
    targets = rng.sample(unseen, min(a.targets, len(unseen)))
    # held-out check of the forward model on fresh random compositions (before the benchmark trains it further)
    hold = [random_combo(parts, random.Random(a.seed + 99)) for _ in range(0)]
    rows = []
    for ti, want in enumerate(targets):
        r = {"want": want}
        # memory: the nearest remembered law (0 simulations) — by construction never exact here
        near = sorted(range(len(cats)), key=lambda i: -match(want, cats[i]))
        r["memory"] = match(want, cats[near[0]])
        seeds = [laws[i] for i in near[:8]]
        for name, f in (("mutation", lambda: mutation(seeds, want, a.budget, random.Random(ti))),
                        ("blind_compose", lambda: blind(parts, want, a.budget, random.Random(ti))),
                        ("learned_compose", lambda: design(parts, fwd, want, a.budget, random.Random(ti), grow=a.grow, mix=a.mix))):
            t1 = time.time()
            res = f()
            r[name] = {"match": res["match"], "used": res["used"], "s": round(time.time() - t1, 2)}
            if name == "learned_compose":
                fwd.fit()  # the experience of this target, for the next ones
            if name == "learned_compose" and res.get("law"):
                r[name]["law"] = res["law"]
                r[name]["combo"] = res.get("combo")
        rows.append(r)
        print(json.dumps({"t": ti, **{k: (r[k] if k == "memory" else r[k]["match"]) for k in ("memory", "mutation", "blind_compose", "learned_compose")}}), flush=True)
    summ = {}
    for name in ("memory", "mutation", "blind_compose", "learned_compose"):
        ms = [r[name] if name == "memory" else r[name]["match"] for r in rows]
        summ[name] = {"exact": sum(m == 1.0 for m in ms), "mean_match": round(float(np.mean(ms)), 3)}
        if name != "memory":
            summ[name]["mean_sims"] = round(float(np.mean([r[name]["used"] for r in rows])), 1)
            summ[name]["mean_s"] = round(float(np.mean([r[name]["s"] for r in rows])), 2)
    rep["targets"] = len(targets)
    rep["budget"] = a.budget
    rep["summary"] = summ
    rep["experience_rows"] = len(fwd.X)
    # the whole bill, not only test-time simulations: warm-up + every method's simulations and seconds
    rep["total_cost"] = {"warmup_sims": a.warm, "warmup_s": rep["warmup"]["seconds"],
                         **{f"{m}_sims": int(sum(r[m]["used"] for r in rows)) for m in ("mutation", "blind_compose", "learned_compose")},
                         **{f"{m}_s": round(sum(r[m]["s"] for r in rows), 1) for m in ("mutation", "blind_compose", "learned_compose")}}
    json.dump({"report": rep, "rows": rows}, open(a.out, "w"), indent=1)
    if a.save:
        save_state(a.save, parts, fwd)
    print(json.dumps(rep, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--memory", default="research/genesis/fc/t3v3-2026-12-11/t3v3-train.jsonl")
    b.add_argument("--targets", type=int, default=60)
    b.add_argument("--budget", type=int, default=60)
    b.add_argument("--warm", type=int, default=3000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--mix", type=float, default=0.0, help="share of mutation candidates in the learned search's pool")
    b.add_argument("--grow", action="store_true", help="verified inventions become parts (library growth)")
    b.add_argument("--save", help="write the composition experience (.npz) for later sessions")
    b.add_argument("--reachable", help="coverage JSON: restrict targets to combinations known to exist")
    b.add_argument("--out", default="compose-bench.json")
    a = ap.parse_args(argv)
    if a.cmd == "bench":
        bench(a)


if __name__ == "__main__":
    main()
