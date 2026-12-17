"""XMED-1: does the ALIFE-2 goal-directed search abstraction transfer to a 2nd medium (law composition)?

Medium: depth-1 compositions genesis.compose.compose(P, i, a, j, b, o, s) over the 1,061 memory parts
(scripts/laws/e1_core.Lib, imported read-only). One simulation = one e1_core.execute (Rust law-sim).
Cell = the 6-key category combination law_task.categories(desc) of an accepted law (3 ordinal values per key,
729 possible), as an index vector in {0,1,2}^6.

Arms (equal simulation budget, batch 50, 300 random warm-up sims for ME/MEk/G/GN as in ALIFE-1/2):
  R   : uniform random compositions.
  ME  : MAP-Elites (alife1.run logic): uniform random elite from the archive (first-found genome per cell),
        mutate = resample 1 field.                                               (primary baseline)
  ME2 : same, resample 2 fields (secondary).
  G   : faithful port of alife2.run arm "G" (goal on frontier, NPAR elites nearest goal x NPER mutations x 3 scales,
        RFF ridge ensemble ranking P(viable) x (0.5 closeness + 0.5 expected-new-cell)). Mutation scales
        sigma in {0.04,0.08,0.16} -> {1,2,3} resampled fields.
  GN  : alife2 arm "GN" ablation (same goals/parents/scales, random candidate, no model) (secondary).
Hyper-parameters BATCH, WARM, E, NF, LAM, NPAR, NPER are IMPORTED from scripts/alife/alife2.py.
The port of Ensemble/frontier is generalised only in dimensions (dx inputs, dz outputs, nb bins);
`selftest` checks it reproduces alife2.Ensemble/frontier exactly at dx=6, dz=4, nb=5.

Usage: nice -n 19 python3 scripts/xmedia/xmed1.py selftest
       nice -n 19 python3 scripts/xmedia/xmed1.py run OUT.json BUDGET SEED [SEED...]
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "alife")); sys.path.insert(0, str(ROOT / "scripts" / "laws"))
import alife2 as A2  # noqa: E402  (constants + reference implementation)

BATCH, WARM, E, NF, LAM, NPAR, NPER = A2.BATCH, A2.WARM, A2.E, A2.NF, A2.LAM, A2.NPAR, A2.NPER
SCALES = (1, 2, 3)  # fields resampled; port of SIGS (0.04, 0.08, 0.16)
ORD = {"pace": ["slow", "moderate", "fast"], "regularity": ["regular", "somewhat", "irregular"],
       "memory": ["short", "medium", "long"], "gain": ["down", "loose", "up"], "step": ["down", "flat", "up"],
       "drift": ["down", "none", "up"]}
KEYS = list(ORD)
NB = 3


# ---------------------------------------------------------------- port of alife2 (dimension-generalised)
class Ensemble:
    """alife2.Ensemble with input dim dx, output dim dz, mid-coordinate zmid, bandwidth multiplier bw."""

    def __init__(self, rng, dx=6, dz=4, zlo=-0.5, zhi=4.5, bw=1.0):
        self.rng, self.dz, self.zlo, self.zhi = rng, dz, zlo, zhi
        self.zmid = (zlo + zhi) / 2
        self.W = [rng.normal(0, 1, (dx, NF)) * s * bw for s in np.geomspace(1.0, 4.0, E)]
        self.b = [rng.uniform(0, 2 * np.pi, NF) for _ in range(E)]

    def _phi(self, e, X):
        return np.sqrt(2.0 / NF) * np.cos(X @ self.W[e] + self.b[e])

    def fit(self, X, V, Z):
        X, V, Z = np.asarray(X), np.asarray(V, float), np.asarray(Z)
        self.Bz, self.Bv = [], []
        for e in range(E):
            idx = self.rng.integers(len(X), size=len(X))
            P = self._phi(e, X[idx])
            A = P.T @ P + LAM * len(idx) * 1e-3 * np.eye(NF) + LAM * np.eye(NF)
            self.Bv.append(np.linalg.solve(A, P.T @ (V[idx] - 0.5)))
            vi = idx[V[idx] > 0]
            Pz = self._phi(e, X[vi])
            Az = Pz.T @ Pz + LAM * np.eye(NF)
            mz = Z[vi].mean(0) if len(vi) else np.full(self.dz, self.zmid)
            self.Bz.append((np.linalg.solve(Az, Pz.T @ (Z[vi] - mz)) if len(vi) else np.zeros((NF, self.dz)), mz))
        return self

    def predict(self, X):
        pv, Zp = [], []
        for e in range(E):
            P = self._phi(e, X)
            pv.append(np.clip(P @ self.Bv[e] + 0.5, 0, 1))
            B, mz = self.Bz[e]
            Zp.append(np.clip(P @ B + mz, self.zlo, self.zhi))
        return np.mean(pv, 0), np.stack(Zp)


def frontier(archive, rng, n, nb=NB):
    """alife2.frontier for any dimension d and nb bins per dimension."""
    filled = np.array(list(archive))
    d_ = filled.shape[1]
    cand = set()
    for c in filled:
        for d in range(d_):
            for s in (-2, -1, 1, 2):
                g = c.copy(); g[d] += s
                if g[d] < 0 or g[d] > nb - 1:
                    continue
                cand.add(tuple(int(x) for x in g))
        for d1 in range(d_):
            for d2 in range(d1 + 1, d_):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        g = c.copy(); g[d1] += s1; g[d2] += s2
                        if 0 <= g[d1] <= nb - 1 and 0 <= g[d2] <= nb - 1:
                            cand.add(tuple(int(x) for x in g))
    cand = [g for g in cand if g not in archive]
    if not cand:
        return [tuple(int(x) for x in rng.integers(0, nb, d_)) for _ in range(n)]
    # alife2 iterates a python set of tuples; order is deterministic for int tuples -> same draw
    return [cand[i] for i in rng.integers(len(cand), size=n)]


def selftest():
    rng = np.random.default_rng(5)
    X = rng.random((400, 6)); V = rng.random(400) < 0.6; Z = rng.uniform(-0.5, 4.5, (400, 4))
    a = A2.Ensemble(np.random.default_rng(1)).fit(X, V, Z).predict(X[:50])
    b = Ensemble(np.random.default_rng(1)).fit(X, V, Z).predict(X[:50])
    ok1 = np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
    arch = {tuple(int(x) for x in rng.integers(0, 5, 4)): None for _ in range(30)}
    f1 = A2.frontier(arch, np.random.default_rng(2), 20); f2 = frontier(arch, np.random.default_rng(2), 20, nb=5)
    ok2 = f1 == f2
    print("ensemble port identical:", ok1, " frontier port identical:", ok2)
    return ok1 and ok2


# ---------------------------------------------------------------- medium-specific parts
def zcoord(D):
    """Continuous bin coordinate in [-0.5, 2.5] per category key from the 9-d descriptor; round(z) = category
    index (ORD order) except exactly on a threshold. Analogue of alife2.zcoord (edge k at k+0.5)."""
    D = np.atleast_2d(np.asarray(D, float))
    peak, ent, a5, a25, a100, gain, resp, lin, drift = D.T
    Z = np.empty((len(D), 6))
    lp = np.log(np.maximum(peak, 1e-9)); le = np.log([0.15, 0.5])
    Z[:, 0] = np.interp(lp, [le[0] - (le[1] - le[0]), le[0], le[1], le[1] + (le[1] - le[0])], [-0.5, 0.5, 1.5, 2.5])
    Z[:, 1] = np.interp(ent, [0.05, 0.4, 0.75, 1.1], [-0.5, 0.5, 1.5, 2.5])
    zl = np.interp(a100, [0.5, 1.0], [1.5, 2.5])  # long
    zs = np.interp(a25, [-0.6, 0.2], [-0.5, 0.5])  # short
    zm = np.minimum(np.interp(a25, [0.2, 1.0], [0.5, 1.5]), 1.499)  # medium
    Z[:, 2] = np.where(a100 > 0.5, np.maximum(zl, 1.501), np.where(a25 < 0.2, np.minimum(zs, 0.499), np.maximum(zm, 0.5)))
    for k, x in ((3, gain), (4, resp), (5, drift)):
        Z[:, k] = np.interp(x, [-0.9, -0.3, 0.3, 0.9], [-0.5, 0.5, 1.5, 2.5])
    return Z


def cell(desc):
    from genesis import law_task
    c = law_task.categories(desc)
    return tuple(ORD[k].index(c[k]) for k in KEYS)


class Medium:
    def __init__(self):
        import e1_core
        self.E1 = e1_core
        self.lib = e1_core.Lib()
        self.n = self.lib.n
        d = self.lib.P.desc
        self.dmin, self.dspan = d.min(0), np.maximum(d.max(0) - d.min(0), 1e-9)
        self.pd = (d - self.dmin) / self.dspan  # parts' descriptors scaled to [0,1]
        self.mem = {tuple(ORD[k].index(v) for k, v in zip(KEYS, mk)) for mk in self.lib.mem_keys}
        self.dom = (self.n, 2, self.n, 2, 6, 3)

    def random(self, rng, n):
        return np.stack([rng.integers(0, m, n) for m in self.dom], 1)

    def mutate(self, g, k, rng):
        g = g.copy()
        for f in rng.choice(6, size=k, replace=False):
            g[f] = rng.integers(0, self.dom[f])
        return g

    def feat(self, G):
        """Genome encoding for the model: [desc_i (9), desc_j (9), a, b, onehot o (6), onehot s (3)] in [0,1]."""
        G = np.atleast_2d(G)
        return np.concatenate([self.pd[G[:, 0]], self.pd[G[:, 2]], G[:, [1, 3]].astype(float),
                               np.eye(6)[G[:, 4]], np.eye(3)[G[:, 5]]], 1)

    def evaluate(self, G):
        out = []
        for g in G:
            st, d = self.E1.execute(self.E1.C.compose(self.lib.P, *[int(x) for x in g]))
            out.append((st, d))
        return out


DX = 29
BW = float(np.sqrt(6 / DX))  # keeps alife2's kernel scale per unit of input distance when going from 6 to 29 dims


def run(M, arm, seed, budget):
    rng = np.random.default_rng(seed * 1000 + {"R": 1, "ME": 2, "ME2": 3, "G": 4, "GN": 6}[arm])
    Gs, V, C, D, Zs, ST = [], [], [], [], [], {}
    archive = {}
    goals, hit_goal, hit_new = 0, 0, 0
    while len(Gs) < budget:
        n = min(BATCH, budget - len(Gs))
        gl = [None] * n
        if arm == "R" or len(Gs) < WARM or not archive:
            G = M.random(rng, n)
        elif arm in ("ME", "ME2"):
            keys = list(archive)
            k = 1 if arm == "ME" else 2
            G = np.stack([M.mutate(archive[keys[i]], k, rng) for i in rng.integers(len(keys), size=n)])
        else:
            keys = list(archive); kc = np.array(keys)
            if arm == "G":
                vi = np.array(V)
                model = Ensemble(rng, dx=DX, dz=6, zlo=-0.5, zhi=2.5, bw=BW).fit(M.feat(np.array(Gs)), vi.astype(float),
                                                                                np.array(Zs))
            gl = frontier(archive, rng, n)
            cands = []
            for g in gl:
                near = np.argsort(np.abs(kc - np.array(g)).sum(1) + rng.random(len(kc)) * 0.1)[:NPAR]
                par = [archive[keys[i]] for i in near]
                cands.append(np.stack([M.mutate(p, s, rng) for s in SCALES for p in par for _ in range(NPER)]))
            Cn = np.stack(cands)  # (n, NC, 6)
            nc = Cn.shape[1]
            if arm == "GN":
                G = Cn[np.arange(n), rng.integers(nc, size=n)]
            else:
                pv, Zp = model.predict(M.feat(Cn.reshape(-1, 6)))
                pv = pv.reshape(n, nc); Zp = Zp.reshape(E, n, nc, 6)
                gz = np.array(gl, float)[None, :, None, :]
                close = np.exp(-((Zp - gz) ** 2).sum(-1) / 2).mean(0)
                pc = np.rint(Zp).astype(int)
                newfrac = np.zeros((n, nc))
                for e in range(E):
                    for i in range(n):
                        newfrac[i] += [tuple(x) not in archive for x in pc[e, i]]
                newfrac /= E
                score = pv * (0.5 * close + 0.5 * newfrac) + rng.random(pv.shape) * 1e-6
                G = Cn[np.arange(n), score.argmax(1)]
        res = M.evaluate(G)
        for i in range(n):
            st, d = res[i]
            ST[st] = ST.get(st, 0) + 1
            c = cell(d) if d is not None else None
            Gs.append(G[i]); V.append(d is not None); C.append(c)
            D.append(None if d is None else [float(x) for x in d])
            Zs.append(zcoord(d)[0] if d is not None else np.zeros(6))
            if gl[i] is not None:
                goals += 1
                hit_goal += c == gl[i]
                hit_new += c is not None and c not in archive
            if c is not None and c not in archive:
                archive[c] = G[i]
    cells = {c for c in C if c is not None}
    fine = {tuple(np.minimum(np.floor(2 * (z + 0.5)).astype(int), 5)) for z, v in zip(Zs, V) if v}
    curve = [len({c for c in C[:m] if c}) for m in range(BATCH, budget + 1, BATCH)]
    return dict(arm=arm, seed=seed, budget=budget, cells=len(cells), cells_not_in_memory=len(cells - M.mem),
                viable_frac=float(np.mean(V)), fine_cells=len(fine), unique_genomes=len({tuple(g) for g in Gs}),
                stages=ST, curve=curve, goal_hit_rate=hit_goal / max(1, goals),
                new_cell_rate_post_warmup=(hit_new / max(1, goals)) if goals else
                sum(1 for i, c in enumerate(C) if i >= WARM and c is not None and c not in set(C[:i])) / max(1, len(C) - WARM),
                cell_list=sorted(cells),
                trace=dict(genomes=[[int(x) for x in g] for g in Gs], viable=V, desc=D))


def main():
    if sys.argv[1] == "selftest":
        ok = selftest()
        M = Medium()
        rng = np.random.default_rng(99)
        G = M.random(rng, 300); res = M.evaluate(G)
        bad = sum(tuple(np.rint(zcoord(d)[0]).astype(int)) != cell(d) for _, d in res if d is not None)
        print("parts", M.n, "memory combos", len(M.mem), "zcoord round != cell:", bad, "of",
              sum(d is not None for _, d in res))
        sys.exit(0 if ok and bad == 0 else 1)
    out, budget, seeds = sys.argv[2], int(sys.argv[3]), [int(s) for s in sys.argv[4:]]
    arms = os.environ.get("XMED_ARMS", "R,ME,ME2,G,GN").split(",")
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["arm"], r["seed"]) for r in res}
    M = Medium()
    for seed in seeds:
        for arm in arms:
            if (arm, seed) in done:
                continue
            t = time.time(); c0 = time.process_time()
            r = run(M, arm, seed, budget)
            r["sec"] = time.time() - t; r["cpu_s_main"] = time.process_time() - c0
            res.append(r)
            json.dump(res, open(out, "w"))
            print(arm, seed, r["cells"], r["cells_not_in_memory"], round(r["viable_frac"], 3), r["fine_cells"],
                  r["unique_genomes"], round(r["new_cell_rate_post_warmup"], 3), round(r["goal_hit_rate"], 3),
                  round(r["sec"], 1), flush=True)


if __name__ == "__main__":
    main()
