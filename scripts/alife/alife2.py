"""ALIFE-2: novelty-directed learned proposal on RENAT's own Lenia executor (same executor/descriptors/grid as
ALIFE-1). New arms (R and ME are re-run unchanged via alife1.run):
  G  : IMGEP-style goal exploration with an online genome->descriptor forward-model ensemble.
       After 300 random warm-up sims (as ME): per proposal slot, sample an EMPTY goal cell on the frontier
       (L1 distance 1..2 in bin-index space from a filled cell), take mutations of the elites nearest to the goal,
       score each candidate by P(viable) x ensemble-mean Gaussian closeness of its predicted bin-coordinates to the
       goal + an expected-new-cell term (fraction of ensemble members predicting an empty cell), simulate the best.
       The model is trained ONLY on sims of this run (refit every batch of 50).
  GP : as G, but the ensemble is additionally pre-trained on the 22,500 ALIFE-1 traces (seeds 0-4; evaluation
       seeds here are 10-14). Disclosed as transfer of prior data, which ME does not get.
Model: E=8 random-Fourier-feature ridge regressors (bootstrap rows, per-member bandwidth), predicting continuous
bin coordinates z in [-0.5,4.5]^4 (round(z) = cell; trained on viable sims) and a viability score (all sims).
Usage: nice -n 19 python3 scripts/alife/alife2.py OUT.json [budget] [seeds...]
"""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import lenia as L
import alife1

BATCH, WARM, E, NF, LAM = 50, 300, 8, 256, 1e-2
SIGS = (0.04, 0.08, 0.16)  # candidate mutation scales
NPAR, NPER = 5, 8  # elites nearest the goal x mutations per elite per scale -> 5*8*3 = 120 candidates/slot
KEYS = ("occ", "speed", "cv", "ncomp")
HERE = os.path.dirname(os.path.abspath(__file__))
PRIOR = os.path.join(HERE, "..", "..", "research", "genesis", "alife-2026-12-17", "alife1.json")


def zcoord(D):
    """Continuous bin coordinate per descriptor: edge k sits at k+0.5, linear in log-value, clamped [-0.5,4.5].
    round(z) reproduces lenia.cells' searchsorted bins (except exactly on an edge)."""
    D = np.atleast_2d(D)
    Z = np.empty((len(D), 4))
    for j, k in enumerate(KEYS):
        le = np.log(np.array(L.EDGES[k]))
        kn = np.concatenate([[le[0] - (le[1] - le[0])], le, [le[-1] + (le[-1] - le[-2])]])
        Z[:, j] = np.interp(np.log(np.maximum(D[:, j], 1e-9)), kn, np.arange(6) - 0.5)
    return Z


class Ensemble:
    def __init__(self, rng):
        self.rng = rng
        self.W = [rng.normal(0, 1, (6, NF)) * s for s in np.geomspace(1.0, 4.0, E)]  # bandwidths (set from offline fit on ALIFE-1 traces, disclosed)
        self.b = [rng.uniform(0, 2 * np.pi, NF) for _ in range(E)]

    def _phi(self, e, X):
        return np.sqrt(2.0 / NF) * np.cos(X @ self.W[e] + self.b[e])

    def fit(self, X, V, Z):
        """X (M,6) genomes, V (M,) viable 0/1, Z (M,4) bin coords (rows with V=0 ignored for Z)."""
        X, V, Z = np.asarray(X), np.asarray(V, float), np.asarray(Z)
        self.Bz, self.Bv = [], []
        for e in range(E):
            idx = self.rng.integers(len(X), size=len(X))  # bootstrap
            P = self._phi(e, X[idx])
            A = P.T @ P + LAM * len(idx) * 1e-3 * np.eye(NF) + LAM * np.eye(NF)
            self.Bv.append(np.linalg.solve(A, P.T @ (V[idx] - 0.5)))
            vi = idx[V[idx] > 0]
            Pz = self._phi(e, X[vi])
            Az = Pz.T @ Pz + LAM * np.eye(NF)
            mz = Z[vi].mean(0) if len(vi) else np.full(4, 2.0)
            self.Bz.append((np.linalg.solve(Az, Pz.T @ (Z[vi] - mz)) if len(vi) else np.zeros((NF, 4)), mz))
        return self

    def predict(self, X):
        """Returns pv (M,) in [0,1] (ensemble mean) and Zp (E,M,4)."""
        pv, Zp = [], []
        for e in range(E):
            P = self._phi(e, X)
            pv.append(np.clip(P @ self.Bv[e] + 0.5, 0, 1))
            B, mz = self.Bz[e]
            Zp.append(np.clip(P @ B + mz, -0.5, 4.5))
        return np.mean(pv, 0), np.stack(Zp)


def load_prior():
    res = json.load(open(PRIOR))
    X, V, Z = [], [], []
    for r in res:
        t = r["trace"]
        X += t["genomes"]; V += t["viable"]
        Z.append(zcoord(np.array(t["desc"])[:, :4]))
    return np.array(X), np.array(V, float), np.concatenate(Z)


def frontier(archive, rng, n):
    """Sample n empty goal cells at L1 distance 1..2 (bin-index space) from filled cells."""
    filled = np.array(list(archive))
    cand = set()
    for c in filled:
        for d in range(4):
            for s in (-2, -1, 1, 2):
                g = c.copy(); g[d] += s
                if g[d] < 0 or g[d] > 4:
                    continue
                cand.add(tuple(int(x) for x in g))
        for d1 in range(4):  # diagonal L1=2 steps
            for d2 in range(d1 + 1, 4):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        g = c.copy(); g[d1] += s1; g[d2] += s2
                        if 0 <= g[d1] <= 4 and 0 <= g[d2] <= 4:
                            cand.add(tuple(int(x) for x in g))
    cand = [g for g in cand if g not in archive]
    if not cand:
        return [tuple(int(x) for x in rng.integers(0, 5, 4)) for _ in range(n)]
    return [cand[i] for i in rng.integers(len(cand), size=n)]


def run(arm, seed, budget, prior=None):
    rng = np.random.default_rng(seed * 1000 + {"G": 4, "GP": 5, "GN": 6}[arm])
    Gs, V, C, D, Zs = [], [], [], [], []
    archive = {}
    goals, hit_goal, hit_new = [], 0, 0
    while len(Gs) < budget:
        n = min(BATCH, budget - len(Gs))
        if len(Gs) < WARM or not archive:
            G = rng.random((n, 6)); gl = [None] * n
        else:
            X = np.array(Gs); Vv = np.array(V, float); Z = np.array(Zs)
            if prior is not None:
                X = np.concatenate([prior[0], X]); Vv = np.concatenate([prior[1], Vv]); Z = np.concatenate([prior[2], Z])
            model = Ensemble(rng).fit(X, Vv, Z) if arm != "GN" else None
            keys = list(archive); kc = np.array(keys)
            gl = frontier(archive, rng, n)
            cands = []
            for g in gl:
                near = np.argsort(np.abs(kc - np.array(g)).sum(1) + rng.random(len(kc)) * 0.1)[:NPAR]
                par = np.array([archive[keys[i]] for i in near])
                cs = [np.clip(par[:, None, :] + rng.normal(0, s, (len(par), NPER, 6)), 0, 1).reshape(-1, 6) for s in SIGS]
                cands.append(np.concatenate(cs))
            Cn = np.stack(cands)  # (n,NC,6)
            if arm == "GN":  # post-hoc ablation (not preregistered): same goals/parents/scales, no model
                G = Cn[np.arange(n), rng.integers(Cn.shape[1], size=n)]
        if len(Gs) >= WARM and archive and arm != "GN":
            pv, Zp = model.predict(Cn.reshape(-1, 6))
            nc = Cn.shape[1]
            pv = pv.reshape(n, nc); Zp = Zp.reshape(E, n, nc, 4)
            gz = np.array(gl, float)[None, :, None, :]
            close = np.exp(-((Zp - gz) ** 2).sum(-1) / 2).mean(0)  # (n,nc)
            pc = np.rint(Zp).astype(int)
            newfrac = np.zeros((n, nc))
            for e in range(E):
                for i in range(n):
                    newfrac[i] += [tuple(x) not in archive for x in pc[e, i]]
            newfrac /= E
            score = pv * (0.5 * close + 0.5 * newfrac) + rng.random(pv.shape) * 1e-6
            G = Cn[np.arange(n), score.argmax(1)]
        d, c = alife1.evaluate(G)
        Dn = np.stack([d[k] for k in KEYS], 1)
        Zn = zcoord(Dn)
        for i in range(n):
            Gs.append(G[i].tolist()); V.append(bool(d["viable"][i])); C.append(c[i]); Zs.append(Zn[i])
            D.append([float(d[k][i]) for k in ("occ", "speed", "cv", "ncomp", "mass")])
            if gl[i] is not None:
                goals.append(list(gl[i]))
                hit_goal += c[i] == gl[i]
                hit_new += c[i] is not None and c[i] not in archive
            if c[i] is not None and c[i] not in archive:
                archive[c[i]] = G[i]
    desc = {k: np.array([x[j] for x in D]) for j, k in enumerate(("occ", "speed", "cv", "ncomp", "mass"))}
    desc["viable"] = np.array(V)
    alt = {b: len({x for x in L.cells(desc, scale=b) if x}) for b in (3, 8)}
    loc = {c for c, x in zip(C, D) if c is not None and x[3] <= 4.5 and x[0] < 0.2}
    curve = [len({c for c in C[:m] if c}) for m in range(BATCH, budget + 1, BATCH)]
    npost = max(1, len(goals))
    return dict(arm=arm, seed=seed, cells=len({c for c in C if c}), viable_frac=float(np.mean(V)),
                cells_bins3=alt[3], cells_bins8=alt[8], localized_cells=len(loc), curve=curve,
                goal_hit_rate=hit_goal / npost, new_cell_rate_post_warmup=hit_new / npost,
                trace=dict(genomes=Gs, viable=V, desc=D))


def me_new_rate(r):
    """Per-proposal new-cell rate after warm-up, from a trace (for R/ME comparison with G)."""
    D = np.array(r["trace"]["desc"]); desc = {k: D[:, j] for j, k in enumerate(("occ", "speed", "cv", "ncomp", "mass"))}
    desc["viable"] = np.array(r["trace"]["viable"]); cs = L.cells(desc)
    seen, new = set(), 0
    for i, c in enumerate(cs):
        if i >= WARM and c is not None and c not in seen:
            new += 1
        if c is not None:
            seen.add(c)
    return new / max(1, len(cs) - WARM)


if __name__ == "__main__":
    out = sys.argv[1]
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    seeds = [int(s) for s in sys.argv[3:]] or [10, 11, 12, 13, 14]
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["arm"], r["seed"]) for r in res}
    prior = None
    for seed in seeds:
        for arm in ("R", "ME", "G", "GP"):
            if (arm, seed) in done:
                continue
            t = time.time()
            if arm in ("R", "ME"):
                r = alife1.run(arm, seed, budget)
                r["new_cell_rate_post_warmup"] = me_new_rate(r)
            else:
                if arm == "GP" and prior is None:
                    prior = load_prior()
                r = run(arm, seed, budget, prior if arm == "GP" else None)
            r["sec"] = time.time() - t
            res.append(r)
            json.dump(res, open(out, "w"))
            print(arm, seed, r["cells"], round(r["viable_frac"], 3), r["cells_bins3"], r["cells_bins8"],
                  r["localized_cells"], round(r["new_cell_rate_post_warmup"], 3), r.get("goal_hit_rate"),
                  round(r["sec"], 1), flush=True)
