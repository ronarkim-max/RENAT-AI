"""ALIFE-1: illumination search over RENAT's own Lenia executor. Arms R (random), ME (MAP-Elites),
L (MAP-Elites + learned kNN proposal filter). Equal simulation budget per arm and seed.
Usage: nice -n 19 python3 scripts/alife/alife1.py OUT.json [budget] [seeds...]
"""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import lenia as L

BATCH, WARM, SIG, NCAND, K = 50, 300, 0.08, 20, 5


def evaluate(G):
    d = L.describe(L.simulate(G))
    return d, L.cells(d)


def run(arm, seed, budget):
    rng = np.random.default_rng(seed * 1000 + {"R": 1, "ME": 2, "L": 3}[arm])
    Gs, V, C, D = [], [], [], []
    archive = {}  # cell -> genome
    while len(Gs) < budget:
        n = min(BATCH, budget - len(Gs))
        if arm == "R" or len(Gs) < WARM or not archive:
            G = rng.random((n, 6))
        else:
            keys = list(archive)
            par = np.array([archive[keys[i]] for i in rng.integers(len(keys), size=n)])
            if arm == "ME":
                G = np.clip(par + rng.normal(0, SIG, par.shape), 0, 1)
            else:  # L: learned proposal = kNN surrogate over all evaluated genomes
                X = np.array(Gs); vv = np.array(V)
                cand = np.clip(par[:, None, :] + rng.normal(0, SIG, (n, NCAND, 6)), 0, 1)
                dist = ((cand[:, :, None, :] - X[None, None]) ** 2).sum(-1)  # (n,NCAND,M)
                nn = np.argsort(dist, -1)[..., :K]
                pv = vv[nn].mean(-1)
                newcell = np.zeros_like(pv)
                for i in range(n):
                    for j in range(NCAND):
                        cs = [C[m] for m in nn[i, j] if C[m] is not None]
                        if cs:
                            top = max(set(cs), key=cs.count)
                            newcell[i, j] = top not in archive
                        else:
                            newcell[i, j] = 1.0  # unknown region: treat as possibly new
                score = pv * (0.3 + 0.7 * newcell) + rng.random(pv.shape) * 1e-3
                G = cand[np.arange(n), score.argmax(1)]
        d, c = evaluate(G)
        for i in range(n):
            Gs.append(G[i].tolist()); V.append(bool(d["viable"][i])); C.append(c[i])
            D.append([float(d[k][i]) for k in ("occ", "speed", "cv", "ncomp", "mass")])
            if c[i] is not None and c[i] not in archive:
                archive[c[i]] = G[i]
    # robustness recounts with 3 and 8 bins per descriptor
    desc = {k: np.array([x[j] for x in D]) for j, k in enumerate(("occ", "speed", "cv", "ncomp", "mass"))}
    desc["viable"] = np.array(V)
    alt = {b: len({x for x in L.cells(desc, scale=b) if x}) for b in (3, 8)}
    loc = {c for c, x in zip(C, D) if c is not None and x[3] <= 4.5 and x[0] < 0.2}
    curve = [len({c for c in C[:m] if c}) for m in range(BATCH, budget + 1, BATCH)]
    return dict(arm=arm, seed=seed, cells=len({c for c in C if c}), viable_frac=float(np.mean(V)),
                cells_bins3=alt[3], cells_bins8=alt[8], localized_cells=len(loc), curve=curve,
                trace=dict(genomes=Gs, viable=V, desc=D))


if __name__ == "__main__":
    out = sys.argv[1]
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    seeds = [int(s) for s in sys.argv[3:]] or [0, 1, 2, 3, 4]
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["arm"], r["seed"]) for r in res}
    for seed in seeds:
        for arm in ("R", "ME", "L"):
            if (arm, seed) in done:
                continue
            t = time.time()
            r = run(arm, seed, budget)
            r["sec"] = time.time() - t
            res.append(r)
            json.dump(res, open(out, "w"))
            print(arm, seed, r["cells"], round(r["viable_frac"], 3), r["cells_bins3"], r["cells_bins8"],
                  r["localized_cells"], round(r["sec"], 1), flush=True)
