"""INV-12 (PREREG-INV12.md): per-key partial-wish proposals pooled, ranked by the own per-key forward model."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv7, inv8
from genesis import compose as C, law_task
import torch


def pool_partial(prop, want, rng, per=120):
    full = I4.cat_vec(want); pools = []
    for q in range(6):
        v = np.full(18, 1 / 3, np.float32); v[3 * q:3 * q + 3] = full[3 * q:3 * q + 3]
        orig = I4.cat_vec; I4.cat_vec = lambda c, v=v: v
        try:
            pools += prop.propose(want, per, rng=rng)
        finally:
            I4.cat_vec = orig
    pools += prop.propose(want, per, rng=rng); seen = []; s = set()
    for c in pools:
        if c not in s:
            s.add(c); seen.append(c)
    return seen


def rank_search(cands, own, P, want, budget=100):
    X = np.array([C.features(P, c) for c in cands]); pv, pc = own.predict(X, want); order = np.argsort(-(pv * pc))
    for n, k in enumerate(order[:budget], 1):
        st, d = C.run(P, cands[k])
        if d is not None and C.match(want, law_task.categories(d)) == 1.0:
            return True
    return False


def main(out):
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws)
    rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]; own = inv8.OwnForward(P, rows)
    S7 = json.load(open("var/inv4/sets7.json")); sets = {"unseen8": ([inv7.as_cats(k) for k in S7["test"]], 5), "strict": ([r["want"] for r in json.load(open(I4.BENCH))["rows"]], 3)}
    from scipy.stats import binomtest
    res = {}
    for sn, (W, ns) in sets.items():
        R = []
        for m in ("g", "g-s1", "g-s2"):
            pr = I4.Proposer("var/inv4/" + m, P)
            for ti, w in enumerate(W):
                for s in range(ns):
                    sd = 7919 * s + ti
                    a = I4.inv4_search(pr, P, w, 100, random.Random(sd))["match"] == 1.0
                    b = rank_search(pr.propose(w, 500, samples=6000, rng=random.Random(sd)), own, P, w)
                    c = rank_search(pool_partial(pr, w, random.Random(sd)), own, P, w)
                    R.append([m, ti, s, a, b, c])
            print(sn, m, [sum(x[k] for x in R if x[0] == m) for k in (3, 4, 5)], flush=True)

        def st(i, j):
            w_ = sum(x[i] and not x[j] for x in R); l_ = sum(x[j] and not x[i] for x in R); return [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0]
        res[sn] = {"pairs": len(R), "exact": {"INV4": sum(x[3] for x in R), "INV8": sum(x[4] for x in R), "INV12": sum(x[5] for x in R)}, "INV12>INV4": st(5, 3), "INV12>INV8": st(5, 4), "rows": R}
    json.dump(res, open(out, "w")); print(json.dumps({k: {x: y for x, y in v.items() if x != "rows"} for k, v in res.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
