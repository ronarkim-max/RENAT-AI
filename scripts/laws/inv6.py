"""INV-6 (research/genesis/inv4-2026-12-16/PREREG-INV6.md): INV-4 proposes, the Table session's linearisation forward model
verifies before simulation.   python scripts/laws/inv6.py <inv4_dir> <out.json>"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4  # noqa: E402
from genesis import compose as C  # noqa: E402
from genesis import law_task  # noqa: E402


def inv6(prop, fwd, P, want, budget, rng, pool=500):
    t0 = time.time(); cands = prop.propose(want, pool, samples=6000, rng=rng)
    X = np.array([C.features(P, c) for c in cands]); pv, pc = fwd.predict(X, want); order = np.argsort(-(pv * pc))
    t_rank = time.time() - t0; best = None; sims = 0
    for k in order[:budget]:
        st, d = C.run(P, cands[k]); sims += 1
        if d is not None:
            m = C.match(want, law_task.categories(d))
            if best is None or m > best:
                best = m
            if m == 1.0:
                break
    return {"match": best or 0.0, "used": sims, "rank_s": round(t_rank, 2)}


def main(inv4_dir, out, warm=6000):
    rows = json.load(open(I4.BENCH))["rows"]; targets = [r["want"] for r in rows]
    laws, cats = C.memory_laws(I4.MEM); P = C.Parts(laws); prop = I4.Proposer(inv4_dir, P)
    rng = random.Random(0); fwd = C.Forward(); t0 = time.time()
    for _ in range(warm):
        c = C.random_combo(P, rng, 0.3); st, d = C.run(P, c); fwd.add(C.features(P, c), d)
    fwd.fit(); warm_s = time.time() - t0
    import copy
    fwd0 = copy.deepcopy(fwd); res = []
    for ti, want in enumerate(targets):
        r = {"want": want}
        for name, f in (("INV4", lambda: I4.inv4_search(prop, P, want, 100, random.Random(ti))),
                        ("INV6", lambda: inv6(prop, fwd0, P, want, 100, random.Random(ti))),
                        ("learned_compose", lambda: C.design(P, fwd, want, 100, random.Random(ti), mix=0.3))):
            t1 = time.time(); o = f(); r[name] = {k: v for k, v in o.items() if k in ("match", "used", "rank_s")} | {"s": round(time.time() - t1, 3)}
            if name == "learned_compose":
                fwd.fit()
        res.append(r); print(json.dumps({"t": ti, **{k: r[k]["match"] for k in r if k != "want"}}), flush=True)
    summ = {n: {"exact": sum(r[n]["match"] == 1.0 for r in res), "mean_match": round(float(np.mean([r[n]["match"] for r in res])), 3),
                "mean_sims": round(float(np.mean([r[n]["used"] for r in res])), 1), "mean_s": round(float(np.mean([r[n]["s"] for r in res])), 3)} for n in ("INV4", "INV6", "learned_compose")}
    json.dump({"warmup_s": round(warm_s, 1), "summary": summ, "rows": res}, open(out, "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
