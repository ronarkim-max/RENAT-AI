"""E1 step 1 (PREREG-E1 §3.1): reach probes at depth 1, 2, 3 (200k each) and sealed evaluation sets.
  python scripts/laws/e1_probe.py probe <n_per_depth> <seed>
  python scripts/laws/e1_probe.py seal
Depth 2/3 probes compose a uniformly drawn VALID previous-depth result (as first operand) with a random part."""
import collections
import hashlib
import json
import random
import sys
import time

import e1_core as E
from genesis import law_task


def rand_step1(n, r):
    return (r.randrange(n), r.randrange(2), r.randrange(n), r.randrange(2), r.randrange(6), r.randrange(3))


def rand_stepk(n, r):
    return (r.randrange(2), r.randrange(n), r.randrange(2), r.randrange(6), r.randrange(3))


def probe(N, seed):
    lib = E.Lib(); r = random.Random(seed); E.OUTDIR.mkdir(parents=True, exist_ok=True); t0 = time.time()
    pools = {0: [[]]}; stats = {}
    with open(E.OUTDIR / "probe.jsonl", "w") as f:
        for depth in (1, 2, 3):
            valid = []; prev = pools[depth - 1]; nv = 0
            for k in range(N):
                if depth == 1:
                    steps = [rand_step1(lib.n, r)]; L = E.C.compose(lib.P, *steps[0])
                else:
                    base = prev[r.randrange(len(prev))]; steps = base[0] + [rand_stepk(lib.n, r)]
                    L = E.compose_law(base[1], *(steps[-1][:1]), lib.P.laws[steps[-1][1]], *steps[-1][2:])
                st, d = E.execute(L)
                if d is not None:
                    nv += 1; cats = law_task.categories(d); valid.append((steps, L))
                    f.write(json.dumps({"d": depth, "s": steps, "k": list(E.key(cats))}) + "\n")
                if k % 50000 == 0:
                    print(json.dumps({"depth": depth, "n": k, "valid": nv, "s": round(time.time() - t0)}), flush=True)
            pools[depth] = valid; stats[depth] = {"sims": N, "valid": nv, "s": round(time.time() - t0)}
            if depth == 1:
                pass
    json.dump({"per_depth": stats, "seed": seed, "seconds": round(time.time() - t0)}, open(E.OUTDIR / "probe-stats.json", "w"), indent=1)
    print(json.dumps(stats))


def seal():
    lib = E.Lib(); ex = E.exclusions(); by = collections.defaultdict(lambda: [0, 0, 0, 0])
    for line in open(E.OUTDIR / "probe.jsonl"):
        r = json.loads(line); by[tuple(r["k"])][r["d"]] += 1
    cand, lapx = [], []
    for k, c in by.items():
        cats = dict(zip(E.KEYS, k)); tot = c[1] + c[2] + c[3]
        if k in lib.mem_keys or tot < 2 or E.is_excluded(cats, ex):
            continue
        (lapx if c[1] + c[2] == 0 else cand).append(k)
    sets = {"dev_new": sorted(k for k in cand if E.h50(k) == "dev"), "final": sorted(k for k in cand if E.h50(k) == "final"),
            "lapx_dev": sorted(k for k in lapx if E.h50(k) == "dev"), "lapx_final": sorted(k for k in lapx if E.h50(k) == "final")}
    blob = json.dumps(sets, sort_keys=True); (E.OUTDIR / "sets.json").write_text(blob)
    summ = {"combos_observed": len(by), "candidates": len(cand), "lapx": len(lapx), **{k: len(v) for k, v in sets.items()},
            "sets_sha256": hashlib.sha256(blob.encode()).hexdigest(), "observations_per_depth": {d: sum(c[d] for c in by.values()) for d in (1, 2, 3)}}
    (E.OUTDIR / "sets-summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe(int(sys.argv[2]), int(sys.argv[3]))
    else:
        seal()
