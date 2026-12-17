"""E1 step 2 (PREREG-E1 §3.2): random depth-1..2 trajectories (every step executed), hindsight-labelled by the final
category; a trajectory is dropped whole if ANY measured combination (intermediate or final) is excluded
(strict 30, locked T3v3, unseen-8, INV-7 practice, is_eval_combo, E1-dev-new, E1-final, L-approx both halves).
  python scripts/laws/e1_data.py data <max_sims> <seed>
  python scripts/laws/e1_data.py audit <n>"""
import json
import random
import sys
import time

import numpy as np

import e1_core as E
from genesis import law_task
from e1_probe import rand_step1, rand_stepk


def make(max_sims, seed, p_depth2=0.6):
    lib = E.Lib(); ex = E.exclusions(); S = json.load(open(E.OUTDIR / "sets.json"))
    for v in S.values():
        ex |= {tuple(k) for k in v}
    r = random.Random(seed); sims = kept = drop = 0; t0 = time.time()
    with open(E.OUTDIR / "data.jsonl", "w") as f:
        while sims < max_sims:
            steps = [rand_step1(lib.n, r)]; L = E.C.compose(lib.P, *steps[0]); st, d = E.execute(L); sims += 1
            if d is None:  # invalid attempts are kept (validity labels for the shared surrogate F; no category)
                f.write(json.dumps({"s": [list(steps[0])], "d": [], "k": [], "inv": 1}) + "\n"); continue
            descs = [d]; cats = [law_task.categories(d)]; inv2 = None
            if r.random() < p_depth2 and sims < max_sims:
                s2 = rand_stepk(lib.n, r); L2 = E.compose_law(L, s2[0], lib.P.laws[s2[1]], *s2[2:]); st2, d2 = E.execute(L2); sims += 1
                if d2 is not None:
                    steps.append(s2); descs.append(d2); cats.append(law_task.categories(d2))
                else:
                    inv2 = s2
            else:
                inv2 = None
            if any(E.is_excluded(c, ex) for c in cats):
                drop += 1; continue
            f.write(json.dumps({"s": [list(x) for x in steps], "d": [np.round(x, 6).tolist() for x in descs], "k": [list(E.key(c)) for c in cats]}) + "\n"); kept += 1
            if inv2 is not None:  # the failed second step of a kept trajectory (validity label only)
                f.write(json.dumps({"s": [list(x) for x in steps] + [list(inv2)], "d": [np.round(x, 6).tolist() for x in descs], "k": [list(E.key(c)) for c in cats], "inv": 1}) + "\n")
            if sims % 50000 < 2:
                print(json.dumps({"sims": sims, "kept": kept, "dropped": drop, "s": round(time.time() - t0)}), flush=True)
    st = {"sims": sims, "trajectories_kept": kept, "dropped_excluded": drop, "seconds": round(time.time() - t0), "seed": seed}
    (E.OUTDIR / "data-stats.json").write_text(json.dumps(st, indent=1)); print(json.dumps(st))


def audit(n):
    lib = E.Lib(); rows = [json.loads(l) for l in open(E.OUTDIR / "data.jsonl")]; r = random.Random(1); bad = 0
    rows = [x for x in rows if not x.get("inv")]
    for row in r.sample(rows, min(n, len(rows))):
        Ls = E.build_chain(lib, [tuple(x) for x in row["s"]])
        for L, dd, kk in zip(Ls, row["d"], row["k"]):
            st, d = E.execute(L)
            if d is None or list(E.key(law_task.categories(d))) != kk or not np.allclose(np.round(d, 6), dd, atol=1e-6):
                bad += 1; break
    res = {"audited": min(n, len(rows)), "mismatch": bad}; (E.OUTDIR / "audit.json").write_text(json.dumps(res)); print(json.dumps(res)); return bad


if __name__ == "__main__":
    if sys.argv[1] == "data":
        make(int(sys.argv[2]), int(sys.argv[3]))
    else:
        sys.exit(1 if audit(int(sys.argv[2])) else 0)
