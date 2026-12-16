"""INV-7 (research/genesis/inv4-2026-12-16/PREREG-INV7.md): practice -> experience -> retrain; test on never-practised combos.
  python scripts/laws/inv7.py sets <out.json>
  python scripts/laws/inv7.py practice <inv4_dir> <sets.json> <out.jsonl>
  python scripts/laws/inv7.py randrows <n> <sets.json> <out.jsonl>
  python scripts/laws/inv7.py test <sets.json> <out.json> <inv4_dir_r0> <inv4_dir_r1> <inv4_dir_rand1>
"""
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4  # noqa: E402
import inv6 as I6  # noqa: E402
from genesis import compose as C  # noqa: E402
from genesis import law_task  # noqa: E402


def make_sets(out, n=100000, seed=707):
    rng = random.Random(seed); P = I4.parts(); ex, _ = I4.excluded(); cnt = {}
    for _ in range(n):
        st, d = C.run(P, C.random_combo(P, rng))
        if d is None:
            continue
        c = law_task.categories(d); k = I4.key(c)
        if law_task.is_eval_combo(json.dumps(c, sort_keys=True)) and k not in ex:
            cnt[k] = cnt.get(k, 0) + 1
    real = sorted(k for k, v in cnt.items() if v >= 2)
    prac = [k for k in real if hashlib.sha256(json.dumps(k).encode()).digest()[0] % 2 == 0]; test = [k for k in real if k not in prac]
    json.dump({"practice": prac, "test": test, "counts": {json.dumps(k): v for k, v in cnt.items()}, "sims": n}, open(out, "w"), indent=1)
    print(json.dumps({"realisable_heldout": len(real), "practice": len(prac), "test": len(test)}))


def as_cats(k):
    return dict(zip(C.KEYS, k))


def practice(inv4_dir, sets, out, warm=6000):
    S = json.load(open(sets)); test = {tuple(k) for k in S["test"]}; prac = [as_cats(k) for k in S["practice"]]
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws); prop = I4.Proposer(inv4_dir, P)
    rng = random.Random(0); fwd = C.Forward()
    for _ in range(warm):
        c = C.random_combo(P, rng, 0.3); st, d = C.run(P, c); fwd.add(C.features(P, c), d)
    fwd.fit(); kept = drop = sims = solved = 0; t0 = time.time(); reached = set(); EX, _ = I4.excluded(); PRAC = {tuple(x) for x in S["practice"]}
    with open(out, "w") as f:
        for ti, want in enumerate(prac):
            cands = prop.propose(want, 500, samples=6000, rng=random.Random(1000 + ti))
            X = np.array([C.features(P, c) for c in cands]); pv, pc = fwd.predict(X, want); order = np.argsort(-(pv * pc))
            for k in order[:100]:
                st, d = C.run(P, cands[k]); sims += 1
                if d is None:
                    continue
                cats = law_task.categories(d)
                kk = I4.key(cats)
                if kk in test or (I4.is_excluded(cats, EX) and kk not in PRAC):
                    drop += 1; continue
                f.write(json.dumps({"c": list(cands[k]), "cats": cats, "src": "practice"}) + "\n"); kept += 1; reached.add(I4.key(cats))
                if C.match(want, cats) == 1.0:
                    solved += 1; break
    st = {"practice_wishes": len(prac), "solved": solved, "sims": sims, "kept": kept, "dropped_test_or_excluded": drop, "seconds": round(time.time() - t0), "combos_reached": len(reached)}
    json.dump(st, open(out.replace(".jsonl", "-stats.json"), "w"), indent=1); print(json.dumps(st))


def randrows(n, sets, out, seed=909):
    S = json.load(open(sets)); test = {tuple(k) for k in S["test"]}; prac = {tuple(k) for k in S["practice"]}; ex, _ = I4.excluded()
    rng = random.Random(seed); P = I4.parts(); kept = 0
    with open(out, "w") as f:
        while kept < n:
            c = C.random_combo(P, rng); st, d = C.run(P, c)
            if d is None:
                continue
            cats = law_task.categories(d); k = I4.key(cats)
            if k in test or (I4.is_excluded(cats, ex) and k not in prac):
                continue
            f.write(json.dumps({"c": list(c), "cats": cats, "src": "random"}) + "\n"); kept += 1


def test(sets, out, d0, d1, dr):
    S = json.load(open(sets)); wishes = [as_cats(k) for k in S["test"]]
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws); props = {n: I4.Proposer(d, P) for n, d in (("r0", d0), ("r1", d1), ("rand1", dr))}
    rng = random.Random(0); fwd = C.Forward()
    for _ in range(6000):
        c = C.random_combo(P, rng, 0.3); st, d = C.run(P, c); fwd.add(C.features(P, c), d)
    fwd.fit(); res = []
    for ti, want in enumerate(wishes):
        r = {"want": want}
        for n, pr in props.items():
            r[f"INV4-{n}"] = I4.inv4_search(pr, P, want, 100, random.Random(ti))["match"]
            r[f"INV6-{n}"] = I6.inv6(pr, fwd, P, want, 100, random.Random(ti))["match"]
        res.append(r); print(json.dumps({"t": ti, **{k: v for k, v in r.items() if k != "want"}}), flush=True)
    from scipy.stats import binomtest
    arms = [k for k in res[0] if k != "want"]; summ = {a: sum(r[a] == 1.0 for r in res) for a in arms}
    for a, b in (("INV4-r1", "INV4-r0"), ("INV4-r1", "INV4-rand1"), ("INV6-r1", "INV6-r0"), ("INV6-r1", "INV6-rand1")):
        w = sum(r[a] == 1 and r[b] < 1 for r in res); l = sum(r[b] == 1 and r[a] < 1 for r in res); summ[f"{a}>{b}"] = [w, l, binomtest(w, w + l).pvalue if w + l else 1.0]
    json.dump({"n_test": len(wishes), "summary": summ, "rows": res}, open(out, "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    a = sys.argv
    {"sets": lambda: make_sets(a[2]), "practice": lambda: practice(a[2], a[3], a[4]), "randrows": lambda: randrows(int(a[2]), a[3], a[4]),
     "test": lambda: test(a[2], a[3], a[4], a[5], a[6])}[a[1]]()
