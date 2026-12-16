"""INV-6R (PREREG-INV6R.md)."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv6 as I6, inv7
from genesis import compose as C
from scipy.stats import binomtest
laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws)
rng = random.Random(0); fwd = C.Forward()
for _ in range(6000):
    c = C.random_combo(P, rng, 0.3); st, d = C.run(P, c); fwd.add(C.features(P, c), d)
fwd.fit()
sets = {"strict": ([r["want"] for r in json.load(open(I4.BENCH))["rows"]], 3),
        "unseen8": ([inv7.as_cats(k) for k in json.load(open("var/inv4/sets7.json"))["test"]], 5)}
out = {}
for sn, (W, ns) in sets.items():
    rows = []
    for m in ("g", "g-s1", "g-s2"):
        pr = I4.Proposer("var/inv4/" + m, P)
        for ti, w in enumerate(W):
            for s in range(ns):
                a = I4.inv4_search(pr, P, w, 100, random.Random(7919 * s + ti))["match"] == 1.0
                b = I6.inv6(pr, fwd, P, w, 100, random.Random(7919 * s + ti))["match"] == 1.0
                rows.append([m, ti, s, a, b])
        print(sn, m, flush=True)
    win = sum(r[4] and not r[3] for r in rows); lose = sum(r[3] and not r[4] for r in rows)
    out[sn] = {"pairs": len(rows), "INV6_only": win, "INV4_only": lose, "p": binomtest(win, win + lose).pvalue if win + lose else 1,
               "per_model": {m: {"INV4": sum(r[3] for r in rows if r[0] == m), "INV6": sum(r[4] for r in rows if r[0] == m)} for m in ("g", "g-s1", "g-s2")}, "rows": rows}
json.dump(out, open(sys.argv[1], "w")); print(json.dumps({k: {x: y for x, y in v.items() if x != "rows"} for k, v in out.items()}, indent=1))
