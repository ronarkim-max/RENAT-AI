"""INV-11 (PREREG-INV11.md): sleep phase — retrain the INV-4 proposer on hindsight data over the grown library."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv7, inv10
from genesis import compose as C


def grown():
    laws, _ = C.memory_laws(I4.MEM); P0 = C.Parts(laws)
    rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]; rows = [r for r in rows if r["c"][0] != "m"]; by = {}
    for r in rows:
        by.setdefault(I4.key(r["cats"]), []).append(r["c"])
    rng = random.Random(10); cur = []
    for k in sorted(by):
        cs = by[k]; rng.shuffle(cs); cur += cs[:3]
    Pc, n = inv10.grow(P0, cur, 10); return P0, Pc, n


def main(stage):
    P0, Pc, n = grown(); I4.parts = lambda: Pc
    if stage == "data":
        I4.make_data("var/inv4/lib-data.jsonl", 300000, 1101)
    elif stage == "audit":
        sys.exit(I4.audit("var/inv4/lib-data.jsonl", 1000) > 0)
    elif stage == "train":
        for s in (0, 1, 2):
            if not Path(f"var/inv4/lib-g{s}/net.pt").exists():
                I4.train("var/inv4/lib-data.jsonl", f"var/inv4/lib-g{s}", seed=s)
    elif stage == "bench":
        from scipy.stats import binomtest
        S7 = json.load(open("var/inv4/sets7.json")); sets = {"unseen8": ([inv7.as_cats(k) for k in S7["test"]], 5), "strict": ([r["want"] for r in json.load(open(I4.BENCH))["rows"]], 3)}
        res = {"library_added": n}
        for sn, (W, ns) in sets.items():
            R = []
            for s, m in enumerate(("g", "g-s1", "g-s2")):
                pb = I4.Proposer("var/inv4/" + m, P0); pl = I4.Proposer(f"var/inv4/lib-g{s}", Pc)
                for ti, w in enumerate(W):
                    for k in range(ns):
                        a = I4.inv4_search(pb, P0, w, 100, random.Random(7919 * k + ti))["match"] == 1.0
                        b = I4.inv4_search(pl, Pc, w, 100, random.Random(7919 * k + ti))["match"] == 1.0
                        R.append([s, ti, k, a, b])
                print(sn, s, sum(x[3] for x in R if x[0] == s), sum(x[4] for x in R if x[0] == s), flush=True)
            w_ = sum(x[4] and not x[3] for x in R); l_ = sum(x[3] and not x[4] for x in R)
            res[sn] = {"pairs": len(R), "base": sum(x[3] for x in R), "lib": sum(x[4] for x in R), "lib>base": [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0], "rows": R}
        json.dump(res, open("var/inv4/inv11.json", "w")); print(json.dumps({k: ({x: y for x, y in v.items() if x != "rows"} if isinstance(v, dict) else v) for k, v in res.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
