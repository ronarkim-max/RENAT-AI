"""INV-10 (PREREG-INV10.md): library learning — compositions become parts; zero-shot proposer over the grown library."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv7
from genesis import compose as C, invent
import torch

torch.set_num_threads(1)


def grow(P, combos, seed):
    laws, desc = list(P.laws), [d for d in P.desc]; added = 0
    for c in combos:
        L = C.build(P, tuple(c)); r = invent.evaluate(L)
        if r is not None:
            laws.append(L); desc.append(np.asarray(r["desc"], float)); added += 1
    return C.Parts(laws, np.array(desc)), added


def proposer(d, P):
    pr = I4.Proposer.__new__(I4.Proposer); pr.torch = torch; pr.P = P
    net = I4.make_net(len(P.laws)); sd = torch.load(Path(d) / "net.pt"); n0 = sd["pe.weight"].shape[0]
    pe = torch.zeros(len(P.laws), sd["pe.weight"].shape[1]); pe[:n0] = sd["pe.weight"]; sd["pe.weight"] = pe
    net.load_state_dict(sd); net.eval(); pr.net = net
    D = torch.tensor(P.desc, dtype=torch.float32)
    # normalise with the BASE library's statistics, as the network was trained
    B = D[:n0]; pr.D = (D - B.mean(0)) / (B.std(0) + 1e-6); return pr


def main(out):
    laws, _ = C.memory_laws(I4.MEM); P0 = C.Parts(laws)
    rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]; rows = [r for r in rows if r["c"][0] != "m"]
    by = {}
    for r in rows:
        by.setdefault(I4.key(r["cats"]), []).append(r["c"])
    rng = random.Random(10); cur = []
    for k in sorted(by):
        cs = by[k]; rng.shuffle(cs); cur += cs[:3]
    Pc, nc = grow(P0, cur, 10)
    rr = random.Random(11); rnd = []
    while len(rnd) < len(cur):
        c = C.random_combo(P0, rr); st, d = C.run(P0, c)
        if d is not None:
            rnd.append(c)
    Pr, nr = grow(P0, rnd, 11)
    print(json.dumps({"curated_added": nc, "random_added": nr, "combos_covered": len(by)}), flush=True)
    S7 = json.load(open("var/inv4/sets7.json")); sets = {"unseen8": ([inv7.as_cats(k) for k in S7["test"]], 5), "strict": ([r["want"] for r in json.load(open(I4.BENCH))["rows"]], 3)}
    from scipy.stats import binomtest
    res = {"added": {"curated": nc, "random": nr}}
    for sn, (W, ns) in sets.items():
        R = []
        for m in ("g", "g-s1", "g-s2"):
            props = {"base": (P0, proposer("var/inv4/" + m, P0)), "cur": (Pc, proposer("var/inv4/" + m, Pc)), "rnd": (Pr, proposer("var/inv4/" + m, Pr))}
            for ti, w in enumerate(W):
                for s in range(ns):
                    row = [m, ti, s]
                    for a, (P, pr) in props.items():
                        row.append(I4.inv4_search(pr, P, w, 100, random.Random(7919 * s + ti))["match"] == 1.0)
                    R.append(row)
            print(sn, m, [sum(x[k] for x in R if x[0] == m) for k in (3, 4, 5)], flush=True)

        def st(i, j):
            w_ = sum(x[i] and not x[j] for x in R); l_ = sum(x[j] and not x[i] for x in R); return [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0]
        res[sn] = {"pairs": len(R), "exact": {"base": sum(x[3] for x in R), "cur": sum(x[4] for x in R), "rnd": sum(x[5] for x in R)},
                   "cur>base": st(4, 3), "cur>rnd": st(4, 5), "rnd>base": st(5, 3), "rows": R}
    json.dump(res, open(out, "w")); print(json.dumps({k: ({x: y for x, y in v.items() if x != "rows"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
