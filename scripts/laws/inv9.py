"""INV-9 (PREREG-INV9.md): per-wish test-time learning from the proposer's own simulated attempts."""
import copy, json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv7
from genesis import compose as C, law_task
import torch

torch.set_num_threads(2)


def inv9(prop, base_sd, P, want, rng, replay, rounds=4, per=25, steps=30):
    """part embeddings frozen (computed once); the wish-conditioned heads q1/q2/h3 adapt to this wish's own attempts."""
    net = prop.net; net.load_state_dict(base_sd); net.eval()
    with torch.no_grad():
        E = net.parts_emb(prop.D); Ch = net.choice_emb(E); Em = E.mean(0)
    ps = list(net.q1.parameters()) + list(net.q2.parameters()) + list(net.h3.parameters()); opt = torch.optim.AdamW(ps, 5e-4, weight_decay=1e-4)
    F = torch.nn.functional; tried = set(); buf = []; t0 = time.time(); sims = 0
    for r in range(rounds):
        cands = [c for c in prop.propose(want, per * 3, rng=rng) if c not in tried][:per]
        for c in cands:
            tried.add(c); st, d = C.run(P, c); sims += 1
            if d is not None:
                cats = law_task.categories(d)
                if C.match(want, cats) == 1.0:
                    return {"match": 1.0, "used": sims, "s": round(time.time() - t0, 2)}
                buf.append((I4.cat_vec(cats), I4.to_idx(c)))
        if r == rounds - 1 or not buf:
            continue
        for _ in range(steps):
            bb = [buf[i] for i in np.random.randint(0, len(buf), 32)] + [replay[i] for i in np.random.randint(0, len(replay), 32)]
            T = torch.tensor(np.stack([b[0] for b in bb])); I = torch.tensor([b[1] for b in bb]); ei = Ch[I[:, 0]]; ej = Ch[I[:, 1]]
            l1 = net.q1(T) @ Ch.T; l2 = net.q2(torch.cat([T, ei, Em.expand_as(ei)], 1)) @ Ch.T; l3 = net.h3(torch.cat([T, ei, ej, ei * ej, Em.expand_as(ei)], 1))
            loss = F.cross_entropy(l1, I[:, 0]) + F.cross_entropy(l2, I[:, 1]) + F.cross_entropy(l3, I[:, 2]); opt.zero_grad(); loss.backward(); opt.step()
    return {"match": 0.0, "used": sims, "s": round(time.time() - t0, 2)}


def main(out):
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws)
    rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]; rr = random.Random(5).sample(rows, 20000)
    replay = [(I4.cat_vec(r["cats"]), I4.to_idx(r["c"])) for r in rr]
    S7 = json.load(open("var/inv4/sets7.json")); sets = {"strict": ([r["want"] for r in json.load(open(I4.BENCH))["rows"]], 3), "unseen8": ([inv7.as_cats(k) for k in S7["test"]], 5)}
    from scipy.stats import binomtest
    res = {}
    for sn, (W, ns) in sets.items():
        R = []
        for m in ("g", "g-s1", "g-s2"):
            pr = I4.Proposer("var/inv4/" + m, P); base = copy.deepcopy(pr.net.state_dict())
            for ti, w in enumerate(W):
                for s in range(ns):
                    sd = 7919 * s + ti; pr.net.load_state_dict(base); pr.net.eval()
                    t0 = time.time(); a = I4.inv4_search(pr, P, w, 100, random.Random(sd))["match"] == 1.0; ta = time.time() - t0
                    o = inv9(pr, base, P, w, random.Random(sd), replay); b = o["match"] == 1.0
                    R.append([m, ti, s, a, b, round(ta, 2), o["s"]])
            pr.net.load_state_dict(base); print(sn, m, sum(x[3] for x in R if x[0] == m), sum(x[4] for x in R if x[0] == m), flush=True)
        w_ = sum(x[4] and not x[3] for x in R); l_ = sum(x[3] and not x[4] for x in R)
        res[sn] = {"pairs": len(R), "INV4": sum(x[3] for x in R), "INV9": sum(x[4] for x in R), "INV9>INV4": [w_, l_, binomtest(w_, w_ + l_).pvalue if w_ + l_ else 1.0],
                   "s_per_wish": {"INV4": round(float(np.mean([x[5] for x in R])), 2), "INV9": round(float(np.mean([x[6] for x in R])), 2)},
                   "per_model": {m: [sum(x[k] for x in R if x[0] == m) for k in (3, 4)] for m in ("g", "g-s1", "g-s2")}, "rows": R}
    json.dump(res, open(out, "w")); print(json.dumps({k: {x: y for x, y in v.items() if x != "rows"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
