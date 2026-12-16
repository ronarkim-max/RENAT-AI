"""Reachability diagnostic: how often random compositions over the base vs the grown library realise each unseen-8 combination."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4, inv11
from genesis import compose as C, law_task
P0, Pc, n = inv11.grown(); U = {tuple(k) for k in json.load(open("var/inv4/sets7.json"))["test"]}; out = {}
for name, P, seed in (("base", P0, 1201), ("grown", Pc, 1202), ("grown_lib_only_first", Pc, 1203)):
    rng = random.Random(seed); hits = {}; valid = 0; N = 200000
    for _ in range(N):
        c = C.random_combo(P, rng)
        if name == "grown_lib_only_first":  # first part from the library, second anywhere
            c = (rng.randrange(len(P0.laws), len(P.laws)),) + c[1:]
        st, d = C.run(P, c)
        if d is None:
            continue
        valid += 1; k = I4.key(law_task.categories(d))
        if k in U:
            hits[str(k)] = hits.get(str(k), 0) + 1
    out[name] = {"sims": N, "valid": valid, "unseen8_hits": sum(hits.values()), "per_combo": hits}; print(name, out[name]["unseen8_hits"], valid, flush=True)
json.dump(out, open("var/inv4/reach.json", "w"), indent=1)
