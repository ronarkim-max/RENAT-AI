"""WM-1 verdict table: surrogate-planned edits (verified by real renders) vs baselines.

  (a) best single edit in the perturbation map (177 renders)       -- meets the same constraint
  (b) best configuration among the random world renders (N renders) -- meets the same constraint
  python3 scripts/world_eval.py <map.json> <world.jsonl> <plan.json> [<plan2.json> ...]
"""
import json
import sys

sys.path.insert(0, "scripts")
from world_model import TARGETS, TARGETS_ISO  # noqa: E402
import os
if os.environ.get("WM_ISO"):
    TARGETS = TARGETS_ISO


def best(rows, base, feat, sign, cons):
    top = None
    for ops, s in rows:
        if all(abs(s[c] - base[c]) <= lim for c, lim in cons.items()):
            g = sign * (s[feat] - base[feat])
            if top is None or g > top[0]:
                top = (g, ops)
    return top


def main(mapf, worldf, *plans):
    m = json.load(open(mapf))
    base = m["base"]
    maprows = [([f'{r["node"]}.{r["param"]}={r["to"]}'], r["sound"]) for r in m["rows"] if r.get("ok") and r.get("sound")]
    w = {}
    for l in open(worldf):
        r = json.loads(l)
        if r.get("ok") and r.get("sound"):
            w[r["i"]] = ([f'{o["node"]}.{o["param"]}={o["value"]:.4g}' for o in r["ops"]], r["sound"])
    out = {"n_world": len(w), "n_map": len(maprows), "targets": {}}
    P = {p: json.load(open(p)) for p in plans}
    for name, (feat, sign, cons) in TARGETS.items():
        a = best(maprows, base, feat, sign, cons)
        b = best(list(w.values()), base, feat, sign, cons)
        row = {"feature": feat, "sign": sign, "constraint": cons,
               "a_map_single": a and round(a[0], 3), "a_ops": a and a[1],
               "b_world_best": b and round(b[0], 3), "b_ops": b and b[1]}
        for p, d in P.items():
            v = [x for x in d["targets"].get(name, []) if x["constraints_ok"]]
            row[f"plan:{p}"] = max((x["target_gain"] for x in v), default=None)
            row[f"plan_ok:{p}"] = f'{len(v)}/{len(d["targets"].get(name, []))}'
        out["targets"][name] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
