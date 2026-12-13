"""ENS (PREREG-ENS): seeded system search (Stitch v3, budget 15,000) per proposal condition and seed, then on the same 60
law-eval v3 targets: for each target the run's best accepted law (category match, then nearest descriptor).
Reports pass (category match 1.0), mean category match, distinct passing laws, novelty vs built-ins.
  T3V3=1 python3 scripts/ens_eval.py run <label> <proposals.jsonl|none> <seed> <out_dir>
  T3V3=1 python3 scripts/ens_eval.py score <out_dir>"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("T3V3", "1")
sys.path.insert(0, "scripts")
import numpy as np  # noqa: E402

from genesis import invent_system, law_task  # noqa: E402
import t3_score  # noqa: E402


def run(label, props, seed, out):
    P = invent_system.load_proposals(props, 3) if props != "none" else None
    if P:  # dedupe by canonical law
        seen, U = set(), []
        for L in P:
            k = json.dumps(L, sort_keys=True, default=list)
            if k not in seen:
                seen.add(k); U.append(L)
        P = U
    res = invent_system.system_search(15000, seed, version=3, stitch=True, proposals=P, keep_all=True)
    acc = [{"law": a["law"], "desc": list(map(float, a["desc"]))} for a in res["accepted"]] if "accepted" in res else []
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{label}-{seed}.json").write_text(json.dumps({"label": label, "seed": seed, "seeds": len(P or []),
                                                               "cells": len(res["archive"]), "accepted": acc}, default=list))
    print(label, seed, len(P or []), len(res["archive"]), len(acc), flush=True)


def score(out):
    B, TR, keys, shapes, scale_d = t3_score.setup()
    tg = t3_score.picks()
    rows = {}
    for f in sorted(Path(out).glob("*.json")):
        d = json.loads(f.read_text())
        A = [(a["law"], np.array(a["desc"])) for a in d["accepted"]]
        picks_, match, passing = [], [], set()
        for t in tg:
            want = law_task.categories(t["desc"])
            best = None
            for L, desc in A:
                got = law_task.categories(desc)
                cm = sum(want[k] == got[k] for k in want) / len(want)
                dist = float(np.linalg.norm(desc - np.array(t["desc"])))
                if best is None or (cm, -dist) > (best[0], -best[1]):
                    best = (cm, dist, L, desc)
            if best:
                match.append(best[0])
                if best[0] == 1.0:
                    passing.add(json.dumps(best[2], sort_keys=True, default=list))
            else:
                match.append(0.0)
        r = rows.setdefault(d["label"], [])
        r.append({"seed": d["seed"], "cells": d["cells"], "accepted": len(A), "pass": round(sum(m == 1.0 for m in match) / len(tg), 4),
                  "category_match": round(float(np.mean(match)), 4), "distinct_passing": len(passing)})
    summ = {k: {"runs": v, "mean_pass": round(float(np.mean([x["pass"] for x in v])), 4),
                "mean_category_match": round(float(np.mean([x["category_match"] for x in v])), 4),
                "mean_distinct_passing": round(float(np.mean([x["distinct_passing"] for x in v])), 2),
                "mean_cells": round(float(np.mean([x["cells"] for x in v])), 1)} for k, v in rows.items()}
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    run(*sys.argv[2:4], int(sys.argv[4]), sys.argv[5]) if sys.argv[1] == "run" else score(sys.argv[2])
