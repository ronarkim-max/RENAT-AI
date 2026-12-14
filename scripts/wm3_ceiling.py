"""WM-3 diagnosis: how solvable are the test items at all? For each test work, render N random <=3-parameter edits
(Table, render_batch) and report per intent whether ANY passes the success rule (ceiling), how many do (base rate),
and properties of the work (silent, static) that make items unsolvable.
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm3_ceiling.py <test_dir> <out.json> [N=120]
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm2_data as D  # noqa: E402
import wm2_plan as PL  # noqa: E402
import wm3_build as W  # noqa: E402


def main(test_dir, out, n=120):
    key = json.load(open(Path(test_dir) / "KEY.json"))
    rng = np.random.default_rng(17)
    res = {}
    for seed, k in key.items():
        d = tempfile.mkdtemp(prefix="wm3c-")
        try:
            w, g, ctrls = PL.make_work(int(seed), d)
            opsl = [PL.rand_ops(ctrls, rng, 3) for _ in range(n)]
            S = D.render_many(w, opsl)
            base = k["base"]
            per = {}
            for intent in W.INTENTS:
                js = [W.judge(s, base, intent) for s in S if s]
                per[intent] = {"any": any(j[2] for j in js), "rate": round(sum(j[2] for j in js) / max(1, len(js)), 4),
                               "constraint_ok_rate": round(sum(j[1] for j in js) / max(1, len(js)), 4)}
            res[seed] = {"silent": base["level_db"] < -70, "level_range": base["level_range_db"], "n_ctrls": len(ctrls), "intents": per}
            print(seed, sum(v["any"] for v in per.values()), flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        Path(out).write_text(json.dumps(res, indent=1))
    tot = {i: {"ceiling": np.mean([r["intents"][i]["any"] for r in res.values()]), "base_rate": np.mean([r["intents"][i]["rate"] for r in res.values()])} for i in W.INTENTS}
    print(json.dumps({i: {k: round(float(v), 3) for k, v in t.items()} for i, t in tot.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 120)
