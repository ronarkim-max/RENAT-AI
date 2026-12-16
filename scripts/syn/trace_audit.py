"""SELF-1 contamination audit: re-render trace programs and compare with the stored features of the sound that was
actually heard (the trace stored C.program(x), which before the 12-16 fix could differ from the slider render).
  python scripts/syn/trace_audit.py <trace prefix> <n sample> <out.json>"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.append("/usr/local/lib/python3.13/site-packages")
import gen as G  # noqa: E402
import search as S  # noqa: E402

pre, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows = [json.loads(l) for l in open(pre + ".jsonl")]; M = np.load(pre + ".npy", mmap_mode="r")
random.seed(0); idx = random.sample(range(len(rows)), min(n, len(rows))); R = S.Renderer(); D = []
for i in idx:
    r = rows[i]; a = R(S.tuple_(r["expr"]), r["width"])
    if a is None:
        D.append(None); continue
    f = G.features(a).astype(np.float32); g = np.asarray(M[r["k"]], dtype=np.float32)
    D.append(float(np.mean(np.abs(f - g))))
d = np.array([x for x in D if x is not None])
summ = {"n": len(idx), "render_failed": sum(x is None for x in D), "mean_abs_feature_diff_median": float(np.median(d)),
        "frac_gt_0.05": float(np.mean(d > 0.05)), "frac_gt_0.2": float(np.mean(d > 0.2)), "frac_exact_lt_0.01": float(np.mean(d < 0.01))}
json.dump({"summary": summ, "diffs": D}, open(out, "w")); print(json.dumps(summ))
