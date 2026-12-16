"""Score LED-1 per PREREG-LED1 (paired sign tests over episode-seeds; diversity guard)."""
import json
import sys

import numpy as np
from scipy.stats import binomtest

d = json.load(open(sys.argv[1])); it = d["items"]; arms = ("RAND", "LED", "LED-shuf")
out = {"tries": d["tries"], "n": len(it)}
for a in arms:
    full = [r[a]["full"] for r in it]
    out[a] = {"full_rate": float(np.mean(full)), "accept_rate": float(np.mean([r[a]["stage"] == "accepted" for r in it])),
              "mean_match": float(np.mean([r[a]["match"] for r in it])),
              "distinct_full_laws": len({r[a]["law"] for r in it if r[a]["full"]}),
              "median_sims_to_full": float(np.median([r[a]["first_full"] for r in it if r[a]["first_full"]])) if any(r[a]["first_full"] for r in it) else None,
              "mean_sims": float(np.mean([r[a]["sims"] for r in it]))}
for a, b in (("LED", "RAND"), ("LED", "LED-shuf"), ("LED-shuf", "RAND")):
    w = sum(r[a]["full"] and not r[b]["full"] for r in it); l = sum(r[b]["full"] and not r[a]["full"] for r in it)
    out[f"{a}>{b}"] = {"wins": w, "losses": l, "p": binomtest(w, w + l).pvalue if w + l else 1.0}
out["diversity_guard"] = out["LED"]["distinct_full_laws"] >= 0.8 * out["RAND"]["distinct_full_laws"]
print(json.dumps(out, indent=1))
