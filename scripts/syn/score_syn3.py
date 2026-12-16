"""Score SYN-3 per PREREG-SYN3 (paired sign tests over targets where arms differ)."""
import json
import sys

import numpy as np
from scipy.stats import binomtest

d = json.load(open(sys.argv[1]))["items"]
print("n", len(d))
for a in ("RC", "RC32", "RCT"):
    print(a, "median", round(float(np.median([r[a] for r in d])), 4), "renders", int(np.median([r[a + "_renders"] for r in d])))
for a, b in (("RCT", "RC"), ("RC32", "RC"), ("RCT", "RC32")):
    w = sum(r[a] < r[b] - 1e-4 for r in d); l = sum(r[a] > r[b] + 1e-4 for r in d)
    imp = 1 - np.median([r[a] for r in d]) / np.median([r[b] for r in d])
    print(f"{a}<{b}: {w} vs {l}, p={binomtest(w, w + l).pvalue:.2g}, median improvement {imp:.1%}")
