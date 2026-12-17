"""Export ALIFE-1/ALIFE-2 traces to the compact common trace format for the cross-media abstraction library.
Output: one .npz (numpy, no pickle) with parallel arrays, one row per simulation:
  genome   float32 (M,6)  genome in [0,1]^6 (lenia.py docstring defines the mapping)
  desc     float32 (M,5)  occ, speed, cv, ncomp, mass at t=T (desc_names)
  cell     int8    (M,4)  5-bin cell index per descriptor, -1 if not viable
  seed     int16   (M,)   search seed;  arm  int8 (M,) index into arm_names;  study int8 (M,) index into study_names
  order    int16   (M,)   simulation index within its run (0..1499)
Usage: python3 scripts/alife/export_traces.py OUT.npz alife1.json alife2.json
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import lenia as L

ARMS = ["R", "ME", "L", "G", "GP", "GN"]
NAMES = ("occ", "speed", "cv", "ncomp", "mass")

out, srcs = sys.argv[1], sys.argv[2:]
cols = {k: [] for k in ("genome", "desc", "cell", "seed", "arm", "study", "order")}
for si, src in enumerate(srcs):
    for r in json.load(open(src)):
        t = r["trace"]; D = np.array(t["desc"], float); m = len(D)
        desc = {k: D[:, j] for j, k in enumerate(NAMES)}; desc["viable"] = np.array(t["viable"])
        cs = L.cells(desc)
        cols["genome"].append(np.array(t["genomes"], np.float32)); cols["desc"].append(D.astype(np.float32))
        cols["cell"].append(np.array([c if c else (-1,) * 4 for c in cs], np.int8))
        cols["seed"].append(np.full(m, r["seed"], np.int16)); cols["arm"].append(np.full(m, ARMS.index(r["arm"]), np.int8))
        cols["study"].append(np.full(m, si, np.int8)); cols["order"].append(np.arange(m, dtype=np.int16))
arr = {k: np.concatenate(v) for k, v in cols.items()}
np.savez_compressed(out, **arr, arm_names=np.array(ARMS), desc_names=np.array(NAMES),
                    study_names=np.array([os.path.basename(s).split(".")[0] for s in srcs]),
                    format=np.array("renat-alife-trace-v1"))
print(out, {k: v.shape for k, v in arr.items()}, os.path.getsize(out))
