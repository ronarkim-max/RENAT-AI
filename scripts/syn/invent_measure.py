"""INV-3 invention measures: sample N programs from the base prior and from the library prior, render each, and report
validity (finite, non-silent), diversity (mean pairwise distance in the learned audio space) and novelty (median
distance to the nearest training program in that space). Same seeds and count for both priors.
  /home/claude/venv-diff/bin/python scripts/syn/invent_measure.py <model_dir> <library.json> <n> <out.json>
"""
import json
import random
import sys
from pathlib import Path

sys.path.append("/usr/local/lib/python3.13/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import gen as G  # noqa: E402
import library as LIBM  # noqa: E402
import search as S  # noqa: E402

md, libp, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
SP = S.Space(md); R = S.Renderer(); lib = json.loads(Path(libp).read_text())["macros"]
res = {}
for name in ("base", "library"):
    S.Q.rsig = S.BASE_RSIG
    if name == "library":
        LIBM.install(lib, 0.3)
    random.seed(4242); Z, ok = [], 0
    for i in range(n):
        e, w = S.rand_prog()
        a = R(e, w)
        if a is None or not np.isfinite(a).all() or np.sqrt(np.mean(a ** 2)) < 1e-3:
            continue
        ok += 1; Z.append(SP.za_audio(a))
    Z = torch.stack(Z)
    pair = 1 - (Z @ Z.T); iu = torch.triu_indices(len(Z), len(Z), 1)
    nn = 1 - (Z @ SP.train_za.T).max(1).values
    res[name] = {"n": n, "valid": ok, "valid_frac": round(ok / n, 3), "diversity_mean_pair_dist": round(float(pair[iu[0], iu[1]].mean()), 4),
                 "novelty_median_nn_dist": round(float(nn.median()), 4)}
    print(name, res[name], flush=True)
S.Q.rsig = S.BASE_RSIG
Path(out).write_text(json.dumps(res, indent=1))
