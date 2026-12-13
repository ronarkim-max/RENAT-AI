"""VS-1 / ENS: diversity of model law proposals before search.
grammatical (v3), distinct canonical laws, oracle-accepted (invent.evaluate), distinct accepted, descriptor cells (6-grid, same
as invent.search) and mean pairwise descriptor distance among accepted.  python3 scripts/proposal_diversity.py <file> ..."""
import json
import sys

import numpy as np

from genesis import invent, invent_system


def stats(path):
    raw = sum(1 for l in open(path, encoding="utf-8") if l.strip())
    laws = invent_system.load_proposals(path, 3)
    canon = {json.dumps(L, sort_keys=True) for L in laws}
    acc, D = set(), []
    for c in canon:
        r = invent.evaluate(json.loads(c))
        if r is not None:
            acc.add(c)
            D.append(r["desc"])
    D = np.array(D)
    cells = len({tuple(np.clip((d * 6).astype(int), 0, 5)) for d in D}) if len(D) else 0
    pd = float(np.mean([np.linalg.norm(a - b) for i, a in enumerate(D) for b in D[i + 1:]])) if len(D) > 1 else 0.0
    return {"file": path.split("/")[-1], "rows": raw, "grammatical": len(laws), "distinct": len(canon), "accepted_distinct": len(acc),
            "cells": cells, "mean_pairwise": round(pd, 3)}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(stats(p)))
