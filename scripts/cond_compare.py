"""Paired comparison of two locked-bench reports (same cases): validity (McNemar exact), score difference with a
family-cluster bootstrap 95% CI, score given valid on cases valid in both, and token usage.
  python scripts/cond_compare.py A.json B.json"""
import json
import sys

import numpy as np
from scipy.stats import binomtest


def load(p):
    d = json.load(open(p, encoding="utf-8-sig"))
    return {r["id"]: r for r in d["rows"]}, (d.get("backend") or {}).get("usage"), d.get("wall_s")


def main(a, b, seed=0):
    A, ua, wa = load(a)
    B, ub, wb = load(b)
    ids = sorted(set(A) & set(B))
    va = np.array([bool(A[i]["valid"]) for i in ids])
    vb = np.array([bool(B[i]["valid"]) for i in ids])
    n01, n10 = int((~va & vb).sum()), int((va & ~vb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    sa = np.array([A[i].get("score") or 0 for i in ids])
    sb = np.array([B[i].get("score") or 0 for i in ids])
    fam = [A[i]["family"] for i in ids]
    fams = sorted(set(fam))
    idx = {f: [k for k, x in enumerate(fam) if x == f] for f in fams}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(5000):
        pick = [k for f in rng.choice(fams, len(fams)) for k in idx[f]]
        boots.append(float((sb[pick] - sa[pick]).mean()))
    both = va & vb
    out = {"n": len(ids), "valid_a": int(va.sum()), "valid_b": int(vb.sum()), "b_only_valid": n01, "a_only_valid": n10,
           "mcnemar_p": round(p, 4), "score_a": round(float(sa.mean()), 4), "score_b": round(float(sb.mean()), 4),
           "diff": round(float((sb - sa).mean()), 4), "diff_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
           "both_valid": int(both.sum()),
           "score_given_both_valid": [round(float(sa[both].mean()), 4), round(float(sb[both].mean()), 4)] if both.any() else None,
           "usage_a": ua, "usage_b": ub, "wall_s": [wa, wb]}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
