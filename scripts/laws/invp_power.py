"""INV-P step A: power of the I1 primary test (IUT of 5 one-sided sign-flip tests, each with a +3 pp floor) under
measured baseline models. 0 simulations of laws (Monte Carlo on binomials only).

  python scripts/laws/invp_power.py <out.json>

Baseline models (per-target robust-hit probability of K = B0):
  devbox : per-target B0 robust rate on the 48 dev box targets (var/inv/reuse/devbox-b0, 10 seeds), resampled over targets
  kc1    : per-target K robust rate on S_new (var/p2/kc1/c1, 18 targets x 10 seeds), resampled over targets
Effect models for B1: add  (p + delta on every target, capped at 1)
                      conc (p + 4*delta on a random 1/4 of targets)
Controls: null (= B0 probability) or C1 carrying a fraction of the effect (c1_share).
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rates(pattern, arm):
    acc = defaultdict(list)
    for f in glob.glob(str(ROOT / pattern)):
        for l in open(f):
            r = json.loads(l)
            if r["arm"] == arm:
                acc[r.get("tkey") or tuple(r["combo"])].append(bool(r["robust_hit"]))
    return np.array([np.mean(v) for v in acc.values()]), {k: len(v) for k, v in list(acc.items())[:1]}


def signflip_p(D, rng, nperm=2000):
    """D: (reps, n) -> one-sided p per rep (H0 mean <= 0), batched."""
    reps, n = D.shape; obs = D.mean(1)
    S = rng.integers(0, 2, size=(nperm, n)).astype(np.float64) * 2 - 1
    null = D @ S.T / n  # (reps, nperm)
    return (1 + (null >= obs[:, None] - 1e-12).sum(1)) / (1 + nperm)


def power(base, n, seeds, delta, model, c1_share=0.0, reps=2000, alpha=0.05, floor=0.03, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.choice(base, size=(reps, n), replace=True)
    if model == "add":
        p1 = np.minimum(1, p + delta)
    else:
        m = rng.random((reps, n)) < 0.25; p1 = np.minimum(1, p + 4 * delta * m)
    pc1 = np.minimum(1, p + c1_share * (p1 - p))
    B1 = rng.binomial(seeds, p1) / seeds
    ok = np.ones(reps, bool); single = {}
    for name, pc in (("B0", p), ("C1", pc1), ("C2", p), ("C3", p), ("C4", p)):
        C = rng.binomial(seeds, pc) / seeds; D = B1 - C
        pv = signflip_p(D, rng); pas = (pv < alpha) & (D.mean(1) >= floor)
        single[name] = float(pas.mean()); ok &= pas
    return float(ok.mean()), single


def main(out):
    res = {"models": {}, "grid": []}
    dev, _ = rates("var/inv/reuse/devbox-b0/rows*.jsonl", "B0")
    kc1, _ = rates("var/p2/kc1/c1/rows-*.jsonl", "K")
    for name, b in (("devbox", dev), ("kc1", kc1)):
        res["models"][name] = {"n_targets": int(len(b)), "mean": round(float(b.mean()), 4), "frac_zero": round(float((b == 0).mean()), 4),
                               "quantiles_50_75_90": [round(float(q), 3) for q in np.quantile(b, [.5, .75, .9])]}
    for bname, b in (("devbox", dev), ("kc1", kc1)):
        for seeds in (5, 10):
            for delta in (0.05, 0.10, 0.15):
                for model in ("add", "conc"):
                    for share in (0.0, 0.5):
                        pw, single = power(b, 48, seeds, delta, model, share)
                        res["grid"].append({"base": bname, "n": 48, "seeds": seeds, "delta": delta, "model": model, "c1_share": share,
                                            "power_IUT": round(pw, 3), "single": {k: round(v, 3) for k, v in single.items()}})
                        print(json.dumps(res["grid"][-1]), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
