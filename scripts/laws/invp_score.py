"""INV-P / I1 scoring (research/genesis/inv-2026-12-18/PREREG-INVP.md §6–§7). 0 law simulations.

  python scripts/laws/invp_score.py <reuse rows dir> <out.json> --prereg-sha SHA [--seeds 10] [--expect-rows N]

Primary (IUT): for every control x in {B0, C1, C2, C3, C4}: mean_g(B1_g - x_g) >= +0.03 AND one-sided sign-flip
p < 0.05 (100,000 permutations, seed 0), B1_g / x_g = per-target robust-hit rate over seeds. No correction among the
five (intersection-union). Gates: usage >= 20 %, breadth >= 2, regression = 0, nearest_known(phi*) >= 0.2.
Secondaries (Holm, family alpha 0.05): S1 raw hit B1 > B0, S2 robust hit within B0's per-target median wall time
B1 > B0, S3 penalised sims-to-robust-hit B1 < B0.
"""
import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
CONTROLS = ["B0", "C1", "C2", "C3", "C4"]
ARMS = ["B1"] + CONTROLS
FLOOR, ALPHA, USAGE_MIN, BREADTH_MIN, NK_MIN = 0.03, 0.05, 0.20, 2, 0.2
NPERM = 100000


def signflip(d, n=NPERM, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed); obs = d.mean(); ge = 0
    for start in range(0, n, 10000):
        k = min(10000, n - start); s = rng.integers(0, 2, size=(k, d.size)).astype(np.float64) * 2 - 1
        ge += int(np.count_nonzero(s @ d / d.size >= obs - 1e-12))
    return (1 + ge) / (1 + n), float(obs)


def boot_ci(d, n=10000, seed=1):
    d = np.asarray(d, float); rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1); return [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]


def holm(ps, alpha=ALPHA):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); rej = [False] * len(ps)
    for r, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - r):
            rej[i] = True
        else:
            break
    return rej


def load(rows_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(rows_dir) / "rows*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    return rows


def score(rows_dir, prereg_sha, seeds_expected=10, expect_rows=None):
    rows = load(rows_dir); keys = Counter((r["tkey"], r["arm"], r["seed"]) for r in rows)
    dup = sum(v > 1 for v in keys.values())
    T = sorted({r["tkey"] for r in rows}); arms = sorted({r["arm"] for r in rows})
    by = {(r["tkey"], r["arm"], r["seed"]): r for r in rows}
    complete = all((t, a, s) in by for t in T for a in ARMS for s in range(seeds_expected))
    res = {"n_rows": len(rows), "duplicates": dup, "targets": len(T), "arms": arms, "complete": complete,
           "expect_rows": expect_rows, "rows_ok": expect_rows is None or len(rows) == expect_rows}
    S = range(seeds_expected)

    def rate(arm, field="robust_hit"):
        return np.array([np.mean([bool(by[(t, arm, s)].get(field)) for s in S]) for t in T])
    R = {a: rate(a) for a in ARMS}; RAW = {a: rate(a, "hit") for a in ARMS}
    prim = {}
    for x in CONTROLS:
        d = R["B1"] - R[x]; p, m = signflip(d)
        prim[x] = {"mean_diff": round(m, 4), "p": round(p, 5), "ci95": boot_ci(d), "pass_floor": m >= FLOOR, "pass_p": p < ALPHA,
                   "targets_pos_neg_zero": [int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())]}
    iut = all(v["pass_floor"] and v["pass_p"] for v in prim.values())
    # gates
    b1_targets = [t for t in T if any(by[(t, "B1", s)].get("robust_hit") for s in S)]
    nec = {}
    for t in b1_targets:
        for s in S:
            r = by[(t, "B1", s)]
            if r.get("robust_hit"):
                ab = r.get("ablation") or {}
                need = bool(ab.get("X1_lost") and ab.get("X2_lost") and ab.get("X3_lost")) and not by[(t, "B0", s)].get("robust_hit")
                nec.setdefault(t, []).append({"seed": s, "X1": ab.get("X1_lost"), "X2": ab.get("X2_lost"), "X3": ab.get("X3_lost"),
                                              "X4_lost_all": ab.get("X4_lost_all"), "B0_robust_same_seed": bool(by[(t, "B0", s)].get("robust_hit")), "necessary": need})
    nec_targets = [t for t in b1_targets if any(x["necessary"] for x in nec[t])]
    usage = len(nec_targets) / len(b1_targets) if b1_targets else 0.0
    half = seeds_expected / 2
    regress = [t for t in T if sum(bool(by[(t, "B0", s)].get("robust_hit")) for s in S) > half
               and (seeds_expected - sum(bool(by[(t, "B1", s)].get("robust_hit")) for s in S)) > half]
    import inv_log
    import os
    ops = inv_log.read(Path(os.environ.get("INV_OUT", str(ROOT / "var/inv"))) / "ops.jsonl"); fz = {r["arm"]: r["op_id"] for r in ops if r["event"] == "freeze" and r.get("arm")}
    nk = next((r.get("nearest_known") for r in ops if r["event"] == "create" and r["op_id"] == fz.get("B1")), None)
    gates = {"usage": round(usage, 4), "usage_pass": usage >= USAGE_MIN, "breadth": len(nec_targets), "breadth_pass": len(nec_targets) >= BREADTH_MIN,
             "regression": len(regress), "regression_pass": len(regress) == 0, "nearest_known": nk,
             "nearest_known_pass": bool(nk and nk["rel_rms"] >= NK_MIN), "b1_robust_targets": len(b1_targets), "necessity_detail": nec}
    confirmed = iut and all(gates[k] for k in ("usage_pass", "breadth_pass", "regression_pass", "nearest_known_pass"))
    # secondaries
    Wg = {t: float(np.median([by[(t, "B0", s)]["wall_s"] for s in S])) for t in T}
    s2 = lambda arm: np.array([np.mean([bool(by[(t, arm, s)].get("robust_hit")) and (arm == "B0" or (by[(t, arm, s)].get("wall_to_hit") or 1e9) <= Wg[t]) for s in S]) for t in T])  # noqa: E731
    pen = lambda arm: np.array([np.mean([by[(t, arm, s)]["sims_to_hit"] if by[(t, arm, s)].get("robust_hit") else 301 for s in S]) for t in T])  # noqa: E731
    sec = {}
    for name, d in (("S1_raw_B1>B0", RAW["B1"] - RAW["B0"]), ("S2_samewall_robust_B1>B0", s2("B1") - s2("B0")), ("S3_sims_to_robust_B1<B0", pen("B0") - pen("B1"))):
        p, m = signflip(d); sec[name] = {"mean_diff": round(m, 4), "p": round(p, 5)}
    rej = holm([v["p"] for v in sec.values()])
    for (k, v), r in zip(sec.items(), rej):
        v["holm_reject"] = r
    # descriptive per arm
    desc = {}
    for a in ARMS:
        rr = [r for r in rows if r["arm"] == a]; hits = [r for r in rr if r["hit"]]
        desc[a] = {"rows": len(rr), "raw": len(hits), "robust": sum(bool(r["robust_hit"]) for r in rr),
                   "raw_targets": int((RAW[a] > 0).sum()), "robust_targets": int((R[a] > 0).sum()), "robust_majority_targets": int((R[a] > .5).sum()),
                   "mean_robust_rate": round(float(R[a].mean()), 4), "search_sims": sum(r["sims"] for r in rr),
                   "verify_sims": sum(r.get("verify", {}).get("verify_sims", 0) for r in rr),
                   "ablation_sims": sum((r.get("ablation") or {}).get("ablation_sims", 0) for r in rr),
                   "cpu_total_s": round(sum(r["cpu_total_s"] or 0 for r in rr), 1), "wall_s": round(sum(r["wall_s"] for r in rr), 1),
                   "sims_to_hit_median": float(np.median([r["sims_to_hit"] for r in hits])) if hits else None,
                   "keep_profile_mean": {k: round(float(np.mean([r["verify"]["keep_of_4"][k] for r in hits if k in r["verify"]["keep_of_4"]])), 3)
                                         for k in ("0.005", "0.01", "0.02", "0.01+op") if any(k in r["verify"]["keep_of_4"] for r in hits)},
                   "grammar_v3_hits": sum(bool(r["law"]["grammar_v3"]) for r in hits), "start_src_raw": sum(r["start_src"].count("x") for r in rr),
                   "contended_rows(load>2.5)": sum(r["loadavg_start"] > 2.5 for r in rr)}
    return {"prereg_sha": prereg_sha, "data": res, "primary": prim, "primary_IUT_pass": iut, "gates": gates, "CONFIRMED": confirmed,
            "secondary": sec, "descriptive": desc, "per_target_robust": {a: [round(float(x), 2) for x in R[a]] for a in ARMS}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("rows_dir"); ap.add_argument("out"); ap.add_argument("--prereg-sha", required=True)
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--expect-rows", type=int, default=None); a = ap.parse_args()
    out = score(a.rows_dir, a.prereg_sha, a.seeds, a.expect_rows); Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("primary", "primary_IUT_pass", "CONFIRMED", "secondary")}, indent=1, default=str))
    print(json.dumps({k: v for k, v in out["gates"].items() if k != "necessity_detail"}, default=str))
