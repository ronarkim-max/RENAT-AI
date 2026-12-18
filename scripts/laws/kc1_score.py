"""KC1 scoring (PREREG-KC1 §5–§7). Committed before the main run. 0 simulations.

  python scripts/laws/kc1_score.py var/p2/kc1/<tag> <out.json> [--expect 1080]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_core as E  # noqa: E402
from int1_data import ser, parse  # noqa: E402
from genesis import law_task  # noqa: E402

ARMS = ["A", "K", "A+K", "LK", "X", "KR"]
V3 = set(law_task.ops_for(3)) | {"add", "sub", "mul", "max", "min"}
CHECKPTS = [10, 25, 50, 100, 200, 300]
ARCHIVE = {"training_archive(data.jsonl)": {"build_sims_approx": 400000, "bytes": 38606537,
                                            "used_by": "K, LK, X, KR starts (nearest hinge) and arm A's training data"},
           "probe_archive": {"build_sims": 600000, "build_s_recorded": 2085, "bytes": 41465934},
           "A_models_dev3_bytes_approx": 11 * 2 ** 20}


def skel(e):
    if isinstance(e, tuple):
        return ("c",) if e[0] == "c" else (e[0],) + tuple(skel(x) for x in e[1:])
    return e


def law_skel(L):
    return json.dumps({"n": L["n"], "f": [skel(f) for f in L["f"]], "out": skel(L["out"])})


def tupl(x):
    return tuple(tupl(i) for i in x) if isinstance(x, list) else x


def from_json(jl):
    return {"n": jl["n"], "f": [tupl(f) for f in jl["f"]], "out": tupl(jl["out"]), "scale": jl["scale"]}


def ops_of(L):
    s = set()

    def w(e):
        if isinstance(e, tuple):
            if e[0] not in ("c", "var", "u"):
                s.add(e[0])
            for x in e[1:]:
                w(x)
    for e in list(L["f"]) + [L["out"]]:
        w(e)
    return s


def signflip(d, n=100000, seed=0):
    rng = np.random.default_rng(seed); obs = d.mean()
    null = np.concatenate([(rng.choice([1.0, -1.0], (10000, len(d))) * d).mean(1) for _ in range(n // 10000)])
    up = float((null >= obs - 1e-12).mean()); lo = float((null <= obs + 1e-12).mean())
    return obs, up, lo


def boot(d, n=10000, seed=0):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (n, len(d))); m = d[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main(a):
    d = Path(a.dir); rows = [json.loads(l) for fp in sorted(d.glob("rows*.jsonl")) for l in open(fp)]
    keys = Counter((tuple(r["combo"]), r["arm"], r["seed"]) for r in rows); dup = sum(v > 1 for v in keys.values())
    T = sorted({tuple(r["combo"]) for r in rows}); S = sorted({r["seed"] for r in rows})
    R = {(tuple(r["combo"]), r["arm"], r["seed"]): r for r in rows}
    out = {"rows": len(rows), "expected": a.expect, "duplicates": dup, "targets": len(T), "seeds": S, "archive_costs": ARCHIVE}
    # probe witnesses of the targets (lookup baseline + classification)
    lib = E.Lib(); wit = {}
    for line in open(E.ROOT / "var/e1/probe.jsonl"):
        r = json.loads(line); k = tuple(r["k"])
        if k in T and k not in wit:
            wit[k] = E.build_chain(lib, [tuple(x) for x in r["s"]])[-1]
    data_hits = 0
    for line in open(E.ROOT / "var/e1/data.jsonl"):
        data_hits += any(tuple(k) in T for k in json.loads(line)["k"])
    out["lookup_baseline"] = {"probe_archive_targets": f"{len(wit)}/{len(T)} (0 search sims; by construction of S_new)",
                              "training_archive_targets": data_hits, "note": "S_new = probe-once, untrained combos"}
    # ---------------- per-arm table ----------------
    tab = {}
    streams = {}
    for (k, arm, s), r in R.items():
        z = np.load(d / r["stream"]); streams[(k, arm, s)] = (z["D"], z["t"])
    for arm in ARMS:
        rs = [R[(k, arm, s)] for k in T for s in S if (k, arm, s) in R]
        if not rs:
            continue
        hits = [r for r in rs if r["hit"]]; rob = [r for r in rs if r["robust_hit"]]
        margins = np.array([r["final"]["margin"] for r in hits]) if hits else np.array([np.nan])
        prof = {p: float(np.mean([r["final"]["verify"]["keep_of_4"][p] / 4 for r in hits])) if hits else None for p in ("0.005", "0.01", "0.02")}
        bestD = np.array([r["best"]["D"] if r.get("best") else 10.0 for r in rs]); missD = bestD[[not r["hit"] for r in rs]]
        cont = [r for r in rs if r["loadavg_start"][0] > a.contended]; unc = [r for r in rs if r["loadavg_start"][0] <= a.contended]
        anyt = {}
        for c in CHECKPTS:
            v = [float(np.min(streams[(tuple(r["combo"]), arm, r["seed"])][0][:c])) if len(streams[(tuple(r["combo"]), arm, r["seed"])][0]) else 10.0 for r in rs]
            h = [r["hit"] and r["sims_to_hit"] <= c for r in rs]
            anyt[c] = {"hit_rate": round(float(np.mean(h)), 3), "median_bestD": round(float(np.median(v)), 4)}
        tth = [float(streams[(tuple(r["combo"]), arm, r["seed"])][1][r["sims_to_hit"] - 1]) for r in hits]
        tab[arm] = {"runs": len(rs), "raw_hits": len(hits), "raw_targets_any": len({tuple(r["combo"]) for r in hits}),
                    "robust_hits": len(rob), "robust_targets_any": len({tuple(r["combo"]) for r in rob}),
                    "robust_targets_majority": int(sum(np.mean([R[(k, arm, s)]["robust_hit"] for s in S if (k, arm, s) in R] or [0]) >= .5 for k in T)),
                    "margin_q": [round(float(x), 4) for x in np.nanpercentile(margins, [25, 50, 75])],
                    "margin_lt_0.02": int((margins < 0.02).sum()) if hits else 0, "perturb_keep_mean": prof,
                    "bestD_mean_all": round(float(bestD.mean()), 4), "bestD_median_misses": round(float(np.median(missD)), 4) if len(missD) else None,
                    "sims_sum": int(sum(r["sims"] for r in rs)), "sims_mean": round(float(np.mean([r["sims"] for r in rs])), 1),
                    "verify_sims": int(sum(r["final"]["verify"]["verify_sims"] for r in hits)),
                    "sims_to_hit_median": float(np.median([r["sims_to_hit"] for r in hits])) if hits else None,
                    "wall_s_sum": round(sum(r["wall_s"] for r in rs), 1), "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rs])), 3),
                    "wall_s_mean_uncontended": round(float(np.mean([r["wall_s"] for r in unc])), 3) if unc else None,
                    "wall_to_hit_median_s": round(float(np.median(tth)), 3) if tth else None,
                    "cpu_py_s_sum": round(sum(r["cpu_py_s"] for r in rs), 1),
                    "cpu_rust_s_sum": round(sum(r["cpu_rust_s"] or 0 for r in rs), 1), "cpu_rust_missing_rows": sum(r["cpu_rust_s"] is None for r in rs),
                    "cpu_total_s_sum": round(sum((r["cpu_total_s"] or r["cpu_py_s"]) for r in rs), 1),
                    "ms_per_sim_uncontended": round(1000 * sum(r["wall_s"] for r in unc) / max(1, sum(r["sims"] for r in unc)), 2) if unc else None,
                    "loadavg_start_mean": round(float(np.mean([r["loadavg_start"][0] for r in rs])), 2), "contended_rows": len(cont),
                    "A_at_100_hits": sum(r["hit"] and r["sims_to_hit"] <= 100 for r in rs) if arm == "A" else None,
                    "anytime": anyt}
        # equal wall clock: cap = A's wall for the same (target, seed)
        if "A" != arm:
            eq = 0
            for r in hits:
                kA = (tuple(r["combo"]), "A", r["seed"])
                if kA in R and streams[(tuple(r["combo"]), arm, r["seed"])][1][r["sims_to_hit"] - 1] <= R[kA]["wall_s"]:
                    eq += 1
            tab[arm]["hits_within_A_wall"] = eq
    out["arms"] = tab
    # ---------------- tests ----------------
    def rate(arm, field):
        return np.array([np.mean([bool(R[(k, arm, s)][field]) for s in S if (k, arm, s) in R] or [0]) for k in T])

    def test(a1, a2, field, side):
        dlt = rate(a1, field) - rate(a2, field); obs, up, lo = signflip(dlt)
        p = up if side == "greater" else min(1.0, 2 * min(up, lo))
        return {"diff_mean": round(float(obs), 4), "p": round(p, 5), "side": side, "boot95": boot(dlt),
                "targets_pos_neg_zero": [int((dlt > 0).sum()), int((dlt < 0).sum()), int((dlt == 0).sum())]}
    tests = {}
    if all(any(r["arm"] == x for r in rows) for x in ("K", "A")):
        prim = test("K", "A", "robust_hit", "greater"); prim["confirmed"] = prim["p"] < 0.05
        tests["PRIMARY K>A robust"] = prim
        fam = [("S1 K>A raw", "K", "A", "hit", "greater"), ("S2 A+K>A robust", "A+K", "A", "robust_hit", "greater"),
               ("S3 LK vs K robust", "LK", "K", "robust_hit", "two-sided"), ("S4 X vs K robust", "X", "K", "robust_hit", "two-sided"),
               ("S5 KR>K robust", "KR", "K", "robust_hit", "greater")]
        sec = {n: test(x, y, f, sd) for n, x, y, f, sd in fam if any(r["arm"] == x for r in rows) and any(r["arm"] == y for r in rows)}
        order = sorted(sec, key=lambda n: sec[n]["p"]); m = len(order); stop = False
        for i, n in enumerate(order):
            thr = 0.05 / (m - i); sec[n]["holm_threshold"] = round(thr, 4)
            sec[n]["holm_reject"] = (not stop) and sec[n]["p"] < thr
            stop = stop or not sec[n]["holm_reject"]
        tests["secondary_holm"] = sec
        tests["descriptive"] = {n: test(x, y, f, "two-sided") for n, x, y, f in (("K vs A+K robust", "K", "A+K", "robust_hit"),
                                                                                 ("K vs A+K raw", "K", "A+K", "hit"), ("X vs K raw", "X", "K", "hit"),
                                                                                 ("LK vs K raw", "LK", "K", "hit"), ("KR vs K raw", "KR", "K", "hit"))}
    out["tests"] = tests
    # ---------------- ability classification of every hit (final law) ----------------
    cls = defaultdict(Counter); anomalies = []
    for (k, arm, s), r in R.items():
        if not r["hit"]:
            continue
        L = from_json(r["final"]["law_json"]); sk = law_skel(L); via = r["final"].get("via", r["hit_law"]["via"])
        ops_ok = ops_of(L) <= V3
        if k in wit and ser(L) == ser(wit[k]):
            c = "archive lookup-equivalent (identical to the probe witness)"
        elif via in ("cma", "lsq", "cmaR"):
            starts = [law_skel(parse(x)) for x in r.get("start_laws", [])]
            if sk in starts:
                c = ("combination+constant (A composition, constants optimised)" if arm == "A+K" else "constant-only (training-archive structure)")
            else:
                c = "UNEXPECTED: constant arm with a structure not among its starts"; anomalies.append([list(k), arm, s])
        elif via == "A":
            c = ("combination (A composition) — same structure as the probe witness" if k in wit and sk == law_skel(wit[k])
                 else "combination (A composition of memory parts, constants inherited)")
        else:
            c = "other:" + via
        if not ops_ok:
            c += " [ops outside v3]"
        cls[arm][c] += 1
    out["classification"] = {a_: dict(v) for a_, v in cls.items()}
    out["classification_note"] = ("structure invention / operator invention / representation invention = 0 by construction: no arm "
                                  "creates new tree structure (K-type arms change constants only; A composes existing memory parts), "
                                  "the executor and operator set are unchanged, the descriptor/target representation is unchanged")
    out["anomalies"] = anomalies
    Path(a.out).write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({"rows": len(rows), "dup": dup, "tests": tests}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("out"); ap.add_argument("--expect", type=int, default=1080)
    ap.add_argument("--contended", type=float, default=2.5); main(ap.parse_args())
