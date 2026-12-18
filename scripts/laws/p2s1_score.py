"""P2 stage 1 scoring (PREREG-P2S1 §5/§6, descriptive; 0 simulations). Reads var/p2/stage1/{s1/rows.jsonl, s1/streams,
targets.json, lookup.json}. Dry runs (var/p2/stage1/dry1..3) are NOT read.

  python scripts/laws/p2s1_score.py <out_json>

Paired test: target-level sign-flip permutation (copy of scripts/laws/int1_score.py `signflip_p`/`paired` at
genesis/integration-01, 100k permutations, one-sided H0 mean(d) <= 0, margin 0), descriptive only (PREREG §6).
Contended wall clock: rows whose run interval [stream mtime - wall_s, stream mtime] overlaps 09:24-09:45 KST 12-18.
"""
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S1 = ROOT / "var/p2/stage1/s1"
ARMS = ["K", "A+K", "A(v4)", "R", "Rrand", "A+"]
KST = timezone(timedelta(hours=9))
CONT = (datetime(2026, 12, 18, 9, 24, tzinfo=KST).timestamp(), datetime(2026, 12, 18, 9, 45, tzinfo=KST).timestamp())
N_PERM = 100_000


def signflip_p(d, n_perm=N_PERM, seed=0, chunk=10_000):
    d = np.asarray(d, dtype=np.float64); t_obs = d.mean(); rng = np.random.default_rng(seed); ge = 0
    for start in range(0, n_perm, chunk):
        k = min(chunk, n_perm - start)
        s = rng.integers(0, 2, size=(k, d.size), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
        ge += int(np.count_nonzero(s @ d / d.size >= t_obs - 1e-12))
    return (1 + ge) / (1 + n_perm), t_obs


def paired(x, y, margin=0.0, seed=0):
    keys = sorted(set(x) & set(y)); xv = np.array([x[k] for k in keys]); yv = np.array([y[k] for k in keys])
    p, _ = signflip_p(xv - yv - margin, seed=seed)
    return {"n": len(keys), "diff": round(float((xv - yv).mean()), 4), "margin": margin, "p": round(p, 5)}


def boot(x, y, B=10000, seed=0):
    keys = sorted(x); xv = np.array([x[k] for k in keys]); yv = np.array([y[k] for k in keys]); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(B, len(keys))); d = (xv[idx] - yv[idx]).sum(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def q(v, ps=(25, 50, 75)):
    return [round(float(np.percentile(v, p)), 4) for p in ps] if len(v) else None


def main(out):
    rows = [json.loads(l) for l in open(S1 / "rows.jsonl")]
    T = json.load(open(ROOT / "var/p2/stage1/targets.json")); T30 = {tuple(k) for k in T["never_hit_by_any_E1_or_INT_arm"]}
    targets = [tuple(k) for k in T["targets"]]
    assert len(rows) == 864 and Counter((r["arm"], r["seed"]) for r in rows) == Counter({(a, s): 48 for a in ARMS for s in (0, 1, 2)})
    assert len({(tuple(r["combo"]), r["arm"], r["seed"]) for r in rows}) == 864
    for r in rows:
        p = S1 / r["stream"]; z = np.load(p); r["_D"] = z["D"]; r["_t"] = z["t"]; end = os.path.getmtime(p)
        r["_start"] = end - r["wall_s"]; r["_end"] = end
        r["_contended"] = r["_start"] < CONT[1] and end > CONT[0]
        assert len(r["_D"]) == r["sims"]
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    first_start = min(r["_start"] for r in rows); last_end = max(r["_end"] for r in rows)
    gap = sorted((r["_start"], r["_end"]) for r in rows); maxgap = max((b[0] - a[1], a[1], b[0]) for a, b in zip(gap, gap[1:]))
    res = {"rows": len(rows), "first_row_start": datetime.fromtimestamp(first_start, KST).isoformat(),
           "last_row_end": datetime.fromtimestamp(last_end, KST).isoformat(),
           "largest_idle_gap": {"s": round(maxgap[0], 1), "from": datetime.fromtimestamp(maxgap[1], KST).isoformat(),
                                "to": datetime.fromtimestamp(maxgap[2], KST).isoformat()},
           "contended_rows": sum(r["_contended"] for r in rows), "arms": {}}
    pertarget = {}; perrate = {}
    CK = [10, 25, 50, 100, 150, 200, 300]
    for a in ARMS:
        rs = by[a]; hits = [r for r in rs if r["hit"]]
        ht = defaultdict(list)
        for r in rs:
            ht[tuple(r["combo"])].append(bool(r["hit"]))
        pertarget[a] = {k: float(any(v)) for k, v in ht.items()}; perrate[a] = {k: float(np.mean(v)) for k, v in ht.items()}
        robust = [r for r in hits if r["verify"]["perturb_keep_6of6"] == 1.0]
        anytime = {s: round(sum(r["hit"] and r["sims_to_hit"] <= s for r in rs) / len(rs), 4) for s in CK}
        bestD = {s: round(float(np.median([float(np.min(r["_D"][:s])) for r in rs])), 4) for s in CK}
        unc = [r for r in rs if not r["_contended"]]
        # same-wall-clock (aux): cap = A+ wall for the same (target, seed)
        aplus = {(tuple(r["combo"]), r["seed"]): r["wall_s"] for r in by["A+"]}
        same_w = sum(r["hit"] and float(r["_t"][r["sims_to_hit"] - 1]) <= aplus[(tuple(r["combo"]), r["seed"])] for r in rs)
        same_w_unc = sum(r["hit"] and not r["_contended"] and float(r["_t"][r["sims_to_hit"] - 1]) <= aplus[(tuple(r["combo"]), r["seed"])]
                         for r in rs)
        d = {"hit_rows": len(hits), "hit_rate_144": round(len(hits) / len(rs), 4),
             "targets_hit_48": int(sum(pertarget[a].values())),
             "targets_hit_30subset": int(sum(v for k, v in pertarget[a].items() if k in T30)),
             "hit_rows_30subset": sum(r["hit"] for r in rs if tuple(r["combo"]) in T30),
             "targets_majority_ge2of3": sum(sum(v) >= 2 for v in ht.values()),
             "targets_all3": sum(all(v) for v in ht.values()),
             "per_seed_targets": [sum(r["hit"] for r in rs if r["seed"] == s) for s in (0, 1, 2)],
             "robust_hit_rows(perturb4/4)": len(robust), "robust_targets": len({tuple(r["combo"]) for r in robust}),
             "perturb_keep_mean": round(float(np.mean([r["verify"]["perturb_keep_6of6"] for r in hits])), 3) if hits else None,
             "hit_margin_q": q([r["best_margin"] for r in hits]), "hit_margin_lt_0.02": sum(r["best_margin"] < 0.02 for r in hits),
             "sims_to_hit_mean": round(float(np.mean([r["sims_to_hit"] for r in hits])), 1) if hits else None,
             "sims_to_hit_median": float(np.median([r["sims_to_hit"] for r in hits])) if hits else None,
             "anytime_hit_rate_at_sims": anytime, "median_best_D_at_sims": bestD,
             "best_D_miss_median": round(float(np.median([r["best_D"] for r in rs if not r["hit"]])), 4) if len(hits) < len(rs) else None,
             "search_sims_total": sum(r["sims"] for r in rs),
             "verify_sims_total": sum(r["verify"]["verify_sims"] for r in hits),
             "wall_s_total": round(sum(r["wall_s"] for r in rs), 1), "cpu_s_total": round(sum(r["cpu_s"] for r in rs), 1),
             "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rs])), 3),
             "wall_s_mean_uncontended": round(float(np.mean([r["wall_s"] for r in unc])), 3),
             "cpu_s_mean_uncontended": round(float(np.mean([r["cpu_s"] for r in unc])), 3),
             "wall_per_sim_ms_uncontended": round(1000 * sum(r["wall_s"] for r in unc) / sum(r["sims"] for r in unc), 2),
             "contended_rows": sum(r["_contended"] for r in rs),
             "wall_s_to_hit_median": round(float(np.median([float(r["_t"][r["sims_to_hit"] - 1]) for r in hits])), 3) if hits else None,
             "same_wall_clock_hits(cap=A+ wall)": same_w, "same_wall_clock_hits_uncontended": same_w_unc,
             "complexity_hits_median": {k: float(np.median([r["complexity"][k] for r in hits])) for k in ("nodes", "depth", "n_consts", "mdl_bits")} if hits else None,
             "grammar_hits": dict(Counter(("v2" if r["grammar"]["v2"] else "v3" if r["grammar"]["v3"] else "v4" if r["grammar"]["v4"] else "none") for r in hits)),
             "gauss_or_step_hits": sum(("gauss" in r["ops"] or "step" in r["ops"]) for r in hits)}
        if a in ("K", "A+K", "R", "Rrand"):
            d["cma_gens_mean"] = round(float(np.mean([r["opt"].get("gens", 0) for r in rs])), 2)
            d["cma_restarts_mean"] = round(float(np.mean([r["opt"].get("restarts", 0) for r in rs])), 2)
        if a in ("A+K", "A(v4)"):
            d["hit_in_a_phase"] = sum(r["hit"] and r["sims_to_hit"] <= 100 for r in rs)
            d["hit_via"] = dict(Counter(r["best_via"] for r in hits))
        if a in ("K", "R", "Rrand"):
            d["start_D_q(best of 3)"] = q([min(r["start_D"]) for r in rs])
        if a == "R":
            ds = [r["distill"] for r in hits]; ok = [x for x in ds if x["distilled_ok"]]
            d["distill"] = {"hits": len(ds), "distilled_ok": len(ok), "share": round(len(ok) / len(ds), 4),
                            "targets_distilled_ok": len({tuple(r["combo"]) for r in hits if r["distill"]["distilled_ok"]}),
                            "kept_lambda": dict(Counter(x["kept"]["lambda"] for x in ok)),
                            "kept_grammar_v3_ok": sum(next(t for t in x["tries"] if t["lambda"] == x["kept"]["lambda"])["grammar_v3"] is None for x in ok),
                            "kept_depth": dict(Counter(next(t for t in x["tries"] if t["lambda"] == x["kept"]["lambda"])["depth"] for x in ok)),
                            "kept_n_terms_q": q([next(t for t in x["tries"] if t["lambda"] == x["kept"]["lambda"])["n_terms"] for x in ok]),
                            "kept_stable_terms_q": q([next(t for t in x["tries"] if t["lambda"] == x["kept"]["lambda"])["stable_terms(incl>=0.6)"] for x in ok]),
                            "kept_complexity_median": {k: float(np.median([x["kept"]["complexity"][k] for x in ok])) for k in ("nodes", "depth", "n_consts", "mdl_bits")},
                            "kept_perturb_keep_mean": round(float(np.mean([x["kept"]["verify"]["perturb_keep_6of6"] for x in ok])), 3),
                            "kept_robust(4/4)": sum(x["kept"]["verify"]["perturb_keep_6of6"] == 1.0 for x in ok),
                            "distill_cpu_s_total": round(sum(x["distill_cpu_s"] for x in ds), 1),
                            "pysindy_cpu_s_total": round(sum(x["pysindy_cpu_s"] for x in ds), 1),
                            "lambdas_tried_mean": round(float(np.mean([len(x["tries"]) for x in ds])), 2),
                            "reconfirm_sims_total": sum(x["reconfirm_sims"] for x in ds),
                            "state_sample_python_sims": sum(x["state_sample_python_sims"] for x in ds),
                            "verify_sims_distilled": sum(x["kept"]["verify"]["verify_sims"] for x in ok),
                            "best_reconfirm_D_failed_q": q([min(t["reconfirm_D"] for t in x["tries"] if t["reconfirm_D"] is not None)
                                                            for x in ds if not x["distilled_ok"] and any(t["reconfirm_D"] is not None for t in x["tries"])]),
                            "r2_last_lambda_q": q([min(x["tries"][-1]["r2"]) for x in ds])}
        res["arms"][a] = d
    # §6 go/no-go
    R = res["arms"]["R"]["targets_hit_48"]; others = {a: res["arms"][a]["targets_hit_48"] for a in ARMS if a != "R"}
    best = max(others.values()); best_arm = [a for a, v in others.items() if v == best]
    dist = res["arms"]["R"]["distill"]
    res["go_nogo"] = {"R_targets": R, "others": others, "max_others": best, "best_arm": best_arm, "R_minus_max": R - best,
                      "cond1_R>=max+5": R >= best + 5, "cond2_distill>=50%": dist["share"] >= 0.5,
                      "nogo_R<=max+2": R <= best + 2,
                      "verdict": "No-go" if R <= best + 2 else ("Go?" if R >= best + 5 else "Indeterminate")}
    stats = {}
    for a in ARMS:
        if a == "R":
            continue
        stats[a] = {"targets_any": paired(pertarget["R"], pertarget[a]), "targets_any_reverse": paired(pertarget[a], pertarget["R"]),
                    "rate": paired(perrate["R"], perrate[a]), "boot95_R_minus_arm_targets": boot(pertarget["R"], pertarget[a])}
    res["paired_R_vs"] = stats
    # pairwise union / exclusivity
    hitT = {a: {k for k, v in pertarget[a].items() if v} for a in ARMS}
    res["union_all_arms_targets"] = len(set().union(*hitT.values()))
    res["union_all_arms_30subset"] = len(set().union(*hitT.values()) & T30)
    res["R_only_targets"] = sorted("|".join(k) for k in hitT["R"] - set().union(*[hitT[a] for a in ARMS if a != "R"]))
    res["only_targets_by_arm"] = {a: len(hitT[a] - set().union(*[hitT[b] for b in ARMS if b != a])) for a in ARMS}
    res["R_subset_of_K_or_Rrand"] = len(hitT["R"] - hitT["K"] - hitT["Rrand"])
    res["never_hit_targets"] = len(set(targets) - set().union(*hitT.values()))
    res["lookup"] = json.load(open(ROOT / "var/p2/stage1/lookup.json"))
    res["cpu_h_total"] = round(sum(r["cpu_s"] for r in rows) / 3600, 3)
    res["wall_h_sum_rows"] = round(sum(r["wall_s"] for r in rows) / 3600, 3)
    res["meta"] = [json.load(open(p)) for p in sorted(S1.glob("meta-*.json"))]
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("arms", "lookup", "meta")}, indent=1, default=str))
    for a in ARMS:
        x = res["arms"][a]
        print(a, x["hit_rows"], x["targets_hit_48"], x["targets_hit_30subset"], x["targets_majority_ge2of3"], x["robust_hit_rows(perturb4/4)"],
              x["robust_targets"], x["sims_to_hit_mean"], x["wall_s_mean_uncontended"], x["contended_rows"])


if __name__ == "__main__":
    main(sys.argv[1])
