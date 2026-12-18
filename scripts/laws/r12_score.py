"""R12 scoring (EXPLORATORY). 0 simulations.

  python3 -I scripts/laws/r12_score.py pilot var/r12/pilot1 var/r12/pilot1-score.json
  python3 -I scripts/laws/r12_score.py main  var/r12/main1  var/r12/main1-score.json
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

J = math.log(1.01) - math.log(0.99)
WIDE_TOL = 2e-3  # bisection tolerance (1e-3 per side): a measured width >= J - 2e-3 counts as 'wide' (conservative)


def load(d):
    return [json.loads(l) for l in open(Path(d) / "rows.jsonl")]


def q(x, ps=(25, 50, 75)):
    x = [v for v in x if v is not None]
    return [round(float(np.percentile(x, p)), 4) for p in ps] if x else None


def signflip(d, n=100000, seed=0):
    rng = np.random.default_rng(seed); obs = float(d.mean())
    null = np.concatenate([(rng.choice([1.0, -1.0], (10000, len(d))) * d).mean(1) for _ in range(n // 10000)])
    return obs, float((null >= obs - 1e-12).mean())


def pilot(rows):
    out = {}; units = {(tuple(r["combo"]), r["seed"]) for r in rows}
    hits = {(tuple(r["combo"]), r["seed"]) for r in rows if r["variant"] == "K" and r["hit"]}
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    for v, rs in by.items():
        hr = [r for r in rs if r["hit"]]
        q16 = [r["verify"]["vertex16_pass"] / 16 for r in hr]
        out[v] = {"rows": len(rs), "hit_rows": len(hr), "robust": sum(r["verify"]["robust_1pct"] for r in hr),
                  "q16_mean": round(float(np.mean(q16)), 4) if q16 else None,
                  "judge_maxD_median": q([r["verify"]["judge_maxD"] for r in hr], (50,)),
                  "cpu_s": round(sum(r["cost"]["cpu_total_s"] for r in rs), 1),
                  "stage2_hitfrac_lt_0.05": round(float(np.mean([r.get("stage2_hit_frac", 1) < 0.05 for r in hr])), 3) if hr else None,
                  "via": dict(Counter(r["final"]["via"] for r in hr)),
                  "sims_mean": round(float(np.mean([r["sims"] for r in rs])), 1)}
    choice = {}
    for fam in ("KW", "KM", "KDC", "KDCr"):
        cand = [(v, s) for v, s in out.items() if v.split()[0] == fam]
        best = max(s["q16_mean"] or 0 for _, s in cand)
        tied = [(v, s) for v, s in cand if (s["q16_mean"] or 0) >= best - 0.005]
        tied.sort(key=lambda vs: (-vs[1]["robust"], vs[1]["cpu_s"]))
        choice[fam] = tied[0][0]
    kdc = out[choice["KDC"]]
    return {"units": len(units), "stage1_hit_units": len(hits), "variants": out, "choice": choice,
            "R2_abandon": (kdc["stage2_hitfrac_lt_0.05"] or 0) > 0.30,
            "cpu_h_total": round(sum(r["cost"]["cpu_total_s"] for r in rows) / 3600
                                 + sum(r["verify"]["verify_cost"]["cpu_total_s"] for r in rows if r.get("verify_charged")) / 3600, 4)}


def main(rows):
    ARMS = ["K", "KR", "KM", "KW", "KDC", "KDC-rand"]
    T = sorted({tuple(r["combo"]) for r in rows}); S = sorted({r["seed"] for r in rows})
    R = {(tuple(r["combo"]), r["arm"], r["seed"]): r for r in rows}
    dup = sum(v > 1 for v in Counter((tuple(r["combo"]), r["arm"], r["seed"]) for r in rows).values())
    out = {"rows": len(rows), "targets": len(T), "seeds": S, "duplicates": dup, "arms": {}}
    stage1_cpu = {(tuple(r["combo"]), r["seed"]): r["stage1_cost"]["cpu_total_s"] for r in rows if r["arm"] == "K"}
    for a in ARMS:
        rs = [R[(k, a, s)] for k in T for s in S if (k, a, s) in R]
        if not rs:
            continue
        hr = [r for r in rs if r["hit"]]; rob = [r for r in hr if r["verify"]["robust_1pct"]]
        cpu2 = sum(r["cost"]["cpu_total_s"] for r in rs)
        cpu_attr = cpu2 + (sum(stage1_cpu.get((tuple(r["combo"]), r["seed"]), 0) for r in rs) if a in ("KM", "KW", "KDC", "KDC-rand") else 0)
        vcpu = sum(r["verify"]["verify_cost"]["cpu_total_s"] for r in hr if r.get("verify_charged"))
        out["arms"][a] = {
            "rows": len(rs), "raw_hits": len(hr), "robust_hits": len(rob),
            "raw_targets_any": len({tuple(r["combo"]) for r in hr}), "robust_targets_any": len({tuple(r["combo"]) for r in rob}),
            "robust_targets_majority": int(sum(np.mean([R[(k, a, s)]["robust_hit"] if "robust_hit" in R[(k, a, s)] else
                                                        (R[(k, a, s)]["hit"] and R[(k, a, s)]["verify"]["robust_1pct"]) for s in S if (k, a, s) in R]) >= .5 for k in T)),
            "robust_rate_given_hit": round(len(rob) / max(1, len(hr)), 4),
            "keep_mean": {p: round(float(np.mean([r["verify"]["keep_of_4"][p] / 4 for r in hr])), 4) for p in ("0.005", "0.01", "0.02")} if hr else None,
            "q16_mean": round(float(np.mean([r["verify"]["vertex16_pass"] / 16 for r in hr])), 4) if hr else None,
            "gauss8_mean": round(float(np.mean([r["verify"]["gauss8_pass"] / 8 for r in hr])), 4) if hr else None,
            "judge_maxD_q": q([r["verify"]["judge_maxD"] for r in hr]), "judge_maxD_q_nonrobust": q([r["verify"]["judge_maxD"] for r in hr if not r["verify"]["robust_1pct"]]),
            "margin_q": q([r["final"]["margin"] for r in hr]), "via": dict(Counter(r["final"]["via"] for r in hr)),
            "sims_mean": round(float(np.mean([r["sims"] for r in rs])), 1), "stage2_sims_mean": round(float(np.mean([r.get("stage2_sims", 0) for r in hr])), 1) if hr else None,
            "cpu_s_own": round(cpu2, 1), "cpu_s_attributed_incl_stage1": round(cpu_attr, 1), "verify_cpu_s": round(vcpu, 1),
            "verify_sims": int(sum(r["verify"]["verify_sims"] for r in hr if r.get("verify_charged"))),
            "wall_s_own": round(sum(r["cost"]["wall_s"] for r in rs), 1),
            "cpu_s_per_robust_hit_attr": round(cpu_attr / len(rob), 2) if rob else None,
            "loadavg_mean": round(float(np.mean([r["loadavg"][0] for r in rs])), 2)}
    # tests (exploratory)
    def rate(a):
        return np.array([np.mean([bool(R[(k, a, s)]["hit"] and R[(k, a, s)]["verify"]["robust_1pct"]) for s in S if (k, a, s) in R] or [0]) for k in T])

    def test(a1, a2):
        dl = rate(a1) - rate(a2); obs, p = signflip(dl)
        return {"diff": round(obs, 4), "p_explor": round(p, 5), "pos_neg_zero": [int((dl > 0).sum()), int((dl < 0).sum()), int((dl == 0).sum())]}
    tests = {}
    if all(a in out["arms"] for a in ARMS):
        iut = {}
        for nm, a in (("IUT-1 KW", "KW"), ("IUT-2 KDC", "KDC")):
            t1, t2 = test(a, "K"), test(a, "KR"); iut[nm] = {f"{a}>K": t1, f"{a}>KR": t2, "p_iut": max(t1["p_explor"], t2["p_explor"])}
        order = sorted(iut, key=lambda n: iut[n]["p_iut"]); stop = False
        for i, n in enumerate(order):
            thr = 0.05 / (len(order) - i); iut[n]["holm_thr"] = thr; iut[n]["reject"] = (not stop) and iut[n]["p_iut"] < thr; stop = stop or not iut[n]["reject"]
        sec = {"KW>KM": test("KW", "KM"), "KM>K": test("KM", "K"), "KDC>KDC-rand": test("KDC", "KDC-rand")}
        order = sorted(sec, key=lambda n: sec[n]["p_explor"]); stop = False
        for i, n in enumerate(order):
            thr = 0.05 / (len(order) - i); sec[n]["holm_thr"] = round(thr, 4); sec[n]["reject"] = (not stop) and sec[n]["p_explor"] < thr; stop = stop or not sec[n]["reject"]
        tests = {"primary_IUT_holm": iut, "secondary_holm": sec, "descr": {"KR>K": test("KR", "K"), "KDC-rand>K": test("KDC-rand", "K"), "KW>KDC": test("KW", "KDC")},
                 "raw_KR_vs_K": {"KR": out["arms"]["KR"]["raw_hits"], "K": out["arms"]["K"]["raw_hits"]}}
    out["tests_exploratory"] = tests
    # unique verified laws (verification is per law; K/KM/KW/KDC/KDC-rand often share x*)
    V = {}
    for r in rows:
        if r["hit"]:
            V[(tuple(r["combo"]), r["seed"], r["final"]["law"])] = (r["verify"], r["arm"])
    # sensitivity by role
    role_n = Counter(); role_f = Counter(); pos_f = Counter(); interact = Counter(); fail_n = 0
    for (k, s, law), (v, a) in V.items():
        for i, (sg, rl) in enumerate(zip(v["single"], v["roles"])):
            role_n[rl] += 1; role_f[rl] += not all(sg)
        nonrob = (not v["robust_1pct"]) or v["vertex16_pass"] < 16
        if nonrob:
            fail_n += 1; interact["all_single_pass"] += v["all_single_pass"]
            interact["n_single_fail_1"] += len(v["single_fail_idx"]) == 1; interact["n_single_fail_ge2"] += len(v["single_fail_idx"]) >= 2
    out["sensitivity"] = {"unique_laws": len(V), "single_fail_rate_by_role": {rl: {"n": role_n[rl], "fail": role_f[rl], "rate": round(role_f[rl] / role_n[rl], 4)} for rl in role_n},
                          "nonrobust_laws(judge fail or q16<16)": fail_n,
                          "of_which_all_single_pass(interaction-only)": interact["all_single_pass"],
                          "of_which_exactly_1_single_fail": interact["n_single_fail_1"], "of_which_ge2_single_fail": interact["n_single_fail_ge2"],
                          "robust_laws_with_single_fail": sum(1 for v, _ in V.values() if v["robust_1pct"] and not v["all_single_pass"])}
    # judge robust vs all-single-pass / q16 crosstab
    ct = Counter((v["robust_1pct"], v["all_single_pass"]) for v, _ in V.values())
    nar = [v for v, _ in V.values() if any(w["width"] < J - WIDE_TOL for w in v["section"].values())]
    wid = [v for v, _ in V.values() if not any(w["width"] < J - WIDE_TOL for w in v["section"].values())]
    out["sensitivity"]["judge_robust_rate_narrow_axis_laws"] = [len(nar), round(float(np.mean([v["robust_1pct"] for v in nar])), 4) if nar else None]
    out["sensitivity"]["judge_robust_rate_wide_laws"] = [len(wid), round(float(np.mean([v["robust_1pct"] for v in wid])), 4) if wid else None]
    out["sensitivity"]["q16_all16_rate_narrow_axis_laws"] = round(float(np.mean([v["vertex16_pass"] == 16 for v in nar])), 4) if nar else None
    out["sensitivity"]["q16_all16_rate_wide_laws"] = round(float(np.mean([v["vertex16_pass"] == 16 for v in wid])), 4) if wid else None
    out["sensitivity"]["crosstab_robust_x_allsingle"] = {f"robust={a},allsingle={b}": c for (a, b), c in ct.items()}
    # volume (KDC)
    kd = [R[(k, "KDC", s)] for k in T for s in S if (k, "KDC", s) in R and R[(k, "KDC", s)]["hit"] and R[(k, "KDC", s)].get("info", {}).get("vol_ratio_to_robust_box") is not None]
    if kd:
        vr = np.array([r["info"]["vol_ratio_to_robust_box"] for r in kd]); rb = np.array([r["verify"]["robust_1pct"] for r in kd], float)
        q16 = np.array([r["verify"]["vertex16_pass"] for r in kd], float)
        out["volume_KDC"] = {"rows": len(kd), "vol_ratio_q": q(list(vr), (10, 25, 50, 75, 90)), "share_ratio_lt_1": round(float((vr < 1).mean()), 4),
                             "spearman_vs_robust": [round(float(x), 4) for x in stats.spearmanr(vr, rb)] if rb.std() > 0 else None,
                             "spearman_vs_q16": [round(float(x), 4) for x in stats.spearmanr(vr, q16)] if q16.std() > 0 else None,
                             "robust_rate_ratio_lt_1": round(float(rb[vr < 1].mean()), 4) if (vr < 1).any() else None,
                             "robust_rate_ratio_ge_1": round(float(rb[vr >= 1].mean()), 4) if (vr >= 1).any() else None,
                             "stage2_hitfrac_q": q([r["stage2_hit_frac"] for r in kd]), "share_hitfrac_lt_0.05": round(float(np.mean([r["stage2_hit_frac"] < 0.05 for r in kd])), 4),
                             "centre_shift_linf_q": q([r["info"]["centre_shift_linf"] for r in kd])}
    # not-found vs non-existence (per target)
    cls = {}; detail = {}
    for k in T:
        rs = [R[(k, a, s)] for a in ARMS for s in S if (k, a, s) in R]
        hr = [r for r in rs if r["hit"]]
        laws = {(r["seed"], r["final"]["law"]): r["verify"] for r in hr}
        if not hr:
            c = "NOHIT"
        elif any(r["verify"]["robust_1pct"] for r in hr):
            c = "FOUND"
        else:
            wide = [v for v in laws.values() if all(w["width"] >= J - WIDE_TOL for w in v["section"].values())]
            c = "NEAR" if wide else "STIFF-LOCAL"
        N = len(laws)
        stiff_roles = Counter()
        for v in laws.values():
            narrow = [w["role"] for w in v["section"].values() if w["width"] < J - WIDE_TOL]
            for rl in set(narrow):
                stiff_roles[rl] += 1
        detail["|".join(k)] = {"class": c, "unique_hit_laws": N, "robust_laws": sum(v["robust_1pct"] for v in laws.values()),
                               "wide_laws": sum(all(w["width"] >= J - WIDE_TOL for w in v["section"].values()) for v in laws.values()),
                               "rho_upper95(3/N)": round(3 / N, 4) if (c == "STIFF-LOCAL" and N) else None,
                               "narrow_axis_roles(law count)": dict(stiff_roles),
                               "max_q16": max((v["vertex16_pass"] for v in laws.values()), default=None),
                               "min_judge_maxD": min((v["judge_maxD"] for v in laws.values()), default=None),
                               "best_min_section_width": max(((v["min_section_width"] if v["min_section_width"] is not None else J) for v in laws.values()), default=None)}
        cls[c] = cls.get(c, 0) + 1
    out["existence"] = {"counts": cls, "targets": detail, "J": J, "wide_tol": WIDE_TOL}
    # cost totals
    out["cpu_h_total_actual"] = round((sum(r["cost"]["cpu_total_s"] for r in rows) + sum(r["verify"]["verify_cost"]["cpu_total_s"] for r in rows if r.get("verify_charged"))) / 3600, 4)
    out["stage1_cpu_s"] = round(sum(stage1_cpu.values()), 1)
    out["wall_h_rows"] = round((sum(r["cost"]["wall_s"] for r in rows) + sum(r["verify"]["verify_cost"]["wall_s"] for r in rows if r.get("verify_charged"))) / 3600, 4)
    return out


if __name__ == "__main__":
    mode, d, o = sys.argv[1:4]; rows = load(d)
    res = pilot(rows) if mode == "pilot" else main(rows)
    Path(o).write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print(json.dumps({k: v for k, v in res.items() if k not in ("variants", "existence")} if mode == "main" else res, indent=1, default=str)[:6000])
