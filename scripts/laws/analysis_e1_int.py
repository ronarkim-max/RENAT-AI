"""Zero-cost analysis (12-18): E1 learned-search combination feasibility + INT root-cause tests.
Reads existing result files only (no training, no search, no simulation). Writes one JSON summary.
Used by research/genesis/analysis-2026-12-18/ANALYSIS-E1-INT.md.

  nice -n 19 python scripts/laws/analysis_e1_int.py [out_json=var/analysis/e1-int-2026-12-18.json]

Everything labelled "est_" is an ESTIMATE from re-combining recorded rows, not a measurement.
"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from int_novelty import info  # noqa: E402

ATTR = ["pace", "regularity", "memory", "gain", "step", "drift"]
COST = {"A": 6.217, "B": 0.83, "C": 0.88}   # RESULTS-E1 rule 6 medians (var/e1/cost.jsonl, uncontended)


def jl(p):
    return [json.loads(x) for x in open(ROOT / p)]


def e1_rows():
    rows = jl("var/e1/final-s1.jsonl") + jl("var/e1/final-s2.jsonl")
    R = defaultdict(dict)   # (set, arm) -> {(combo, tseed, sseed): row}
    for r in rows:
        R[(r["set"], r["arm"])][(tuple(r["combo"]), r["tseed"], r["sseed"])] = r
    return R


def per_combo(R, st, arm):
    d = defaultdict(list)
    for (c, t, s), r in R[(st, arm)].items():
        d[c].append(r["hit"])
    return {c: float(np.mean(v)) for c, v in d.items()}


def a_sims_fit():
    """Linear fit wall_s ~ a + b*sims on uncontended A rows (cost.jsonl)."""
    a = [r for r in jl("var/e1/cost.jsonl") if r["arm"] == "A"]
    x = np.array([r["sims"] for r in a], float); y = np.array([r["wall_s"] for r in a])
    b, c = np.polyfit(x, y, 1)
    return float(c), float(b), len(a)


def task1(R):
    out = {}
    c0, b1, n = a_sims_fit(); out["A_time_fit"] = {"intercept_s": round(c0, 3), "s_per_sim": round(b1, 4), "n": n}
    for st in ("final", "strict30"):
        o = {}
        pc = {a: per_combo(R, st, a) for a in ("A0", "A", "B", "C")}
        combos = sorted(pc["A"])
        o["n_combos"] = len(combos)
        o["rate"] = {a: round(np.mean([pc[a][c] for c in combos]), 4) for a in pc}
        hs = {a: {c for c in combos if pc[a][c] > 0} for a in pc}
        o["combos_hit_any_of_15"] = {a: len(hs[a]) for a in hs}
        o["overlap"] = {"A&B": len(hs["A"] & hs["B"]), "A&C": len(hs["A"] & hs["C"]), "B&C": len(hs["B"] & hs["C"]),
                        "B-A": len(hs["B"] - hs["A"]), "C-A": len(hs["C"] - hs["A"]), "(B|C)-A": len((hs["B"] | hs["C"]) - hs["A"]),
                        "A-B": len(hs["A"] - hs["B"]), "A-(B|C)": len(hs["A"] - hs["B"] - hs["C"]),
                        "A0-A": len(hs["A0"] - hs["A"]), "union_all4": len(hs["A0"] | hs["A"] | hs["B"] | hs["C"])}
        o["only_B_or_C_not_A_combos"] = ["/".join(c) for c in sorted((hs["B"] | hs["C"]) - hs["A"])]
        o["corr_A_B_percombo"] = round(float(np.corrcoef([pc["A"][c] for c in combos], [pc["B"][c] for c in combos])[0, 1]), 3)
        o["corr_B_C_percombo"] = round(float(np.corrcoef([pc["B"][c] for c in combos], [pc["C"][c] for c in combos])[0, 1]), 3)
        o["A_ge_0.5_and_B_0"] = sum(pc["A"][c] >= 0.5 and pc["B"][c] == 0 for c in combos)
        o["B_ge_0.5_and_A_0"] = sum(pc["B"][c] >= 0.5 and pc["A"][c] == 0 for c in combos)
        # dispersion: per-combo hit fractions vs a binomial with one common p (random-miss null)
        disp = {}
        for a in ("A", "B", "C"):
            f = np.array([pc[a][c] for c in combos]); p = f.mean()
            disp[a] = {"var_obs": round(float(f.var()), 4), "var_binom15": round(float(p * (1 - p) / 15), 4),
                       "frac_combos_0": round(float((f == 0).mean()), 3), "frac_combos_ge_0.8": round(float((f >= 0.8).mean()), 3)}
        o["dispersion"] = disp
        # within-combo: do B hits depend on the trained model (tseed)?
        dep = {}
        for a in ("A", "B", "C"):
            cnt = Counter()
            for c in combos:
                ts = defaultdict(int)
                for (cc, t, s), r in R[(st, a)].items():
                    if cc == c:
                        ts[t] += r["hit"]
                k = sum(v > 0 for v in ts.values())
                if k:
                    cnt[k] += 1
            dep[a] = {f"hit_by_{k}_of_3_tseeds": cnt[k] for k in (1, 2, 3)}
        o["tseed_dependence"] = dep
        # per attribute value: A and B rates, B-A
        av = {}
        for i, name in enumerate(ATTR):
            for v in sorted({c[i] for c in combos}):
                cs = [c for c in combos if c[i] == v]
                av[f"{name}={v}"] = {"n": len(cs), "A": round(np.mean([pc["A"][c] for c in cs]), 3),
                                     "B": round(np.mean([pc["B"][c] for c in cs]), 3), "C": round(np.mean([pc["C"][c] for c in cs]), 3)}
        o["by_attr"] = av
        # restart estimates (per (combo,tseed) p over 5 sseeds, combination-unit average)
        est = {}
        for a in ("B", "C"):
            k_eq = COST["A"] / COST[a]
            res = {}
            for k in (1, 5, 7, k_eq):
                vals = defaultdict(list)
                for c in combos:
                    for t in (10, 11, 12):
                        hits = [R[(st, a)][(c, t, s)]["hit"] for s in range(5)]
                        p = np.mean(hits)
                        vals[c].append(any(hits) if k == 5 else 1 - (1 - p) ** k)
                res[f"k={round(k, 2)}"] = round(float(np.mean([np.mean(v) for v in vals.values()])), 4)
            est[a] = res | {"k_equal_to_A_time": round(k_eq, 2)}
        for a in ("A", "B", "C"):   # reference: any of 5 search seeds (same model), any of 3 models (same search seed)
            est.setdefault(a, {})["any_of_5_sseeds"] = round(float(np.mean([np.mean([any(R[(st, a)][(c, t, s)]["hit"] for s in range(5))
                                                                                    for t in (10, 11, 12)]) for c in combos])), 4)
            est[a]["any_of_3_tseeds"] = round(float(np.mean([np.mean([any(R[(st, a)][(c, t, s)]["hit"] for t in (10, 11, 12))
                                                                      for s in range(5)]) for c in combos])), 4)
        o["est_restarts"] = est   # k=5 is the empirical any-of-5 (same model); others assume independence
        # portfolio: k runs of X, then A truncated to the remaining time of A's median; pairs recorded rows
        port = {}
        for a in ("B", "C"):
            res = {}
            for k in range(0, 6):
                rem = COST["A"] - k * COST[a]
                smax = int((rem - c0) / b1) if rem > c0 else 0
                tot = defaultdict(list)
                for c in combos:
                    for t in (10, 11, 12):
                        for j in range(5):
                            xh = any(R[(st, a)][(c, t, (j + 1 + i) % 5)]["hit"] for i in range(k))
                            ra = R[(st, "A")][(c, t, j)]
                            ah = ra["hit"] and ra["sims"] <= smax
                            tot[c].append(xh or ah)
                res[f"{k}x{a}+A(sims<={min(smax, 100)})"] = round(float(np.mean([np.mean(v) for v in tot.values()])), 4)
            port[a] = res
        o["est_portfolio_equal_wall"] = port
        # same with A at full budget (wall = A + k*X)
        o["est_portfolio_A_full_plus_1B"] = round(float(np.mean([np.mean([
            R[(st, "A")][(c, t, j)]["hit"] or R[(st, "B")][(c, t, (j + 1) % 5)]["hit"] for t in (10, 11, 12) for j in range(5)])
            for c in combos])), 4)
        out[st] = o
    # T1E (zero simulations to build; 10 scored executions)
    t1 = defaultdict(lambda: defaultdict(list))
    for r in jl("var/e1/final-t1e.jsonl"):
        if r["set"] == "final":
            t1[r["arm"]][tuple(r["combo"])].append(r["hit"])
    a3 = {c for c, v in per_combo(R, "final", "A").items() if v > 0}
    out["t1e_final"] = {a: {"rate": round(float(np.mean([np.mean(v) for v in d.values()])), 4),
                            "combos_hit": sum(any(v) for v in d.values()),
                            "combos_hit_not_A_T3": sum(any(v) and c not in a3 for c, v in d.items())} for a, d in t1.items()}
    return out


def task2(R):
    out = {}
    tc = [tuple(x) for x in json.load(open(ROOT / "var/int1/data/train_combos.json"))]
    dn = [tuple(x) for x in json.load(open(ROOT / "var/int1/data/dev_new.json"))]
    pairs_seen = {(i, c[i], j, c[j]) for c in tc for i, j in combinations(range(6), 2)}
    trip_seen = {(i, c[i], j, c[j], k, c[k]) for c in tc for i, j, k in combinations(range(6), 3)}
    vals_seen = [Counter(c[i] for c in tc) for i in range(6)]
    out["train_value_counts"] = {ATTR[i]: dict(vals_seen[i]) for i in range(6)}
    out["dev_value_counts"] = {ATTR[i]: dict(Counter(c[i] for c in dn)) for i in range(6)}
    feat = {}
    for c in dn:
        ham = min(sum(a != b for a, b in zip(c, t)) for t in tc)
        up = sum((i, c[i], j, c[j]) not in pairs_seen for i, j in combinations(range(6), 2))
        ut = sum((i, c[i], j, c[j], k, c[k]) not in trip_seen for i, j, k in combinations(range(6), 3))
        uv = sum(c[i] not in vals_seen[i] for i in range(6))
        feat[c] = {"ham": ham, "unseen_pairs": up, "unseen_triples": ut, "unseen_values": uv}
    out["dev_nearest_hamming"] = dict(Counter(f["ham"] for f in feat.values()))
    out["dev_unseen_pairs"] = dict(Counter(f["unseen_pairs"] for f in feat.values()))
    out["dev_unseen_triples_hist"] = dict(Counter(min(f["unseen_triples"], 5) for f in feat.values()))
    out["dev_unseen_values"] = dict(Counter(f["unseen_values"] for f in feat.values()))
    # hit rates by novelty bin
    ir = jl("var/int1/full/rows.jsonl") + jl("var/int2/full/rows.jsonl")
    e1 = [r for r in jl("var/e1/dev3-eval.jsonl") if r["set"] == "dev_new"]
    def rate_by(rows, key):
        d = defaultdict(list)
        for r in rows:
            d[key(feat[tuple(r["combo"])])].append(r["hit"])
        return {k: [round(float(np.mean(v)), 3), len(v) // 5] for k, v in sorted(d.items())}
    for nm, rows in (("INT_L0+L1+S+SR", [r for r in ir if r["arm"] != "R"]), ("E1_A", [r for r in e1 if r["arm"] == "A"]),
                     ("E1_B", [r for r in e1 if r["arm"] == "B"])):
        out[f"rate_by_hamming[{nm}]"] = rate_by(rows, lambda f: f["ham"])
        out[f"rate_by_unseen_pairs[{nm}]"] = rate_by(rows, lambda f: min(f["unseen_pairs"], 2))
        out[f"rate_by_unseen_triples[{nm}]"] = rate_by(rows, lambda f: min(f["unseen_triples"], 2))
    # (c) S vs SR share the first 50 samples (int2_kernel: sampling key independent of arm); hits after 50 = refine vs sample
    s = {(tuple(r["combo"]), r["sseed"]): r for r in ir if r["arm"] == "S"}
    sr = {(tuple(r["combo"]), r["sseed"]): r for r in ir if r["arm"] == "SR"}
    out["S_vs_SR"] = {"S_hits_le50": sum(r["hit"] and r["sims"] <= 50 for r in s.values()),
                      "SR_hits_le50": sum(r["hit"] and r["sims"] <= 50 for r in sr.values()),
                      "S_hits_gt50": sum(r["hit"] and r["sims"] > 50 for r in s.values()),
                      "SR_hits_gt50": sum(r["hit"] and r["sims"] > 50 for r in sr.values()),
                      "searches_alive_after_50_S": sum(not (r["hit"] and r["sims"] <= 50) for r in s.values()),
                      "same_first50_outcome": sum((s[k]["hit"] and s[k]["sims"] <= 50) == (sr[k]["hit"] and sr[k]["sims"] <= 50) for k in s),
                      "SR_ref_totals[samples,copies,valid,better_than_parent]": [sum(r["ref"][i] for r in sr.values()) for i in range(4)]}
    for a in ("S", "SR"):
        out[f"best_h_hist[{a}]"] = dict(Counter(round(r["best_h"] * 6) if r["best_h"] is not None else -1 for r in ir if r["arm"] == a))
    for a in ("A0", "A", "B", "C"):
        out[f"best_hist_e1final[{a}]"] = dict(Counter(round(r["best"] * 6) for r in R[("final", a)].values() if r.get("best") is not None))
    # (b)/(d): training-law vocabulary and which attributes the dynamics fix
    tr = jl("var/int1/data/pairs.jsonl")
    laws = sorted({r["law"] for r in tr})
    inf = {t: info(t) for t in laws}
    fpool = {c for x in inf.values() for c in x["comp"][:2]}
    opool = {x["comp"][2] for x in inf.values()}
    out["train_unique_laws"] = len(laws)
    out["f_skeleton_pool"] = len(fpool); out["out_skeleton_pool"] = len(opool)
    out["dyn_skeleton_pairs"] = len({tuple(sorted(x["comp"][:2])) for x in inf.values()})
    consts = Counter(round(c, 2) for x in inf.values() for c in x["consts"])
    out["train_distinct_consts_2dp"] = len(consts)
    out["train_consts_top10_share"] = round(sum(v for _, v in consts.most_common(10)) / sum(consts.values()), 3)
    # exact dynamics (scale, f0, f1 text): across different readouts, is each attribute constant?
    g = defaultdict(set)
    for r in tr:
        sc, f0, f1, o = [p.split("=", 1)[1] for p in r["law"].split(" ; ")]
        g[(sc, f0, f1)].add((o, tuple(r["combo"])))
    multi = [v for v in g.values() if len({o for o, _ in v}) >= 2]
    const_attr = {ATTR[i]: round(float(np.mean([len({c[i] for _, c in v}) == 1 for v in multi])), 3) for i in range(6)}
    out["same_dynamics_groups_ge2_readouts"] = len(multi)
    out["attr_constant_given_dynamics"] = const_attr
    out["combos_per_dynamics_group_mean"] = round(float(np.mean([len({c for _, c in v}) for v in multi])), 2)
    # f-term count per hit law in pool (cross-check of int_novelty)
    hl = [r["hit_law"] for r in ir if r["hit"]]
    u = sorted(set(hl))
    out["hits_unique_laws"] = len(u)
    out["hits_both_f_in_pool"] = sum(info(t)["comp"][0] in fpool and info(t)["comp"][1] in fpool for t in u)
    out["hits_out_in_pool"] = sum(info(t)["comp"][2] in opool for t in u)
    # R (nearest-combination retrieval) hit rate
    out["R_hits"] = sum(r["hit"] for r in ir if r["arm"] == "R")
    return out


def main(out_json):
    R = e1_rows()
    res = {"task1": task1(R), "task2": task2(R)}
    p = ROOT / out_json; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "var/analysis/e1-int-2026-12-18.json")
