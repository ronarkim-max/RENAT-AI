"""EVAL-RESTRUCTURE (12-18, D-PARALLEL-REDESIGN): archive reachability, continuous-descriptor rescoring, ability-class
reclassification of E1/INT results. Zero cost: reads existing files, no training, no search. Simulations: one witness
law per target from the 600k probe archive (up to W per target) plus every unique INT hit law, ~4 ms each (Rust law-sim).

  nice -n 19 python scripts/laws/eval_restructure.py <out_json>

Reads (read-only): var/e1/{probe,data,final-combined,dev3-eval}.jsonl, var/e1/sets.json, var/int{1,2,3}/full/rows.jsonl,
var/int1/data/pairs.jsonl. Creates no evaluation set and changes none.
"""
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_core as E  # noqa: E402  (also puts ROOT on sys.path)
from int1_data import parse, parse_expr, ser, ser_expr  # noqa: E402
from genesis import compose as C, invent, law_task  # noqa: E402

ROOT = E.ROOT
W = 5  # archive witnesses re-executed per target


# ---------- continuous interval-hinge distance on the 9-dim descriptor ----------
def signed(desc, combo):
    """Per attribute: >0 = hinge distance outside the target interval (descriptor units), <=0 = -(margin inside).
    Thresholds are exactly law_task.categories(); memory is the 2-D region on (a25, a100)."""
    peak, ent, a5, a25, a100, gain, resp, lin, drift = desc
    want = dict(zip(C.KEYS, combo))

    def iv(x, lo, hi):  # open/closed edges are ignored (measure-zero)
        if x < lo:
            return lo - x
        if x > hi:
            return x - hi
        return -min(x - lo, hi - x)
    lohi3 = {"pace": (peak, {"slow": (-math.inf, .15), "moderate": (.15, .5), "fast": (.5, math.inf)}),
             "regularity": (ent, {"regular": (-math.inf, .4), "somewhat": (.4, .75), "irregular": (.75, math.inf)}),
             "gain": (gain, {"down": (-math.inf, -.3), "loose": (-.3, .3), "up": (.3, math.inf)}),
             "step": (resp, {"down": (-math.inf, -.3), "flat": (-.3, .3), "up": (.3, math.inf)}),
             "drift": (drift, {"down": (-math.inf, -.3), "none": (-.3, .3), "up": (.3, math.inf)})}
    out = {}
    for k, (x, tab) in lohi3.items():
        lo, hi = tab[want[k]]
        out[k] = iv(x, lo, hi)
    m = want["memory"]
    if m == "long":
        out["memory"] = 0.5 - a100
    else:
        o1 = max(0.0, a100 - 0.5)
        o2 = max(0.0, a25 - 0.2) if m == "short" else max(0.0, 0.2 - a25)
        out["memory"] = o1 + o2 if (o1 + o2) > 0 else -min(0.5 - a100, (0.2 - a25) if m == "short" else (a25 - 0.2))
    return out


def hinge(desc, combo):
    return sum(max(0.0, v) for v in signed(desc, combo).values())


def margin(desc, combo):
    s = signed(desc, combo)
    return -max(s.values())  # >0: inside every interval by at least this much


def tup(c):
    return tuple(c) if isinstance(c, (list, tuple)) else tuple(json.loads(c.replace("'", '"')))


def is_hit(r):
    return r["hit"] in (True, "True")


def main(out_path):
    t0 = time.time()
    sets = json.load(open(ROOT / "var/e1/sets.json"))
    targets = {name: [tuple(k) for k in v] for name, v in sets.items()}
    fc = [json.loads(l) for l in open(ROOT / "var/e1/final-combined.jsonl")]
    dv = [json.loads(l) for l in open(ROOT / "var/e1/dev3-eval.jsonl")]
    targets["strict30"] = sorted({tup(r["combo"]) for r in fc if r["set"] == "strict30"})
    targets["unseen8"] = sorted({tup(r["combo"]) for r in dv if r["set"] == "unseen8"})
    intdev = [tuple(k) for k in json.load(open(ROOT / "var/int1/data/dev_new.json"))]
    assert sorted(intdev) == sorted(targets["dev_new"])
    allt = sorted({k for v in targets.values() for k in v})

    # ---------- 1. archive reachability ----------
    cnt = defaultdict(lambda: [0, 0, 0, 0]); first = {}
    tset = set(allt)
    for i, line in enumerate(open(ROOT / "var/e1/probe.jsonl")):
        r = json.loads(line); k = tuple(r["k"]); cnt[k][r["d"]] += 1
        if k in tset and len(first.setdefault(k, [])) < W:
            first[k].append(r["s"])
    n_probe = i + 1
    dcnt = Counter(); dD = []; dK = []
    for line in open(ROOT / "var/e1/data.jsonl"):
        r = json.loads(line)
        for k, d in zip(r["k"], r["d"]):
            dcnt[tuple(k)] += 1; dD.append(d)
    dD = np.array(dD)
    reach = {}
    for k in allt:
        c = cnt.get(k, [0, 0, 0, 0])
        reach[k] = {"probe_total": sum(c[1:]), "by_depth": c[1:], "min_depth": next((d for d in (1, 2, 3) if c[d]), None),
                    "data_steps": dcnt.get(k, 0)}
    reach_summary = {name: {"n": len(v), "archive_reachable": sum(reach[k]["probe_total"] > 0 for k in v),
                            "reachable_depth1": sum(reach[k]["min_depth"] == 1 for k in v),
                            "only_depth3": sum(reach[k]["min_depth"] == 3 for k in v),
                            "median_probe_count": float(np.median([reach[k]["probe_total"] for k in v])),
                            "in_e1_training_data": sum(reach[k]["data_steps"] > 0 for k in v)} for name, v in targets.items()}

    # witnesses: rebuild probe programs symbolically and re-execute
    lib = E.Lib()
    wit = {}
    for k in allt:
        rows = []
        for s in first.get(k, []):
            L = E.build_chain(lib, s)[-1]; st, d = E.execute(L)
            ok = d is not None and E.key(law_task.categories(d)) == k
            rows.append({"ok": ok, "margin": margin(d, k) if d is not None else None, "law": ser(L), "desc": None if d is None else d.tolist()})
        wit[k] = rows
    wit_ok = sum(all(w["ok"] for w in v) for v in wit.values() if v)
    wit_n = sum(1 for v in wit.values() if v)

    # continuous coverage of each target by E1 training-data descriptors (data.jsonl; eval combos filtered by E1)
    def hinge_vec(D, k):
        return np.array([hinge(d, k) for d in D])
    # vectorised version for speed
    def hinge_all(D, k):
        peak, ent, a25, a100, gain, resp, drift = D[:, 0], D[:, 1], D[:, 3], D[:, 4], D[:, 5], D[:, 6], D[:, 8]
        want = dict(zip(C.KEYS, k)); h = np.zeros(len(D))
        def iv(x, lo, hi):
            return np.maximum(0, lo - x) + np.maximum(0, x - hi)
        h += iv(peak, *{"slow": (-9, .15), "moderate": (.15, .5), "fast": (.5, 9)}[want["pace"]])
        h += iv(ent, *{"regular": (-9, .4), "somewhat": (.4, .75), "irregular": (.75, 9)}[want["regularity"]])
        for x, key in ((gain, "gain"), (resp, "step"), (drift, "drift")):
            h += iv(x, *{"down": (-9, -.3), "loose": (-.3, .3), "flat": (-.3, .3), "none": (-.3, .3), "up": (.3, 9)}[want[key]])
        m = want["memory"]
        if m == "long":
            h += np.maximum(0, 0.5 - a100)
        else:
            h += np.maximum(0, a100 - 0.5) + (np.maximum(0, a25 - 0.2) if m == "short" else np.maximum(0, 0.2 - a25))
        return h
    cov = {}
    for k in allt:
        h = hinge_all(dD, k)
        cov[k] = {"min_hinge": float(h.min()), "frac_within_0.05": float((h < 0.05).mean()), "exact_in_data": int((h == 0).sum())}

    # ---------- 2. results per system / target ----------
    sysrows = defaultdict(list)  # (system, set) -> rows
    for r in fc:
        sysrows[("E1-" + r["arm"], r["set"])].append(r)
    for r in dv:
        sysrows[("E1-" + r["arm"], r["set"])].append(r)
    for tag in ("int1", "int2", "int3"):
        for r in map(json.loads, open(ROOT / f"var/{tag}/full/rows.jsonl")):
            sysrows[(tag.upper() + "-" + r["arm"], "dev_new")].append(r)

    def stratum(k):
        n = reach[k]["probe_total"]
        return "rare(<10)" if n < 10 else "mid(10-99)" if n < 100 else "common(>=100)"
    by_sys = {}
    for (sy, st), rows in sorted(sysrows.items()):
        per = defaultdict(list)
        for r in rows:
            per[tup(r["combo"])].append(is_hit(r))
        tg = list(per)
        hitc = [k for k in tg if any(per[k])]
        strata = defaultdict(lambda: {"targets": 0, "hit_targets": 0, "rate_sum": 0.0})
        for k in tg:
            s = strata[stratum(k)]; s["targets"] += 1; s["hit_targets"] += any(per[k]); s["rate_sum"] += float(np.mean(per[k]))
        by_sys[f"{sy}|{st}"] = {"targets": len(tg), "hit_targets_on_reachable": sum(reach[k]["probe_total"] > 0 for k in hitc),
                                "hit_targets_on_unreached": sum(reach[k]["probe_total"] == 0 for k in hitc),
                                "miss_targets_on_reachable": sum(reach[k]["probe_total"] > 0 for k in tg if k not in hitc),
                                "miss_targets_on_unreached": sum(reach[k]["probe_total"] == 0 for k in tg if k not in hitc),
                                "rate": float(np.mean([np.mean(per[k]) for k in tg])),
                                "strata": {n: {"targets": v["targets"], "hit_targets": v["hit_targets"], "rate": round(v["rate_sum"] / v["targets"], 4)}
                                           for n, v in sorted(strata.items())}}

    # continuous coverage vs hit rate (descriptive Spearman), dev_new targets
    from scipy.stats import spearmanr
    corr = {}
    for sy in ("E1-A|dev_new", "E1-B|dev_new", "INT1-L0|dev_new", "INT2-SR|dev_new", "INT3-S|dev_new"):
        sy_, st = sy.split("|"); per = defaultdict(list)
        for r in sysrows[(sy_, st)]:
            per[tup(r["combo"])].append(is_hit(r))
        ks = sorted(per); y = [np.mean(per[k]) for k in ks]
        lf = [math.log10(reach[k]["probe_total"]) for k in ks]; mh = [cov[k]["min_hinge"] for k in ks]
        nb = [cov[k]["frac_within_0.05"] for k in ks]
        corr[sy] = {"rho_hit_logfreq": round(spearmanr(y, lf)[0], 3), "rho_hit_minhinge_traindata": round(spearmanr(y, mh)[0], 3),
                    "rho_hit_frac_near_traindata": round(spearmanr(y, nb)[0], 3), "rho_minhinge_logfreq": round(spearmanr(mh, lf)[0], 3)}

    # ---------- 3. INT hit laws: archive membership, component vocabulary, continuous margin ----------
    def canon(e):
        return ser_expr(parse_expr(ser_expr(e)))
    voc = {0: set(), 1: set()}
    for A in lib.P.laws:
        for a in (0, 1):
            for slot in (0, 1):
                m = {a: slot, 1 - a: 1 - slot}; f = C.remap(A["f"][a], m); f = (f[0], f[1], ("mul", f[2][1], ("var", slot)))
                voc[slot].add(canon(f))
    hits = {}
    for (sy, st), rows in sysrows.items():
        if not sy.startswith("INT"):
            continue
        for r in rows:
            if is_hit(r) and r.get("hit_law") not in (None, "None"):
                hits.setdefault((tup(r["combo"]), r["hit_law"]), set()).add(sy + ("/" + r["hit_by"] if r.get("hit_by") not in (None, "None") else ""))
    hit_combos = {k for k, _ in hits}
    arch_laws = defaultdict(set)  # exact probe laws for hit combos (symbolic rebuild, no simulation)
    for line in open(ROOT / "var/e1/probe.jsonl"):
        r = json.loads(line); k = tuple(r["k"])
        if k in hit_combos:
            arch_laws[k].add(ser(parse(ser(E.build_chain(lib, r["s"])[-1]))))
    hrows = []
    for (k, lawtxt), who in hits.items():
        L = parse(lawtxt); st, d = E.execute(L)
        f_in = [canon(L["f"][i]) in voc[i] for i in (0, 1)]
        hrows.append({"combo": list(k), "who": sorted(who), "reexec_ok": d is not None and E.key(law_task.categories(d)) == k,
                      "margin": None if d is None else round(margin(d, k), 4), "in_archive_exact": ser(parse(lawtxt)) in arch_laws[k],
                      "f_in_part_vocab": f_in, "probe_count": reach[k]["probe_total"], "law": lawtxt})
    # functional (behavioural) distance of out-of-vocabulary f-terms to the part vocabulary
    def states(law):
        t = np.arange(invent.N) * invent.DT; X = []
        for dr in invent.DRIVES.values():
            u = dr(t); s = np.array([0.1, 0.11])
            with np.errstate(all="ignore"):
                for j in range(invent.N):
                    s = s + invent.DT * law["scale"] * np.array([invent.ev(f, s, u[j]) for f in law["f"]], float)
                    if j % 5 == 0:
                        X.append((s[0], s[1], u[j]))
        return np.array(X)
    vocT = {i: [parse_expr(v) for v in voc[i]] for i in (0, 1)}
    func = []
    for h in hrows:
        if all(h["f_in_part_vocab"]):
            continue
        L = parse(h["law"]); X = states(L); S = [X[:, 0], X[:, 1]]; u = X[:, 2]
        for i in (0, 1):
            if h["f_in_part_vocab"][i]:
                continue
            y = np.asarray(invent.ev(L["f"][i], S, u), float) * np.ones(len(u))
            best = min((float(np.sqrt(np.mean((np.asarray(invent.ev(g, S, u), float) * np.ones(len(u)) - y) ** 2))), canon(g)) for g in vocT[i])
            func.append({"combo": h["combo"], "who": h["who"], "slot": i, "term": canon(L["f"][i]), "nearest_vocab": best[1],
                         "rms_on_visited_states": round(best[0], 4), "term_std": round(float(np.std(y)), 4)})
    int_summary = {"unique_hit_laws": len(hrows), "reexec_ok": sum(h["reexec_ok"] for h in hrows),
                   "in_archive_exact": sum(h["in_archive_exact"] for h in hrows),
                   "both_f_in_part_vocab": sum(all(h["f_in_part_vocab"]) for h in hrows),
                   "out_of_vocab_terms": len(func),
                   "out_of_vocab_terms_functionally_equal(rms<1e-3)": sum(f["rms_on_visited_states"] < 1e-3 for f in func),
                   "margin_quartiles_int_hits": np.percentile([h["margin"] for h in hrows if h["margin"] is not None], [0, 25, 50, 75, 100]).round(4).tolist(),
                   "margin_lt_0.02": sum(1 for h in hrows if h["margin"] is not None and h["margin"] < 0.02),
                   "lookup_only": sum(1 for h in hrows if all("/lookup" in w for w in h["who"]))}
    wm = [w["margin"] for v in wit.values() for w in v if w["margin"] is not None and w["ok"]]
    out = {"seconds": round(time.time() - t0, 1), "probe_rows": n_probe, "data_steps_with_desc": int(len(dD)),
           "reach_summary": reach_summary, "witness_reexec": {"targets_with_witness": wit_n, "all_witnesses_reproduce": wit_ok,
                                                             "witness_margin_quartiles": np.percentile(wm, [0, 25, 50, 75, 100]).round(4).tolist(),
                                                             "witness_margin_lt_0.02_frac": round(float(np.mean(np.array(wm) < 0.02)), 3)},
           "traindata_continuous_coverage_dev_new": {"min_hinge_quartiles": np.percentile([cov[k]["min_hinge"] for k in targets["dev_new"]], [0, 25, 50, 75, 100]).round(4).tolist(),
                                                     "targets_exact_in_traindata": sum(cov[k]["exact_in_data"] > 0 for k in targets["dev_new"])},
           "by_system": by_sys, "coverage_correlations": corr, "int_hits": int_summary, "int_out_of_vocab_terms": func,
           "int_hit_rows": hrows, "per_target": {"|".join(k): {**reach[k], **cov[k], "witness": wit[k][:1]} for k in allt}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: out[k] for k in ("seconds", "probe_rows", "reach_summary", "witness_reexec", "traindata_continuous_coverage_dev_new",
                                          "coverage_correlations", "int_hits")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
