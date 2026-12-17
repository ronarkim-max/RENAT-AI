"""E1 statistics (PREREG-E1 §5, §6.2). The combination is the unit; seeds are averaged within a combination.
  python e1_stats.py report <rows.jsonl> <set> <out.json>          per-arm rates, primary family {B-A, C-B} + auxiliaries
  python e1_stats.py power <dev_rows.jsonl> <set> <n_final> <out.json>"""
import json
import sys
from collections import defaultdict

import numpy as np


def table(rows, setname, t1e=False):
    """Do not turn repeated appends or unmatched runs into paired evidence."""
    T = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    cells = defaultdict(set)
    for r in rows:
        if r["set"] != setname:
            continue
        if type(r.get("t1e")) is not bool or type(r.get("hit")) is not bool:
            raise ValueError("expected boolean t1e and hit")
        if r["t1e"] != t1e:
            continue
        arm, ts, ss = r["arm"], r["tseed"], r["sseed"]
        if type(ts) is not int or type(ss) is not int or ss < 0:
            raise ValueError("invalid seed")
        if not isinstance(r["combo"], list) or len(r["combo"]) != 6 or not all(
                isinstance(x, str) and x for x in r["combo"]):
            raise ValueError("expected a six-key combination")
        cell = tuple(r["combo"]), ts, ss
        if cell in cells[arm]:
            raise ValueError("duplicate trial in " + arm)
        cells[arm].add(cell)
        T[arm][cell[0]][ts].append(float(r["hit"]))
    if cells:
        first = next(iter(cells.values()))
        if any(c != first for c in cells.values()):
            raise ValueError("unpaired combinations or seeds")
        combos, trains, searches = map(set, zip(*first))
        if len(first) != len(combos)*len(trains)*len(searches):
            raise ValueError("incomplete trial grid")
        if setname == "final":
            # Frozen counts only, no target identities or sealed inputs.
            if (not {"A", "B", "C"} <= cells.keys() or len(combos) != 114
                    or len(trains) != 3 or searches != set(range(5))):
                raise ValueError("incomplete final panel (114 x 3 x 5 for A/B/C)")
            for r in rows:
                if r["set"] != setname or r["t1e"] != t1e or r["arm"] not in ("A", "B", "C"):
                    continue
                if type(r.get("sims")) is not int or not (0 if t1e else 1) <= r["sims"] <= 100:
                    raise ValueError("invalid simulation budget")
                if t1e and (r["sims"] or type(r.get("score_sims")) is not int or r["score_sims"] != 10):
                    raise ValueError("invalid T1E budget")
    return T


def per_combo(T, arm):
    return {c: float(np.mean([np.mean(v) for v in d.values()])) for c, d in T[arm].items()}


def perm_test(delta, n_perm=100000, seed=0):
    """One-sided sign-flip permutation test of mean(delta) > 0 (exact when n <= 20)."""
    d = np.asarray(delta, float)
    n = len(d)
    if n == 0:
        return 1.0
    if not np.isfinite(d).all():
        raise ValueError("non-finite paired differences")
    obs = d.mean()
    exact = n <= 20
    trials = 2**n if exact else n_perm
    rng = np.random.default_rng(seed)
    extreme = 0
    # Preserve sign order and the seeded random stream without materialising
    # all permutations or a list of a million tuples for the exact test.
    for start in range(0, trials, 2048):
        stop = min(start+2048, trials)
        if exact:
            bits = np.arange(start, stop)[:, None] >> np.arange(n-1, -1, -1)
            signs = 1. - 2.*(bits & 1)
        else:
            signs = rng.choice([1.0, -1.0], (stop-start, n))
        extreme += int(np.count_nonzero((signs*d).mean(1) >= obs-1e-12))
    return extreme/trials


def boot_ci(T, X, Y, level, B=10000, seed=0):
    """Two-way cluster bootstrap: resample combinations x training seeds; returns (lo, hi) of mean delta."""
    rng = np.random.default_rng(seed); combos = sorted(set(T[X]) & set(T[Y])); tseeds = sorted({t for c in combos for t in T[X][c]})
    M = np.array([[np.mean(T[X][c][t]) - np.mean(T[Y][c][t]) if t in T[X][c] and t in T[Y][c] else np.nan for t in tseeds] for c in combos])
    est = []
    for _ in range(B):
        ci = rng.integers(0, len(combos), len(combos)); ti = rng.integers(0, len(tseeds), len(tseeds)); est.append(np.nanmean(M[np.ix_(ci, ti)]))
    a = (1 - level) / 2; return float(np.quantile(est, a)), float(np.quantile(est, 1 - a))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def compare(T, X, Y, level, *, decision=False):
    px, py = per_combo(T, X), per_combo(T, Y); cs = sorted(set(px) & set(py)); d = [px[c] - py[c] for c in cs]
    seeds = sorted({t for c in cs for t in T[X][c]})
    by_seed = {t: float(np.mean([np.mean(T[X][c][t]) - np.mean(T[Y][c][t]) for c in cs if t in T[X][c] and t in T[Y][c]])) for t in seeds}
    lo, hi = boot_ci(T, X, Y, level) if cs else (np.nan, np.nan)
    result = {"n_combos": len(cs), "delta_pp": round(100 * float(np.mean(d)), 2) if d else None, "p_perm": perm_test(d), "ci": [round(100 * lo, 2), round(100 * hi, 2)], "ci_level": level,
            "seed_deltas_pp": {str(k): round(100 * v, 2) for k, v in by_seed.items()}}
    if decision:
        result["passes_1_3_4"] = bool(float(np.mean(d)) >= 0.10 - 1e-12 and lo > 0
                                     and sum(v > 1e-12 for v in by_seed.values()) >= 2)
    return result


def report(path, setname, out, regression_rows=None):
    rows = [json.loads(l) for l in open(path)]; res = {"set": setname}
    for t1e in (False, True):
        T = table(rows, setname, t1e); tag = "T1E" if t1e else "T3"
        if not T:
            continue
        R = {"rates": {a: round(float(np.mean(list(per_combo(T, a).values()))), 4) for a in T},
             "median_s": {a: round(float(np.median([r["s"] for r in rows if r["set"] == setname and r["arm"] == a and bool(r.get("t1e")) == t1e])), 3) for a in T}}
        fam = [("B", "A"), ("C", "B")]; prim = {f"{x}-{y}": compare(T, x, y, 0.975, decision=setname == "final") for x, y in fam if x in T and y in T}
        adj = holm([v["p_perm"] for v in prim.values()])
        for (k, v), a in zip(prim.items(), adj):
            v["p_holm"] = a
            v["GO_1to4"] = bool(v.pop("passes_1_3_4") and a < 0.05) if setname == "final" else None
        aux_pairs = [("C", "A"), ("B", "B-noexec"), ("C", "C-noexec"), ("A", "A0"), ("C", "C-shuf"), ("C-oracle", "C")]
        aux = {f"{x}-{y}": compare(T, x, y, 0.95) for x, y in aux_pairs if x in T and y in T}
        for (k, v), a in zip(aux.items(), holm([v["p_perm"] for v in aux.values()])):
            v["p_holm_reported_only"] = a
        R["primary"] = prim; R["auxiliary"] = aux; res[tag] = R
    if len(res) == 1:
        raise ValueError("no trials for requested set")
    with open(out, "w") as stream:
        json.dump(res, stream, indent=1, allow_nan=False)
    print(json.dumps(res, indent=1))


def power(dev_path, setname, n_final, out, sims=2000, n_perm=2000, seed=0):
    """Simulate E1-final with n_final combinations: A's per-combination success from the dev distribution (beta fit),
    training-seed spread from dev, +10pp effect with between-combination heterogeneity; full §5.2 procedure
    (sign-flip test with n_perm permutations, Holm over 2 tests with the second at null, cluster bootstrap CI)."""
    rows = [json.loads(l) for l in open(dev_path)]; T = table(rows, setname); pa = np.array(list(per_combo(T, "A").values()))
    tseed_sd = float(np.mean([np.std([np.mean(v) for v in d.values()]) for d in T["A"].values()])) if T["A"] else 0.05
    m, v = pa.mean(), pa.var() + 1e-4; k = max(0.5, m * (1 - m) / v - 1); al, be = max(0.05, m * k), max(0.05, (1 - m) * k)
    het = float(np.std([per_combo(T, a).get(c, 0) - per_combo(T, "A").get(c, 0) for a in ("B", "C") if a in T for c in per_combo(T, "A")])) or 0.1
    rng = np.random.default_rng(seed); det = det_ci = det_all = 0
    for _ in range(sims):
        base = rng.beta(al, be, n_final); eff = np.clip(0.10 + rng.normal(0, het, n_final), -1, 1)
        def draw(p):
            ps = np.clip(p[:, None] + rng.normal(0, tseed_sd, (n_final, 3)), 0, 1); return rng.binomial(5, ps) / 5.0  # 3 train x 5 search seeds
        xa, xb = draw(base), draw(np.clip(base + eff, 0, 1)); d = (xb - xa).mean(1)
        p1 = perm_test(d, n_perm, int(rng.integers(1 << 30))); p2 = perm_test(rng.normal(0, het, n_final), n_perm, int(rng.integers(1 << 30)))
        adj = holm([p1, p2])[0]; sig = adj < 0.05; det += sig
        if sig:
            bs = [(xb - xa)[np.ix_(rng.integers(0, n_final, n_final), rng.integers(0, 3, 3))].mean() for _ in range(300)]
            det_ci += bool(np.quantile(bs, 0.0125) > 0); det_all += bool(np.quantile(bs, 0.0125) > 0 and d.mean() >= 0.10)
    res = {"n_final": n_final, "A_beta": [round(al, 3), round(be, 3)], "A_mean": round(float(m), 4), "tseed_sd": round(tseed_sd, 4), "het_sd": round(het, 4), "sims": sims,
           "power": det / sims, "power_with_ci": det_ci / sims, "p_meet_GO_1to3_incl_observed_ge10pp": det_all / sims,
           "definition": "power = P(Holm-adjusted sign-flip p < 0.05) at a true +10pp effect (PREREG-E1 6.2); the other two are reported for context"}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res)); return res


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "report":
        report(a[2], a[3], a[4])
    else:
        power(a[2], a[3], int(a[4]), a[5])
