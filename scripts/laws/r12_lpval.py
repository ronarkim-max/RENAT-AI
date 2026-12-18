"""R12 — validation harness for the external Lp-Adaptation port (VALIDATION-LP.md). 0 law simulations.

  python3 -I scripts/laws/r12_lpval.py <out.json>

T1 sampler uniformity (radial CDF r^n, KS) — port sampler (seeded) vs reference, p in {1, 2, 100}; port's p>100 cube branch.
T2 vol_lp vs closed forms.   T3 Lowner (Khachiyan) vs known minimum-volume ellipsoid.
T4 Storn 2-D example (Asmus et al. 2017 Fig. 3: rectangle [5,10]x[-10,10] + arm [0,5]x[-0.1,0.1]; published Lp-Adaptation
   centre (7.45, -0.62), volume 100.8 vs true 101.0): port (p=2) and reference, 10 seeds, start in the arm.
T5 small-budget box centring (our regime): feasible = axis box with half-widths w_i (log-spaced), n in {4, 6, 8},
   start 10% inside a corner, budget 245, p = 2 (port) / inf and 2 (reference); centre error in units of w_i.
T6 port output fields: reported lastMu / muLastVec vs the true mean trajectory muVec.
"""
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r12_lp as LP  # noqa: E402

SCHED_P = [0.35, 0.15, 0.06, 0.03, 0.01]
SCHED_F = [0.5, 0.125, 0.125, 0.125, 0.125]


def t1():
    LP.load_port(); out = {}
    for p in (1, 2, 100):
        for n in (2, 6):
            gen = np.random.default_rng(1)
            ball = LP._PORT["LBS"].LpBall(dim=n, pnorm=p); f = LP._seeded_sampler(gen)
            X = f(ball, 4000); rr = np.sum(np.abs(X) ** p, 1) ** (1 / p)
            ks = stats.kstest(rr ** n, "uniform")
            Xr = LP.lp_ball(np.random.default_rng(2), n, 4000, p); rr2 = np.sum(np.abs(Xr) ** p, 1) ** (1 / p)
            ks2 = stats.kstest(rr2 ** n, "uniform")
            out[f"p{p}_n{n}"] = {"port_ks_p": round(float(ks.pvalue), 4), "port_max_norm": round(float(rr.max()), 6),
                                 "port_coord_absmax": round(float(np.abs(X).max()), 4), "ref_ks_p": round(float(ks2.pvalue), 4),
                                 "port_nan": int(np.isnan(X).sum())}
    # p=100 marginal check: a uniform cube has |x_i| ~ U(0,1); the L100 ball is close to that
    gen = np.random.default_rng(3); f = LP._seeded_sampler(gen); X = f(LP._PORT["LBS"].LpBall(dim=6, pnorm=100), 4000)
    out["p100_n6_coord_ks_vs_cube"] = round(float(stats.kstest(np.abs(X[:, 0]), "uniform").pvalue), 4)
    # cube branch (pn > 100) of the port's main loop
    try:
        LP.run_port(lambda x: 1, np.zeros(2), {"pn": 101, "maxEval": 100}, 0)
        out["port_cube_branch_pn>100"] = "ran"
    except Exception as e:  # noqa: BLE001
        out["port_cube_branch_pn>100"] = f"CRASH {type(e).__name__}: {e}"[:160]
    return out


def t2():
    V = LP._PORT["VL"].vol_lp
    cases = {"L2 n2 r1": (2, 1, 2, math.pi), "L2 n3 r1": (3, 1, 2, 4 / 3 * math.pi), "L1 n4 r1": (4, 1, 1, 2 ** 4 / 24),
             "L2 n6 r2": (6, 2, 2, math.pi ** 3 / 6 * 2 ** 6), "Linf(p=1000) n3 r0.5": (3, 0.5, 1000, 1.0)}
    return {k: {"port": float(V(n, r, p)), "true": t, "rel_err": abs(float(V(n, r, p)) - t) / t} for k, (n, r, p, t) in cases.items()}


def t3():
    a = np.array([[1, 1, -1, -1], [1, -1, 1, -1]], float)  # square vertices -> min ellipsoid = circle radius sqrt(2)
    try:
        E = LP._PORT["LW"].lowner(a, 1e-6); ok = np.allclose(E, np.eye(2) / 2, atol=1e-3)
        return {"E": np.round(E, 5).tolist(), "expected": [[0.5, 0], [0, 0.5]], "match": bool(ok)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def storn(x):
    x1, x2 = x[0], x[1]
    return int((5 <= x1 <= 10 and -10 <= x2 <= 10) or (0 <= x1 <= 5 and -0.1 <= x2 <= 0.1))


def port_centre(out, frac_stage=0.5, stage=0):
    """Centre of a stage from the TRUE mean trajectory (muVec per generation) — mean over the last half of the stage."""
    mv = out["muVec"]; cv = out["cntVec"][:, 0]; ad = out.get("adaption", {}); it = ad.get("iterVec")
    end = float(it[stage, 0]) if it is not None and len(it) > stage else float(cv[-1])
    start = float(it[stage - 1, 0]) if stage > 0 and it is not None else 0.0
    sel = (cv > start + (1 - frac_stage) * (end - start)) & (cv <= end)
    return mv[sel].mean(0) if sel.any() else mv[-1]


def t4(seeds=10):
    """Port's 5-stage fixed schedule crashes (IndexError in muLast sizing after a stage switch) -> recorded; centre and
    volume are then compared with single-stage runs (P = 0.35 for the centre, P = 0.06 for the volume), 4000 evals."""
    rows = []
    try:
        LP.run_port(storn, [2.5, 0.0], {"maxEval": 4000, "pn": 2, "r": 1.0, "hitP_adapt_cond": True,
                                        "hitP_adapt": {"pVec": SCHED_P, "fixedSchedule": True, "maxEvalSchedule": SCHED_F,
                                                       "numLastSchedule": [0.5, .75, .75, .75, .75]}}, 0)
        multi = "ran"
    except Exception as e:  # noqa: BLE001
        multi = f"CRASH {type(e).__name__}: {e}"[:160]
    for s in range(seeds):
        row = {"seed": s}
        for P in (0.35, 0.06):
            try:
                o, calls, _ = LP.run_port(storn, [2.5, 0.0], {"maxEval": 4000, "pn": 2, "r": 1.0, "hitP_adapt_cond": True,
                                                              "hitP_adapt": {"pVec": [P], "fixedSchedule": True, "maxEvalSchedule": [1.0],
                                                                             "numLastSchedule": [0.5]}}, s)
                ad = o["adaption"]; mv = o["muVec"]
                row[f"port_P{P}"] = {"calls": calls, "centre": mv[len(mv) // 2:].mean(0).round(3).tolist(),
                                     "vol": float(np.asarray(ad["approxVolVec"]).ravel()[0]) if len(ad["approxVolVec"]) else
                                     float(o["P_empWindow"] * LP.vol_lp(2, float(np.mean(o["rVec"][len(o["rVec"]) // 2:])), 2)),
                                     "p_emp_window": round(float(o["P_empWindow"]), 3)}
            except Exception as e:  # noqa: BLE001
                row[f"port_P{P}"] = {"error": f"{type(e).__name__}: {e}"[:160]}
            ref = LP.lp_ref(storn, [2.5, 0.0], 1.0, [(P, 1.0)], 4000, p=2, seed=s)
            row[f"ref_P{P}"] = {"centre": np.round(ref["stages"][0]["centre"], 3).tolist(), "vol": ref["stages"][0]["vol_est"],
                                "p_emp": round(ref["stages"][0]["p_emp"], 3)}
        rows.append(row)

    def med(key, fld):
        v = [r[key][fld] for r in rows if fld in r[key]]
        return {"n": len(v), "median": np.round(np.median(np.array(v, float), 0), 3).tolist() if v else None,
                "iqr": np.round(np.percentile(np.array(v, float), [25, 75], 0), 3).tolist() if v else None}
    return {"port_5stage_schedule": multi, "rows": rows,
            "summary": {"port_centre_P0.35": med("port_P0.35", "centre"), "ref_centre_P0.35": med("ref_P0.35", "centre"),
                        "port_vol_P0.06": med("port_P0.06", "vol"), "ref_vol_P0.06": med("ref_P0.06", "vol"),
                        "port_vol_P0.35": med("port_P0.35", "vol"), "ref_vol_P0.35": med("ref_P0.35", "vol"),
                        "published": {"centre": [7.45, -0.62], "vol": 100.8, "true_vol": 101.0, "rect_centre": [7.5, 0.0]}}}


def t5(seeds=20, budget=245):
    out = {}
    for n in (4, 6, 8):
        w = np.logspace(-1, 0, n) * 0.03  # half-widths 0.003..0.03 (log space units, like our constants)
        box = lambda x, w=w: int(np.all(np.abs(np.asarray(x)) <= w))  # noqa: E731
        x0 = -0.9 * w  # 10% inside a corner (a 'boundary hit')
        res = {"port_p2": [], "ref_p2": [], "ref_pinf": [], "start_err": float(np.max(np.abs(x0) / w))}
        sched = [(0.35, 0.5), (0.35, 0.5)]
        for s in range(seeds):
            r0 = float(np.median(w))
            try:
                o, calls, _ = LP.run_port(box, x0, {"maxEval": budget, "pn": 2, "r": r0, "hitP_adapt_cond": True,
                                                    "hitP_adapt": {"pVec": [0.35, 0.35], "fixedSchedule": True,
                                                                   "maxEvalSchedule": [0.5, 0.5], "numLastSchedule": [0.5, 0.5]}}, s)
                c = o["muVec"][-max(1, len(o["muVec"]) // 4):].mean(0)
                res["port_p2"].append({"err": float(np.max(np.abs(c) / w)), "mean_err": float(np.mean(np.abs(c) / w)), "calls": calls, "feasible": bool(box(c))})
            except Exception as e:  # noqa: BLE001
                res["port_p2"].append({"error": f"{type(e).__name__}: {e}"[:120]})
            for key, p in (("ref_p2", 2), ("ref_pinf", math.inf)):
                rr = LP.lp_ref(box, x0, r0, sched, budget, p=p, seed=s, num_last=0.25)
                res[key].append({"err": float(np.max(np.abs(rr["centre"]) / w)), "mean_err": float(np.mean(np.abs(rr["centre"]) / w)), "calls": rr["sims"], "feasible": bool(box(rr["centre"]))})
        for key in ("port_p2", "ref_p2", "ref_pinf"):
            e = [x["err"] for x in res[key] if "err" in x]
            res[key + "_summary"] = {"ok_runs": len(e), "errors": sum("error" in x for x in res[key]),
                                     "max_rel_err_median": round(float(np.median(e)), 3) if e else None,
                                     "mean_rel_err_median": round(float(np.median([x["mean_err"] for x in res[key] if "err" in x])), 3) if e else None, "share_err<0.5": round(float(np.mean(np.array(e) < 0.5)), 3) if e else None,
                                     "share_feasible": round(float(np.mean([x["feasible"] for x in res[key] if "err" in x])), 3) if e else None,
                                     "calls_max": max(x["calls"] for x in res[key] if "calls" in x) if e else None}
            res[key] = res[key][:3]
        out[f"n{n}"] = res
    return out


def t6():
    o, calls, _ = LP.run_port(lambda x: int(np.all(np.abs(x - np.array([3.0, -1.0, 0.5])) <= 1)), [3.9, -1.9, 1.4],
                              {"maxEval": 3000, "pn": 2, "r": 0.5, "hitP_adapt_cond": True,
                               "hitP_adapt": {"pVec": [0.35, 0.15], "fixedSchedule": True, "maxEvalSchedule": [0.5, 0.5],
                                              "numLastSchedule": [0.5, 0.5]}}, 0)
    return {"true_centre": [3.0, -1.0, 0.5], "muVec_last_quarter_mean": o["muVec"][-len(o["muVec"]) // 4:].mean(0).round(3).tolist(),
            "reported_lastMu(muLastVec)": np.asarray(o["lastMu"]).ravel().round(3).tolist(), "xAcc_field_is_cntAcc": bool(np.array_equal(o["xAcc"], o["cntAcc"]))}


if __name__ == "__main__":
    t0 = time.time(); cpu0 = time.process_time(); res = {"port_sha": LP.PORT_SHA}
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        for name, f in (("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", t6)):
            try:
                res[name] = f()
            except Exception as e:  # noqa: BLE001
                res[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
            print(name, "done", round(time.time() - t0, 1), flush=True)
        res["warnings_during_runs"] = len(W)
    res["wall_s"] = round(time.time() - t0, 1); res["cpu_s"] = round(time.process_time() - cpu0, 1)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v.get("summary") if isinstance(v, dict) and "summary" in v else None) for k, v in res.items() if k.startswith("T")}, indent=1, default=float))
