"""Self-analysis and self-revision of a work using ONLY the system's own measurements.

analyze(): executes a plan and reports, per medium, activity / silence / saturation / variation /
dominant period, pairwise lagged correlations, dead laws (outputs reaching no medium) and causal
sensitivity of every principle (counterfactual re-execution). It never reads benchmark case
properties, so using it inside a planner is not grader leakage.

revise(): bounded hill-climb over a small set of edits (re-route a medium to an unused principle
output, scale media rates, scale principle time constants / ranges) that keeps a change only if the
self-quality score improves. Every step is returned as a revision trace (failure → fix data).
"""
from __future__ import annotations

import copy

import numpy as np

from .bench import CF, CONTROL_HZ, _autocorr_peak, _xcorr, envelopes
from .compile import compile_plan, media_kinds, perturbed
from .laws import LAW_SPECS, MEDIA_SPECS
from .util import ContractError
from .world import execute

MEDIA_RATE_KEYS = {"granular_audio": ("grain_rate_max", 80.0), "modal_audio": ("rate_max", 6.0),
                   "particle_video": ("spawn_max", 12.0)}
TIME_KEYS = {"lotka_volterra": "time_scale", "sir": "time_scale", "kuramoto": "k_scale", "damped_oscillator": "freq_hz",
             "linear_map": "in_hi"}


def _dominant_period(x):
    best, at = 0.0, None
    for lag in range(int(0.2 * CONTROL_HZ), min(len(x) - 2, int(4 * CONTROL_HZ))):
        z = (x - x.mean()) / (x.std() + 1e-9)
        c = float(np.mean(z[:-lag] * z[lag:]))
        if c > best:
            best, at = c, lag / CONTROL_HZ
    return at, best


_RUN_ERRORS = (ContractError, KeyError, TypeError, ValueError, IndexError)


def _run(plan, seed, duration_s):
    """Compile+execute; any executor failure (incl. unconnected law inputs that the locked V2 compiler does not
    pre-check — see F-G2-02) is normalised to ContractError."""
    try:
        return execute(compile_plan(plan, seed=seed, duration_s=duration_s))
    except _RUN_ERRORS as e:
        raise ContractError(f"{type(e).__name__}: {e}") from e


def analyze(plan: dict, *, seed: int = 0, duration_s: float = 6.0, counterfactual: bool = True) -> dict:
    res = _run(plan, seed, duration_s)
    kinds = media_kinds(plan)
    n = int(round(duration_s * CONTROL_HZ))
    env = envelopes(res, kinds, n)
    media = {}
    for mid, kind in kinds.items():
        e = env.get(kind)
        if e is None:
            continue
        sat = 0.0
        if f"{mid}.audio" in res["outputs"]:
            a = res["outputs"][f"{mid}.audio"]
            sat = float(np.mean(np.abs(a) > 0.99))
        per, strength = _dominant_period(e)
        media[kind] = {"node": mid, "silent": bool(e.max() < 1e-4), "activity": float(e.std() / (abs(e.mean()) + 1e-6)),
                       "variation": float(np.mean(np.abs(np.diff(e))) / (np.ptp(e) + 1e-9)), "saturation": sat,
                       "dominant_period_s": per, "periodicity": round(strength, 3)}
    pairs = {}
    ks = sorted(env)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            c0 = float(np.mean((env[a] - env[a].mean()) * (env[b] - env[b].mean())) / (env[a].std() * env[b].std() + 1e-12))
            cl, lag = _xcorr(env[a], env[b], 0, 2.0)
            pairs[f"{a}~{b}"] = {"corr": round(c0, 3), "best_lag_s": lag, "lagged_corr": round(cl, 3)}
    # dead laws: outputs that reach no medium (transitively)
    reach = {m["id"] for m in plan["media"]}
    changed = True
    while changed:
        changed = False
        for a, b in plan.get("routes", []):
            if b.split(".")[0] in reach and a.split(".")[0] not in reach:
                reach.add(a.split(".")[0])
                changed = True
    dead = [lw["id"] for lw in plan.get("laws", []) if lw["id"] not in reach]
    causal = {}
    if counterfactual:
        for lw in plan.get("laws", []):
            if lw["kind"] == "linear_map" or lw["id"] in dead:
                causal[lw["id"]] = 0.0
                continue
            try:
                res2 = _run(perturbed(plan, lw["id"], CF[lw["kind"]]), seed, duration_s)
            except ContractError:
                causal[lw["id"]] = 0.0
                continue
            env2 = envelopes(res2, kinds, n)
            d = [float(np.mean(np.abs(env[k] - env2[k])) / (np.ptp(env[k]) + 1e-6)) for k in env if k in env2]
            causal[lw["id"]] = round(min(1.0, max(d) / 0.1) if d else 0.0, 3)
    principles = [lw["id"] for lw in plan.get("laws", []) if lw["kind"] != "linear_map"]
    media_ok = [0.0 if m["silent"] else min(1.0, m["activity"] / 0.3) * (1 - min(1.0, m["saturation"] * 20)) for m in media.values()]
    q = 0.5 * (float(np.mean(media_ok)) if media_ok else 0.0) + 0.5 * (float(np.mean([causal.get(p, 0) for p in principles])) if principles else 0.0)
    return {"media": media, "pairs": pairs, "dead_laws": dead, "causal": causal, "quality": round(q, 4),
            "observations": {k: v for k, v in res["observations"].items() if not isinstance(v, list)}}


def _candidates(plan: dict, rep: dict):
    """Small, explainable edit set. Yields (description, new_plan)."""
    laws = {lw["id"]: lw for lw in plan.get("laws", [])}
    # 1. re-route: a medium driven by a raw source while a principle output is unused
    used_outputs = {a for a, _ in plan.get("routes", [])}
    for i, (a, b) in enumerate(plan.get("routes", [])):
        src = a.split(".")[0]
        if src in laws or b.split(".")[0] not in {m["id"] for m in plan["media"]}:
            continue
        for lid, lw in laws.items():
            if lw["kind"] == "linear_map":
                continue
            for out in LAW_SPECS[lw["kind"]]["out"]:
                if f"{lid}.{out}" not in used_outputs and out not in ("phases", "field", "p_wind"):
                    p = copy.deepcopy(plan)
                    p["routes"][i] = [f"{lid}.{out}", b]
                    yield f"reroute {b} from {a} to {lid}.{out}", p
    # 2. dead principle with an output nobody uses: drive the least-active medium with it
    for lid in rep["dead_laws"]:
        lw = laws.get(lid)
        if not lw or lw["kind"] == "linear_map":
            continue
        for i, (a, b) in enumerate(plan.get("routes", [])):
            if b.split(".")[0] in {m["id"] for m in plan["media"]}:
                out = LAW_SPECS[lw["kind"]]["out"][0]
                if out in ("phases", "field"):
                    continue
                p = copy.deepcopy(plan)
                p["routes"][i] = [f"{lid}.{out}", b]
                yield f"connect dead {lid}.{out} → {b}", p
    # 3. media rate scaling (sparse events are hard to perceive)
    for m in plan["media"]:
        if m["type"] in MEDIA_RATE_KEYS:
            k, d = MEDIA_RATE_KEYS[m["type"]]
            for f in (3.0, 0.5):
                p = copy.deepcopy(plan)
                mm = next(x for x in p["media"] if x["id"] == m["id"])
                mm.setdefault("params", {})[k] = float((m.get("params") or {}).get(k, d)) * f
                yield f"scale {m['id']}.{k} ×{f}", p
    # 4. principle time constants / mapping ranges
    for lid, lw in laws.items():
        k = TIME_KEYS.get(lw["kind"])
        if not k:
            continue
        base = float((lw.get("params") or {}).get(k, LAW_SPECS[lw["kind"]]["params"].get(k, 1.0)) or 1.0)
        for f in (2.0, 0.5):
            p = copy.deepcopy(plan)
            next(x for x in p["laws"] if x["id"] == lid).setdefault("params", {})[k] = base * f
            yield f"scale {lid}.{k} ×{f}", p


def revise(plan: dict, *, steps: int = 6, seed: int = 0, duration_s: float = 6.0, max_evals: int = 40) -> dict:
    cur = copy.deepcopy(plan)
    try:
        rep = analyze(cur, seed=seed, duration_s=duration_s)
    except ContractError as e:
        return {"plan": plan, "trace": [{"step": 0, "error": str(e)}], "quality": 0.0, "evals": 0}
    trace = [{"step": 0, "edit": "initial", "quality": rep["quality"], "dead_laws": rep["dead_laws"]}]
    evals = 1
    for s in range(1, steps + 1):
        best = None
        for desc, cand in _candidates(cur, rep):
            if evals >= max_evals:
                break
            try:
                r = analyze(cand, seed=seed, duration_s=duration_s)
            except ContractError:
                continue
            evals += 1
            if r["quality"] > rep["quality"] + 1e-3 and (best is None or r["quality"] > best[2]["quality"]):
                best = (desc, cand, r)
        if best is None:
            trace.append({"step": s, "edit": "stop: no improving edit", "quality": rep["quality"]})
            break
        cur, rep = best[1], best[2]
        trace.append({"step": s, "edit": best[0], "quality": rep["quality"]})
    return {"plan": cur, "trace": trace, "quality": rep["quality"], "evals": evals, "analysis": rep}
