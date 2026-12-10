"""TC-01 / TC-H3 technical pilot: Quality-Diversity (MAP-Elites) vs independent random generation under the same
evaluation budget, over executable plan_v2 works.

Genome = an executable plan (built by the curriculum generator's wiring rules, no locked data). Every evaluation
executes the plan and measures, on the rendered media envelopes:
  quality     = causal score (counterfactual perturbation of each principle must move the media; decorative or dead
                laws score 0) — the same causal definition the bench uses, on a case built from the plan itself;
  descriptor  = (temporal behaviour: periodicity of the primary medium, cross-medium coupling |corr|), 8 x 8 grid.
MAP-Elites mutates elites (law parameters, source shapes/levels, media type within kind); random search draws fresh
plans. Reported: coverage, QD-score, mean elite quality. This measures diversity of *working mechanisms*, not
aesthetic value — human judgement stays unmeasured here.
"""
from __future__ import annotations

import copy
import json
import random

import numpy as np

from . import bench, curriculum
from .compile import compile_plan, media_kinds
from .laws import LAW_SPECS
from .world import CONTROL_HZ, execute

GRID = 8
DUR = 6.0


def _random_plan(rng: random.Random) -> dict | None:
    s = curriculum.make_one(rng, excluded=set(), duration=DUR)
    return s["plan"] if s else None


def _mutate(plan: dict, rng: random.Random) -> dict:
    p = copy.deepcopy(plan)
    k = rng.randrange(4)
    laws = [lw for lw in p["laws"] if lw["kind"] != "linear_map"]
    if k == 0 and laws:
        lw = rng.choice(laws)
        name, base = rng.choice(list(LAW_SPECS[lw["kind"]]["params"].items()))
        if name not in ("n", "size", "steps_per_frame"):
            cur = (lw.get("params") or {}).get(name, base)
            lw.setdefault("params", {})[name] = round(float(cur) * rng.uniform(0.5, 2.0), 4)
    elif k == 1 and p["sources"]:
        s = rng.choice(p["sources"])
        s["shape"] = rng.choice(["const", "ramp", "sine", "step", "gusts"])
        if s["shape"] == "sine":
            s["hz"] = rng.choice([0.25, 0.5, 1.0, 2.0])
    elif k == 2 and p["sources"]:
        s = rng.choice(p["sources"])
        for key in ("base", "peak"):
            s[key] = round(float(s.get(key, 0.5)) * rng.uniform(0.6, 1.6), 4)
    else:
        swaps = {"granular_audio": ["tone_audio", "modal_audio"], "tone_audio": ["granular_audio", "modal_audio"],
                 "modal_audio": ["granular_audio", "tone_audio"]}
        port = {"granular_audio": "density", "tone_audio": "freq", "modal_audio": "excite"}
        ms = [m for m in p["media"] if m["type"] in swaps]
        if ms:
            m = rng.choice(ms)
            old = m["type"]
            m["type"] = rng.choice(swaps[old])
            p["routes"] = [[a, f"{m['id']}.{port[m['type']]}" if b == f"{m['id']}.{port[old]}" else b] for a, b in p["routes"]]
    return p


def _structural(plan: dict, rng: random.Random) -> dict | None:
    """Transformational move: bring in a principle the work does not use yet (or replace one) and hand it one
    medium's input. The new driver's range is measured by executing the work, then mapped to 0..1."""
    from .curriculum import _INPUT_SRC, PRINCIPLES
    p = copy.deepcopy(plan)
    have = {lw["kind"] for lw in p["laws"]}
    new = rng.choice([k for k in PRINCIPLES if k not in have] or PRINCIPLES)
    outs = [o for o in LAW_SPECS[new]["out"] if o not in ("p_wind", "phases", "field")]
    targets = [(m["id"], r) for m in p["media"] for r in p["routes"]
               if r[1].startswith(m["id"] + ".") and m["type"] in ("granular_audio", "tone_audio", "modal_audio", "particle_video", "light")]
    if not outs or not targets:
        return None
    i = len(p["laws"])
    lid, mid_map = f"x{new.split('_')[0]}{i}", f"xmap{i}"
    p["laws"].append({"id": lid, "kind": new})
    for inp in LAW_SPECS[new]["in"]:
        shapes, br, pk = _INPUT_SRC[inp]
        sid = f"x{inp}{i}"
        p["sources"].append({"id": sid, "shape": rng.choice(shapes), "base": round(rng.uniform(*br), 3), "peak": round(rng.uniform(*pk), 3)})
        p["routes"].append([f"{sid}.out", f"{lid}.{inp}"])
    out = rng.choice(outs)
    _, route = rng.choice(targets)
    p["routes"].remove(route)
    p["laws"].append({"id": mid_map, "kind": "linear_map"})
    p["routes"] += [[f"{lid}.{out}", f"{mid_map}.in"], [f"{mid_map}.out", route[1]]]
    # drop laws/sources that no longer reach any medium (keeps the work non-decorative)
    for _ in range(3):
        used = {r[0].split(".")[0] for r in p["routes"]}
        dead = [lw["id"] for lw in p["laws"] if lw["id"] not in used]
        p["laws"] = [lw for lw in p["laws"] if lw["id"] not in dead]
        p["routes"] = [r for r in p["routes"] if r[1].split(".")[0] not in dead]
        used = {r[0].split(".")[0] for r in p["routes"]}
        p["sources"] = [s_ for s_ in p["sources"] if s_["id"] in used]
    if len(p["sources"]) > 6 or len(p["laws"]) > 8 or len(p["routes"]) > 24:
        return None
    try:
        res = execute(compile_plan(p, seed=7, duration_s=DUR))
        x = np.asarray(res["outputs"][f"{lid}.{out}"], float)
    except Exception:  # noqa: BLE001
        return None
    lo, hi = float(np.percentile(x, 2)), float(np.percentile(x, 98))
    if hi - lo < 1e-6:
        return None
    next(lw for lw in p["laws"] if lw["id"] == mid_map)["params"] = {"in_lo": round(lo, 4), "in_hi": round(hi, 4), "out_lo": 0.0, "out_hi": 1.0}
    return p


def evaluate(plan: dict, seed: int = 7) -> dict | None:
    try:
        res = execute(compile_plan(plan, seed=seed, duration_s=DUR))
        kinds = media_kinds(plan)
        n = int(round(DUR * CONTROL_HZ))
        env = bench.envelopes(res, kinds, n)
        prin = sorted({lw["kind"] for lw in plan["laws"] if lw["kind"] != "linear_map"})
        case = {"id": "qd", "family": "qd", "tier": "Q", "brief": "", "duration_s": DUR, "seed": seed,
                "media": sorted(set(kinds.values())), "principles": [[p] for p in prin], "props": []}
        g = bench.grade(case, plan)
    except Exception:  # noqa: BLE001 — an invalid/unstable work is simply not placed
        return None
    if not g["valid"]:
        return None
    ks = sorted(env)
    a = env[ks[0]]
    per = bench._autocorr_peak(a, 0.2, 2.5)  # noqa: SLF001 — same periodicity measure as the bench
    coup = 0.0
    if len(ks) > 1:
        cs = [abs(float(np.mean(bench._z(env[x]) * bench._z(env[y])))) for i, x in enumerate(ks) for y in ks[i + 1:]]  # noqa: SLF001
        coup = float(np.mean(cs))
    d = (min(GRID - 1, int(max(per, 0.0) * GRID)), min(GRID - 1, int(coup * GRID)))
    return {"quality": float(g["causal"]), "cell": d, "periodicity": per, "coupling": coup}


def run(method: str, budget: int, seed: int, init: int = 40) -> dict:
    rng = random.Random(seed)
    archive: dict[tuple, tuple[float, dict]] = {}
    evals = 0
    trace = []
    while evals < budget:
        if method == "random" or len(archive) < 1 or evals < init:
            plan = _random_plan(rng)
            if plan is None:
                evals += 1  # a failed draw costs an evaluation too (same budget accounting for both methods)
                continue
        else:
            parent = rng.choice(list(archive.values()))[1]
            plan = None
            if method == "map-elites-struct" and rng.random() < 0.3:
                plan = _structural(parent, rng)
                if plan is None:
                    evals += 1
                    continue
            if plan is None:
                plan = _mutate(parent, rng)
        evals += 1
        r = evaluate(plan)
        if r and r["quality"] > 0 and (r["cell"] not in archive or r["quality"] > archive[r["cell"]][0]):
            archive[r["cell"]] = (r["quality"], plan)
        if evals % 50 == 0:
            trace.append({"evals": evals, "coverage": len(archive), "qd_score": round(sum(q for q, _ in archive.values()), 3)})
    qs = [q for q, _ in archive.values()]
    return {"method": method, "seed": seed, "budget": budget, "coverage": len(archive), "cells": GRID * GRID,
            "qd_score": round(sum(qs), 3), "mean_quality": round(float(np.mean(qs)) if qs else 0.0, 3), "trace": trace,
            "elites": {f"{c[0]},{c[1]}": {"quality": q, "plan": p} for c, (q, p) in archive.items()}}


if __name__ == "__main__":
    import sys
    m, b, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    print(json.dumps({k: v for k, v in run(m, b, s).items() if k != "elites"}))
