"""FC-02 T2 data: intent-first search -> (chosen, rejected) plan pairs for preference training.

T1b showed that imitation (SFT on correct plans) raised validity but not the quality of valid plans
(causal 0.49, property 0.31 given valid). Here the *intent* is fixed first — principles, media and a target
behaviour (periodic / anti / pos / increasing / rise_fall / lagged) — and the RENAT system searches for plans that
realise it (random wirings + mutations, each executed and graded by the oracle on that intent case). The best plan
(>= 0.85) is `chosen`; a valid plan for the same intent that misses the behaviour (score gap >= 0.3) is `rejected`.
Training on such pairs (ORPO) carries the quality difference itself into the weights: this is distillation of
verified search, not imitation of a template.
Exclusions as in the curriculum: locked V2, held-out dev and sealed P1 combinations.
"""
from __future__ import annotations

import copy
import json
import random

import numpy as np

from . import bench, curriculum, qd
from .compile import compile_plan
from .laws import LAW_SPECS
from .util import sha256_obj
from .world import execute

VERSION = "intent-v1"
PROP_TYPES = ["periodic", "anti", "pos", "increasing", "rise_fall", "lagged"]


def sample_intent(rng: random.Random, excluded: set) -> dict | None:
    k = 2 if rng.random() < 0.5 else 1
    prin = sorted(rng.sample(curriculum.PRINCIPLES, k))
    kinds = sorted(rng.sample(["sound", "image", "light"], rng.choice([1, 2, 2, 3])))
    if "kuramoto" in prin and rng.random() < 0.4:
        kinds = sorted(set(kinds) | {"space"})
    key = (tuple(prin), tuple(kinds))
    if key in excluded or curriculum.sealed_combo(prin, kinds):
        return None
    t = rng.choice(PROP_TYPES)
    scal = [x for x in kinds if x != "space"]
    if t in ("anti", "pos", "lagged"):
        if len(scal) < 2:
            return None
        a, b = rng.sample(scal, 2)
        prop = {"type": t, "a": a, "b": b} | ({"lo": 0.1, "hi": 2.0} if t == "lagged" else {})
    else:
        if not scal:
            return None
        prop = {"type": t, "a": rng.choice(scal)} | ({"lo": 0.2, "hi": 4.0} if t == "periodic" else {})
    return {"principles": prin, "media": kinds, "prop": prop}


def wire(rng: random.Random, prin: list[str], kinds: list[str]) -> dict | None:
    plan = {"sources": [], "laws": [], "media": [], "routes": []}
    law_ids = {}
    for i, pr in enumerate(prin):
        lid = f"{pr.split('_')[0]}{i}"
        law_ids[pr] = lid
        law = {"id": lid, "kind": pr}
        if pr == "lotka_volterra":
            law["params"] = {"time_scale": rng.choice([2.0, 3.0, 4.0])}
        plan["laws"].append(law)
        for inp in LAW_SPECS[pr]["in"]:
            shapes, br, pk = curriculum._INPUT_SRC[inp]  # noqa: SLF001
            sid = f"{inp}_{i}"
            src = {"id": sid, "shape": rng.choice(shapes), "base": round(rng.uniform(*br), 3), "peak": round(rng.uniform(*pk), 3)}
            if src["shape"] == "sine":
                src["hz"] = rng.choice([0.25, 0.5, 1.0])
            if src["shape"] in ("step", "ramp"):
                src["t0"] = round(rng.uniform(0.3, 2.0), 2)
            plan["sources"].append(src)
            plan["routes"].append([f"{sid}.out", f"{lid}.{inp}"])
    used = set()
    for j, kd in enumerate(kinds):
        opts = []
        for pr in prin:
            for o in LAW_SPECS[pr]["out"]:
                arr = curriculum._ARRAY_OUT.get((pr, o))  # noqa: SLF001
                table = curriculum._PHASE_MEDIA if arr == "phase" else curriculum._FIELD_MEDIA if arr == "field" else curriculum._SCALAR_MEDIA  # noqa: SLF001
                if kd in table and o != "p_wind":
                    opts.append((pr, o, arr, table[kd]))
        if not opts:
            return None
        # prefer principles not yet used so every principle reaches a medium
        fresh = [x for x in opts if x[0] not in used] or opts
        pr, o, arr, choices = rng.choice(fresh)
        used.add(pr)
        mtype, mport = rng.choice(choices)
        mid = f"{kd}_{j}"
        plan["media"].append({"id": mid, "type": mtype})
        if arr:
            plan["routes"].append([f"{law_ids[pr]}.{o}", f"{mid}.{mport}"])
        else:
            mp = f"map_{j}"
            plan["laws"].append({"id": mp, "kind": "linear_map", "params": {"in_lo": 0.0, "in_hi": 1.0, "out_lo": 0.0, "out_hi": 1.0}})
            plan["routes"] += [[f"{law_ids[pr]}.{o}", f"{mp}.in"], [f"{mp}.out", f"{mid}.{mport}"]]
    if used != set(prin):
        return None
    return rescale(plan)


def rescale(plan: dict, seed: int = 7, dur: float = 6.0) -> dict | None:
    try:
        res = execute(compile_plan(plan, seed=seed, duration_s=dur))
    except Exception:  # noqa: BLE001
        return None
    p = copy.deepcopy(plan)
    for lw in p["laws"]:
        if lw["kind"] != "linear_map":
            continue
        src = next(r[0] for r in p["routes"] if r[1] == f"{lw['id']}.in")
        x = np.asarray(res["outputs"].get(src, []), float)
        if x.size == 0 or not np.isfinite(x).all():
            return None
        lo, hi = float(np.percentile(x, 2)), float(np.percentile(x, 98))
        if hi - lo < 1e-6:
            return None
        lw["params"] = {"in_lo": round(lo, 4), "in_hi": round(hi, 4), "out_lo": 0.0, "out_hi": 1.0}
    return p


def search(intent: dict, rng: random.Random, budget: int = 30, seed: int = 0) -> dict | None:
    case = {"id": "intent", "family": "intent", "tier": "I", "brief": "", "duration_s": 6.0, "seed": seed,
            "media": intent["media"], "principles": [[p] for p in intent["principles"]], "props": [intent["prop"]]}
    pool = []
    for n in range(budget):
        if pool and n >= budget // 3 and rng.random() < 0.6:
            parent = max(pool, key=lambda t: t[0])[1]
            cand = rescale(qd._mutate(parent, rng)) if rng.random() < 0.7 else wire(rng, intent["principles"], intent["media"])  # noqa: SLF001
        else:
            cand = wire(rng, intent["principles"], intent["media"])
        if cand is None:
            continue
        try:
            g = bench.grade(case, cand)
        except Exception:  # noqa: BLE001
            continue
        if g["valid"]:
            pool.append((g["score"], cand, {k: g[k] for k in ("structure", "media", "causal", "property")}))
    if not pool:
        return None
    pool.sort(key=lambda t: -t[0])
    best = pool[0]
    worse = [t for t in pool if t[0] <= best[0] - 0.3]
    if best[0] < 0.85 or not worse:
        return None
    rej = worse[-1] if rng.random() < 0.5 else rng.choice(worse)  # mix of clearly-bad and near-miss negatives
    return {"version": VERSION, "intent": intent, "seed": seed, "chosen": best[1], "chosen_score": best[0], "chosen_comp": best[2],
            "rejected": rej[1], "rejected_score": rej[0], "rejected_comp": rej[2], "evaluated": len(pool)}


def generate(n: int, seed: int = 0, budget: int = 30, log=print, out_path=None) -> list[dict]:
    rng = random.Random(seed)
    excluded = curriculum._excluded_keys()  # noqa: SLF001
    grams = curriculum._locked_grams()  # noqa: SLF001
    out, tries = [], 0
    while len(out) < n and tries < n * 20:
        tries += 1
        it = sample_intent(rng, excluded)
        if it is None:
            continue
        r = search(it, rng, budget=budget, seed=rng.randrange(10**6))
        if r is None:
            continue
        lang = rng.choice([0, 1])
        r["brief"] = intent_brief(rng, lang, r)
        if curriculum._leaks(r["brief"], grams):  # noqa: SLF001
            continue
        r["hash"] = sha256_obj({"c": r["chosen"], "r": r["rejected"], "b": r["brief"]})
        out.append(r)
        if out_path:  # append as we go: long CPU runs get cut by container restarts
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if len(out) % 20 == 0:
            log(json.dumps({"pairs": len(out), "intents_tried": tries}))
    return out


def intent_brief(rng, lang, r) -> str:
    """Brief from the INTENT (principles, media, target behaviour); the wiring is left to the planner."""
    it = r["intent"]
    T = lambda d, key: rng.choice(d[key][lang])  # noqa: E731
    mname = {kd: T(curriculum._M_TXT, kd) for kd in it["media"]}  # noqa: SLF001
    prop = it["prop"]
    d = {"a": mname[prop["a"]], "b": mname.get(prop.get("b"), "")}
    for k in ("a", "b"):
        for pr in ("이/가", "은/는", "을/를", "과/와"):
            d[f"{k}_{pr[0]}"] = curriculum._josa(d[k], pr) if d[k] else ""  # noqa: SLF001
    pt = rng.choice(curriculum._PROP_TXT[prop["type"]][lang]).format(**d)  # noqa: SLF001
    media = ", ".join(mname[k] for k in it["media"])
    if lang == 0:
        ps = " 그리고 ".join(T(curriculum._P_TXT, p) for p in it["principles"])  # noqa: SLF001
        return rng.choice([f"{ps}의 원리로 {curriculum._josa(media, '을/를')} 움직이는 작품. {pt}.",  # noqa: SLF001
                           f"{curriculum._josa(media, '으로/로')} {curriculum._josa(ps, '을/를')} 표현하라. {pt}."])  # noqa: SLF001
    ps = " together with ".join(T(curriculum._P_TXT, p) for p in it["principles"])  # noqa: SLF001
    return rng.choice([f"A piece where {ps} drives {media}. {pt[0].upper() + pt[1:]}.",
                       f"Express {ps} through {media}. {pt[0].upper() + pt[1:]}."])
