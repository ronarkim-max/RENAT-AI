"""Non-learned planners for Creative Bench V2 baselines (plan_v2 programs from brief text).

null_planner     : ignores the brief (one fixed competition piece) — floor.
keyword_planner  : hand-written keyword → principle/media heuristics, incl. mechanism words for
                   held-out principles. It encodes the *author's* knowledge, so it is an upper-ish
                   engineered baseline, not a learned capability.
"""
from __future__ import annotations

import re

NULL_PLAN = {"sources": [{"id": "da", "shape": "const", "base": 0.5}, {"id": "db", "shape": "ramp", "base": 0.0, "peak": 1.5}],
             "laws": [{"id": "eco", "kind": "resource_competition", "mode": "artistic", "params": {}}],
             "media": [{"id": "snd", "type": "granular_audio", "params": {}}, {"id": "img", "type": "particle_video", "params": {}}],
             "routes": [["da.out", "eco.demand_a"], ["db.out", "eco.demand_b"], ["eco.share_a", "snd.density"],
                        ["eco.share_b", "img.density"]]}


def null_planner(brief: str) -> dict:
    return NULL_PLAN


PRINCIPLE_WORDS = [
    ("sir", r"감염|접촉|번지|번져|소문|contagion|spread|rumou?r|fever|infect"),
    ("kuramoto", r"동기|박자를 맞|반딧불|synchron|firefl|rhythm lock|align|coupling between oscillators"),
    ("gray_scott", r"반응|확산하|반점|줄무늬|react|diffus|spots|stripes"),
    ("lotka_volterra", r"포식|피식|생태|predator|prey|ecolog"),
    ("wind_rotor", r"바람|돌풍|풍차|wind|gust"),
    ("damped_oscillator", r"공진|진동|울리|resonat|ring"),
    ("resource_competition", r"예산|희소|경쟁|다툰|budget|scarce|compet|fight"),
]
MEDIA_WORDS = [("sound", r"소리|음|종|타격|click|sound|bell|tone|strike"), ("light", r"빛|조명|등불|light|lamp"),
               ("image", r"영상|입자|무늬|image|particle|video|pattern"), ("space", r"3차원|조형|3d|sculpt")]

# default output port per principle and a ready media chain per kind
OUT = {"sir": ["infected", "recovered"], "kuramoto": ["order", "order"], "gray_scott": ["coverage", "coverage"],
       "lotka_volterra": ["prey", "predator"], "wind_rotor": ["omega", "power"], "damped_oscillator": ["energy", "energy"],
       "resource_competition": ["share_a", "share_b"]}
MEDIUM = {"sound": ("granular_audio", "density"), "light": ("light", "intensity"), "image": ("particle_video", "density"),
          "space": ("pointcloud", "phases")}


def keyword_planner(brief: str) -> dict:
    b = brief.lower()
    kinds = [k for k, rx in PRINCIPLE_WORDS if re.search(rx, b)][:2] or ["resource_competition"]
    media = [m for m, rx in MEDIA_WORDS if re.search(rx, b)][:2] or ["sound", "image"]
    plan = {"sources": [], "laws": [], "media": [], "routes": []}
    k = kinds[0]
    plan["laws"].append({"id": "p0", "kind": k, "mode": "artistic", "params": {}})
    if k in ("resource_competition",):
        plan["sources"] += [{"id": "da", "shape": "const", "base": 0.5}, {"id": "db", "shape": "ramp", "base": 0.0, "peak": 1.5}]
        plan["routes"] += [["da.out", "p0.demand_a"], ["db.out", "p0.demand_b"]]
    if k == "wind_rotor":
        plan["sources"].append({"id": "w", "shape": "gusts", "base": 6.0, "peak": 12.0})
        plan["routes"].append(["w.out", "p0.wind"])
    if k == "damped_oscillator":
        plan["sources"].append({"id": "f", "shape": "step", "base": 0.0, "peak": 40.0, "t0": 0.2})
        plan["routes"].append(["f.out", "p0.force"])
    if k == "kuramoto":
        plan["sources"].append({"id": "c", "shape": "ramp", "base": 0.0, "peak": 1.0})
        plan["routes"].append(["c.out", "p0.coupling"])
    for i, m in enumerate(media):
        t, port = MEDIUM[m]
        src = OUT[k][i % 2]
        if m == "space" and k != "kuramoto":
            continue
        if m == "space":
            src = "phases"
        mid = f"m{i}"
        plan["media"].append({"id": mid, "type": t, "params": {}})
        if k in ("wind_rotor", "damped_oscillator"):  # needs range mapping to 0..1
            hi = {"omega": 120, "power": 40, "energy": 20}[src]
            plan["laws"].append({"id": f"map{i}", "kind": "linear_map", "mode": "artistic", "params": {"in_hi": hi}})
            plan["routes"] += [[f"p0.{src}", f"map{i}.in"], [f"map{i}.out", f"{mid}.{port}"]]
        else:
            plan["routes"].append([f"p0.{src}", f"{mid}.{port}"])
    if not plan["media"]:
        return NULL_PLAN
    return plan


# ---------------------------------------------------------------- studio offline planner
# Principle-aware media binding on top of keyword_planner (which stays frozen as the recorded baseline).
NATIVE_MEDIUM = {("gray_scott", "image"): ("field_video", "field", "field"),
                 ("kuramoto", "sound"): ("pulse_audio", "phases", "phases"),
                 ("kuramoto", "space"): ("pointcloud", "phases", "phases"),
                 ("damped_oscillator", "sound"): ("modal_audio", "excite", "energy")}


def studio_planner(brief: str) -> dict:
    """Offline planner for RENAT Studio: keyword principle choice + native media per principle + self-revision.
    Built by the author with knowledge of Bench V2 briefs ⇒ its V2 score is contaminated like keyword_planner."""
    from .analyze import revise
    plan = keyword_planner(brief)
    if plan is NULL_PLAN:
        return plan
    import copy
    plan = copy.deepcopy(plan)
    k = plan["laws"][0]["kind"]
    for m in plan["media"]:
        kind = {"granular_audio": "sound", "particle_video": "image", "light": "light", "pointcloud": "space"}.get(m["type"])
        nat = NATIVE_MEDIUM.get((k, kind))
        if not nat:
            continue
        t, port, src = nat
        old_port = {"granular_audio": "density", "particle_video": "density", "light": "intensity", "pointcloud": "phases"}[m["type"]]
        m["type"] = t
        plan["routes"] = [r for r in plan["routes"] if r[1] != f"{m['id']}.{old_port}"]
        if k == "damped_oscillator":
            plan["laws"].append({"id": f"nm_{m['id']}", "kind": "linear_map", "mode": "artistic", "params": {"in_hi": 20.0}})
            plan["routes"] += [[f"p0.{src}", f"nm_{m['id']}.in"], [f"nm_{m['id']}.out", f"{m['id']}.{port}"]]
        else:
            plan["routes"].append([f"p0.{src}", f"{m['id']}.{port}"])
    used = {r[1].split(".")[0] for r in plan["routes"]} | {r[0].split(".")[0] for r in plan["routes"]}
    plan["laws"] = [lw for lw in plan["laws"] if lw["id"] in used or lw["id"] == "p0"]
    return revise(plan, steps=3, max_evals=16)["plan"]
