"""plan_v2 → Creative IR compiler (the only path from model output to the executor).

plan_v2 = {"sources": [{"id","shape",...}], "laws": [{"id","kind","mode","params"}],
           "media": [{"id","type","params"}], "routes": [["from_id.port", "to_id.port"], ...]}
Everything is validated against LAW_SPECS / MEDIA_SPECS; unknown kinds, dangling ports, unconnected
media inputs and oversize plans are rejected (structured-output gate for any backend, incl. LLMs).
"""
from __future__ import annotations

import copy

from .ir import new_work, validate
from .laws import LAW_SPECS, MEDIA_SPECS, SOURCE_SHAPES
from .util import ContractError

LIMITS = {"sources": 6, "laws": 8, "media": 6, "routes": 24}
SOURCE_KEYS = {"shape", "base", "peak", "t0", "hz", "smooth_s", "values"}


def compile_plan(plan: dict, *, work_id: str = "plan", intent: str = "", seed: int = 0,
                 duration_s: float = 4.0) -> dict:
    if not isinstance(plan, dict) or not set(plan) <= {"sources", "laws", "media", "routes"}:
        raise ContractError("plan keys must be subset of sources/laws/media/routes")
    for k, lim in LIMITS.items():
        if len(plan.get(k, [])) > lim:
            raise ContractError(f"plan.{k} exceeds limit {lim}")
    doc = new_work(work_id, intent or "compiled plan", seed=seed, duration_s=duration_s)
    ports: dict[str, tuple[set, set]] = {}
    ids = set()

    def claim(i):
        if not isinstance(i, str) or not i.isidentifier() or i in ids:
            raise ContractError(f"bad or duplicate id {i!r}")
        ids.add(i)

    for s in plan.get("sources", []):
        claim(s["id"])
        params = {k: v for k, v in s.items() if k != "id"}
        if not set(params) <= SOURCE_KEYS or params.get("shape") not in SOURCE_SHAPES:
            raise ContractError(f"source {s['id']} invalid")
        ntype = "sensor" if params["shape"] == "sensor" else "signal"
        doc["nodes"][s["id"]] = {"type": ntype, "params": params, "ports": {"in": [], "out": ["out"]}}
        ports[s["id"]] = (set(), {"out"})
    for lw in plan.get("laws", []):
        claim(lw["id"])
        spec = LAW_SPECS.get(lw.get("kind"))
        if spec is None:
            raise ContractError(f"unknown law kind {lw.get('kind')!r}")
        mode = lw.get("mode", "artistic")
        params = dict(spec["params"])
        for k, v in (lw.get("params") or {}).items():
            if k not in spec["params"] or not isinstance(v, (int, float)):
                raise ContractError(f"law {lw['id']}: bad param {k}")
            params[k] = float(v)
        doc["laws"][lw["id"]] = {"kind": lw["kind"], "mode": mode, "source_domain": spec["domain"], "params": params}
        doc["nodes"][lw["id"]] = {"type": "law", "params": {"law": lw["id"]}, "ports": {"in": [], "out": list(spec["out"])}}
        ports[lw["id"]] = (set(spec["in"]), set(spec["out"]))
    for m in plan.get("media", []):
        claim(m["id"])
        spec = MEDIA_SPECS.get(m.get("type"))
        if spec is None:
            raise ContractError(f"unknown media type {m.get('type')!r}")
        params = {k: v for k, v in (m.get("params") or {}).items() if isinstance(v, (int, float, list))}
        doc["nodes"][m["id"]] = {"type": m["type"], "params": params, "ports": {"in": [], "out": list(spec["out"])}}
        ports[m["id"]] = (set(spec["in"]), set(spec["out"]))
    seen_dst = set()
    for r in plan.get("routes", []):
        if not (isinstance(r, (list, tuple)) and len(r) == 2):
            raise ContractError(f"route {r!r} malformed")
        (sn, _, sp), (dn, _, dp) = (str(x).partition(".") for x in r)
        if sn not in ports or sp not in ports[sn][1]:
            raise ContractError(f"route source {r[0]!r} unknown")
        if dn not in ports or dp not in ports[dn][0]:
            raise ContractError(f"route target {r[1]!r} unknown")
        if r[1] in seen_dst:
            raise ContractError(f"route target {r[1]!r} driven twice")
        seen_dst.add(r[1])
        doc["nodes"][dn]["ports"]["in"].append(dp)
        doc["edges"].append({"from": r[0], "to": r[1]})
    for m in plan.get("media", []):
        need = set(MEDIA_SPECS[m["type"]]["in"])
        have = set(doc["nodes"][m["id"]]["ports"]["in"])
        if need - have:
            raise ContractError(f"media {m['id']} inputs not connected: {sorted(need - have)}")
    if not plan.get("media"):
        raise ContractError("plan produces no media")
    validate(doc)
    return doc


def media_kinds(plan: dict) -> dict[str, str]:
    return {m["id"]: MEDIA_SPECS[m["type"]]["kind"] for m in plan.get("media", [])}


def perturbed(plan: dict, law_id: str, changes: dict) -> dict:
    """Counterfactual copy: multiply (or set) parameters of one law — used for causal checks."""
    p = copy.deepcopy(plan)
    for lw in p["laws"]:
        if lw["id"] == law_id:
            base = dict(LAW_SPECS[lw["kind"]]["params"], **(lw.get("params") or {}))
            lw["params"] = {k: (base[k] * v[1] if isinstance(v, tuple) else v) for k, v in changes.items()} | \
                {k: base[k] for k in base if k not in changes}
    return p
