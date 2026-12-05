"""UCR 0.1 — common work / execution / edit contract between RENAT AI (Genesis) and Renat Table V2.

Designed from Renat-table-v2 PR #3 (docs/UNIVERSAL_CREATIVE_ENVIRONMENT.md §2, §7, §9 and
docs/RENAT_AI_SUBSTRATE.md capability ABI). Principles carried over:
  - ONE work representation: UCR is a lossless exchange view of the Genesis Creative IR, not a second format
    (export ∘ import = identity, checked by hash); unknown fields from Table are preserved in `extensions`.
  - stable IDs; explicit units, ranges, time bases (audio / frame / control rates), seed and version lock;
    typed ports; latency stated; module contract per law (source ref, I/O, parameter/state schema, deps,
    seed, resource bounds, editability, provenance, test report).
  - edits are transactions on a base revision with author + protected-range check + bidirectional diff.
  - execution records separate OBSERVED (executor measured) / PREDICTED (model said) / ESTIMATED values.
  - capabilities are typed actions shared by UI / MCP / CLI (same transaction path).
Table V2 owns its runtime; this module only defines and validates the exchange contract.
"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

from . import world
from .ir import SCHEMA as IR_SCHEMA
from .ir import Work, doc_hash, validate
from .laws import LAW_SPECS, MEDIA_SPECS
from .util import ContractError, sha256_bytes, sha256_obj

UCR_VERSION = "0.1"
SCHEMA_DIR = Path(__file__).resolve().parent.parent / "contracts" / "ucr-0.1"

PORT_TYPES = {  # port name -> (value type, unit, range)
    "density": ("signal", "ratio", [0, 1]), "intensity": ("signal", "ratio", [0, 1]), "excite": ("signal", "ratio", [0, 1]),
    "pan": ("signal", "ratio", [0, 1]), "freq": ("signal", "Hz", [20, 20000]), "wind": ("signal", "m/s", [0, 60]),
    "omega": ("signal", "rad/s", [0, None]), "power": ("signal", "W", [0, None]), "p_wind": ("signal", "W", [0, None]),
    "force": ("signal", "N", [None, None]), "position": ("signal", "m", [None, None]), "energy": ("signal", "J", [0, None]),
    "demand_a": ("signal", "share", [0, None]), "demand_b": ("signal", "share", [0, None]),
    "share_a": ("signal", "share", [0, 1]), "share_b": ("signal", "share", [0, 1]),
    "prey": ("signal", "normalized-population", [0, 1]), "predator": ("signal", "normalized-population", [0, 1]),
    "infected": ("signal", "normalized-fraction", [0, 1]), "recovered": ("signal", "fraction", [0, 1]),
    "susceptible": ("signal", "fraction", [0, 1]), "contact": ("signal", "ratio", [0, None]),
    "coupling": ("signal", "ratio", [0, None]), "order": ("signal", "ratio", [0, 1]), "phases": ("signal[n]", "rad", [0, 6.2832]),
    "feed": ("signal", "rate", [0, 0.1]), "coverage": ("signal", "ratio", [0, 1]), "field": ("field2d-seq", "ratio", [0, 1]),
    "audio": ("audio", "pcm-float", [-1, 1]), "frames": ("image-seq", "luminance", [0, 1]), "light": ("signal", "ratio", [0, 1]),
    "points": ("pointcloud", "m", [None, None]), "out": ("signal", "any", [None, None]), "in": ("signal", "any", [None, None]),
}


def _port(name: str, node_type: str) -> dict:
    t, unit, rng = PORT_TYPES.get(name, ("signal", "any", [None, None]))
    rate = "audio" if t == "audio" else "frame" if t in ("image-seq", "field2d-seq") else "control"
    return {"name": name, "type": t, "unit": unit, "range": rng, "time_base": rate}


def _module_contract(kind: str) -> dict:
    spec = LAW_SPECS[kind]
    fn = world.LAW_KINDS[kind]
    src = inspect.getsource(fn)
    return {"id": f"genesis.law.{kind}", "source_ref": f"{fn.__module__}:{fn.__name__}", "source_sha256": sha256_bytes(src.encode()),
            "inputs": [_port(p, "law") for p in spec["in"]], "outputs": [_port(p, "law") for p in spec["out"]],
            "parameter_schema": {k: {"type": "number", "default": v} for k, v in spec["params"].items()},
            "state_schema": {"type": "internal-integrator-state", "persisted": False},
            "dependencies": ["numpy"], "seed": "world.seed + node id (per-node stream)",
            "resource_bounds": {"time": "O(duration × control_rate)", "memory": "O(duration × control_rate)"},
            "editability": "native-editable-params; source editable in Genesis repo", "domain": spec["domain"],
            "provenance": {"lineage": "genesis self-written", "executor": world.EXECUTOR_VERSION},
            "test_report": "tests/test_g1prep.py, tests/test_g2lowend.py",
            "lce_manifest_hash": _lce_hash(kind)}


def _lce_hash(kind: str) -> str:
    from .modules import law_manifest  # LCE-01 draft view of the same law; one source of truth
    return law_manifest(kind)["module"]["hash"]


def export(work: Work | dict, *, title: str | None = None) -> dict:
    w = work if isinstance(work, Work) else Work.create(work)
    doc = w.doc
    clock = doc["world"]["clock"]
    objects = []
    for nid, nd in doc["nodes"].items():
        role = "law" if nd["type"] == "law" else "medium" if nd["type"] in MEDIA_SPECS else "source"
        objects.append({"id": nid, "role": role, "type": nd["type"], "params": copy.deepcopy(nd["params"]),
                        "ports": {"in": [_port(p, nd["type"]) for p in nd["ports"].get("in", [])],
                                  "out": [_port(p, nd["type"]) for p in nd["ports"].get("out", [])]},
                        "editability": "native"})
    ucr = {
        "ucr": UCR_VERSION,
        "work": {"id": doc["work_id"], "title": title or doc["intent"]["text"][:80], "revision": w.hash,
                 "lineage": [{"rev": r["rev"], "hash": r["hash"], "parent": r["parent"], "author": r["author"]} for r in w.revisions]},
        "version_lock": {"ir_schema": IR_SCHEMA, "executor": world.EXECUTOR_VERSION},
        "world": {"seed": doc["world"]["seed"], "duration_s": clock["duration_s"], "units": doc["world"]["units"],
                  "time_bases": [{"id": "audio", "rate_hz": clock["sample_rate"]}, {"id": "frame", "rate_hz": clock["frame_rate"]},
                                 {"id": "control", "rate_hz": world.CONTROL_HZ}],
                  "coordinate_system": {"handedness": "right", "up": "+z", "length_unit": "m"}},
        "intent": copy.deepcopy(doc["intent"]),
        "objects": objects,
        "laws": [{"id": lid, **copy.deepcopy(lw)} for lid, lw in doc["laws"].items()],
        "connections": [{"from": e["from"], "to": e["to"], "latency_s": 0.0} for e in doc["edges"]],
        "constraints": [{"law": lid, "check": "physical-mode plausibility", "enforced_by": "executor"}
                        for lid, lw in doc["laws"].items() if lw["mode"] == "physical"],
        "protected": list(doc["protected"]), "permissions": copy.deepcopy(doc["permissions"]),
        "rights": copy.deepcopy(doc["assets"]),
        "modules": [_module_contract(k) for k in sorted({lw["kind"] for lw in doc["laws"].values()})],
        "extensions": {},
        "_ir": doc,  # canonical payload: guarantees lossless round trip; Table may ignore
    }
    ucr["content_sha256"] = sha256_obj({k: v for k, v in ucr.items() if k != "content_sha256"})
    return ucr


def import_(ucr: dict) -> tuple[dict, dict]:
    """UCR → Genesis IR. Fields Genesis does not understand are returned untouched as extensions.
    If Table edited the typed view (objects/connections/laws), those edits are applied onto _ir."""
    if ucr.get("ucr") != UCR_VERSION:
        raise ContractError(f"unsupported UCR version {ucr.get('ucr')}")
    known = {"ucr", "work", "version_lock", "world", "intent", "objects", "laws", "connections", "constraints", "protected",
             "permissions", "rights", "modules", "extensions", "_ir", "content_sha256"}
    ext = dict(ucr.get("extensions", {}))
    ext.update({k: v for k, v in ucr.items() if k not in known})
    doc = copy.deepcopy(ucr["_ir"])
    for o in ucr["objects"]:
        if o["id"] in doc["nodes"]:
            doc["nodes"][o["id"]]["params"] = copy.deepcopy(o["params"])
        else:
            ext.setdefault("unsupported_objects", []).append(o)
    for lw in ucr["laws"]:
        if lw["id"] in doc["laws"]:
            doc["laws"][lw["id"]].update({k: copy.deepcopy(v) for k, v in lw.items() if k != "id"})
    doc["edges"] = [{"from": c["from"], "to": c["to"]} for c in ucr["connections"]]
    doc["intent"] = copy.deepcopy(ucr["intent"])
    validate(doc)
    return doc, ext


def edit_transaction(work: Work, txn: dict) -> dict:
    """Apply a UCR edit transaction. Rejects stale bases; returns forward/backward diff and new revision."""
    if txn.get("base_revision") != work.hash:
        raise ContractError("stale base_revision: re-sync before editing")
    before = len(work.revisions) - 1
    base_idx = work.head
    new = work.edit(txn["ops"], txn["author"])
    return {"txn_id": txn.get("txn_id"), "base_revision": txn["base_revision"], "new_revision": new,
            "forward_diff": work.diff(base_idx, work.head), "backward_diff": work.diff(work.head, base_idx),
            "undo": {"op": "undo", "to": txn["base_revision"]}, "revisions": before + 2}


def execution_record(work: Work, result: dict, artifacts: dict, predicted: dict | None = None) -> dict:
    obs = json.loads(json.dumps(result["observations"], default=lambda x: None))
    return {"ucr": UCR_VERSION, "run_id": sha256_obj([work.hash, artifacts])[:16], "work_revision": work.hash,
            "executor": result.get("executor"), "seed": work.doc["world"]["seed"],
            "observed": {"observations": obs, "artifacts": artifacts},
            "predicted": predicted or {}, "estimated": {},
            "claims": "observed = measured by executor; predicted = model statement, unverified; estimated = derived approximation"}


CAPABILITIES = [
    {"name": "compile_plan", "inputs": {"plan": "plan_v2"}, "outputs": {"ir": "genesis-ir"}, "side_effects": "none",
     "permissions": [], "time_domain": "offline", "verification": "schema + port/unit check", "rollback": "n/a"},
    {"name": "execute", "inputs": {"work_revision": "hash"}, "outputs": {"execution_record": "ucr-execution"},
     "side_effects": "none (pure, deterministic per seed)", "permissions": [], "time_domain": "offline",
     "verification": "replay hash equality", "rollback": "n/a"},
    {"name": "render_preview", "inputs": {"work_revision": "hash"}, "outputs": {"artifacts": "wav/png/mp4/ply"},
     "side_effects": "writes files to the workspace", "permissions": ["workspace.write"], "time_domain": "offline",
     "verification": "artifact sha256", "rollback": "delete artifacts"},
    {"name": "perturb_rule", "inputs": {"law_id": "id", "changes": "params"}, "outputs": {"execution_record": "ucr-execution"},
     "side_effects": "none (counterfactual branch)", "permissions": [], "time_domain": "offline",
     "verification": "observed media delta", "rollback": "n/a"},
    {"name": "compare_observations", "inputs": {"a": "execution", "b": "execution"}, "outputs": {"delta": "metrics"},
     "side_effects": "none", "permissions": [], "time_domain": "offline", "verification": "deterministic", "rollback": "n/a"},
    {"name": "apply_edit", "inputs": {"txn": "ucr-edit"}, "outputs": {"revision": "hash", "diff": "paths"},
     "side_effects": "new revision", "permissions": ["work.edit"], "time_domain": "offline",
     "verification": "protected ranges + IR validation", "rollback": "undo to base_revision"},
    {"name": "analyze", "inputs": {"work_revision": "hash"}, "outputs": {"report": "analysis"}, "side_effects": "none",
     "permissions": [], "time_domain": "offline", "verification": "measured metrics only", "rollback": "n/a"},
]


def validate_schema(obj: dict, name: str) -> None:
    import jsonschema
    schema = json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text())
    try:
        jsonschema.validate(obj, schema)
    except jsonschema.ValidationError as e:
        raise ContractError(f"{name}: {e.message}") from e
