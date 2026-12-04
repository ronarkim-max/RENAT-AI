"""UCR 0.2 — the one shared work contract for RENAT AI and Renat Table.

The graph core is *Renat Table V1's* `Project.composition` (schemaVersion 3:
nodes/nodeOrder/edges/edgeOrder, typed ports with domain/unit/shape, params
base/min/max/unit, explicit delay, state slots, effects, tags). RENAT does not
invent a second graph format; it adds only what Table V1 lacks, under `renat`:

  clock      multi-rate time base (ticks/s, audio rate, frame rate, physics rate)
  world      coordinate frame, unit system, law mode (physical | artistic), objects
  intent     original words, must / must_not / options, protected time ranges
  modules    per-node module contract: op, source_ref, editability
             (native | source | opaque), provenance, test report
  rights     asset/data rights;  history  revisions with author and diff
  seed

`to_table_project()` returns a V1 Project v3 document that V1's own
`parseProject` accepts (tests/test_table_contract.py runs V1's validator).
Nodes whose op Table cannot execute are exported as `mock: true` with a
`renat.op:<id>` tag, so Table can show, edit and keep them without pretending
to run them.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time

SCHEMA = "renat.ucr/0.2"

# SI-first unit table. Superset of Table V1 model/units.ts (same names keep the same meaning).
UNITS = {
    "1": ("none", 1), "ratio": ("none", 1), "%": ("none", 0.01),
    "s": ("time", 1), "ms": ("time", 1e-3),
    "Hz": ("frequency", 1), "kHz": ("frequency", 1e3),
    "m": ("length", 1), "cm": ("length", 0.01), "mm": ("length", 1e-3),
    "rad": ("angle", 1), "deg": ("angle", 3.141592653589793 / 180),
    "dB": ("level-db", 1), "semitone": ("pitch", 1), "rgb": ("color", 1), "count": ("count", 1),
    # RENAT additions for physical worlds (not yet in Table V1; Table reads them as 'unknown')
    "m/s": ("speed", 1), "rad/s": ("angular-speed", 1), "N": ("force", 1), "N*m": ("torque", 1),
    "kg": ("mass", 1), "kg*m^2": ("inertia", 1), "W": ("power", 1), "J": ("energy", 1),
    "kg/m^3": ("density", 1), "m^2": ("area", 1),
}
TABLE_V1_UNITS = {"1", "ratio", "%", "s", "ms", "Hz", "kHz", "m", "cm", "mm", "rad", "deg", "dB", "semitone", "rgb", "count"}
DOMAINS = {"control", "audio", "image", "event", "state"}
TABLE_KINDS = {"source", "mapper", "audio", "visual", "output", "delay", "external", "mapping"}
DELAY_UNIT = {"audio": "samples", "image": "frames", "control": "control-ticks", "event": "event-ticks"}


def port(pid, direction, domain="control", unit=None, label=None, **kw):
    p = {"id": pid, "label": label or pid, "direction": direction, "domain": domain}
    if direction == "in":
        p["accepts"] = kw.pop("accepts", "single")
    if unit:
        p["unit"] = unit
    p.update(kw)
    return p


def param(pid, base, lo, hi, unit=None, label=None):
    p = {"id": pid, "label": label or pid, "base": float(base), "min": float(lo), "max": float(hi)}
    if unit:
        p["unit"] = unit
    return p


def node(nid, kind, op, ports, params, label=None, editability="source", delay=None, state=None, effects=None):
    """A Table-shaped node plus the RENAT module contract for it."""
    assert kind in TABLE_KINDS, kind
    n = {"id": nid, "kind": kind, "label": label or nid, "mock": True, "ports": ports, "params": params,
         "feedthrough": [], "tags": [f"renat.op:{op}"]}
    if delay:
        n["delay"] = delay
    if state:
        n["state"] = state
    if effects:
        n["effects"] = effects
    module = {"op": op, "source_ref": f"renat.runtime:{op}", "editability": editability,
              "provenance": "renat", "test_report": None}
    return n, module


def edge(eid, src, sport, dst, dport):
    return {"id": eid, "source": {"nodeId": src, "portId": sport}, "target": {"nodeId": dst, "portId": dport}}


def new_work(name, nodes_modules, edges, duration_s, intent=None, world=None, seed=1, rights=None,
             fps=30, audio_sr=48_000, physics_hz=240, work_id=None):
    nodes = {n["id"]: n for n, _ in nodes_modules}
    doc = {
        "schema": SCHEMA,
        "work_id": work_id or hashlib.sha1(f"{name}{time.time()}".encode()).hexdigest()[:12],
        "name": name,
        "revision": 0,
        "composition": {"nodes": nodes, "nodeOrder": list(nodes), "edges": {e["id"]: e for e in edges},
                        "edgeOrder": [e["id"] for e in edges]},
        "renat": {
            "clock": {"ticks_per_s": audio_sr, "audio_sr": audio_sr, "fps": fps, "physics_hz": physics_hz,
                      "duration_ticks": int(duration_s * audio_sr)},
            "world": world or {"frame": "right-handed, y-up, metres", "units": "SI", "law_mode": "physical", "objects": []},
            "intent": intent or {"original": None, "must": [], "must_not": [], "options": [], "protected_ranges": []},
            "modules": {n["id"]: m for n, m in nodes_modules},
            "rights": rights or [{"asset": "all", "status": "generated-procedurally", "approved_purposes": ["research"]}],
            "seed": seed,
            "history": [{"revision": 0, "author": "renat", "t": time.time(), "diff": None, "approved": True}],
        },
    }
    return doc


def doc_hash(doc) -> str:
    body = {k: v for k, v in doc.items() if k != "renat"}
    body["renat"] = {k: v for k, v in doc["renat"].items() if k != "history"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ------------------------------------------------------------------ validation
def unit_relation(a, b):
    if a is None or b is None or a not in UNITS or b not in UNITS:
        return "unknown"
    if UNITS[a][0] != UNITS[b][0]:
        return "mismatch"
    return "same" if a == b else "convert"


def validate(doc):
    """Structural + execution checks. Returns a list of (code, message); empty means runnable."""
    issues = []
    if doc.get("schema") != SCHEMA:
        issues.append(("schema", f"expected {SCHEMA}"))
    comp = doc["composition"]
    nodes, edges = comp["nodes"], comp["edges"]
    if sorted(comp["nodeOrder"]) != sorted(nodes) or sorted(comp["edgeOrder"]) != sorted(edges):
        issues.append(("order", "nodeOrder/edgeOrder must list every node/edge once"))
    mods = doc["renat"]["modules"]
    for nid, n in nodes.items():
        if n["kind"] not in TABLE_KINDS:
            issues.append(("kind", f"{nid}: {n['kind']}"))
        if nid not in mods:
            issues.append(("module", f"{nid}: no module contract"))
        for p in n["params"]:
            if not (p["min"] <= p["base"] <= p["max"]):
                issues.append(("param-range", f"{nid}.{p['id']}={p['base']} outside [{p['min']},{p['max']}]"))
        ids = [p["id"] for p in n["ports"]]
        for d in sorted({i for i in ids if ids.count(i) > 1}):
            issues.append(("duplicate-port-id", f"{nid}.{d} (Table V1 rule: port ids are unique per node)"))
        for p in n["ports"]:
            if p["domain"] not in DOMAINS:
                issues.append(("domain", f"{nid}.{p['id']}"))
    incoming = {}
    for eid, e in edges.items():
        s, t = e["source"], e["target"]
        if s["nodeId"] not in nodes or t["nodeId"] not in nodes:
            issues.append(("dangling", eid))
            continue
        sp = next((p for p in nodes[s["nodeId"]]["ports"] if p["id"] == s["portId"] and p["direction"] == "out"), None)
        tp = next((p for p in nodes[t["nodeId"]]["ports"] if p["id"] == t["portId"] and p["direction"] == "in"), None)
        if not sp or not tp:
            issues.append(("port", eid))
            continue
        if sp["domain"] != tp["domain"]:
            issues.append(("domain-mismatch", f"{eid}: {sp['domain']}->{tp['domain']}"))
        if unit_relation(sp.get("unit"), tp.get("unit")) == "mismatch":
            issues.append(("unit-mismatch", f"{eid}: {sp.get('unit')} -> {tp.get('unit')}"))
        incoming.setdefault((t["nodeId"], t["portId"]), []).append(eid)
    for (nid, pid), es in incoming.items():
        tp = next(p for p in nodes[nid]["ports"] if p["id"] == pid)
        if len(es) > 1 and (tp.get("accepts") != "multi" or not tp.get("combine")):
            issues.append(("combine-policy-required", f"{nid}.{pid}"))
    # zero-delay cycles are not executable; a delay node of >=1 tick breaks a cycle
    adj = {nid: [] for nid in nodes}
    for e in edges.values():
        if e["source"]["nodeId"] in nodes and e["target"]["nodeId"] in nodes and nodes[e["source"]["nodeId"]]["kind"] != "delay":
            adj[e["source"]["nodeId"]].append(e["target"]["nodeId"])
    state = {}

    def dfs(u):
        state[u] = 1
        for v in adj[u]:
            if state.get(v) == 1 or (state.get(v) is None and dfs(v)):
                return True
        state[u] = 2
        return False
    if any(state.get(u) is None and dfs(u) for u in nodes):
        issues.append(("zero-delay-cycle", "feedback needs a delay node of at least one tick"))
    return issues


# ------------------------------------------------------- edits and revisions
def apply_edit(doc, ops, author="human", approved=True):
    """Apply edit ops and return a new revision (the input is not modified).

    ops: {"op": "set_param", "node", "param", "value"} | {"op": "add_node", "node", "module"}
         {"op": "remove_node", "node"} | {"op": "add_edge", "edge"} | {"op": "remove_edge", "edge"}
         {"op": "replace_module", "node", "new_node", "module"}  (keeps id; edges stay if ports match)
         {"op": "protect", "range": [t0, t1]}
    Unapproved edits are recorded but not applied (proposal only)."""
    new = copy.deepcopy(doc)
    comp, ren = new["composition"], new["renat"]
    applied = []
    if approved:
        for o in ops:
            k = o["op"]
            if k == "set_param":
                p = next(p for p in comp["nodes"][o["node"]]["params"] if p["id"] == o["param"])
                p["base"] = float(o["value"])
            elif k == "add_node":
                comp["nodes"][o["node"]["id"]] = o["node"]
                comp["nodeOrder"].append(o["node"]["id"])
                ren["modules"][o["node"]["id"]] = o["module"]
            elif k == "remove_node":
                nid = o["node"]
                for eid in [e for e, v in comp["edges"].items() if nid in (v["source"]["nodeId"], v["target"]["nodeId"])]:
                    del comp["edges"][eid]
                    comp["edgeOrder"].remove(eid)
                del comp["nodes"][nid]
                comp["nodeOrder"].remove(nid)
                ren["modules"].pop(nid, None)
            elif k == "add_edge":
                comp["edges"][o["edge"]["id"]] = o["edge"]
                comp["edgeOrder"].append(o["edge"]["id"])
            elif k == "remove_edge":
                del comp["edges"][o["edge"]]
                comp["edgeOrder"].remove(o["edge"])
            elif k == "replace_module":
                assert o["new_node"]["id"] == o["node"]
                comp["nodes"][o["node"]] = o["new_node"]
                ren["modules"][o["node"]] = o["module"]
            elif k == "protect":
                ren["intent"]["protected_ranges"].append(list(o["range"]))
            else:
                raise ValueError(k)
            applied.append(o)
        new["revision"] = doc["revision"] + 1
    ren["history"].append({"revision": new["revision"], "parent": doc["revision"], "author": author, "t": time.time(),
                           "diff": ops, "approved": approved, "applied": len(applied)})
    return new


def structural_diff(a, b):
    ca, cb = a["composition"], b["composition"]
    out = {"nodes_added": sorted(set(cb["nodes"]) - set(ca["nodes"])),
           "nodes_removed": sorted(set(ca["nodes"]) - set(cb["nodes"])),
           "edges_added": sorted(set(cb["edges"]) - set(ca["edges"])),
           "edges_removed": sorted(set(ca["edges"]) - set(cb["edges"])), "edges_repatched": [], "ports_changed": [],
           "params_changed": []}
    for eid in sorted(set(ca["edges"]) & set(cb["edges"])):
        ea, eb = ca["edges"][eid], cb["edges"][eid]
        if ea["source"] != eb["source"] or ea["target"] != eb["target"]:
            out["edges_repatched"].append((eid, [ea["source"], ea["target"]], [eb["source"], eb["target"]]))
    for nid in set(ca["nodes"]) & set(cb["nodes"]):
        pa = {p["id"]: p["base"] for p in ca["nodes"][nid]["params"]}
        pb = {p["id"]: p["base"] for p in cb["nodes"][nid]["params"]}
        for k in sorted(set(pa) | set(pb)):
            if pa.get(k) != pb.get(k):
                out["params_changed"].append((nid, k, pa.get(k), pb.get(k)))
        qa = {(p["id"], p["direction"]) for p in ca["nodes"][nid]["ports"]}
        qb = {(p["id"], p["direction"]) for p in cb["nodes"][nid]["ports"]}
        if qa != qb:
            out["ports_changed"].append((nid, sorted(qb - qa), sorted(qa - qb)))
        if ca["nodes"][nid].get("tags") != cb["nodes"][nid].get("tags"):
            out["params_changed"].append((nid, "<module>", ca["nodes"][nid].get("tags"), cb["nodes"][nid].get("tags")))
    return out


# --------------------------------------------------------- Table interchange
def to_table_project(doc):
    """UCR -> Renat Table V1 Project v3 (graph only; RENAT fields ride along under a
    namespaced key only on the RENAT side). Table units it does not know are dropped from
    the exported port/param and listed in the report, never silently converted."""
    comp = copy.deepcopy(doc["composition"])
    dropped = []
    for n in comp["nodes"].values():
        for p in n["ports"] + n["params"]:
            u = p.get("unit")
            if u is not None and u not in TABLE_V1_UNITS:
                dropped.append(f"{n['id']}.{p['id']}:{u}")
                del p["unit"]
    proj = {"schemaVersion": 3, "id": doc["work_id"], "name": doc["name"], "composition": comp,
            "layout": {"nodes": {nid: {"x": 40 + 180 * i, "y": 80 + 60 * (i % 3)} for i, nid in enumerate(comp["nodeOrder"])}}}
    return proj, {"units_not_in_table_v1": dropped}


def from_table_project(proj, base_doc):
    """Table edit -> new UCR revision. Units Table dropped are restored from the base where the
    port still exists; RENAT-only fields are kept from the base revision."""
    new = copy.deepcopy(base_doc)
    comp = copy.deepcopy(proj["composition"])
    for nid, n in comp["nodes"].items():
        old = base_doc["composition"]["nodes"].get(nid)
        if not old:
            continue
        for kind in ("ports", "params"):
            ou = {p["id"]: p.get("unit") for p in old[kind]}
            for p in n[kind]:
                if "unit" not in p and ou.get(p["id"]):
                    p["unit"] = ou[p["id"]]
    new["composition"] = comp
    for nid in comp["nodes"]:
        if nid not in new["renat"]["modules"]:
            tag = next((t for t in comp["nodes"][nid].get("tags", []) if t.startswith("renat.op:")), None)
            new["renat"]["modules"][nid] = {"op": tag.split(":", 1)[1] if tag else "table-native",
                                            "source_ref": "renat-table" if not tag else f"renat.runtime:{tag.split(':', 1)[1]}",
                                            "editability": "native" if not tag else "source", "provenance": "table-edit",
                                            "test_report": None}
    for nid in list(new["renat"]["modules"]):
        if nid not in comp["nodes"]:
            del new["renat"]["modules"][nid]
    new["revision"] = base_doc["revision"] + 1
    new["renat"]["history"].append({"revision": new["revision"], "parent": base_doc["revision"], "author": "table",
                                    "t": time.time(), "diff": structural_diff(base_doc, new), "approved": True})
    return new
