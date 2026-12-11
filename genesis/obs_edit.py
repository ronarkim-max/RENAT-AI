"""Observation-format experiment: the same Table work edits asked with the full content JSON (condition F) or the
compact digest with kind signatures (condition G, genesis.table_digest). The model only proposes Table ops; the
Table itself applies and judges them (in the container, scripts/table/apply_ops.ts), and fixed per-task checks read
the Table's resulting parameters. Instructions describe nodes by role, never by id (semantic reference)."""
from __future__ import annotations

import json
import time
from pathlib import Path

OPS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ops"],
              "properties": {"ops": {"type": "array", "minItems": 1, "maxItems": 6, "items": {
                  "type": "object", "additionalProperties": False, "required": ["op", "node", "param", "value"],
                  "properties": {"op": {"enum": ["setParam"]}, "node": {"type": "string"}, "param": {"type": "string"},
                                 "value": {"type": ["number", "string", "boolean"]}}}}}}

_REF = {"type": "object", "additionalProperties": False, "required": ["node", "port"],
        "properties": {"node": {"type": "string"}, "port": {"type": "string"}}}
OPS_SCHEMA_WIRE = {"type": "object", "additionalProperties": False, "required": ["ops"],
                   "properties": {"ops": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"anyOf": [
                       OPS_SCHEMA["properties"]["ops"]["items"],
                       {"type": "object", "additionalProperties": False, "required": ["op", "edge"],
                        "properties": {"op": {"enum": ["connect"]}, "edge": {
                            "type": "object", "additionalProperties": False, "required": ["id", "from", "to"],
                            "properties": {"id": {"type": "string"}, "from": _REF, "to": _REF}}}},
                       {"type": "object", "additionalProperties": False, "required": ["op", "id"],
                        "properties": {"op": {"enum": ["disconnect"]}, "id": {"type": "string"}}}]}}}}

SYSTEM_WIRE = ("You edit a Renat Table work. Reply ONLY with JSON {\"ops\": [...]} where each op is one of "
               "{\"op\": \"setParam\", \"node\", \"param\", \"value\"}, {\"op\": \"connect\", \"edge\": {\"id\": <new unique edge id>, "
               "\"from\": {\"node\", \"port\"}, \"to\": {\"node\", \"port\"}}} or {\"op\": \"disconnect\", \"id\": <existing edge id>}. "
               "An input takes one wire: disconnect its old wire before connecting a new one. Use ids exactly as they appear "
               "in the work below; change only what the instruction asks.\n\nThe work:\n")

SYSTEM = ("You edit a Renat Table work. Reply ONLY with JSON {\"ops\": [{\"op\": \"setParam\", \"node\": <node id>, "
          "\"param\": <parameter id>, \"value\": <value>}]}. Use node ids and parameter ids exactly as they appear in the "
          "work below; change only what the instruction asks.\n\nThe work:\n")


def generate(backend, task_dir: str, cond: str, out_path: str) -> dict:
    d = Path(task_dir)
    obs = (d / "content.json").read_text() if cond == "F" else (d / "digest.txt").read_text()
    tasks = [json.loads(x) for x in (d / "tasks.jsonl").read_text().splitlines() if x.strip()]
    wire = (d / "WIRE").exists()  # rewiring task set: wider op schema and prompt
    schema, system = (OPS_SCHEMA_WIRE, SYSTEM_WIRE) if wire else (OPS_SCHEMA, SYSTEM)
    rows = []
    for t in tasks:
        msgs = [{"role": "system", "content": system + obs}, {"role": "user", "content": t["instruction"]}]
        u0 = dict(backend.usage)
        t0 = time.perf_counter()
        try:
            text = backend.chat(msgs, max_tokens=400, temperature=0.0,
                                extra={"response_format": {"type": "json_schema",
                                                           "json_schema": {"name": "ops", "schema": schema, "strict": True}}})
            ops, err = json.loads(text)["ops"], None
        except Exception as e:  # recorded, judged as a failure
            ops, err = None, f"{type(e).__name__}: {str(e)[:200]}"
        rows.append({"id": t["id"], "cond": cond, "ops": ops, "error": err, "s": round(time.perf_counter() - t0, 2),
                     "prompt_tokens": backend.usage["prompt"] - u0["prompt"],
                     "completion_tokens": backend.usage["completion"] - u0["completion"]})
    rep = {"cond": cond, "rows": rows}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(rep, indent=1))
    return rep


def check(task: dict, params: dict, wires: list | None = None) -> bool:
    """params: {"node.param": value} read from the Table after applying the ops; wires: ["a.p>b.q", ...]."""
    w = set(wires or [])
    if any(x not in w for x in task.get("wires_present", [])) or any(x in w for x in task.get("wires_absent", [])):
        return False
    if any(x.endswith(">" + i) for i in task.get("no_input", []) for x in w):
        return False
    for k, want in task.get("check", {}).items():
        v = params.get(k)
        if isinstance(want[0], str):
            if v not in want:
                return False
        elif not isinstance(v, (int, float)) or isinstance(v, bool) or not (want[0] <= v <= want[1]):
            return False
    return True
