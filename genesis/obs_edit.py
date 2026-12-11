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

SYSTEM = ("You edit a Renat Table work. Reply ONLY with JSON {\"ops\": [{\"op\": \"setParam\", \"node\": <node id>, "
          "\"param\": <parameter id>, \"value\": <value>}]}. Use node ids and parameter ids exactly as they appear in the "
          "work below; change only what the instruction asks.\n\nThe work:\n")


def generate(backend, task_dir: str, cond: str, out_path: str) -> dict:
    d = Path(task_dir)
    obs = (d / "content.json").read_text() if cond == "F" else (d / "digest.txt").read_text()
    tasks = [json.loads(x) for x in (d / "tasks.jsonl").read_text().splitlines() if x.strip()]
    rows = []
    for t in tasks:
        msgs = [{"role": "system", "content": SYSTEM + obs}, {"role": "user", "content": t["instruction"]}]
        u0 = dict(backend.usage)
        t0 = time.perf_counter()
        try:
            text = backend.chat(msgs, max_tokens=400, temperature=0.0,
                                extra={"response_format": {"type": "json_schema",
                                                           "json_schema": {"name": "ops", "schema": OPS_SCHEMA, "strict": True}}})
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


def check(task: dict, params: dict) -> bool:
    """params: {"node.param": value} read from the Table after applying the ops."""
    for k, want in task["check"].items():
        v = params.get(k)
        if isinstance(want[0], str):
            if v not in want:
                return False
        elif not isinstance(v, (int, float)) or isinstance(v, bool) or not (want[0] <= v <= want[1]):
            return False
    return True
