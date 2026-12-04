"""RENAT as an MCP server (stdio, newline-delimited JSON-RPC 2.0, stdlib only).

This is the Renat Table side door: Renat Table's MCP hub (or any MCP client)
starts `python -m renat.mcp_server --model ... --home ...` and calls the same
core the chat app and HTTP API use, so memory and works are shared.
Tools: renat_identity, renat_plan, renat_render, renat_works.
"""
from __future__ import annotations

import argparse
import json
import sys

from .core import Renat

PROTOCOL = "2025-06-18"

TOOLS = [
    {"name": "renat_identity", "description": "Which weights answer (base model, RENAT adapter or none).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "renat_plan", "description": "Korean artist brief -> sound+video plan JSON, checked by simulating the chosen principle.",
     "inputSchema": {"type": "object", "properties": {"brief": {"type": "string"}, "duration": {"type": "number"}},
                     "required": ["brief"]}},
    {"name": "renat_render", "description": "Render a saved work offline to wav+mp4 and return measured report.",
     "inputSchema": {"type": "object", "properties": {"work_id": {"type": "string"}, "seed": {"type": "integer"}},
                     "required": ["work_id"]}},
    {"name": "renat_works", "description": "List recent saved works.",
     "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}},
]


def handle(renat, msg):
    m, mid, p = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if m == "initialize":
        return {"protocolVersion": p.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                "serverInfo": {"name": "renat-ai", "version": "0.1"}}
    if m == "tools/list":
        return {"tools": TOOLS}
    if m == "tools/call":
        name, args = p.get("name"), p.get("arguments") or {}
        try:
            if name == "renat_identity":
                out = renat.identity()
            elif name == "renat_plan":
                w = renat.plan(args["brief"], args.get("duration"))
                out = {k: w[k] for k in ("work_id", "plan", "verdict", "model")}
            elif name == "renat_render":
                out = renat.render(args["work_id"], args.get("seed", 1))
            elif name == "renat_works":
                out = [{k: w[k] for k in ("work_id", "brief", "plan", "verdict")} for w in renat.store.works()[: args.get("limit", 10)]]
            else:
                raise KeyError(name)
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
        except Exception as e:  # tool errors are results, not protocol errors
            return {"content": [{"type": "text", "text": repr(e)}], "isError": True}
    if m == "ping":
        return {}
    if mid is not None:
        raise LookupError(m)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--home", default="~/.renat")
    a = ap.parse_args()
    renat = Renat.open(a.home, a.model)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if "id" not in msg:  # notification
            continue
        try:
            res = {"jsonrpc": "2.0", "id": msg["id"], "result": handle(renat, msg)}
        except LookupError as e:
            res = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"method not found: {e}"}}
        sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
