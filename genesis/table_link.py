"""Genesis ↔ Renat Table V2 link (LCE-01 01-draft.2) — the RENAT AI side of live capability extension.

RENAT AI reads a running Table (work, render observations) and submits capability proposals: a sealed
module (source + manifest + fixture tests) plus what it suggests doing with it. Table validates the
module in its own isolated runtime, shows it to the human and applies it only on an explicit decision.
This module never writes a work directly and holds no editor, scheduler or UI logic (Table owns those).

    python -m genesis table inspect --work DIR
    python -m genesis table propose MODULE_DIR --work DIR --intent TEXT [--origin ai:renat-genesis] [--suggest FILE.json]

`origin` must say who authored the module: `ai:renat-genesis` for RENAT AI's own synthesis, or
`ai:dev-external(<model>)` when a replaceable development model wrote it — never the same label.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from .modules import load as load_module
from .util import ContractError

SESSION_FILE = ".table-session.json"


class Table:
    def __init__(self, url: str, token: str):
        if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ContractError("Table link is local-only")
        self.url, self.token = url.rstrip("/"), token

    @classmethod
    def from_work(cls, work_dir: str | Path) -> "Table":
        info = json.loads((Path(work_dir) / SESSION_FILE).read_text(encoding="utf-8"))
        return cls(info["url"], info["token"])

    def _req(self, path: str, body: dict | None = None, timeout: float = 120) -> dict:
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json"}
        if body is not None:
            headers["x-renat-token"] = self.token
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:  # 409 etc. carry a JSON reason
            return json.loads(e.read() or b"{}") | {"http_status": e.code}

    def work(self) -> dict:
        return self._req("/api/work")

    def render(self) -> dict:
        return self._req("/api/render")

    def proposals(self) -> list:
        return self._req("/api/proposals")

    def command(self, ops: list, label: str, origin: str = "ai:renat-genesis", command_id: str | None = None) -> dict:
        """An ordinary typed command (e.g. a parameter suggestion). Table checks revision, protection, ranges."""
        import uuid
        head = self.work()["head"]
        return self._req("/api/commit", {"commandId": command_id or f"genesis-{uuid.uuid4().hex[:12]}", "expectedRevision": head["revision"],
                                         "expectedHash": head["hash"], "origin": origin, "label": label, "ops": ops})

    def propose(self, module_dir: str | Path, intent: str, origin: str = "ai:renat-genesis",
                suggest: dict | None = None, rationale: str | None = None) -> dict:
        d = Path(module_dir)
        man = load_module(d)  # sealed and self-consistent before it leaves RENAT AI
        if not (d / "fixture.json").exists():
            raise ContractError("a proposal must carry its own fixture tests")
        names = ["module.json", "fixture.json"] + [f["path"] for f in man["source"]["files"]]
        files = {n: (d / n).read_text(encoding="utf-8") for n in names}
        body = {"intent": intent, "origin": origin, "files": files}
        if suggest:
            body["suggest"] = suggest
        if rationale:
            body["rationale"] = rationale
        return self._req("/api/proposals", body, timeout=600)

    def apply(self, proposal_id: str, approved_by: str) -> dict:
        """Only for a decision a person actually made (CLI flag / UI). RENAT AI never self-approves."""
        if not approved_by or approved_by.startswith("ai:"):
            raise ContractError("applying a capability needs a human decision")
        head = self.work()["head"]
        return self._req(f"/api/proposals/{proposal_id}/apply",
                         {"by": approved_by, "expected": {"revision": head["revision"], "hash": head["hash"]}})


def cli(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="genesis table")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--work", required=True)
    p = sub.add_parser("propose")
    p.add_argument("module_dir")
    p.add_argument("--work", required=True)
    p.add_argument("--intent", required=True)
    p.add_argument("--origin", default="ai:renat-genesis")
    p.add_argument("--suggest")
    p.add_argument("--rationale")
    a = ap.parse_args(argv)
    t = Table.from_work(a.work)
    if a.cmd == "inspect":
        w = t.work()
        print(json.dumps({"head": w["head"], "nodes": {k: v["module"][:12] for k, v in w["content"]["nodes"].items()},
                          "palette": [m["id"] for m in w["palette"]]}, indent=1))
    else:
        sug = json.loads(Path(a.suggest).read_text(encoding="utf-8")) if a.suggest else None
        r = t.propose(a.module_dir, a.intent, a.origin, sug, a.rationale)
        print(json.dumps({k: r.get(k) for k in ("id", "status", "error", "module", "evidence")}, indent=1))
    return 0
