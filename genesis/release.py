"""Release registry: candidate → (pre-registered gate + human approval) → active; rollback pointer.

There is no code path that promotes automatically. Research/experiment code never imports this.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .util import ContractError, sha256_file


class ReleaseRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write({"releases": [], "active": None, "history": []})

    def _read(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, d):
        self.path.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")

    @property
    def active(self):
        return self._read()["active"]

    def get(self, rid):
        for r in self._read()["releases"]:
            if r["id"] == rid:
                return r
        raise ContractError(f"unknown release {rid}")

    def register_candidate(self, rid: str, checkpoint: str | Path, manifest: dict, reports: dict,
                           parent: str | None, rights_gate: bool) -> dict:
        d = self._read()
        if any(r["id"] == rid for r in d["releases"]):
            raise ContractError(f"release {rid} exists")
        rec = {"id": rid, "parent": parent, "checkpoint": str(checkpoint),
               "checkpoint_sha256": sha256_file(checkpoint), "manifest": manifest, "reports": reports,
               "rights_gate": bool(rights_gate), "status": "candidate", "approved_by": None,
               "registered": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        d["releases"].append(rec)
        self._write(d)
        return rec

    def promote(self, rid: str, *, comparison: dict, approved_by: str) -> dict:
        if not approved_by or not approved_by.startswith("human:"):
            raise ContractError("promotion requires explicit human approval ('human:<name>')")
        d = self._read()
        rec = next((r for r in d["releases"] if r["id"] == rid), None)
        if rec is None or rec["status"] != "candidate":
            raise ContractError(f"{rid} is not a candidate")
        if not comparison.get("pass"):
            raise ContractError(f"{rid} failed pre-registered gate: {comparison.get('checks')}")
        if not rec["rights_gate"]:
            raise ContractError(f"{rid} failed rights gate")
        if sha256_file(rec["checkpoint"]) != rec["checkpoint_sha256"]:
            raise ContractError(f"{rid} checkpoint changed after registration")
        prev = d["active"]
        rec.update(status="active", approved_by=approved_by, rollback_to=prev)
        for r in d["releases"]:
            if r["id"] == prev:
                r["status"] = "retired"
        d["active"] = rid
        d["history"].append({"event": "promote", "id": rid, "from": prev, "by": approved_by})
        self._write(d)
        return rec

    def reject(self, rid: str, reason: str) -> None:
        d = self._read()
        for r in d["releases"]:
            if r["id"] == rid and r["status"] == "candidate":
                r.update(status="rejected", reason=reason)
        d["history"].append({"event": "reject", "id": rid, "reason": reason})
        self._write(d)

    def rollback(self, by: str) -> str | None:
        d = self._read()
        cur = next((r for r in d["releases"] if r["id"] == d["active"]), None)
        if cur is None:
            raise ContractError("no active release to roll back")
        target = cur.get("rollback_to")
        cur["status"] = "rolled_back"
        for r in d["releases"]:
            if r["id"] == target:
                r["status"] = "active"
        d["active"] = target
        d["history"].append({"event": "rollback", "from": cur["id"], "to": target, "by": by})
        self._write(d)
        return target
