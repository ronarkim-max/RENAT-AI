"""Creative IR (UCR) — the single work format shared by model, executors, Table V2 adapter and humans.

A work is a JSON document plus an immutable revision chain. Every change is an explicit edit
(list of ops) with an author. Protected paths cannot be touched by non-human authors.
Undo/redo move a pointer; they never delete revisions (원본 보존).
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import ContractError, canonical, sha256_obj

SCHEMA = "renat.genesis.ir/0.1"
LAW_MODES = ("physical", "artistic")  # artistic = intentional deviation from physical reality
TOP_KEYS = {"schema", "work_id", "intent", "world", "nodes", "edges", "laws", "protected", "assets", "permissions"}
EDITABLE_ROOTS = {"intent", "world", "nodes", "edges", "laws", "assets", "protected", "permissions"}
HUMAN_ONLY_ROOTS = {"protected", "permissions"}  # models may never change protection or permissions


def new_work(work_id: str, intent_text: str, *, seed: int = 0, duration_s: float = 4.0,
             sample_rate: int = 22050, frame_rate: int = 24) -> dict:
    return {
        "schema": SCHEMA,
        "work_id": work_id,
        "intent": {"text": intent_text, "constraints": [], "open_choices": []},
        "world": {
            "seed": seed,
            "clock": {"duration_s": duration_s, "sample_rate": sample_rate, "frame_rate": frame_rate},
            "units": {"time": "s", "length": "m", "mass": "kg", "budget": "share"},
        },
        "nodes": {},
        "edges": [],
        "laws": {},
        "protected": [],
        "assets": {},
        "permissions": {"devices": [], "network": False},
    }


def validate(doc: dict) -> None:
    if not isinstance(doc, dict) or set(doc) != TOP_KEYS:
        raise ContractError(f"IR top-level keys must be exactly {sorted(TOP_KEYS)}")
    if doc["schema"] != SCHEMA:
        raise ContractError(f"unsupported schema {doc['schema']!r}")
    clock = doc["world"].get("clock", {})
    for k in ("duration_s", "sample_rate", "frame_rate"):
        v = clock.get(k)
        if not isinstance(v, (int, float)) or v <= 0:
            raise ContractError(f"world.clock.{k} must be > 0")
    if not isinstance(doc["world"].get("seed"), int):
        raise ContractError("world.seed must be int")
    for nid, node in doc["nodes"].items():
        if not isinstance(node, dict) or not isinstance(node.get("type"), str):
            raise ContractError(f"node {nid} needs a type")
        node.setdefault("params", {})
        node.setdefault("ports", {"in": [], "out": []})
    for e in doc["edges"]:
        src, dst = e.get("from", ""), e.get("to", "")
        for ref, side in ((src, "out"), (dst, "in")):
            nid, _, port = ref.partition(".")
            if nid not in doc["nodes"] or port not in doc["nodes"][nid]["ports"].get(side, []):
                raise ContractError(f"edge references unknown port {ref!r} ({side})")
    for lid, law in doc["laws"].items():
        if law.get("mode") not in LAW_MODES:
            raise ContractError(f"law {lid} mode must be one of {LAW_MODES}")
        if not law.get("kind") or not law.get("source_domain"):
            raise ContractError(f"law {lid} needs kind and source_domain")
    for aid, asset in doc["assets"].items():
        if not asset.get("rights") or not asset.get("sha256"):
            raise ContractError(f"asset {aid} needs rights and sha256")
    canonical(doc)  # rejects NaN / non-JSON values


def doc_hash(doc: dict) -> str:
    return sha256_obj(doc)


# ---------------------------------------------------------------- path ops
def _split(path: str) -> list[str]:
    parts = path.split(".")
    if not parts or parts[0] not in EDITABLE_ROOTS:
        raise ContractError(f"path {path!r} is not editable")
    return parts


def _overlaps(path: str, protected: str) -> bool:
    return path == protected or path.startswith(protected + ".") or protected.startswith(path + ".")


def _apply_op(doc: dict, op: dict) -> None:
    kind, path = op.get("op"), op.get("path", "")
    parts = _split(path)
    parent = doc
    for p in parts[:-1]:
        if isinstance(parent, list):
            parent = parent[int(p)]
        elif p in parent:
            parent = parent[p]
        elif kind in ("set", "add"):
            parent = parent.setdefault(p, {})
        else:
            raise ContractError(f"path {path!r} not found")
    leaf = parts[-1]
    if kind in ("set", "add"):
        if kind == "add" and isinstance(parent, dict) and leaf in parent:
            raise ContractError(f"add: {path!r} exists")
        if isinstance(parent, list):
            if leaf == "-":
                parent.append(copy.deepcopy(op["value"]))
            else:
                parent[int(leaf)] = copy.deepcopy(op["value"])
        else:
            parent[leaf] = copy.deepcopy(op["value"])
    elif kind == "remove":
        if isinstance(parent, list):
            del parent[int(leaf)]
        elif leaf in parent:
            del parent[leaf]
        else:
            raise ContractError(f"remove: {path!r} not found")
    else:
        raise ContractError(f"unknown op {kind!r}")


def apply_edit(doc: dict, ops: list[dict], author: str) -> dict:
    """Return a NEW validated document. Original is never mutated."""
    if not author:
        raise ContractError("edit needs an author")
    human = author == "human" or author.startswith("human:")
    for op in ops:
        path = op.get("path", "")
        root = path.split(".")[0]
        if not human:
            if root in HUMAN_ONLY_ROOTS:
                raise ContractError(f"{author} may not edit {root}")
            for prot in doc["protected"]:
                if _overlaps(path, prot):
                    raise ContractError(f"{author} edit {path!r} touches protected range {prot!r}")
    new = copy.deepcopy(doc)
    for op in ops:
        _apply_op(new, op)
    validate(new)
    return new


# ---------------------------------------------------------------- revisions
@dataclass
class Work:
    """Revision chain with undo/redo pointer. Revisions are append-only."""
    revisions: list[dict] = field(default_factory=list)  # {rev, parent, hash, author, ops, doc}
    head: int = -1

    @classmethod
    def create(cls, doc: dict, author: str = "human") -> "Work":
        validate(doc)
        w = cls()
        w.revisions.append({"rev": 0, "parent": None, "hash": doc_hash(doc), "author": author,
                            "ops": [], "doc": copy.deepcopy(doc)})
        w.head = 0
        return w

    @property
    def doc(self) -> dict:
        return copy.deepcopy(self.revisions[self.head]["doc"])

    @property
    def hash(self) -> str:
        return self.revisions[self.head]["hash"]

    def edit(self, ops: list[dict], author: str) -> str:
        new = apply_edit(self.revisions[self.head]["doc"], ops, author)
        rev = {"rev": len(self.revisions), "parent": self.hash, "hash": doc_hash(new),
               "author": author, "ops": copy.deepcopy(ops), "doc": new}
        self.revisions.append(rev)
        self.head = rev["rev"]
        return rev["hash"]

    def undo(self) -> str:
        parent = self.revisions[self.head]["parent"]
        if parent is None:
            raise ContractError("nothing to undo")
        self.head = self._index(parent)
        return self.hash

    def redo(self) -> str:
        children = [r for r in self.revisions if r["parent"] == self.hash]
        if not children:
            raise ContractError("nothing to redo")
        self.head = children[-1]["rev"]
        return self.hash

    def _index(self, h: str) -> int:
        for r in self.revisions:
            if r["hash"] == h:
                return r["rev"]
        raise ContractError(f"unknown revision {h}")

    def diff(self, a: int, b: int) -> list[str]:
        """Changed leaf paths between two revisions (for review / Table display)."""
        out: list[str] = []

        def walk(x, y, prefix):
            if isinstance(x, dict) and isinstance(y, dict):
                for k in sorted(set(x) | set(y)):
                    walk(x.get(k, _MISSING), y.get(k, _MISSING), f"{prefix}.{k}" if prefix else k)
            elif x != y:
                out.append(prefix)

        walk(self.revisions[a]["doc"], self.revisions[b]["doc"], "")
        return out

    def verify_chain(self) -> None:
        """Recompute every hash and replay every edit from rev 0. Raises on tampering."""
        hashes = set()
        for r in self.revisions:
            if doc_hash(r["doc"]) != r["hash"]:
                raise ContractError(f"rev {r['rev']} hash mismatch")
            if r["parent"] is not None:
                if r["parent"] not in hashes:
                    raise ContractError(f"rev {r['rev']} parent unknown")
                parent_doc = self.revisions[self._index(r["parent"])]["doc"]
                if doc_hash(apply_edit(parent_doc, r["ops"], r["author"])) != r["hash"]:
                    raise ContractError(f"rev {r['rev']} not reproducible from its edit")
            hashes.add(r["hash"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"head": self.head, "revisions": self.revisions},
                                         ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Work":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        w = cls(revisions=data["revisions"], head=data["head"])
        w.verify_chain()
        return w


class _Missing:
    def __repr__(self):
        return "<missing>"


_MISSING = _Missing()
