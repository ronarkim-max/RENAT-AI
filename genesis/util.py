"""Canonical hashing and small shared helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical(obj: Any) -> str:
    """Deterministic JSON encoding used for every content hash."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(paths: list[str | Path]) -> str:
    """Hash of several files (sorted by path) — used to pin evaluator code + data."""
    items = sorted((str(p), sha256_file(p)) for p in paths)
    return sha256_obj(items)


class ContractError(ValueError):
    """Raised when an input violates a Genesis contract (schema, rights, protection, gate)."""
