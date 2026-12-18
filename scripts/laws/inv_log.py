"""INV-P provenance log var/inv/ops.jsonl: append-only, sha256-chained (research/genesis/inv-2026-12-18/PREREG-INVP.md §3).

  python scripts/laws/inv_log.py verify [path]     -> {"rows", "head", "genesis_prev", "frozen": [...]}

Row: seq, prev, event (create|freeze|retire|annotate), op_id, grade, expr_grade, family, def, def_sha256, generator,
created_on, parents, fingerprint, nearest_known, mdl_bits, budget, t, row_sha256 (sha256 of the row without
row_sha256, sorted-key compact JSON). Existing rows are never modified; a single writer (append) checks the last row.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "var/inv/ops.jsonl"


def genesis_prev(prereg_sha):
    return hashlib.sha256(f"INV-P-GENESIS|{prereg_sha}".encode()).hexdigest()


def row_hash(row):
    r = {k: v for k, v in row.items() if k != "row_sha256"}
    return hashlib.sha256(json.dumps(r, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path=LOG):
    p = Path(path)
    return [json.loads(l) for l in open(p)] if p.exists() else []


def verify(path=LOG, prereg_sha=None):
    rows = read(path); prev = genesis_prev(prereg_sha) if prereg_sha else (rows[0]["prev"] if rows else None)
    g0 = prev
    for i, r in enumerate(rows):
        if r["seq"] != i:
            raise ValueError(f"seq gap at {i}")
        if r["prev"] != prev:
            raise ValueError(f"chain break at seq {i}")
        if row_hash(r) != r["row_sha256"]:
            raise ValueError(f"row hash mismatch at seq {i}")
        prev = r["row_sha256"]
    frozen = [{"op_id": r["op_id"], "def_sha256": r.get("def_sha256")} for r in rows if r["event"] == "freeze"]
    return {"rows": len(rows), "head": prev, "genesis_prev": g0, "frozen": frozen}


def append(event, op_id, prereg_sha, path=LOG, **fields):
    assert event in ("create", "freeze", "retire", "annotate")
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    rows = read(p)
    if rows:
        v = verify(p, prereg_sha); prev = v["head"]
    else:
        prev = genesis_prev(prereg_sha)
    row = {"seq": len(rows), "prev": prev, "event": event, "op_id": op_id, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}
    row["row_sha256"] = row_hash(row)
    with open(p, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        print(json.dumps(verify(sys.argv[2] if len(sys.argv) > 2 else LOG, sys.argv[3] if len(sys.argv) > 3 else None), indent=1))
