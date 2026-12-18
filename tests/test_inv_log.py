"""INV-P provenance log: chain verification and tamper detection."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/laws"))
import inv_log  # noqa: E402


def test_chain_and_tamper(tmp_path):
    p = tmp_path / "ops.jsonl"; sha = "deadbeef"
    inv_log.append("create", "a", sha, path=p, grade="N", **{"def": {"x": 1}})
    inv_log.append("create", "b", sha, path=p, grade="H")
    inv_log.append("freeze", "a", sha, path=p, def_sha256="00")
    v = inv_log.verify(p, sha)
    assert v["rows"] == 3 and v["genesis_prev"] == inv_log.genesis_prev(sha) and v["frozen"] == [{"op_id": "a", "def_sha256": "00"}]
    rows = p.read_text().splitlines(); r = json.loads(rows[1]); r["grade"] = "N"; rows[1] = json.dumps(r, sort_keys=True)
    p.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError):
        inv_log.verify(p, sha)
    with pytest.raises(ValueError):
        inv_log.verify(tmp_path / "ops.jsonl", "otherprereg") if p.write_text("\n".join(json.dumps(json.loads(x), sort_keys=True) for x in p.read_text().splitlines()) + "\n") else None
