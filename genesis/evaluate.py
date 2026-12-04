"""Locked evaluation. Evaluator code + data are pinned by hash; any change invalidates the run.

Locks are write-once per versioned name; a new evaluation gets a new name. Locking is a
release-engineering action, never done by training or research code paths.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import PLAN_LAWS
from .util import ContractError, sha256_file, sha256_obj

EVAL_ROOT = Path(__file__).resolve().parent.parent / "evals" / "locked"
EVALUATOR_FILES = [Path(__file__).resolve()]


def evaluator_hash() -> str:
    return sha256_obj([sha256_file(p) for p in EVALUATOR_FILES])


def lock_eval(name: str, cases: list[dict], prereg: dict, locked_by: str, root: Path = EVAL_ROOT) -> dict:
    if not locked_by:
        raise ContractError("locking an evaluation requires an accountable actor")
    d = root / name
    if (d / "LOCK.json").exists():
        raise ContractError(f"{name} already locked; create a new versioned eval instead of overwriting")
    d.mkdir(parents=True, exist_ok=True)
    (d / "cases.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in cases),
                                   encoding="utf-8")
    lock = {"name": name, "cases_sha256": sha256_file(d / "cases.jsonl"), "n": len(cases),
            "evaluator_sha256": evaluator_hash(), "prereg": prereg, "locked_by": locked_by,
            "human_review": "approved" if locked_by.startswith("human:") else "pending"}
    (d / "LOCK.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False), encoding="utf-8")
    return lock


def load_locked(name: str, root: Path = EVAL_ROOT) -> tuple[list[dict], dict]:
    d = root / name
    lock = json.loads((d / "LOCK.json").read_text(encoding="utf-8"))
    if sha256_file(d / "cases.jsonl") != lock["cases_sha256"]:
        raise ContractError(f"locked eval {name}: cases modified")
    if evaluator_hash() != lock["evaluator_sha256"]:
        raise ContractError(f"locked eval {name}: evaluator code modified since lock")
    cases = [json.loads(line) for line in (d / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return cases, lock


def score(backend, cases: list[dict]) -> dict:
    """Per-case results + aggregate. A schema/contract failure is a hard-gate violation."""
    rows = []
    for c in cases:
        try:
            out = backend.infer({"task": "plan_rai", "intent": c["intent"]})
            plan = out["plan"]
            rows.append({"family": c["family"], "law_ok": plan["law_kind"] == c["target"]["law_kind"],
                         "smooth_err": abs(plan["smoothing_s"] - c["target"]["smoothing_s"]), "violation": False})
        except ContractError:
            rows.append({"family": c["family"], "law_ok": False, "smooth_err": 0.5, "violation": True})
    fams = sorted({r["family"] for r in rows})
    return {
        "n": len(rows),
        "law_acc": float(np.mean([r["law_ok"] for r in rows])) if rows else 0.0,
        "smooth_mae": float(np.mean([r["smooth_err"] for r in rows])) if rows else 0.0,
        "violations": int(sum(r["violation"] for r in rows)),
        "by_family": {f: float(np.mean([r["law_ok"] for r in rows if r["family"] == f])) for f in fams},
        "_rows": rows,
    }


def compare(cand: dict, base: dict, prereg: dict, seed: int = 0, n_boot: int = 2000) -> dict:
    """Paired bootstrap over cases on law_acc difference; apply the pre-registered criteria."""
    a = np.array([r["law_ok"] for r in cand["_rows"]], float)
    b = np.array([r["law_ok"] for r in base["_rows"]], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    diffs = (a[idx] - b[idx]).mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    delta = float(a.mean() - b.mean())
    checks = {
        "law_acc_gain": delta >= prereg["min_law_acc_gain"],
        "bootstrap_lower_gt_0": float(lo) > 0,
        "smooth_noninferior": cand["smooth_mae"] <= base["smooth_mae"] + prereg["smooth_mae_margin"],
        "zero_violations": cand["violations"] == 0,
    }
    return {"delta_law_acc": delta, "ci95": [float(lo), float(hi)], "checks": checks, "pass": all(checks.values())}


def public(report: dict) -> dict:
    return {k: v for k, v in report.items() if not k.startswith("_")}


PLAN_LAWS = PLAN_LAWS  # re-export for evaluator hash stability documentation
