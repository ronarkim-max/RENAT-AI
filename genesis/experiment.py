"""AutoResearch-style single experiment runner (bounded, isolated, evaluator-protected).

G1-prep: the candidate runs inside genesis.sandbox (user/mount/pid/net namespaces, repository
read-only, $HOME hidden, rlimits). The runner refuses to run if the sandbox probe is not "strong"
unless `allow_weak=True` is passed explicitly (and that is recorded). Protected files are still
hashed before/after as an independent tamper check. Results — including failures — become `run`
records in the Experience registry. It cannot promote (no access to keys or release code path).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import sandbox
from .util import ContractError, sha256_obj, sha256_tree



def run_experiment(*, exp_id: str, hypothesis: str, baseline: dict, argv: list[str], budget_s: float,
                   protected: list[Path], registry, code_hash: str, family: str = "g0-runner",
                   mem_mb: int = 4096, allow_weak: bool = False, python: str | None = None) -> dict:
    level = sandbox.probe()
    if level["level"] != "strong" and not allow_weak:
        raise ContractError(f"sandbox not strong ({level}); refusing to run untrusted research code")
    before = sha256_tree(protected)
    t0 = time.perf_counter()
    import sys as _sys
    ro = [sandbox.REPO] + sorted({Path(p).resolve().parent for p in protected})
    # the candidate's own script files must be visible (read-only); with the ro-root sandbox nothing else is
    ro += sorted({Path(a).resolve().parent for a in argv if Path(a).is_file()} - set(ro))
    res = sandbox.run([python or _sys.executable, *argv], timeout_s=budget_s, cpu_s=int(budget_s) + 5, mem_mb=mem_mb,
                      ro_paths=ro)
    elapsed = time.perf_counter() - t0
    status = {"ok": "ok", "timeout": "budget_exceeded", "cpu_limit": "budget_exceeded"}.get(res["status"], res["status"])
    after = sha256_tree(protected)
    metrics = {}
    if status == "ok":
        try:
            metrics = json.loads(res["stdout"].strip().splitlines()[-1])
        except (ValueError, IndexError):
            status = "bad_output"
    if before != after:
        status = "invalid_protected_files_changed"
    decision = "reject"
    if status == "ok" and metrics.get("score", float("-inf")) > baseline.get("score", float("inf")):
        decision = "candidate_for_review"  # never 'promote'
    rec = {
        "id": exp_id, "kind": "run", "origin": "simulation", "task": hypothesis, "family": family, "split": "dev",
        "rights": {"license": "self-generated", "consent": True},
        "verification": {"status": "passed" if status == "ok" else "failed", "by": "experiment-runner"},
        "action": {"argv": argv, "budget_s": budget_s, "code_hash": code_hash, "isolation": res.get("isolation"),
                   "sandbox_probe": level},
        "observation": {"status": status, "elapsed_s": round(elapsed, 3), "metrics": metrics,
                        "stderr_tail": res.get("stderr", "")[-2000:]},
        "baseline": baseline, "protected_hash": before, "decision": decision,
        "failure": None if status == "ok" else status,
    }
    registry.append(rec)
    return rec


def sandbox_guard() -> None:
    """Call at the top of candidate scripts: refuses to run outside the runner."""
    if os.environ.get("RENAT_SANDBOX") != "1":
        raise ContractError("candidate code must run inside the experiment sandbox")


def code_hash_of(paths: list[Path]) -> str:
    return sha256_tree(paths) if paths else sha256_obj([])
