"""AutoResearch-style single experiment runner (bounded, isolated, evaluator-protected).

The candidate runs as a separate process in a scratch directory, with a wall-clock budget, no
proxy variables (no network route) and the protected files hashed before and after. Results —
including failures — become `run` records in the Experience registry. It cannot promote.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .util import ContractError, sha256_obj, sha256_tree

_NET_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY")


def run_experiment(*, exp_id: str, hypothesis: str, baseline: dict, argv: list[str], budget_s: float,
                   protected: list[Path], registry, code_hash: str, family: str = "g0-runner") -> dict:
    before = sha256_tree(protected)
    env = {k: v for k, v in os.environ.items() if k not in _NET_VARS}
    env["RENAT_SANDBOX"] = "1"
    env["PYTHONHASHSEED"] = "0"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"renat-{exp_id}-") as tmp:
        for p in protected:  # read-only during the run
            os.chmod(p, 0o444)
        try:
            proc = subprocess.run([sys.executable, *argv], cwd=tmp, env=env, capture_output=True,
                                  text=True, timeout=budget_s)
            status = "ok" if proc.returncode == 0 else "error"
            stdout, stderr = proc.stdout, proc.stderr[-2000:]
        except subprocess.TimeoutExpired:
            status, stdout, stderr = "budget_exceeded", "", ""
        finally:
            for p in protected:
                os.chmod(p, 0o644)
    elapsed = time.perf_counter() - t0
    after = sha256_tree(protected)
    tampered = before != after
    metrics = {}
    if status == "ok":
        try:
            metrics = json.loads(stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            status = "bad_output"
    if tampered:
        status = "invalid_protected_files_changed"
    decision = "reject"
    if status == "ok" and metrics.get("score", float("-inf")) > baseline.get("score", float("inf")):
        decision = "candidate_for_review"  # never 'promote'
    rec = {
        "id": exp_id, "kind": "run", "origin": "simulation", "task": hypothesis, "family": family, "split": "dev",
        "rights": {"license": "self-generated", "consent": True},
        "verification": {"status": "passed" if status == "ok" else "failed", "by": "experiment-runner"},
        "action": {"argv": argv, "budget_s": budget_s, "code_hash": code_hash},
        "observation": {"status": status, "elapsed_s": round(elapsed, 3), "metrics": metrics, "stderr_tail": stderr},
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
