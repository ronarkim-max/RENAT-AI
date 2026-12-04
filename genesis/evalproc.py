"""Independent evaluation protocol for Creative Bench V2.

1. Candidate side (untrusted): runs inside genesis.sandbox and may only WRITE a plans file
   {case_id: plan_v2}. It sees briefs only — never references, grader state or the lock.
2. Grader side (trusted, separate fresh process): verifies the lock hashes, runs a reference
   SELF-TEST (fixed cases must reproduce scores recorded at lock time — catches environment drift
   such as a changed numpy), grades the plans file twice and requires identical results.
Untrusted code never runs in the grader's process, and the grader never imports candidate code.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import bench, sandbox
from .util import ContractError, sha256_file, sha256_obj

SELFTEST_IDS = ["F02-ecology-sound-light-v0", "F09-contagion-sound-light-v0", "F14-ecology-feeds-pattern-v0"]
SELFTEST_FILE = bench.ROOT / f"{bench.BENCH_NAME}.selftest.json"


def write_selftest(locked_by: str) -> dict:
    if SELFTEST_FILE.exists():
        raise ContractError("selftest already recorded")
    cases, refs, lock = bench.load_v2()
    by = {c["id"]: c for c in cases}
    scores = {cid: bench.grade(by[cid], refs[cid])["score"] for cid in SELFTEST_IDS}
    rec = {"bench": lock["name"], "grader_sha256": lock["grader_sha256"], "scores": scores, "locked_by": locked_by}
    rec["sha256"] = sha256_obj(rec)
    SELFTEST_FILE.write_text(json.dumps(rec, indent=1))
    return rec


def selftest() -> dict:
    rec = json.loads(SELFTEST_FILE.read_text())
    body = {k: v for k, v in rec.items() if k != "sha256"}
    if sha256_obj(body) != rec["sha256"]:
        raise ContractError("selftest record modified")
    cases, refs, lock = bench.load_v2()
    if rec["grader_sha256"] != lock["grader_sha256"]:
        raise ContractError("selftest recorded for a different grader")
    by = {c["id"]: c for c in cases}
    now = {cid: bench.grade(by[cid], refs[cid])["score"] for cid in SELFTEST_IDS}
    drift = {cid: (rec["scores"][cid], now[cid]) for cid in SELFTEST_IDS if abs(rec["scores"][cid] - now[cid]) > 1e-6}
    if drift:
        raise ContractError(f"grader environment drift: {drift}")
    return {"ok": True, "cases": len(SELFTEST_IDS)}


def grade_plans_file(plans_path: str | Path) -> dict:
    """Trusted grading of an untrusted plans file (run this in a fresh process: `python -m genesis grade`)."""
    st = selftest()
    cases, _, lock = bench.load_v2()
    plans = json.loads(Path(plans_path).read_text())
    if not isinstance(plans, dict):
        raise ContractError("plans file must map case id → plan")

    def once():
        return [bench.grade(c, plans.get(c["id"])) for c in cases]

    r1, r2 = once(), once()
    if sha256_obj(r1) != sha256_obj(r2):
        raise ContractError("non-deterministic grading")
    return {"bench": lock["name"], "grader_sha256": lock["grader_sha256"], "selftest": st,
            "plans_sha256": sha256_file(plans_path), "summary": bench.summarize(r1), "rows": r1}


def predict_in_sandbox(argv: list[str], *, timeout_s: float = 1800, mem_mb: int = 6144) -> Path:
    """Run an untrusted predictor in the sandbox. It receives the briefs JSON path as last argv and must
    write plans.json in its working directory."""
    cases, _, _ = bench.load_v2()
    import tempfile
    wd = Path(tempfile.mkdtemp(prefix="renat-pred-"))
    (wd / "briefs.json").write_text(json.dumps({c["id"]: c["brief"] for c in cases}, ensure_ascii=False))
    res = sandbox.run([*argv, str(wd / "briefs.json")], timeout_s=timeout_s, cpu_s=int(timeout_s), mem_mb=mem_mb, workdir=wd)
    if res["status"] != "ok" or not (wd / "plans.json").exists():
        raise ContractError(f"predictor failed: {res['status']} {res['stderr'][-500:]}")
    return wd / "plans.json"


def grade_in_fresh_process(plans_path: Path) -> dict:
    p = subprocess.run([sys.executable, "-m", "genesis", "grade", "--plans", str(plans_path)], capture_output=True,
                       text=True, timeout=3600, cwd=str(bench.ROOT.parent.parent))
    if p.returncode != 0:
        raise ContractError(f"grader failed: {p.stderr[-800:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])
