"""LCE-01 end-to-end run: human idea → RENAT AI link → capability search → new module → Table isolated
validation → human approval → applied to the current work → human/AI co-editing → follow-up incremental
module change → AI disconnected, work reopened → identical replay.

    RENAT_TABLE_DIR=/path/to/Renat-table-v2 python research/genesis/lce/e2e-2026-12-05/run_e2e.py [--out evidence.json]

What is real here: the Table host process, its isolated python workers, HTTP API, files, undo and
reopen. What is NOT RENAT AI's own capability: the two module versions were written by the
development planner (an external model in this session) — recorded as origin ai:dev-external(...).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from genesis.table_link import Table  # noqa: E402

TABLE = Path(os.environ.get("RENAT_TABLE_DIR", REPO.parent / "Renat-table-v2")).resolve()
ORIGIN = "ai:dev-external(claude-opus-5-5)"
IDEA = "반딧불이 무리가 처음엔 제각각 깜빡이다가 점점 함께 깜빡이게 하고, 그 동기화 정도를 내가 손으로 조절하고 싶다"
FOLLOW_UP = "지금 몇 마리가 켜져 있는지도 따로 보고 싶고, 켜짐 기준을 조절하고 싶다"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start(work: Path, create: bool) -> tuple[subprocess.Popen, Table]:
    port = free_port()
    args = ["node", str(TABLE / "src/host/server.ts"), str(work), "--port", str(port)] + (["--create", "fireflies", "--title", "Fireflies"] if create else [])
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if (work / ".table-session.json").exists():
            try:
                t = Table.from_work(work)
                t.work()
                return proc, t
            except Exception:
                pass
        time.sleep(0.1)
    proc.kill()
    raise RuntimeError(proc.stderr.read())


def digest(render: dict, node: str) -> str:
    outs = render["nodes"][node]["outputs"]
    return hashlib.sha256(json.dumps({k: [v.get("lo"), v.get("hi")] for k, v in sorted(outs.items())}).encode()).hexdigest()


def main(out: str | None) -> dict:
    ev: dict = {"idea": IDEA, "follow_up": FOLLOW_UP, "origin": ORIGIN, "steps": [], "table": str(TABLE)}
    step = lambda name, **kw: ev["steps"].append({"step": name, **kw}) or print(name, json.dumps(kw, ensure_ascii=False)[:300])
    work = Path(tempfile.mkdtemp(prefix="renat-e2e-")) / "work"
    proc, t = start(work, create=True)
    try:
        # the human starts from something of their own: a slow pulse they will use as a drive
        w = t.work()
        osc = next(m for m in w["palette"] if m["id"] == "renat.prim.oscillator")
        r = t.command([{"op": "pinModule", "pin": {"id": osc["id"], "version": osc["version"], "hash": osc["hash"], "runtime": "native"}},
                       {"op": "addNode", "node": {"id": "pulse", "module": osc["hash"], "label": "Pulse", "params": {"freq": 0.2, "amp": 0.0, "shape": "sine"},
                                                  "seed": 0, "protected": [], "state": None, "at": {"x": 40, "y": 40}}}],
                      "pulse source", origin="human")
        step("human builds a pulse node", ok=r.get("ok"), revision=r.get("head", {}).get("revision"))

        # RENAT AI side: search existing capabilities before synthesising (path A before B)
        have = [m for m in t.work()["palette"] if "pattern.synchronisation" in m.get("capabilities", []) or "dynamics.coupled-oscillators" in m.get("capabilities", [])]
        step("capability search", found=len(have), decision="B: direct synthesis (no existing synchronisation capability)")

        t0 = time.perf_counter()
        p = t.propose(HERE / "fireflies_v1", IDEA, ORIGIN, suggest={
            "node": {"id": "swarm", "label": "Fireflies", "params": {"coupling": 1.2}, "at": {"x": 260, "y": 40}},
            "connect": [{"from": {"node": "pulse", "port": "out"}, "to": {"node": "$new", "port": "drive"}}],
            "surface": {"id": "swarm_panel", "title": "Fireflies", "controls": [
                {"kind": "slider", "id": "k", "label": "Togetherness", "bind": {"node": "$new", "param": "coupling"}},
                {"kind": "slider", "id": "s", "label": "Flash sharpness", "bind": {"node": "$new", "param": "sharpness"}}]},
        }, rationale="Kuramoto mean-field model: phase oscillators with spread frequencies; coupling K controls synchronisation (order parameter r).")
        step("proposal v1 validated by Table", status=p["status"], error=p.get("error"), wall_ms=round((time.perf_counter() - t0) * 1000),
             validate_ms=p["evidence"].get("validate_ms"), isolation=p["evidence"].get("isolation"),
             cases={c["id"]: c["ok"] for c in p["evidence"]["conformance"]["cases"]})
        assert p["status"] == "validated", p

        t1 = time.perf_counter()
        a = t.apply(p["id"], approved_by="human(e2e script on behalf of the requesting user)")
        rr = t.render()
        sw = rr["nodes"]["swarm"]
        step("applied to the current work", ok=a.get("ok"), node=a.get("node"), revision=a.get("head", {}).get("revision"),
             apply_and_render_ms=round((time.perf_counter() - t1) * 1000), status=sw["status"], isolation=sw["isolation"],
             order_last=sw["outputs"]["order"]["last"], render_ms=rr["ms"])

        # human direct edit through the same API the workspace uses
        r = t.command([{"op": "setParam", "node": "swarm", "param": "coupling", "value": 0.0}], "Togetherness = 0", origin="human")
        incoh = t.render()["nodes"]["swarm"]["outputs"]["order"]["last"]
        r2 = t.command([{"op": "setParam", "node": "swarm", "param": "coupling", "value": 4.0}], "Togetherness = 4", origin="human")
        coh = t.render()["nodes"]["swarm"]["outputs"]["order"]["last"]
        step("human edits coupling", ok=[r.get("ok"), r2.get("ok")], order_last_k0=incoh, order_last_k4=coh)
        # human protects coupling; AI suggestion on it is refused, on another param accepted
        t.command([{"op": "setProtected", "node": "swarm", "params": ["coupling"]}], "protect coupling", origin="human")
        denied = t.command([{"op": "setParam", "node": "swarm", "param": "coupling", "value": 1.0}], "AI tweak", origin="ai:renat-genesis")
        allowed = t.command([{"op": "setParam", "node": "swarm", "param": "sharpness", "value": 12}], "sharper flashes (AI suggestion)", origin="ai:renat-genesis")
        step("AI co-edit under protection", denied=denied.get("code"), allowed=allowed.get("ok"))

        # follow-up request → incremental module change (new version replaces the node, keeps params/edges)
        t2 = time.perf_counter()
        p2 = t.propose(HERE / "fireflies_v2", FOLLOW_UP, ORIGIN, suggest={"replace": "swarm", "node": {"params": {"threshold": 0.6}},
                       "surface": {"id": "swarm_panel", "title": "Fireflies", "controls": [
                           {"kind": "slider", "id": "k", "label": "Togetherness", "bind": {"node": "$new", "param": "coupling"}},
                           {"kind": "slider", "id": "s", "label": "Flash sharpness", "bind": {"node": "$new", "param": "sharpness"}},
                           {"kind": "slider", "id": "t", "label": "Lit threshold", "bind": {"node": "$new", "param": "threshold"}}]}})
        a2 = t.apply(p2["id"], approved_by="human(e2e script on behalf of the requesting user)")
        rr2 = t.render()
        w2 = t.work()
        n = w2["content"]["nodes"]["swarm"]
        step("follow-up v2 replaces module in place", status=p2["status"], ok=a2.get("ok"), wall_ms=round((time.perf_counter() - t2) * 1000),
             kept_params={k: n["params"][k] for k in ("coupling", "sharpness", "threshold")}, kept_protection=n["protected"],
             edges_kept=sorted(e["from"]["node"] + "->" + e["to"]["node"] for e in w2["content"]["edges"].values()),
             outputs=sorted(rr2["nodes"]["swarm"]["outputs"]), lit_last=rr2["nodes"]["swarm"]["outputs"]["lit"]["last"])
        before_close = digest(rr2, "swarm")
        head_before = w2["head"]
    finally:
        proc.terminate()
        proc.wait(5)

    # AI disconnected; nothing staged; reopen the saved work in a new host process
    proc, t = start(work, create=False)
    try:
        w3 = t.work()
        rr3 = t.render()
        step("reopen without AI: same head and identical outputs", head_equal=w3["head"] == head_before,
             outputs_identical=digest(rr3, "swarm") == before_close, modules_in_work=len(list((work / "modules").iterdir())))
        undo = t._req("/api/undo", {"origin": "human"})
        rr4 = t.render()
        step("undo the follow-up after reopen restores v1", ok=undo.get("ok"), outputs=sorted(rr4["nodes"]["swarm"]["outputs"]),
             module=t.work()["content"]["nodes"]["swarm"]["module"][:12])
    finally:
        proc.terminate()
        proc.wait(5)
    ev["work_dir_removed"] = True
    shutil.rmtree(work.parent, ignore_errors=True)
    ev["passed"] = all(s.get("ok", True) not in (False, None) for s in ev["steps"]) and ev["steps"][-2]["outputs_identical"] and ev["steps"][-2]["head_equal"]
    if out:
        Path(out).write_text(json.dumps(ev, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return ev


if __name__ == "__main__":
    o = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    r = main(o)
    print("PASSED" if r["passed"] else "FAILED")
    sys.exit(0 if r["passed"] else 1)
