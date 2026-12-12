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
import socket
import subprocess
import sys
import tempfile
import time
import re
import urllib.error
import urllib.request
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


class Human:
    """The person's side, as the workspace UI does it: a session from the host's one-time launch link.
    In this script it stands in for the requesting user (the script launched the host itself).
    RENAT AI code never has this: genesis.table_link only holds the agent token."""

    def __init__(self, launch: str):
        import http.cookiejar
        self.base = launch.split("/?k=")[0]
        self.jar = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(self.jar))
        self.op.open(launch, timeout=10).read()

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", "x-renat-human": "1"})
        try:
            with self.op.open(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read() or b"{}") | {"http_status": e.code}

    def head(self) -> dict:
        with self.op.open(self.base + "/api/work", timeout=30) as r:
            return json.loads(r.read())["head"]

    def command(self, ops: list, label: str) -> dict:
        import uuid
        h = self.head()
        return self.post("/api/commit", {"commandId": f"h-{uuid.uuid4().hex[:10]}", "expectedRevision": h["revision"], "expectedHash": h["hash"],
                                         "origin": "human", "label": label, "ops": ops})

    def apply(self, pid: str) -> dict:
        h = self.head()
        return self.post(f"/api/proposals/{pid}/apply", {"expected": {"revision": h["revision"], "hash": h["hash"]}})


def start(work: Path, create: bool) -> tuple[subprocess.Popen, Table, Human]:
    port = free_port()
    args = ["node", str(TABLE / "src/host/server.ts"), str(work), "--port", str(port)] + (["--create", "fireflies", "--title", "Fireflies"] if create else [])
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8")
    try:
        line = proc.stdout.readline()
        m = re.search(r"(http://127\.0\.0\.1:\d+/\?k=[\w-]+)", line)
        if not m:
            raise RuntimeError("Table did not provide a launch URL")
        return proc, Table.from_work(work), Human(m.group(1))
    except BaseException:
        # The caller cannot clean up a server it never received.
        stop(proc)
        raise


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()


def passed(steps: list[dict]) -> bool:
    """Fail closed on absent steps and distinguish protection from a stale command."""
    if len(steps) != 9:
        return False
    pulse, search, validation, apply, edits, coedit, replace, reopen, undo = steps
    cases = {"bounded", "strong_coupling_syncs", "no_coupling_stays_incoherent", "resume"}

    def validated(row, required):
        outcomes = row.get("cases") or {}
        return (row.get("status") == "validated" and required <= outcomes.keys()
                and all(value is True for value in outcomes.values()))

    return (pulse.get("ok") is True and pulse.get("revision") == 1 and search.get("found") == 0
            and validated(validation, cases) and validation.get("error") is None
            and apply.get("ok") is True and apply.get("node") == "swarm" and apply.get("status") == "ok"
            and apply.get("revision") == 2
            and len(edits.get("ok") or []) == 2 and all(x is True for x in edits["ok"])
            and 0 <= edits.get("order_last_k0", 2) < edits.get("order_last_k4", -1) <= 1
            and coedit.get("protection_set") is True and coedit.get("denied") == "conflict-pending"
            and coedit.get("reason") == "protected" and coedit.get("allowed") is True
            and coedit.get("agent_claiming_human") == coedit.get("agent_apply") == 403
            and validated(replace, cases | {"synced_swarm_lights_together"}) and replace.get("ok") is True
            and replace.get("kept_params") == {"coupling": 4, "sharpness": 12, "threshold": .6}
            and replace.get("kept_protection") == ["coupling"] and replace.get("edges_kept") == ["pulse->swarm"]
            and replace.get("outputs") == ["flash", "lit", "order"]
            and reopen.get("head_equal") is True and reopen.get("outputs_identical") is True
            and undo.get("ok") is True and undo.get("restored_v1") is True and undo.get("outputs") == ["flash", "order"])


def digest(render: dict, node: str) -> str:
    outs = render["nodes"][node]["outputs"]
    return hashlib.sha256(json.dumps(outs, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main(out: str | None) -> dict:
    with tempfile.TemporaryDirectory(prefix="renat-e2e-") as d:
        ev = _run(Path(d) / "work")
    ev["work_dir_removed"] = not Path(d).exists()
    ev["passed"] = passed(ev["steps"]) and ev["work_dir_removed"]
    if out:
        Path(out).write_text(json.dumps(ev, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return ev


def _run(work: Path) -> dict:
    ev: dict = {"idea": IDEA, "follow_up": FOLLOW_UP, "origin": ORIGIN, "steps": [], "table": str(TABLE)}
    step = lambda name, **kw: ev["steps"].append({"step": name, **kw}) or print(name, json.dumps(kw, ensure_ascii=False)[:300])
    proc, t, human = start(work, create=True)
    try:
        # the human starts from something of their own: a slow pulse they will use as a drive
        w = t.work()
        osc = next(m for m in w["palette"] if m["id"] == "renat.prim.oscillator")
        r = human.command([{"op": "pinModule", "pin": {"id": osc["id"], "version": osc["version"], "hash": osc["hash"], "runtime": "native"}},
                           {"op": "addNode", "node": {"id": "pulse", "module": osc["hash"], "label": "Pulse", "params": {"freq": 0.2, "amp": 0.0, "shape": "sine"},
                                                      "seed": 0, "protected": [], "state": None, "at": {"x": 40, "y": 40}}}],
                          "pulse source")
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
        a = human.apply(p["id"])
        rr = t.render()
        sw = rr["nodes"]["swarm"]
        step("applied to the current work", ok=a.get("ok"), node=a.get("node"), revision=a.get("head", {}).get("revision"),
             apply_and_render_ms=round((time.perf_counter() - t1) * 1000), status=sw["status"], isolation=sw["isolation"],
             order_last=sw["outputs"]["order"]["last"], render_ms=rr["ms"])

        # human direct edit through the same API the workspace uses
        r = human.command([{"op": "setParam", "node": "swarm", "param": "coupling", "value": 0.0}], "Togetherness = 0")
        incoh = t.render()["nodes"]["swarm"]["outputs"]["order"]["last"]
        r2 = human.command([{"op": "setParam", "node": "swarm", "param": "coupling", "value": 4.0}], "Togetherness = 4")
        coh = t.render()["nodes"]["swarm"]["outputs"]["order"]["last"]
        step("human edits coupling", ok=[r.get("ok"), r2.get("ok")], order_last_k0=incoh, order_last_k4=coh)
        # human protects coupling; AI suggestion on it is refused, on another param accepted
        protected = human.command([{"op": "setProtected", "node": "swarm", "params": ["coupling"]}], "protect coupling")
        _, view = t.observe()  # both suggestions are based on the protected revision
        v1 = view["content"]["nodes"]["swarm"]["module"]
        spoof = t._req("/api/commit", {"commandId": "spoof-1", "expectedRevision": 0, "expectedHash": "x", "origin": "human", "label": "x", "ops": []})
        denied = t.command([{"op": "setParam", "node": "swarm", "param": "coupling", "value": 1.0}], "AI tweak", origin="ai:renat-genesis")
        allowed = t.command([{"op": "setParam", "node": "swarm", "param": "sharpness", "value": 12}], "sharper flashes (AI suggestion)", origin="ai:renat-genesis")
        step("AI co-edit under protection", protection_set=protected.get("ok"), denied=denied.get("code"),
             reason=denied.get("reason", {}).get("code"), allowed=allowed.get("ok"), agent_claiming_human=spoof.get("http_status"),
             agent_apply=t._req(f"/api/proposals/{p['id']}/apply", {"expected": {}}).get("http_status"))

        # follow-up request → incremental module change (new version replaces the node, keeps params/edges)
        t2 = time.perf_counter()
        p2 = t.propose(HERE / "fireflies_v2", FOLLOW_UP, ORIGIN, suggest={"replace": "swarm", "node": {"params": {"threshold": 0.6}},
                       "surface": {"id": "swarm_panel", "title": "Fireflies", "controls": [
                           {"kind": "slider", "id": "k", "label": "Togetherness", "bind": {"node": "$new", "param": "coupling"}},
                           {"kind": "slider", "id": "s", "label": "Flash sharpness", "bind": {"node": "$new", "param": "sharpness"}},
                           {"kind": "slider", "id": "t", "label": "Lit threshold", "bind": {"node": "$new", "param": "threshold"}}]}})
        a2 = human.apply(p2["id"])
        rr2 = t.render()
        w2 = t.work()
        n = w2["content"]["nodes"]["swarm"]
        step("follow-up v2 replaces module in place", status=p2["status"], ok=a2.get("ok"), wall_ms=round((time.perf_counter() - t2) * 1000),
             cases={c["id"]: c["ok"] for c in p2["evidence"]["conformance"]["cases"]},
             kept_params={k: n["params"][k] for k in ("coupling", "sharpness", "threshold")}, kept_protection=n["protected"],
             edges_kept=sorted(e["from"]["node"] + "->" + e["to"]["node"] for e in w2["content"]["edges"].values()),
             outputs=sorted(rr2["nodes"]["swarm"]["outputs"]), lit_last=rr2["nodes"]["swarm"]["outputs"]["lit"]["last"])
        before_close = digest(rr2, "swarm")
        head_before = w2["head"]
    finally:
        stop(proc)

    # AI disconnected; nothing staged; reopen the saved work in a new host process
    proc, t, human = start(work, create=False)
    try:
        w3 = t.work()
        rr3 = t.render()
        step("reopen without AI: same head and identical outputs", head_equal=w3["head"] == head_before,
             outputs_identical=digest(rr3, "swarm") == before_close, modules_in_work=len(list((work / "modules").iterdir())))
        undo = human.post("/api/undo", {})
        rr4 = t.render()
        restored = t.work()["content"]["nodes"]["swarm"]["module"]
        step("undo the follow-up after reopen restores v1", ok=undo.get("ok"), outputs=sorted(rr4["nodes"]["swarm"]["outputs"]),
             module=restored[:12], restored_v1=restored == v1)
    finally:
        stop(proc)
    return ev


if __name__ == "__main__":
    o = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    r = main(o)
    print("PASSED" if r["passed"] else "FAILED")
    sys.exit(0 if r["passed"] else 1)
