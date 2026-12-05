"""RENAT Studio — the standalone RENAT AI runtime (one core: chat, plan, create, render, analyze, revise,
edit, memory, rating, model swap, UCR export). Python stdlib HTTP server + one HTML page.

Run:  python -m genesis studio [--workspace DIR] [--port 7860]
Security: binds 127.0.0.1 only; rejects foreign Host headers (DNS rebinding); every POST needs the
per-launch token embedded in the page (cross-site requests cannot read it); media served only from
the workspace; external model endpoints must be loopback unless the user passes --allow-remote.
Works without any LLM (offline keyword planner + self-revision); with a local llama.cpp server it
uses the model for chat, planning and revision. All plans pass the same compile_plan IR gate.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import analyze as A
from . import compute, corpus, modules, planners, ucr, world  # modules: registers the LCE `module` IR node (standalone replay of shared-contract modules; no Table editor here)
from .compile import compile_plan, media_kinds
from .experience import ExperienceRegistry
from .ir import Work
from .util import ContractError, sha256_obj

PAGE = Path(__file__).resolve().parent / "studio.html"
PERSONA = ("You are RENAT AI, a creative intelligence that turns real scientific mechanisms (ecology, epidemics, "
           "synchronisation, reaction-diffusion, resonance, wind power, scarcity) into executable works of sound, image, "
           "light and space. Be concise. When the user wants a piece made, say what principle and media you propose; "
           "the studio will compile and run it. Never claim a result you have not measured.")

DEFAULT_MODELS = [
    {"id": "offline-keyword", "type": "keyword", "note": "no LLM; works on any PC"},
    {"id": "local-llm", "type": "openai", "url": "http://127.0.0.1:8080/v1", "model": "local",
     "manifest": "qwen3.5-4b", "note": "start llama-server first (see research/genesis/PC-runbook.md)"},
]


class Studio:
    def __init__(self, workspace: str | Path, allow_remote: bool = False):
        self.ws = Path(workspace).expanduser()
        (self.ws / "works").mkdir(parents=True, exist_ok=True)
        self.mem = ExperienceRegistry(self.ws / "memory.jsonl")
        mf = self.ws / "models.json"
        if not mf.exists():
            mf.write_text(json.dumps(DEFAULT_MODELS, indent=1))
        self.models = json.loads(mf.read_text())
        self.active = self.models[0]["id"]
        self.allow_remote = allow_remote
        self._backends = {}
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- models
    def backend(self):
        cfg = next(m for m in self.models if m["id"] == self.active)
        if cfg["type"] == "keyword":
            return None
        if cfg["id"] not in self._backends:
            if cfg["type"] == "openai":
                from .backends import OpenAICompatBackend, manifest_template
                from .model import ModelManifest
                tmpl = manifest_template(cfg.get("manifest", "qwen3.5-4b")) if cfg.get("manifest") in ("nemotron-bolt-74b", "qwen3.8-27b") else \
                    ModelManifest(f"ext-{cfg['id']}", "external", cfg.get("repo", f"{cfg['id']}@user-pinned"), "user-supplied GGUF",
                                  "model-bundled", cfg.get("license", "see model card"), None, "llama.cpp", "GGUF", ["text"], {})
                be = OpenAICompatBackend(tmpl, cfg["url"], cfg.get("model", "local"), allow_remote=self.allow_remote)
                be.load()
                self._backends[cfg["id"]] = be
            elif cfg["type"] == "seq":
                from . import plandsl, seq
                params, scfg, vocab, _ = seq.load_params(cfg["checkpoint"], cfg.get("sha256"))
                sp = seq.SeqPlanner(params, scfg, vocab)
                self._backends[cfg["id"]] = ("seq", lambda b: plandsl.from_tokens(sp.generate_batch([b])[0]))
        return self._backends[cfg["id"]]

    def set_model(self, mid: str) -> dict:
        if mid not in {m["id"] for m in self.models}:
            raise ContractError(f"unknown model {mid}")
        prev, self.active = self.active, mid
        try:
            self.backend()
        except ContractError as e:
            self.active = prev
            raise ContractError(f"cannot activate {mid}: {e}") from e
        return {"active": self.active}

    def author(self) -> str:
        return f"model:{self.active}" if self.active != "offline-keyword" else "agent:keyword-planner"

    # ---------------------------------------------------------------- core actions
    def plan(self, brief: str) -> dict:
        be = self.backend()
        used = self.active
        try:
            if be is None:
                plan = planners.studio_planner(brief)
            elif isinstance(be, tuple):
                plan = be[1](brief)
            else:
                plan = be.infer({"task": "plan_v2", "brief": brief})["plan"]
            compile_plan(plan)
        except (ContractError, ValueError, KeyError) as e:
            plan, used = planners.studio_planner(brief), f"offline-keyword (fallback: {str(e)[:120]})"
        return {"plan": plan, "planner": used}

    def chat(self, message: str, history: list[dict]) -> dict:
        be = self.backend()
        hits = self.mem.search(message, k=3, kinds=("evidence", "creation", "source", "wiki"))
        context = "\n".join(f"- [{h['kind']}] {h['task'][:120]}" for h in hits)
        if be is None or isinstance(be, tuple):
            reply = ("(offline mode — no language model connected) I can still plan, render, analyse and revise works. "
                     "Describe a piece (principle + media) and press Create, or connect a local model in Settings.")
            if context:
                reply += "\nRelated memory:\n" + context
            return {"reply": reply, "memory": [h["id"] for h in hits]}
        msgs = [{"role": "system", "content": PERSONA + ("\nRelevant memory:\n" + context if context else "")}]
        msgs += [m for m in history[-10:] if m.get("role") in ("user", "assistant")]
        msgs.append({"role": "user", "content": message})
        return {"reply": be.chat(msgs), "memory": [h["id"] for h in hits]}

    def render(self, plan: dict, brief: str, parent: str | None = None) -> dict:
        wid = f"w{int(time.time())}-{sha256_obj(plan)[:6]}"
        doc = compile_plan(plan, work_id=wid, intent=brief or "studio work", duration_s=float(plan.get("_duration_s", 6.0)) if False else 6.0)
        work = Work.create(doc, author=self.author())
        res = world.execute(doc)
        out = self.ws / "works" / wid
        arts = world.render_artifacts(res, doc, out)
        kinds = media_kinds(plan)
        frames = next((res["outputs"][f"{m}.frames"] for m, k in kinds.items() if k == "image"), None)
        sounds = [res["outputs"][f"{m}.audio"] for m, k in kinds.items() if k == "sound"]
        mix = None
        if sounds:
            s0 = [x.mean(1) if x.ndim == 2 else x for x in sounds]
            n = min(len(x) for x in s0)
            mix = sum(x[:n] for x in s0) / len(s0)
            mix = (mix / max(1e-9, float(np.abs(mix).max())) * 0.9).astype(np.float32)
            arts["mix.wav"] = world.write_wav(out / "mix.wav", mix, doc["world"]["clock"]["sample_rate"])
        if frames is not None:
            h = world.render_mp4(frames, mix, doc["world"]["clock"]["frame_rate"], doc["world"]["clock"]["sample_rate"], out / "work.mp4")
            if h:
                arts["work.mp4"] = h
        work.save(out / "work.json")
        (out / "plan.json").write_text(json.dumps({"brief": brief, "plan": plan}, ensure_ascii=False, indent=1))
        rep = A.analyze(plan, duration_s=6.0)
        corpus.add_creation(self.mem, wid, plan=plan, ir_hash=work.hash, artifacts=arts,
                            grade={"valid": True, "score": rep["quality"], "kind": "self-quality"}, author=self.author(),
                            brief=brief, family="studio")
        return {"work_id": wid, "revision": work.hash, "media": {k: f"/media/{wid}/{k}" for k in sorted(arts)},
                "analysis": rep, "parent": parent}

    def revise(self, plan: dict, mode: str, instruction: str = "") -> dict:
        if mode == "llm":
            be = self.backend()
            if be is None or isinstance(be, tuple):
                raise ContractError("LLM revision needs a connected language model")
            rep = A.analyze(plan)
            new = be.revise_plan(plan, rep, instruction)
            compile_plan(new)
            return {"plan": new, "trace": [{"edit": "llm revision", "instruction": instruction}], "analysis": A.analyze(new)}
        r = A.revise(plan)
        return {"plan": r["plan"], "trace": r["trace"], "analysis": r.get("analysis")}

    def edit(self, work_id: str, ops: list[dict], base_revision: str) -> dict:
        out = self.ws / "works" / work_id
        work = Work.load(out / "work.json")
        res = ucr.edit_transaction(work, {"txn_id": secrets.token_hex(4), "base_revision": base_revision,
                                          "author": "human:local-user", "ops": ops})
        work.save(out / "work.json")
        return res

    def rate(self, work_id: str, score: int, note: str, consent: bool) -> dict:
        if not consent:
            raise ContractError("rating not stored without consent")
        if not 1 <= int(score) <= 5:
            raise ContractError("score must be 1..5")
        n = sum(1 for r in self.mem.records() if r["kind"] == "human_eval")
        return self.mem.append({"id": f"rating-{work_id}-{n}", "kind": "human_eval", "origin": "human", "task": f"rate {work_id}",
                                "family": "studio-ratings", "split": "dev", "work": work_id, "score": int(score), "note": note,
                                "rights": {"license": "user-owned", "consent": True, "uses": ["reference", "analysis"]},
                                "verification": {"status": "passed", "by": "user-consent"}})

    def note(self, text: str) -> dict:
        n = len(self.mem.records())
        return self.mem.append({"id": f"note-{n}", "kind": "evidence", "origin": "human", "task": text[:500], "family": "studio-notes",
                                "split": "dev", "rights": {"license": "user-owned", "consent": True, "uses": ["reference", "analysis"]},
                                "verification": {"status": "unverified", "by": "user-note"}})

    def works(self) -> list[dict]:
        out = []
        for d in sorted((self.ws / "works").iterdir(), reverse=True)[:50]:
            pj = d / "plan.json"
            if pj.exists():
                p = json.loads(pj.read_text())
                out.append({"work_id": d.name, "brief": p["brief"][:120],
                            "media": {f.name: f"/media/{d.name}/{f.name}" for f in sorted(d.iterdir()) if f.suffix in (".mp4", ".wav", ".png", ".ply")}})
        return out

    def status(self) -> dict:
        return {"active": self.active, "models": self.models, "workspace": str(self.ws),
                "compute": {"measured": compute.measure(), "pc_profile": "gtx1660s-6g", "shortlist": compute.lowend_shortlist()[:6]},
                "memory_records": len(self.mem.records())}


def make_handler(st: Studio):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _host_ok(self):
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def _send(self, code, obj=None, raw=None, ctype="application/json"):
            body = raw if raw is not None else json.dumps(obj, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; media-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, {"error": "bad host"})
            u = urlparse(self.path)
            if u.path == "/":
                html = PAGE.read_text().replace("__TOKEN__", st.token)
                return self._send(200, raw=html.encode(), ctype="text/html; charset=utf-8")
            if u.path == "/api/status":
                return self._send(200, st.status())
            if u.path == "/api/works":
                return self._send(200, st.works())
            if u.path == "/api/memory":
                q = parse_qs(u.query).get("q", [""])[0]
                hits = st.mem.search(q, k=20, kinds=("evidence", "creation", "source", "wiki", "revision", "human_eval"))
                return self._send(200, [{"id": h["id"], "kind": h["kind"], "task": h["task"][:200], "origin": h["origin"]} for h in hits])
            if u.path == "/api/export/ucr":
                wid = parse_qs(u.query).get("work_id", [""])[0]
                p = (st.ws / "works" / wid / "work.json").resolve()
                if not str(p).startswith(str((st.ws / "works").resolve())) or not p.exists():
                    return self._send(404, {"error": "no such work"})
                return self._send(200, ucr.export(Work.load(p)))
            if u.path.startswith("/media/"):
                p = (st.ws / "works" / u.path[len("/media/"):]).resolve()
                root = (st.ws / "works").resolve()
                if root not in p.parents or not p.is_file() or p.suffix not in (".mp4", ".wav", ".png", ".ply", ".json"):
                    return self._send(404, {"error": "not found"})
                ct = {".mp4": "video/mp4", ".wav": "audio/wav", ".png": "image/png", ".ply": "text/plain", ".json": "application/json"}[p.suffix]
                return self._send(200, raw=p.read_bytes(), ctype=ct)
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok() or self.headers.get("X-RENAT-Token") != st.token:
                return self._send(403, {"error": "forbidden"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > 2_000_000:
                return self._send(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                path = urlparse(self.path).path
                with st.lock:
                    if path == "/api/model":
                        r = st.set_model(body["id"])
                    elif path == "/api/chat":
                        r = st.chat(body.get("message", ""), body.get("history", []))
                    elif path == "/api/plan":
                        r = st.plan(body["brief"])
                    elif path == "/api/render":
                        r = st.render(body["plan"], body.get("brief", ""), body.get("parent"))
                    elif path == "/api/analyze":
                        r = A.analyze(body["plan"])
                    elif path == "/api/revise":
                        r = st.revise(body["plan"], body.get("mode", "auto"), body.get("instruction", ""))
                    elif path == "/api/edit":
                        r = st.edit(body["work_id"], body["ops"], body["base_revision"])
                    elif path == "/api/rate":
                        r = st.rate(body["work_id"], body["score"], body.get("note", ""), bool(body.get("consent")))
                    elif path == "/api/note":
                        r = st.note(body["text"])
                    else:
                        return self._send(404, {"error": "not found"})
                return self._send(200, r)
            except (ContractError, KeyError, ValueError, TypeError) as e:
                return self._send(400, {"error": f"{type(e).__name__}: {e}"[:500]})
    return H


def serve(workspace: str | Path, port: int = 7860, allow_remote: bool = False, open_browser: bool = False):
    st = Studio(workspace, allow_remote=allow_remote)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(st))
    url = f"http://127.0.0.1:{srv.server_port}/"
    print(json.dumps({"studio": url, "workspace": str(st.ws)}), flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    srv.serve_forever()
