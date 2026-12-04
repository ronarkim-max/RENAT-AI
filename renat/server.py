"""HTTP API + chat app for RENAT core (stdlib only, binds to 127.0.0.1).

GET  /                    chat app
GET  /v1/identity         which weights are actually answering
GET  /v1/conversations    conversation ids;  GET /v1/conversations/<id> history
POST /v1/chat             {"conversation": id, "text": "..."}
POST /v1/plan             {"brief": "...", "duration": 10}
POST /v1/render           {"work_id": "..."}
POST /v1/chat/completions OpenAI-compatible (LibreChat, Open WebUI, DSPy/LiteLLM, evolutionary search tools)
GET  /v1/models           OpenAI-compatible model list
GET  /v1/works            saved works; GET /works/<id>/<file> media
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UI = os.path.join(os.path.dirname(__file__), "ui.html")


def make_handler(renat):
    lock = threading.Lock()  # one model, one request at a time

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                return self._send(200, open(UI, "rb").read(), "text/html; charset=utf-8")
            if p == "/v1/identity":
                return self._send(200, renat.identity())
            if p == "/v1/conversations":
                return self._send(200, renat.store.conversations())
            if p.startswith("/v1/conversations/"):
                return self._send(200, renat.store.history(os.path.basename(p)))
            if p == "/v1/models":
                ident = renat.identity()
                return self._send(200, {"object": "list", "data": [{"id": "renat-0.1" if ident.get("renat_weights") else "renat-base",
                                                                    "object": "model", "owned_by": "renat", "renat": ident}]})
            if p == "/v1/works":
                return self._send(200, renat.store.works()[:50])
            if p.startswith("/works/"):
                parts = p.split("/")
                if len(parts) == 4 and all(x and ".." not in x for x in parts[2:]):
                    f = os.path.join(renat.store.root, "works", parts[2], parts[3])
                    if os.path.isfile(f):
                        ctype = {"mp4": "video/mp4", "wav": "audio/wav", "json": "application/json"}.get(f.rsplit(".", 1)[-1], "application/octet-stream")
                        return self._send(200, open(f, "rb").read(), ctype)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                with lock:
                    if self.path == "/v1/chat":
                        conv = req.get("conversation") or uuid.uuid4().hex[:10]
                        return self._send(200, {"conversation": conv, **renat.chat(conv, req["text"])})
                    if self.path == "/v1/chat/completions":
                        return self._send(200, openai_completion(renat, req))
                    if self.path == "/v1/plan":
                        return self._send(200, renat.plan(req["brief"], req.get("duration"), req.get("cond")))
                    if self.path == "/v1/render":
                        return self._send(200, renat.render(req["work_id"], req.get("seed", 1)))
                self._send(404, {"error": "not found"})
            except Exception as e:
                self._send(400, {"error": repr(e)})

    return H


def openai_completion(renat, req):
    """Stateless pass-through to the same backend; no memory is written here."""
    import time as _t
    msgs = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else
             "".join(c.get("text", "") for c in m["content"])} for m in req["messages"]]
    outs, meta = renat.backend.chat([msgs], max_new_tokens=int(req.get("max_tokens") or req.get("max_completion_tokens") or 300))
    ident = renat.identity()
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(_t.time()),
            "model": req.get("model") or ("renat-0.1" if ident.get("renat_weights") else "renat-base"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": outs[0]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": meta.get("prompt_tokens", 0), "completion_tokens": meta.get("new_tokens", 0),
                      "total_tokens": meta.get("prompt_tokens", 0) + meta.get("new_tokens", 0)}, "renat": ident}


def serve(renat, port=4638):
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(renat))
    print(f"RENAT AI on http://127.0.0.1:{port}  ({renat.identity()})", flush=True)
    srv.serve_forever()
