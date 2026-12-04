"""Model-free checks of the RENAT core surfaces (SDK, HTTP API, CLI store) and
cross-process continuity. A stub backend returns a fixed plan; nothing here
claims model quality."""
import json, os, subprocess, sys, tempfile, threading, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat.core import Renat, Store
from renat.model import Backend

PLAN = {"principle": "kuramoto", "regime": "sync", "params": {"K": 4.0}, "lead": "sound", "sign": "+",
        "sound": "density", "video": "brightness", "avoid": ["strobe"], "range": [0, 10]}

class Stub(Backend):
    name = "stub"
    def chat(self, batch, max_new_tokens=200):
        last = batch[0][-1]["content"]
        return ([json.dumps(PLAN) if "브리프" in last else "안녕하세요"], {"wall_s": 0})
    def identity(self): return {"backend": "stub", "renat_weights": False}

def run():
    home = tempfile.mkdtemp()
    r = Renat(Store(home), Stub())
    ok = []
    w = r.plan("10초짜리 소리+영상 작품. 박자가 하나로 맞아 들어가는 느낌. (조건: 박자 편차 w=±1)")
    ok.append(("plan verified by simulation", w["verdict"]["regime_holds"] is True and w["verdict"]["cond"] == {"w": 1.0}))
    rep = r.render(w["work_id"])
    ok.append(("render wrote mp4", os.path.getsize(rep["artifact_refs"]["mp4"]) > 10000 and rep["error_code"] is None))
    r.chat("c1", "안녕")
    # process B: a fresh interpreter reads the same store
    code = f"import sys; sys.path.insert(0, {os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))!r}); from renat.core import Store; s=Store({home!r}); print(len(s.history('c1')), s.works()[0]['work_id'], len(s.works()[0]['renders']))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.split()
    ok.append(("separate process restores conversation+work", out == ["2", w["work_id"], "1"]))
    # HTTP API
    from renat.server import make_handler
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(r)); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    def post(p, b):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{p}", json.dumps(b).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())
    res = post("/v1/chat", {"text": "12초짜리 소리+영상 작품. 박자가 맞물리게"})
    ok.append(("API chat routes briefs to planner", res["kind"] == "plan" and res["work"]["duration"] == 12.0))
    ui = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read()
    ok.append(("API serves chat app", b"RENAT AI" in ui))
    ident = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/identity").read())
    ok.append(("identity does not claim RENAT weights for a stub", ident["renat_weights"] is False))
    oa = post("/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "안녕"}]})
    ok.append(("OpenAI-compatible completion", oa["choices"][0]["message"]["content"] == "안녕하세요" and oa["object"] == "chat.completion"))
    srv.shutdown()
    for name, good in ok: print("PASS" if good else "FAIL", name)
    return all(g for _, g in ok)

if __name__ == "__main__":
    sys.exit(0 if run() else 1)
