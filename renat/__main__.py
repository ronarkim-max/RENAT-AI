"""RENAT CLI.

  python -m renat serve  --model hf:BASE[+ADAPTER] | ollama:NAME  [--port 4638] [--home ~/.renat]
  python -m renat plan   --model ... "10초짜리 소리+영상 작품. ..."
  python -m renat render --home ~/.renat WORK_ID
  python -m renat chat   --model ...            (interactive, memory persists in --home)
  python -m renat bench-audit                    (split leakage audit, no model)
"""
import argparse
import json
import uuid

from .core import Renat, Store


def main():
    ap = argparse.ArgumentParser(prog="renat")
    ap.add_argument("cmd", choices=["serve", "plan", "render", "chat", "bench-audit"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--home", default="~/.renat")
    ap.add_argument("--port", type=int, default=4638)
    a = ap.parse_args()
    if a.cmd == "bench-audit":
        from .bench import audit, build_splits
        print(json.dumps(audit(build_splits()), ensure_ascii=False, indent=1))
        return
    if a.cmd == "render":
        r = Renat(Store(a.home), None)
        print(json.dumps(r.render(a.arg), ensure_ascii=False, indent=1))
        return
    r = Renat.open(a.home, a.model)
    if a.cmd == "serve":
        from .server import serve
        serve(r, a.port)
    elif a.cmd == "plan":
        w = r.plan(a.arg)
        print(json.dumps({k: w[k] for k in ("work_id", "plan", "verdict", "model")}, ensure_ascii=False, indent=1))
    elif a.cmd == "chat":
        conv = uuid.uuid4().hex[:10]
        print(f"conversation {conv} · {r.identity()} · 빈 줄로 종료")
        while True:
            try:
                t = input("> ").strip()
            except EOFError:
                break
            if not t:
                break
            res = r.chat(conv, t)
            print(json.dumps(res["work"]["plan"], ensure_ascii=False) if res["kind"] == "plan" else res["content"])


if __name__ == "__main__":
    main()
