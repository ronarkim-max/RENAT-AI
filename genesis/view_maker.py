"""RENAT AI writes a control for a Table module: given the module's parameters and outputs and a person's wish, the
model writes one self-contained HTML page that speaks MCP Apps (JSON-RPC over postMessage) to Table.

Nothing here is a template: the page is the model's. The prompt states only the protocol and the module. Table then
validates the page (sandbox, declared parameters) and a browser check measures whether it works (handshake, drawing,
a drag that becomes set_params). Run on the PC beside the local model server:

    python -m genesis.view_maker --llm http://127.0.0.1:8091 --out <dir> [--n 6] [--temperature 0.7]

Writes <dir>/view-<k>.html and <dir>/views.jsonl (prompt hash, seconds, tokens per view).
"""
import argparse, hashlib, json, re, time, urllib.request
from pathlib import Path

MODULE = {
    "title": "Fold (a sine wavefolder)",
    "what": "out = (1 - mix) * in + mix * sin(drive * pi/2 * in): more drive folds the wave back on itself, more upper partials",
    "parameters": {"drive": {"min": 0, "max": 20, "default": 1}, "mix": {"min": 0, "max": 1, "default": 1}},
    "outputs": {"out": "the folded audio signal"},
}
WISHES = [
    "a control that shows how the fold bends the wave, and lets me drag to fold harder",
    "something I can grab to go from clean to broken, seeing the transfer curve change",
    "a pad: left-right is how much of the fold I hear, up-down is how hard it folds",
]
PROTOCOL = """You write one complete HTML page (no external files, no network, inline <script> only) that runs inside a
sandboxed iframe in RENAT Table and controls a module through the MCP Apps protocol: JSON-RPC 2.0 messages sent with
window.parent.postMessage(msg, '*') and received with window.addEventListener('message', e => ...).

The exchange, exactly:
1. The page sends a request: {"jsonrpc":"2.0","id":1,"method":"ui/initialize","params":{"protocolVersion":"2026-01-26","appCapabilities":{},"clientInfo":{"name":"<your name>","version":"1.0.0"}}}
2. Table answers {"jsonrpc":"2.0","id":1,"result":{...}}. Then the page sends the notification {"jsonrpc":"2.0","method":"ui/notifications/initialized","params":{}}.
3. Table then sends {"jsonrpc":"2.0","method":"ui/notifications/tool-result","params":{"structuredContent":{"params":{"<name>":{"value":v,"min":a,"max":b,"label":"...","protected":false}}}}} with the current values (and again later).
4. To change values the page sends a request {"jsonrpc":"2.0","id":<new id>,"method":"tools/call","params":{"name":"set_params","arguments":{"values":{"<name>":<number>}}}}. Table answers with a result, or an error if the person's hand is not on the page. Send it when the person finishes a drag (pointerup), not on every move.

Draw with a <canvas> (100% wide, about 160 px tall), use pointer events (pointerdown / pointermove / pointerup with setPointerCapture), keep values inside min..max, and show the current values as text. Dark background, light lines. Reply with the HTML only, starting with <!doctype html>."""


SDK_PROTOCOL = """You write one complete HTML page (no external files, no network, inline <script> only) that runs inside a
sandboxed iframe in RENAT Table and controls a module. Table has already loaded the MCP Apps SDK into the page as the
global McpApps. Use it exactly like this:

  const app = new McpApps.App({ name: '<your name>', version: '1.0.0' })
  app.ontoolresult = result => { const p = result.structuredContent.params  // p.<name> = { value, min, max, label, protected }
    /* update your drawing from p */ }
  app.connect()   // once, after setting ontoolresult
  // to change values, when the person finishes a drag (pointerup), not on every move:
  app.callServerTool({ name: 'set_params', arguments: { values: { <name>: <number> } } })

Draw with a <canvas> (100% wide, about 160 px tall), use pointer events (pointerdown / pointermove / pointerup with
canvas.setPointerCapture(e.pointerId)), keep values inside min..max, and show the current values as text. Dark
background, light lines. Reply with the HTML only, starting with <!doctype html>."""


GUIDE: dict | None = None   # Table's own guide for a view's author (GET /api/views/guide), when given with --guide


def guide_text(g: dict) -> str:
    """Table's contract and design rules as Table states them (knowledge Table serves; the model still writes)."""
    c = g.get("contract", {})
    return ("\n\nRENAT Table's own guide for views (follow it):\n" + "\n".join(f"- {k}: {v}" for k, v in c.items())
            + "\nDesign rules:\n" + "\n".join(f"- {r}" for r in g.get("rules", []))
            + "\nCSS variables you can use: " + ", ".join(sorted(g.get("tokens", {}).get("table", {}).keys()))
            + "\nA starting skeleton (change it to fit the wish):\n" + g.get("skeleton", ""))


def prompt(wish: str, sdk: bool = False) -> list:
    system = (SDK_PROTOCOL if sdk else PROTOCOL) + (guide_text(GUIDE) if GUIDE else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"The module: {json.dumps(MODULE)}\nThe person's wish: {wish}\nWrite the page."}]


def chat(url: str, messages: list, temperature: float, max_tokens: int) -> tuple[str, dict]:
    # the base model as it is (no adapter): llama-server's OpenAI-compatible endpoint, one answer
    body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(r, timeout=1800) as f:
        d = json.load(f)
    tm = d.get("timings") or {}
    return d["choices"][0]["message"]["content"], {"prompt_tokens": tm.get("prompt_n"), "predicted_tokens": tm.get("predicted_n"), "tokens_per_s": round(tm.get("predicted_per_second") or 0, 1)}


def html_of(text: str) -> str | None:
    m = re.search(r"<!doctype html>.*?</html>", text, re.S | re.I)
    if m:
        return m.group(0)
    # a page may end without </html> (valid HTML; Table's skeleton does): up to the closing code fence, or the end
    m = re.search(r"<!doctype html>.*?(?=\n```|\Z)", text, re.S | re.I)
    return m.group(0).rstrip() if m and "</script>" in m.group(0) else None


def problems(page: str) -> list[str]:
    """What a reader of the protocol sees wrong in a page (a static reading, not a run: the run is Table's check)."""
    out = []
    sends = re.findall(r"postMessage\s*\(", page)
    if not re.search(r"method[\"']?\s*:\s*[\"']ui/initialize[\"']", page) or re.search(r"\.method\s*===?\s*[\"']ui/initialize[\"']", page):
        out.append("the page itself must SEND the request ui/initialize (with an id) first; Table never sends ui/initialize")
    if re.search(r"\.method\s*===?\s*[\"']ui/notifications/initialized[\"']", page):
        out.append("ui/notifications/initialized is sent BY THE PAGE after Table's answer to ui/initialize (a message with the same id and a result); the page does not wait for it")
    if re.search(r"method[\"']?\s*:\s*[\"']ui/notifications/tool-result[\"']", page):
        out.append("ui/notifications/tool-result comes FROM Table; the page must not send it. To change values the page sends tools/call with name set_params")
    if not re.search(r"set_params", page):
        out.append("values are changed only by a tools/call request named set_params with arguments {values: {...}}")
    if not sends:
        out.append("the page never calls window.parent.postMessage")
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--llm", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--temperature", type=float, default=0.7)
    a.add_argument("--max-tokens", type=int, default=7000)
    a.add_argument("--sdk", action="store_true", help="the page uses Table's copy of the MCP Apps SDK (window.McpApps)")
    a.add_argument("--feedback", help="a JSON file {view-<k>.html: [what Table saw running it]}: revise each page from that (Table's own observation, not a reading)")
    a.add_argument("--revise", action="store_true", help="read each view-<k>.html in --out, and where a reading finds problems, give them back to the model once")
    a.add_argument("--guide", help="Table's guide for a view's author (JSON from GET /api/views/guide): added to the system prompt")
    o = a.parse_args()
    global GUIDE
    if o.guide:
        GUIDE = json.loads(Path(o.guide).read_text(encoding="utf-8"))
    out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    if o.feedback:
        seen = json.loads(Path(o.feedback).read_text(encoding="utf-8"))
        with open(out / "feedback-revisions.jsonl", "w", encoding="utf-8") as log:
            for k in range(o.n):
                f, obs = out / f"view-{k}.html", seen.get(f"view-{k}.html") or []
                if not f.exists() or not obs:
                    continue
                msgs = prompt(WISHES[k % len(WISHES)], o.sdk) + [{"role": "assistant", "content": f.read_text(encoding="utf-8")},
                    {"role": "user", "content": "Table ran your page in its workspace and saw:\n- " + "\n- ".join(obs) + "\nFix the page so these do not happen and reply with the whole page again, HTML only."}]
                t0 = time.time()
                text, stats = chat(o.llm, msgs, o.temperature, o.max_tokens)
                fixed = html_of(text or "")
                (out / f"raw-{k}-fb.txt").write_text(text or "", encoding="utf-8")
                if fixed:
                    (out / f"view-{k}-fb.html").write_text(fixed, encoding="utf-8")
                rec = {"k": k, "observations": obs, "seconds": round(time.time() - t0, 1), "html": bool(fixed), "stats": stats}
                log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
                print(json.dumps(rec, ensure_ascii=False), flush=True)
        return
    if o.revise:
        with open(out / "revisions.jsonl", "w", encoding="utf-8") as log:
            for k in range(o.n):
                f = out / f"view-{k}.html"
                if not f.exists():
                    continue
                page, wish = f.read_text(encoding="utf-8"), WISHES[k % len(WISHES)]
                found = problems(page)
                rec = {"k": k, "problems": found}
                if found:
                    msgs = prompt(wish) + [{"role": "assistant", "content": page},
                                           {"role": "user", "content": "Reading your page against the protocol found:\n- " + "\n- ".join(found) + "\nFix these and reply with the whole page again, HTML only."}]
                    t0 = time.time()
                    text, stats = chat(o.llm, msgs, o.temperature, o.max_tokens)
                    fixed = html_of(text or "")
                    (out / f"raw-{k}-r1.txt").write_text(text or "", encoding="utf-8")
                    if fixed:
                        (out / f"view-{k}-r1.html").write_text(fixed, encoding="utf-8")
                    rec.update({"seconds": round(time.time() - t0, 1), "html": bool(fixed), "problems_after": problems(fixed) if fixed else None, "stats": stats})
                log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
                print(json.dumps(rec, ensure_ascii=False), flush=True)
        return
    with open(out / "views.jsonl", "w", encoding="utf-8") as log:
        for k in range(o.n):
            wish = WISHES[k % len(WISHES)]
            msgs = prompt(wish, o.sdk)
            t0 = time.time()
            text, stats = chat(o.llm, msgs, o.temperature, o.max_tokens)
            page = html_of(text or "")
            (out / f"raw-{k}.txt").write_text(text or "", encoding="utf-8")  # what the model said, whole (failures are data)
            if page:
                (out / f"view-{k}.html").write_text(page, encoding="utf-8")
            rec = {"k": k, "wish": wish, "seconds": round(time.time() - t0, 1), "html": bool(page), "chars": len(page or ""), "raw_chars": len(text or ""),
                   "truncated": stats.get("predicted_tokens") == o.max_tokens, "sdk": o.sdk,
                   "prompt_sha": hashlib.sha256(json.dumps(msgs).encode()).hexdigest()[:12], "stats": stats, "temperature": o.temperature}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
            print(json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
