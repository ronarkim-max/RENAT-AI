"""RENAT AI as Table's co-creator (proposal from the Table session, 12-16; AI team to own and replace).

The loop: Table (the work, the person's voice, pointing and hands) <-> RENAT (understanding, law invention).
On each line the person says (Table SSE `utterance`), RENAT reads Table's `/api/context` (the line, what "this" is,
that part as Act text, its sound now, head and fence), then:
  1. plan   — the base model (LoRA scale 0) reads the person's wish and the pointed part and answers in a fixed JSON
              shape: which input drives it, which parameter it drives, the wanted behaviour as categories (pace,
              regularity, memory, gain, step, tone, drift), and one short line to say;
  2. invent — RENAT's law inventor (the T3v3 adapter, LoRA scale 1, grammar v3) writes a law for that behaviour
              (law_task.system_for(3); llama.cpp GBNF from law_task.gbnf so it is always in the bounded form);
  3. check  — law_task.verify runs the oracle (alive, steerable, not a pass-through, stable) and compares the law's
              measured categories with the wanted ones; up to `tries` samples, the best kept;
  4. apply  — Table translates the law into its own language (`POST /api/renat-law`) and RENAT applies it as Act
              under the fence it read (`POST /api/act`, rebase) — a person's interruption refuses it;
  5. say    — presence (doing / say / nodes) throughout, and the line spoken (`utterance speak`).
On Table's `interrupt`, the generation in flight is cut (the streaming request is closed: llama-server stops the
slot) and nothing made before it is applied.

What is RENAT and what is not, stated in every record: the base weights are external (Qwen3.5-4B); the inventor is the
renat-derived T3v3 research adapter (not promoted); the plan step is the external base without the adapter.

  python -m genesis.table_cocreate --table http://127.0.0.1:PORT --token-file <work>/.table-session.json \
      --llm http://127.0.0.1:8091 --log cocreate.jsonl [--once]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request

from . import law_task

CATS = {
    "pace": ["slow", "moderate", "fast"], "regularity": ["regular", "somewhat", "irregular"], "memory": ["short", "medium", "long"],
    "gain": ["up", "down", "loose"], "step": ["up", "down", "flat"], "tone": ["clean", "rich"], "drift": ["up", "down", "none"],
}
# a descriptor vector inside each category (law_task.categories reads it back the same way)
DESC = {
    "pace": {"slow": 0.08, "moderate": 0.3, "fast": 0.8}, "regularity": {"regular": 0.2, "somewhat": 0.55, "irregular": 0.9},
    "gain": {"up": 0.6, "down": -0.6, "loose": 0.0}, "step": {"up": 0.6, "down": -0.6, "flat": 0.0},
    "tone": {"clean": 0.8, "rich": 0.2}, "drift": {"up": 0.6, "down": -0.6, "none": 0.0},
}


def desc_of(c: dict) -> list:
    mem = {"short": (0.1, 0.1, 0.1), "medium": (0.6, 0.4, 0.3), "long": (0.9, 0.8, 0.7)}[c["memory"]]
    return [DESC["pace"][c["pace"]], DESC["regularity"][c["regularity"]], mem[0], mem[1], mem[2],
            DESC["gain"][c["gain"]], DESC["step"][c["step"]], DESC["tone"][c["tone"]], DESC["drift"][c["drift"]]]


class Table:
    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token

    def req(self, path: str, body: dict | None = None, timeout: float = 120):
        data = None if body is None else json.dumps({**body, "origin": "ai:renat"}).encode()
        r = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                   headers={"x-renat-token": self.token, "content-type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=timeout) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            return json.load(e)

    def events(self, on, stop: threading.Event):
        r = urllib.request.Request(self.url + "/api/events", headers={"x-renat-token": self.token})
        with urllib.request.urlopen(r, timeout=3600) as f:
            ev = None
            for raw in f:
                if stop.is_set():
                    return
                line = raw.decode("utf-8").rstrip("\n")
                if line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:") and ev:
                    try:
                        on(ev, json.loads(line[5:]))
                    except Exception as e:  # noqa: BLE001
                        print(json.dumps({"event_error": str(e)}))


class LLM:
    """llama-server (OpenAI-compatible), streaming so that a closed request stops the generation."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def chat(self, messages: list, lora: float, cancel: threading.Event, grammar: str | None = None, schema: dict | None = None,
             temperature: float = 0.0, max_tokens: int = 600) -> tuple[str | None, dict]:
        body = {"messages": messages, "stream": True, "temperature": temperature, "max_tokens": max_tokens,
                "lora": [{"id": 0, "scale": lora}], "chat_template_kwargs": {"enable_thinking": False}}
        if grammar:
            body["grammar"] = grammar
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
        r = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        t0, first, out, n = time.time(), None, [], 0
        with urllib.request.urlopen(r, timeout=900) as f:
            for raw in f:
                if cancel.is_set():
                    f.close()  # closing the stream: llama-server stops this slot
                    return None, {"cancelled_after_s": round(time.time() - t0, 3), "tokens": n}
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                piece = (d.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                if piece:
                    if first is None:
                        first = time.time() - t0
                    out.append(piece)
                    n += 1
        return "".join(out), {"first_token_s": round(first or 0, 3), "total_s": round(time.time() - t0, 3), "tokens": n}


PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["into", "input", "pace", "regularity", "memory", "gain", "step", "tone", "drift", "say"],
    "properties": {"into": {"type": "string"}, "input": {"type": "string"}, "say": {"type": "string"},
                   **{k: {"type": "string", "enum": v} for k, v in CATS.items()}},
}


def plan_messages(ctx: dict) -> list:
    u = ctx.get("utterance") or {}
    return [
        {"role": "system", "content": (
            "You help a person shape a living artwork in RENAT Table. The person points at a part of the work and says how it "
            "should behave. Answer with ONE JSON object: `into` = the parameter to drive, as node.param, chosen from the "
            "pointed node's numeric parameters in the Act text; `input` = the signal that drives it, as node.port, chosen "
            "from the outputs in the Act text (an envelope, a take, a sensor), or \"\" if none fits; the wanted behaviour of "
            "the driving law as categories: pace slow|moderate|fast, regularity regular|somewhat|irregular, memory "
            "short|medium|long, gain up|down|loose (how it follows the input level), step up|down|flat (after a step up of "
            "the input), tone clean|rich (its response to a periodic push), drift up|down|none; `say` = one short sentence "
            "to the person in their language saying what you will do.")},
        {"role": "user", "content": f"The person said: {u.get('text', '')}\nThey pointed at: {', '.join(ctx.get('nodes') or []) or '(nothing)'}\n"
                                    f"The work around it (Act):\n{ctx.get('act', '')[:1500]}\nIts inputs you may drive: {', '.join(ctx.get('targets') or [])}\nSignals in the work: {', '.join(ctx.get('sources') or [])}\nIts outputs now:\n" +
                                    "\n".join(f"{k}: {v}" for k, v in (ctx.get("outputs") or {}).items())},
    ]


def seeded_search(proposals: list, desc: list, budget: int, cancel: threading.Event, seed: int = 0) -> dict:
    """Mutate the adapter's proposals with RENAT's own operators until the oracle admits laws; keep the one whose
    measured categories best match the wanted ones."""
    import random
    from . import invent
    rng = random.Random(seed)
    saved = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = law_task.ops_for(3)
    want = law_task.categories(desc)
    pool = [{"n": int(p["n"]), "f": [law_task._tup(f) for f in p["f"]], "out": law_task._tup(p["out"]), "scale": float(p["scale"])} for p in proposals]
    best, passed, k = None, 0, 0
    try:
        for k in range(budget):
            if cancel.is_set():
                break
            cand = invent.mutate(rng.choice(pool), rng)
            r = invent.evaluate(cand)
            if r is None:
                continue
            passed += 1
            got = law_task.categories(r["desc"])
            match = sum(want[q] == got[q] for q in want) / len(want)
            pool.append(cand)
            if best is None or match > best[1]["category_match"]:
                best = (json.loads(json.dumps(cand)), {"oracle": True, "category_match": match, "steer": r["steer"], "got": got})
            if match >= 0.85:
                break
    finally:
        invent.GEN_OPS1[:] = saved
    return {"best": best, "evaluated": k + 1, "passed": passed}


def turn(table: Table, llm: LLM, n: int, cancel: threading.Event, tries: int = 6, log=print) -> dict:
    rec: dict = {"utterance": n, "models": {"plan": "external base (Qwen3.5-4B, LoRA scale 0)", "invent": "renat-derived T3v3 adapter (research candidate, not promoted) on the same base"}}
    t0 = time.time()
    ctx = table.req(f"/api/context?utterance={n}")
    rec["context_s"] = round(time.time() - t0, 3)
    fence, head = ctx["fence"], ctx["head"]
    nodes = ctx.get("nodes") or []
    table.req("/api/presence", {"nodes": nodes, "doing": "thinking", "say": "듣고 있어요"})
    # the parameter and the input chosen among the work's real ports (Table lists them): the schema admits only those
    schema = json.loads(json.dumps(PLAN_SCHEMA))
    if ctx.get("targets"):
        schema["properties"]["into"] = {"type": "string", "enum": ctx["targets"]}
    schema["properties"]["input"] = {"type": "string", "enum": list(ctx.get("sources") or []) + [""]}
    txt, st = llm.chat(plan_messages(ctx), 0.0, cancel, schema=schema, max_tokens=300)
    rec["plan_llm"] = st
    if txt is None:
        rec["result"] = "interrupted while planning"
        return rec
    plan = json.loads(txt)
    rec["plan"] = plan
    table.req("/api/utterance", {"text": plan["say"], "speak": True, "lang": "ko"})
    table.req("/api/presence", {"nodes": nodes, "doing": "trying", "say": plan["say"]})
    want = {k: plan[k] for k in CATS}
    # the oracle admits only laws the input steers (law_task: alive, steerable, not a pass-through): a law loosely tied
    # to its input with no step response asks for what it rejects — keep the person's other wishes, let it follow
    if want["gain"] == "loose" and want["step"] == "flat":
        want["gain"] = "up"
        rec["adjusted"] = "gain loose + step flat cannot be steered: gain up"
    rec["wanted"] = want
    desc = desc_of(want)
    prompt = __import__("genesis.invent", fromlist=["describe_text"]).describe_text(desc, 1)
    rec["description"] = prompt
    best, proposals = None, []
    builtin = __import__("numpy").array(list(__import__("genesis.invent", fromlist=["builtin_descriptors"]).builtin_descriptors().values()))
    for k in range(tries):
        out, st = llm.chat([{"role": "system", "content": law_task.system_for(3)}, {"role": "user", "content": prompt}], 1.0, cancel,
                           grammar=law_task.gbnf(law_task.ops_for(3)), temperature=0.0 if k == 0 else 0.7)
        rec.setdefault("invent_llm", []).append(st)
        if out is None:
            rec["result"] = "interrupted while inventing"
            return rec
        v = law_task.verify(law_task._extract(out), desc, builtin, law_task.ops_for(3))
        rec.setdefault("checks", []).append(v)
        if v.get("grammar"):
            proposals.append(json.loads(law_task._extract(out)))
        if v.get("oracle") and (best is None or v["category_match"] > best[1]["category_match"]):
            best = (json.loads(law_task._extract(out)), v)
        if best and best[1]["category_match"] >= 0.85:
            break
    if not best and proposals and not cancel.is_set():
        # RENAT's system, not the adapter alone: its own law search seeded with the adapter's proposals (the T3
        # results: search best-10 pass 0.47, best-100 1.00) — the mutation operators and the oracle are RENAT's
        t2 = time.time()
        found = seeded_search(proposals, desc, budget=400, cancel=cancel)
        rec["search"] = {"seconds": round(time.time() - t2, 2), "evaluated": found["evaluated"], "passed": found["passed"]}
        if found["best"]:
            best = (found["best"][0], found["best"][1])
            rec["found_by"] = "RENAT law search seeded with the T3v3 proposals"
    if not best:
        rec["result"] = "no law passed the oracle"
        table.req("/api/utterance", {"text": "아직 살아 있는 법칙을 찾지 못했어요. 다르게 말해 주세요.", "speak": True})
        return rec
    law, v = best
    rec["law"], rec["check"] = law, v
    tr = table.req("/api/renat-law", {"law": law, "into": plan["into"], **({"input": plan["input"]} if plan["input"] else {}), "id": "renat_law"})
    rec["translate"] = {k: tr.get(k) for k in ("ok", "message", "id")}
    if not tr.get("ok"):
        rec["result"] = "Table could not take the law"
        return rec
    if cancel.is_set():
        rec["result"] = "interrupted before applying"
        return rec
    table.req("/api/presence", {"nodes": nodes, "doing": "changing", "say": plan["say"]})
    t1 = time.time()
    r = table.req("/api/act", {"text": tr["act"], "expected": head, "fence": fence, "rebase": True, "commandId": f"renat-{n}-{int(t0)}",
                               "probe": [f"{tr['id']}.out"]})
    rec["apply_s"] = round(time.time() - t1, 3)
    rec["applied"] = {k: r.get(k) for k in ("ok", "code", "message", "probes", "digest")}
    rec["result"] = "applied" if r.get("ok") else f"refused: {r.get('code')}"
    rec["turn_s"] = round(time.time() - t0, 3)
    table.req("/api/presence", {"nodes": nodes, "doing": "done", "say": plan["say"] if r.get("ok") else "멈췄어요"})
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--llm", required=True)
    ap.add_argument("--log", default="cocreate.jsonl")
    ap.add_argument("--once", action="store_true", help="stop after --turns lines")
    ap.add_argument("--turns", type=int, default=1)
    a = ap.parse_args(argv)
    table = Table(a.table, json.load(open(a.token_file, encoding="utf-8"))["token"])
    llm = LLM(a.llm)
    stop, cancel, queue, busy = threading.Event(), threading.Event(), [], threading.Lock()

    def on(ev, d):
        if ev == "interrupt":
            cancel.set()
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"interrupt": d, "at": time.time()}) + "\n")
        elif ev == "utterance" and d.get("who") == "human":
            queue.append(d["n"])

    threading.Thread(target=table.events, args=(on, stop), daemon=True).start()
    table.req("/api/presence", {"doing": "listening", "say": "RENAT 듣는 중"})
    done = 0
    while not stop.is_set():
        if not queue:
            time.sleep(0.05)
            continue
        n = queue.pop(0)
        cancel.clear()
        rec = turn(table, llm, n, cancel)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("utterance", "result", "turn_s")}), flush=True)
        done += 1
        if a.once and done >= a.turns:
            stop.set()


if __name__ == "__main__":
    main()
