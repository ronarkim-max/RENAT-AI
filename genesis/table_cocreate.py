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
import numpy as np
import random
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
             temperature: float = 0.0, max_tokens: int = 600, on_first=None) -> tuple[str | None, dict]:
        body = {"messages": messages, "stream": True, "temperature": temperature, "max_tokens": max_tokens,
                "lora": [{"id": 0, "scale": lora}], "chat_template_kwargs": {"enable_thinking": False}}
        if grammar:
            body["grammar"] = grammar
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
        r = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        t0, first, out, n, stats = time.time(), None, [], 0, {}
        body["timings_per_token"] = False
        body["cache_prompt"] = True
        with urllib.request.urlopen(r, timeout=900) as f:
            for raw in f:
                if cancel.is_set():
                    f.close()  # closing the stream: llama-server stops this slot
                    return None, {"cancelled_after_s": round(time.time() - t0, 3), "tokens": n}
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("timings"):
                    tm = d["timings"]
                    stats = {"prompt_tokens": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms") or 0), "cached_tokens": tm.get("cache_n"),
                             "gen_tokens": tm.get("predicted_n"), "gen_ms": round(tm.get("predicted_ms") or 0)}
                piece = (d.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                if piece:
                    if first is None:
                        first = time.time() - t0
                        if on_first:
                            on_first()
                    out.append(piece)
                    n += 1
        return "".join(out), {"first_token_s": round(first or 0, 3), "total_s": round(time.time() - t0, 3), "tokens": n, **stats}


PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["into", "input", "pace", "regularity", "memory", "gain", "step", "tone", "drift", "say"],
    "properties": {"into": {"type": "string"}, "input": {"type": "string"}, "say": {"type": "string"},
                   **{k: {"type": "string", "enum": v} for k, v in CATS.items()}},
}


PLAN_SCHEMA_CATS = {"type": "object", "additionalProperties": False, "required": ["pace", "regularity", "memory", "gain", "step", "tone", "drift", "say"],
                    "properties": {"say": {"type": "string"}, **{k: {"type": "string", "enum": v} for k, v in CATS.items()}}}


PLAN_SYSTEM = (
    "You help a person shape a living artwork in RENAT Table. They point at a part of the work and say how it should "
    "behave; a control-rate law will drive it. Read their wish and answer with ONE JSON object of categories: pace "
    "slow|moderate|fast; regularity regular|somewhat|irregular; memory short|medium|long; gain up|down|loose (how it "
    "follows its input's level); step up|down|flat (after its input steps up); tone clean|rich (its answer to a "
    "periodic push); drift up|down|none; and `say`: one short sentence to the person, in their language, saying what "
    "you will do — your own words, not theirs.")


def plan_messages(ctx: dict) -> list:
    """A fixed system prefix (the server keeps its computed state between turns) and a short line: what was said and
    what is pointed at — not the whole Act text (the deep path does not need the Faust code to read a wish)."""
    u = ctx.get("utterance") or {}
    return [{"role": "system", "content": PLAN_SYSTEM},
            {"role": "user", "content": f"Said: {u.get('text', '')}\nPointing at: {', '.join(ctx.get('nodes') or []) or 'nothing'} ({', '.join(ctx.get('targets') or [])})"}]


# ---------------------------------------------------------------- the fast path (no model: milliseconds)
LEX = [  # (category, value, words) — Korean and English; the first match per category wins, in this order
    ("pace", "slow", ["천천히", "느리", "느긋", "숨 쉬", "숨쉬", "잔잔", "slow", "gentle", "breath"]),
    ("pace", "fast", ["빠르", "빨리", "떨리", "떨림", "급하", "재빠", "fast", "quick", "tremble", "jitter"]),
    ("regularity", "irregular", ["불규칙", "제멋대로", "혼란", "요동", "들쭉", "chaotic", "irregular", "erratic"]),
    ("regularity", "somewhat", ["너무 똑같지", "똑같지는 않", "자연스럽", "조금씩 다르", "살짝", "natural", "not too"]),
    ("regularity", "regular", ["규칙", "일정", "맥박", "박자", "regular", "steady", "pulse"]),
    ("memory", "long", ["오래", "여운", "잔향", "남아", "linger", "long"]),
    ("memory", "short", ["즉각", "바로", "짧게", "곧바로", "instant", "short"]),
    ("gain", "down", ["반대로", "거꾸로", "커지면 작아", "inverse", "opposite"]),
    ("gain", "up", ["따라", "맞춰", "따르", "follow", "with the"]),
    ("step", "up", ["부풀", "올라", "커지", "swell", "rise"]),
    ("tone", "rich", ["거칠", "일그러", "지글", "풍부", "rough", "distort", "gritty"]),
    ("tone", "clean", ["깨끗", "맑", "부드럽", "clean", "smooth", "soft"]),
    ("drift", "up", ["점점 커", "점점 올라", "갈수록 커", "grow"]),
    ("drift", "down", ["점점 줄", "사라지", "갈수록 작", "fade", "die away"]),
]
DEFAULTS = {"pace": "moderate", "regularity": "regular", "memory": "medium", "gain": "up", "step": "flat", "tone": "clean", "drift": "none"}


def said_of(text: str) -> set:
    """The categories the person's words actually named (the rest are defaults): these weigh more in every choice."""
    t = (text or "").lower()
    return {cat for cat, _, words in LEX if any(w in t for w in words)}


def weight_of(said: set) -> dict:
    return {q: (3.0 if q in said else 1.0) for q in DEFAULTS}


def match_of(want: dict, got: dict, w: dict | None = None) -> float:
    keys = [q for q in want if q in got]
    w = w or {}
    tot = sum(w.get(q, 1.0) for q in keys)
    return sum(w.get(q, 1.0) for q in keys if want[q] == got[q]) / tot if tot else 0.0


def intent_of(text: str) -> dict:
    """The person's wish as behaviour categories by words alone (deterministic, ~0.1 ms): the fast path's reading;
    the model's reading, when it comes, may refine it."""
    t = (text or "").lower()
    got = {}
    for cat, val, words in LEX:
        if cat not in got and any(w in t for w in words):
            got[cat] = val
    w = {**DEFAULTS, **got}
    if w["gain"] == "loose" and w["step"] == "flat":
        w["gain"] = "up"
    return w


def choose_ports(ctx: dict) -> tuple[str, str]:
    """The parameter to drive (the pointed node's first control input, not its audio inputs) and a signal to drive it
    (a control signal of the work: a take, an oscillator, a law) — deterministic."""
    targets = [t for t in (ctx.get("targets") or []) if not t.split(".")[-1].startswith("in")]
    sources = [x for x in (ctx.get("sources") or []) if not x.split(".")[-1].startswith("out_")]
    return (targets[0] if targets else ""), (sources[0] if sources else "")


class Memory:
    """Verified laws RENAT found before (its invention archive: oracle-admitted, categories measured), two-state only
    (what one Table law node holds). Retrieval by category agreement: the SYN-1 finding — memory finds better starts
    than blind search at an eighth of the evaluations."""

    def __init__(self, paths: list[str]):
        self.rows = []
        for p in paths:
            try:
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    law = json.loads(r["messages"][-1]["content"])
                    if int(law["n"]) != 2:
                        continue
                    self.rows.append((json.loads(r["provenance"]["combo"]), law))
            except FileNotFoundError:
                pass

    def nearest(self, want: dict, k: int = 1, w: dict | None = None) -> list:
        wanted = {q: v for q, v in want.items() if q != "tone"}
        scored = sorted(((match_of(wanted, c, w), i) for i, (c, _) in enumerate(self.rows)), reverse=True)
        return [(self.rows[i][1], m, self.rows[i][0]) for m, i in scored[:k]]


def law2_grammar() -> str:
    """RENAT's law grammar narrowed before generation to what can work here: two states (one Table law node), and an
    output that reads the state — `out` of the input or a constant alone is a passthrough or dead by construction
    (the oracle's verdict on such a law is known without simulating it)."""
    g = law_task.gbnf(law_task.ops_for(3)).replace("root ::= law2 | law3", "root ::= law2")
    g = g.replace('"\\"out\\"" ws ":" ws e2', '"\\"out\\"" ws ":" ws outv2')
    g += ('\noutv2 ::= var2 | "[" ws op1 ws "," ws outv2 ws "]" | "[" ws op2 ws "," ws outv2 ws "," ws e2 ws "]"'
          ' | "[" ws op2 ws "," ws e2 ws "," ws outv2 ws "]"')
    return g


COMPOSE: dict = {}


def law_task_law(d: dict) -> dict:
    return {"n": int(d["n"]), "f": [law_task._tup(f) for f in d["f"]], "out": law_task._tup(d["out"]), "scale": float(d["scale"])}


def load_compose(path: str, budget: int = 60, pool: int = 600):
    """In the background at start: the composition experience and its forward model (fit: seconds)."""
    from . import compose as cp
    t0 = time.perf_counter()
    parts, fwd = cp.load_state(path)
    COMPOSE.update(parts=parts, fwd=fwd, budget=budget, pool=pool, ready=True, load_s=round(time.perf_counter() - t0, 1))


def oracle_stage(law: dict) -> str:
    from . import invent
    L = {"n": int(law["n"]), "f": [law_task._tup(f) for f in law["f"]], "out": law_task._tup(law["out"]), "scale": float(law["scale"])}
    return invent.diagnose(L)["stage"]


def seeded_search(proposals: list, desc: list, budget: int, cancel: threading.Event, seed: int = 0, origins: list | None = None,
                  weights: dict | None = None) -> dict:
    """Mutate the adapter's proposals with RENAT's own operators until the oracle admits laws; keep the one whose
    measured categories best match the wanted ones."""
    import random
    from . import invent
    rng = random.Random(seed)
    saved = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = law_task.ops_for(3)
    want = law_task.categories(desc)
    pool = [{"n": int(p["n"]), "f": [law_task._tup(f) for f in p["f"]], "out": law_task._tup(p["out"]), "scale": float(p["scale"])} for p in proposals]
    orig = list(origins or ["seed"] * len(pool))
    best, passed, k, skipped = None, 0, 0, 0
    # the seeds as they are first: an adapter proposal or a remembered law may already be the answer (no search)
    for i, cand in enumerate(list(pool)):
        r = invent.evaluate(cand)
        if r is None:
            continue
        got = law_task.categories(r["desc"])
        match = match_of(want, got, weights)
        if best is None or match > best[1]["category_match"]:
            best = (json.loads(json.dumps(cand)), {"oracle": True, "category_match": match, "steer": r["steer"], "got": got, "from": orig[i], "mutations": 0})
    if best and best[1]["category_match"] >= 0.999:
        return {"best": best, "evaluated": len(pool), "skipped_by_scorer": 0, "passed": None}
    depth = [0] * len(pool)
    pre = None
    try:  # RENAT's int8 micro-scorer: candidates it predicts the oracle rejects are not simulated (tc/library-learning)
        from . import micro
        pre = micro.prefilter()
    except Exception:  # noqa: BLE001
        pre = None
    try:
        for k in range(budget):
            if cancel.is_set():
                break
            j = rng.randrange(len(pool))
            cand = invent.mutate(pool[j], rng)
            if int(cand["n"]) != 2:
                continue
            if pre is not None and not pre(cand):
                skipped += 1
                continue
            r = invent.evaluate(cand)
            if r is None:
                continue
            passed += 1
            got = law_task.categories(r["desc"])
            match = match_of(want, got, weights)
            pool.append(cand)
            orig.append(orig[j])
            depth.append(depth[j] + 1)
            if best is None or match > best[1]["category_match"]:
                best = (json.loads(json.dumps(cand)), {"oracle": True, "category_match": match, "steer": r["steer"], "got": got, "from": orig[j], "mutations": depth[j] + 1})
            if match >= 0.999:
                break
    finally:
        invent.GEN_OPS1[:] = saved
    return {"best": best, "evaluated": k + 1 - skipped, "skipped_by_scorer": skipped, "passed": passed}


def apply_law(table: Table, law: dict, into: str, inp: str, fence: int, head: dict, n: int, tag: str, node: str | None = None,
              offer: bool = False, why: str = "") -> dict:
    """A RENAT law into the work: a new law node (Table translates it), or a new law on the node already placed"""
    if node:
        from_tr = table.req("/api/renat-law", {"law": law, "id": "probe_only"})
        if not from_tr.get("ok"):
            return {"ok": False, "code": "law-error", "message": from_tr.get("message")}
        return table.req("/api/commit", {"commandId": f"renat-{n}-{tag}-{int(time.time() * 1000)}", "expectedRevision": head["revision"], "expectedHash": head["hash"],
                                         "fence": fence, "rebase": True, "label": f"RENAT: {tag}", "ops": [{"op": "setParam", "node": node, "param": "law", "value": from_tr["law"]}],
                                         **({"offer": True, "rationale": why} if offer else {})}) | {"node": node}
    tr = table.req("/api/renat-law", {"law": law, "into": into, **({"input": inp} if inp else {}), "id": "renat_law"})
    if not tr.get("ok"):
        return {"ok": False, "code": "law-error", "message": tr.get("message")}
    r = table.req("/api/act", {"text": tr["act"], "expected": head, "fence": fence, "rebase": True, "commandId": f"renat-{n}-{tag}-{int(time.time() * 1000)}", "probe": [f"{tr['id']}.out"],
                               **({"offer": True, "rationale": why} if offer else {})})
    return r | {"node": tr["id"]}


def fast(table: Table, mem: "Memory", n: int, rec: dict) -> dict | None:
    """The fast path: words → categories, the pointed part → ports, memory → a verified law, applied. No model."""
    t0 = time.perf_counter()
    ctx = table.req(f"/api/context?utterance={n}&probes=0")
    t1 = time.perf_counter()
    text = (ctx.get("utterance") or {}).get("text", "")
    want, w = intent_of(text), weight_of(said_of(text))
    into, inp = choose_ports(ctx)
    hit = mem.nearest(want, 1, w)
    t2 = time.perf_counter()
    rec["fast"] = {"context_ms": round((t1 - t0) * 1000, 1), "intent_and_memory_ms": round((t2 - t1) * 1000, 2), "wanted": want, "into": into, "input": inp}
    if not into or not hit:
        rec["fast"]["result"] = "nothing to drive" if not into else "empty memory"
        return None
    law, match, got = hit[0]
    said = said_of(text)
    # the person's sovereignty: apply at once only when the words said enough and the remembered law does all of it;
    # otherwise offer it (the person can listen, adopt or reject; the work does not move)
    sure = len(said - {"tone"}) >= 2 and all(got.get(q) == want[q] for q in said if q != "tone")
    rec["fast"]["sure"] = sure
    table.req("/api/presence", {"nodes": ctx.get("nodes") or [], "doing": "changing" if sure else "offering", "say": "우선 이렇게 해 볼게요" if sure else "이런 건 어떨까요"})
    r = apply_law(table, law, into, inp, ctx["fence"], ctx["head"], n, "memory", offer=not sure, why="말씀하신 것 중 일부만 확실해서 먼저 들어 보시라고 제안합니다")
    if not sure and r.get("code") == "conflict-pending":
        rec["fast"] |= {"apply_ms": round((time.perf_counter() - t2) * 1000, 1), "offered": r.get("pending")}
        table.req("/api/utterance", {"text": "확실하지 않아서 바꾸지 않고 제안으로 두었어요. 들어 보고 고르세요.", "speak": True, "lang": "ko"})
        return {"ctx": ctx, "want": want, "w": w, "into": into, "input": inp, "node": None, "match": match, "law": law, "head": ctx["head"], "offered": r.get("pending")}
    t3 = time.perf_counter()
    rec["fast"] |= {"match": match, "got": got, "apply_ms": round((t3 - t2) * 1000, 1), "total_ms": round((t3 - t0) * 1000, 1), "applied": r.get("ok"), "code": r.get("code")}
    if r.get("ok"):
        table.req("/api/utterance", {"text": "우선 비슷한 법칙으로 해 봤어요. 더 맞는 걸 찾는 중이에요.", "speak": True, "lang": "ko"})
    return {"ctx": ctx, "want": want, "w": w, "into": into, "input": inp, "node": r.get("node") if r.get("ok") else None, "match": match, "law": law, "head": r.get("head")} if r.get("ok") else None


def deep(table: Table, llm: LLM, mem: "Memory", n: int, first: dict, cancel: threading.Event, rec: dict, slots: int = 4):
    """The deep path, on the same state: the model reads the wish, RENAT's adapter invents (in parallel), RENAT's search
    refines from memory and from the inventions; a better law replaces the first one under the same fence — or nothing
    lands if the person cut in or changed it meanwhile."""
    D: dict = {}
    rec["deep"] = D
    t0 = time.perf_counter()
    ctx = first["ctx"]
    table.req("/api/presence", {"nodes": ctx.get("nodes") or [], "doing": "thinking", "say": "더 맞는 법칙을 찾는 중"})
    # 1. the model's reading (a fixed prefix the server's prompt cache keeps; the line last)
    txt, st = llm.chat(plan_messages(ctx), 0.0, cancel, schema=PLAN_SCHEMA_CATS, max_tokens=120)
    D["plan_llm"] = st
    if txt is None:
        D["result"] = "interrupted while planning"
        return
    plan = json.loads(txt)
    want = {k: plan.get(k, first["want"][k]) for k in CATS}
    if want["gain"] == "loose" and want["step"] == "flat":
        want["gain"] = "up"
    D["wanted"], D["say"] = want, plan.get("say")
    desc = desc_of(want)
    # 2. RENAT's adapter: `slots` proposals at once (parallel slots of one server: one batched decode), two-state only
    #    (the grammar admits only what one Table law node can run)
    from . import invent
    prompt = invent.describe_text(desc, 1)
    g2 = law2_grammar()
    results: list = [None] * slots
    t1 = time.perf_counter()

    # the first request computes the whole prompt once; the others start when it has (its first token), so the server
    # reuses that computed prompt for them instead of computing the same tokens four times at once
    primed = threading.Event()

    def one(i):
        results[i] = llm.chat([{"role": "system", "content": law_task.system_for(3)}, {"role": "user", "content": prompt}], 1.0, cancel,
                              grammar=g2, temperature=0.0 if i == 0 else 0.8, max_tokens=400, on_first=primed.set if i == 0 else None)
        primed.set()
    th = [threading.Thread(target=one, args=(i,)) for i in range(slots)]
    th[0].start()
    primed.wait(300)
    for x in th[1:]:
        x.start()
    for x in th:
        x.join()
    D["invent_s"] = round(time.perf_counter() - t1, 2)
    D["invent_llm"] = [r[1] if r else None for r in results]
    if cancel.is_set():
        D["result"] = "interrupted while inventing"
        return
    props, stages = [], []
    for out, _ in [r for r in results if r]:
        if out is None:
            continue
        try:
            law = json.loads(law_task._extract(out))
        except Exception:  # noqa: BLE001
            stages.append("unparsed")
            continue
        stages.append(oracle_stage(law))
        props.append(law)
    D["proposal_stages"] = stages
    D["proposals"] = props
    table.req("/api/presence", {"nodes": ctx.get("nodes") or [], "doing": "trying", "say": f"후보 {len(props)}개에서 다듬는 중"})
    # 3. RENAT's search from memory's nearest laws and the proposals (micro-scorer prefilter when present)
    t2 = time.perf_counter()
    near = [x[0] for x in mem.nearest(want, 8, first["w"])]
    found = seeded_search(props + near, desc, budget=300, cancel=cancel, origins=["adapter"] * len(props) + ["memory"] * len(near), weights=first["w"])
    D["search"] = {"seconds": round(time.perf_counter() - t2, 2), "evaluated": found["evaluated"], "skipped_by_scorer": found.get("skipped_by_scorer"), "passed": found["passed"]}
    best = found["best"]
    # invention by composition (genesis.compose): verified laws — and the adapter's admitted proposals — as parts;
    # a learned forward model says which compositions will be valid and on target before any runs
    if COMPOSE.get("ready") and not cancel.is_set() and (not best or best[1]["category_match"] < 0.999):
        from . import compose as cp
        t3 = time.perf_counter()
        parts, fwd = COMPOSE["parts"], COMPOSE["fwd"]
        for prop in props:
            r0 = invent.evaluate(law_task_law(prop))
            if r0 is not None:
                parts.laws.append(law_task_law(prop))
                parts.desc = np.vstack([parts.desc, r0["desc"]])
        want6 = {q: want[q] for q in cp.KEYS}
        res = cp.design(parts, fwd, want6, COMPOSE.get("budget", 60), random.Random(n), pool=COMPOSE.get("pool", 600), grow=True)
        D["compose"] = {"seconds": round(time.perf_counter() - t3, 2), "sims": res.get("used"), "match": res.get("match")}
        if res.get("law") and (not best or match_of(want, res["got"], first["w"]) > best[1]["category_match"]):
            best = (res["law"], {"oracle": True, "category_match": match_of(want, res["got"], first["w"]), "got": res["got"], "from": "composition (learned)", "mutations": 0})
    if cancel.is_set():
        D["result"] = "interrupted while searching"
        return
    if not best or best[1]["category_match"] <= first["match"] - 1e-9 and want == first["want"]:
        D["result"] = "kept the first law (nothing better)"
        D["total_s"] = round(time.perf_counter() - t0, 2)
        table.req("/api/presence", {"nodes": ctx.get("nodes") or [], "doing": "done", "say": "처음 법칙이 가장 잘 맞아요"})
        return
    law, v = best
    D["chosen"] = {"category_match": v["category_match"], "got": v.get("got"), "from": v.get("from"), "mutations": v.get("mutations")}
    # on the head the first law made, under the fence read at the start: a cut-in or an edit of it since — not applied.
    # If the model read what the person SAID differently from the first answer, that is a question for the person,
    # not a correction to impose: offered, not applied
    said = said_of((ctx.get("utterance") or {}).get("text", ""))
    differs = [q for q in said if q in want and want[q] != first["want"].get(q)]
    D["reading_differs"] = differs
    if first.get("offered"):  # nothing was applied: the deeper answer is one more offer beside the first
        differs = differs or ["(첫 제안을 다듬은 안)"]
    r = apply_law(table, law, first["into"], first["input"], ctx["fence"], first["head"] or ctx["head"], n, "deep", node=first["node"],
                  offer=bool(differs), why=f"다르게 읽었습니다: {', '.join(differs)}" if differs else "")
    if differs and r.get("code") == "conflict-pending":
        D["result"] = "offered (a different reading of what was said)"
        D["total_s"] = round(time.perf_counter() - t0, 2)
        table.req("/api/utterance", {"text": "말씀을 조금 다르게도 읽을 수 있어서 다른 안을 제안으로 두었어요.", "speak": True, "lang": "ko"})
        table.req("/api/presence", {"nodes": ctx.get("nodes") or [], "doing": "done", "say": "제안 하나를 두었어요"})
        return
    D["applied"], D["code"] = r.get("ok"), r.get("code")
    D["result"] = "replaced the first law" if r.get("ok") else f"refused: {r.get('code')}"
    D["total_s"] = round(time.perf_counter() - t0, 2)
    if r.get("ok"):
        table.req("/api/utterance", {"text": plan.get("say") or "더 맞는 법칙으로 바꿨어요.", "speak": True, "lang": "ko"})
    table.req("/api/presence", {"nodes": ctx.get("nodes") or [], "doing": "done", "say": plan.get("say") or ""})


def prewarm(llm: LLM, slots: int = 4) -> dict:
    """The fixed prefixes once, before anyone speaks: the plan instructions and the law-invention instructions computed
    into the server's slots (KV state), so a turn processes only its own few tokens. One request per slot, at once."""
    from . import invent
    t0 = time.perf_counter()
    ev = threading.Event()
    sys_inv = law_task.system_for(3)
    jobs = [([{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": "Said: -"}], 0.0)] + \
           [([{"role": "system", "content": sys_inv}, {"role": "user", "content": invent.describe_text(desc_of(DEFAULTS), 1)}], 1.0)] * slots
    out = [None] * len(jobs)

    def one(i):
        out[i] = llm.chat(jobs[i][0], jobs[i][1], ev, max_tokens=1)[1]
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(jobs))]
    for x in th:
        x.start()
    for x in th:
        x.join()
    return {"seconds": round(time.perf_counter() - t0, 2), "requests": out}


def turn(table: Table, llm: LLM, mem: "Memory", n: int, cancel: threading.Event) -> dict:
    rec: dict = {"utterance": n, "models": {"fast": "no model: words → categories, RENAT's verified-law memory", "plan": "external base (LoRA scale 0)",
                                            "invent": "renat-derived T3v3 adapter (research candidate)", "search": "RENAT law search + oracle"}}
    t0 = time.perf_counter()
    first = fast(table, mem, n, rec)
    if first and not cancel.is_set():
        deep(table, llm, mem, n, first, cancel, rec)
    rec["turn_s"] = round(time.perf_counter() - t0, 2)
    rec["result"] = (rec.get("deep") or {}).get("result") or (rec.get("fast") or {}).get("result") or ("first law applied" if first else "nothing applied")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--llm", required=True)
    ap.add_argument("--memory", action="append", default=[], help="JSONL of verified laws (RENAT's invention archive)")
    ap.add_argument("--log", default="cocreate.jsonl")
    ap.add_argument("--compose-state", help="RENAT's composition experience (.npz): invention by learned composition in the deep path")
    ap.add_argument("--prewarm", action="store_true", help="compute the fixed instruction prefixes into the model server's slots before listening")
    ap.add_argument("--once", action="store_true", help="stop after --turns lines")
    ap.add_argument("--turns", type=int, default=1)
    a = ap.parse_args(argv)
    table = Table(a.table, json.load(open(a.token_file, encoding="utf-8"))["token"])
    llm = LLM(a.llm)
    mem = Memory(a.memory)
    stop, queue = threading.Event(), []
    state = {"cancel": threading.Event()}

    def on(ev, d):
        if ev == "interrupt":
            state["cancel"].set()
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"interrupt": d, "at": time.time()}) + "\n")
        elif ev == "utterance" and d.get("who") == "human":
            # a new line from the person ends the deep work on the last one (the newer wish wins)
            state["cancel"].set()
            queue.append(d["n"])

    threading.Thread(target=table.events, args=(on, stop), daemon=True).start()
    if a.compose_state:
        threading.Thread(target=load_compose, args=(a.compose_state,), daemon=True).start()
    if a.prewarm:
        w = prewarm(llm)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"prewarm": w}) + "\n")
    table.req("/api/presence", {"doing": "listening", "say": f"RENAT 듣는 중 (기억 {len(mem.rows)}개)"})
    done = 0
    while not stop.is_set():
        if not queue:
            time.sleep(0.01)
            continue
        n = queue.pop(0)
        state["cancel"] = threading.Event()
        rec = turn(table, llm, mem, n, state["cancel"])
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("utterance", "result", "turn_s")} | {"fast_ms": (rec.get("fast") or {}).get("total_ms")}), flush=True)
        done += 1
        if a.once and done >= a.turns:
            stop.set()


if __name__ == "__main__":
    main()
