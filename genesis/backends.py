"""External-model adapters for G1 (Nemotron 3.5 Bolt, Qwen3.8-27B, …) behind the ONE ModelBackend contract.

OpenAICompatBackend talks to any OpenAI-compatible chat endpoint — llama.cpp `llama-server` and
vLLM `vllm serve` both expose /v1/chat/completions with JSON-schema constrained output — so model
choice never changes Creative World, evaluation or experience code. Output must still pass
compile_plan (IR gate) before execution; latent/reasoning text is never treated as verified.

Only the HTTP client is implemented and tested here (against a local stub). No real model has been
run through it in this environment (no GPU). See research/genesis/G1-runbook.md.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .compile import compile_plan
from .laws import LAW_SPECS, MEDIA_SPECS, SOURCE_SHAPES
from .model import ModelManifest
from .util import ContractError

SYSTEM = (
    "You are the planner of RENAT AI's Creative World. Return ONLY a JSON plan_v2 program. "
    "Use real mechanisms: each law kind implements a scientific principle; route law outputs to media inputs. "
    "Law kinds and ports: " + json.dumps({k: {"in": v["in"], "out": v["out"], "params": list(v["params"])} for k, v in LAW_SPECS.items()}) +
    " Media types and input ports: " + json.dumps({k: v["in"] for k, v in MEDIA_SPECS.items()}) +
    f" Source shapes: {list(SOURCE_SHAPES)}. Routes are [\"id.port\", \"id.port\"]. Signals into media should be 0..1 "
    "(use linear_map laws for scaling). mode is 'physical' when the law must respect physical limits."
)

PLAN_JSON_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "sources": {"type": "array", "maxItems": 6, "items": {"type": "object", "required": ["id", "shape"],
                    "properties": {"id": {"type": "string"}, "shape": {"enum": list(SOURCE_SHAPES)},
                                   "base": {"type": "number"}, "peak": {"type": "number"}, "t0": {"type": "number"},
                                   "hz": {"type": "number"}, "smooth_s": {"type": "number"}}}},
        "laws": {"type": "array", "maxItems": 8, "items": {"type": "object", "required": ["id", "kind"],
                 "properties": {"id": {"type": "string"}, "kind": {"enum": sorted(LAW_SPECS)},
                                "mode": {"enum": ["physical", "artistic"]}, "params": {"type": "object"}}}},
        "media": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "object", "required": ["id", "type"],
                  "properties": {"id": {"type": "string"}, "type": {"enum": sorted(MEDIA_SPECS)}, "params": {"type": "object"}}}},
        "routes": {"type": "array", "maxItems": 24, "items": {"type": "array", "minItems": 2, "maxItems": 2,
                                                               "items": {"type": "string"}}},
    },
    "required": ["laws", "media", "routes"],
}


def typed_slots(plan: dict) -> tuple[list[str], list[str]]:
    """Type information for constrained routing (staged, type-constrained decoding; cf. Muendler et al., PLDI 2025):
    every output port that may drive something ("id.port") and every input port that must be driven exactly once
    (all law inputs, which the executor reads, and all media inputs). Raises if the node part itself is invalid.
    Lives here, not in compile.py: the compiler is part of the locked Bench V2 grader hash."""
    probe = {k: v for k, v in plan.items() if k != "routes"}
    try:
        compile_plan(dict(probe, routes=[]))
    except ContractError as e:
        if "inputs not connected" not in str(e):
            raise
    outs, ins = [], []
    for s in plan.get("sources", []):
        outs.append(f"{s['id']}.out")
    for lw in plan.get("laws", []):
        spec = LAW_SPECS[lw["kind"]]
        outs += [f"{lw['id']}.{p}" for p in spec["out"]]
        ins += [f"{lw['id']}.{p}" for p in spec["in"]]
    for m in plan.get("media", []):
        spec = MEDIA_SPECS[m["type"]]
        outs += [f"{m['id']}.{p}" for p in spec["out"]]
        ins += [f"{m['id']}.{p}" for p in spec["in"]]
    return outs, ins


def _cycle_choices(wiring: dict) -> dict:
    """{input: chosen output} pairs whose node edge lies inside a strongly connected component (i.e. on a cycle)."""
    node = lambda x: x.split(".")[0]  # noqa: E731
    g = {}
    for dst, src in wiring.items():
        g.setdefault(node(src), set()).add(node(dst))

    def reach(a, b):
        seen, st = set(), [a]
        while st:
            x = st.pop()
            if x == b:
                return True
            if x not in seen:
                seen.add(x)
                st.extend(g.get(x, ()))
        return False
    return {dst: src for dst, src in wiring.items() if reach(node(dst), node(src))}


class OpenAICompatBackend:
    """runtime='llama.cpp' or 'vllm'. base_url like http://127.0.0.1:8080/v1 (loopback only by default)."""

    def __init__(self, manifest: ModelManifest, base_url: str, model: str, *, runtime: str = "llama.cpp",
                 timeout_s: float = 300, allow_remote: bool = False, temperature: float = 0.0, max_tokens: int = 1200,
                 chat_template_kwargs: dict | None = None):
        manifest.validate()
        if not allow_remote and not (base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
            raise ContractError("non-loopback endpoint needs allow_remote=True (external transfer approval)")
        self.manifest, self.base_url, self.model, self.runtime = manifest, base_url.rstrip("/"), model, runtime
        self.timeout_s, self.temperature, self.max_tokens = timeout_s, temperature, max_tokens
        # e.g. {"enable_thinking": False}: Qwen3.5 / Nemotron 3.5 reasoning switch (model-card control, not a prompt trick)
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.repair_log: list = []
        self.loaded, self.calls, self.latency_ms, self.usage = False, 0, [], {"prompt": 0, "completion": 0}
        self._cancel = False

    # ModelBackend contract --------------------------------------------------
    def capabilities(self):
        return {"tasks": ["plan_v2"], "modalities": self.manifest.modality, "trainable": False, "runtime": self.runtime}

    def load(self):
        self._get("/models")
        self.loaded = True

    def unload(self):
        self.loaded = False

    def cancel(self):
        self._cancel = True

    def health(self):
        lat = sorted(self.latency_ms)
        return {"loaded": self.loaded, "calls": self.calls, "p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
                "usage": self.usage}

    # Bench V2 condition switches (system conditions, reported separately from the model-alone condition):
    #   rules  — two generic plan rules appended to the system prompt (unique ids, every law input routed)
    #   repair — up to N repairs from the IR gate + a 0.5 s dry execution, fed back as concrete errors
    #   schema — json_schema constrained decoding (default on; off = free JSON text)
    PLAN_RULES = (" Rules: every id must be unique across sources, laws and media and be a Python identifier;"
                  " every input port of every law must be the target of exactly one route.")

    def infer(self, request: dict, *, rules: bool = False, schema: bool = True, messages: list | None = None) -> dict:
        if not self.loaded:
            raise ContractError("backend not loaded")
        if self._cancel:
            self._cancel = False
            return {"status": "cancelled"}
        if request.get("task") != "plan_v2":
            raise ContractError("unsupported task")
        msgs = messages or [{"role": "system", "content": SYSTEM + (self.PLAN_RULES if rules else "")},
                            {"role": "user", "content": request["brief"]}]
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens, "messages": msgs}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan_v2", "schema": PLAN_JSON_SCHEMA,
                                                                              "strict": True}}
        t0 = time.perf_counter()
        data = self._post("/chat/completions", body)
        self.latency_ms.append((time.perf_counter() - t0) * 1000)
        self.calls += 1
        u = data.get("usage") or {}
        self.usage["prompt"] += int(u.get("prompt_tokens", 0))
        self.usage["completion"] += int(u.get("completion_tokens", 0))
        try:
            text = data["choices"][0]["message"]["content"]
            if not schema:  # free text: take the outermost JSON object
                text = text[text.find("{"): text.rfind("}") + 1]
            plan = json.loads(text)
        except (KeyError, IndexError, ValueError) as e:
            raise ContractError(f"model output is not JSON: {e}") from e
        self._last_text = data["choices"][0]["message"].get("content", "")
        compile_plan(plan)  # IR gate: raises ContractError on invalid programs
        return {"status": "ok", "plan": plan}

    def chat(self, messages: list[dict], max_tokens: int = 800, temperature: float = 0.7, extra: dict | None = None) -> str:
        """Free-form conversation (no schema). Text is never executed; only plans pass the IR gate."""
        if not self.loaded:
            raise ContractError("backend not loaded")
        t0 = time.perf_counter()
        data = self._post("/chat/completions", {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                                                "messages": messages, **(extra or {})})
        self.latency_ms.append((time.perf_counter() - t0) * 1000)
        self.calls += 1
        u = data.get("usage") or {}
        self.usage["prompt"] += int(u.get("prompt_tokens", 0))
        self.usage["completion"] += int(u.get("completion_tokens", 0))
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise ContractError(f"bad chat response: {e}") from e

    def revise_plan(self, plan: dict, analysis: dict, instruction: str) -> dict:
        msg = (f"Current plan_v2:\n{json.dumps(plan)}\n\nMeasured analysis of its execution:\n{json.dumps(analysis)[:4000]}\n\n"
               f"Revise the plan. Instruction: {instruction or 'fix dead laws, silent or saturated media, weak causality'}")
        return self.infer({"task": "plan_v2", "brief": msg})["plan"]

    def plan_typed(self, brief: str, *, rules: bool = False, schema: bool = True) -> dict:
        """Stage 1: the usual plan. If it fails the IR gate (or a 0.5 s dry run), keep its declared nodes and re-ask
        ONLY the wiring as a typed slot-filling object: one key per input port that must be driven, each value
        constrained to the declared output ports (json_schema enum). Every slot is filled exactly once by a real
        output, so unknown ports, double drives and unconnected inputs cannot occur. Valid stage-1 plans are kept
        unchanged. A harness (system) condition, reported apart from the model-alone condition."""
        from . import world
        self.typed_log = getattr(self, "typed_log", [])
        try:
            plan = self.infer({"task": "plan_v2", "brief": brief}, rules=rules, schema=schema)["plan"]
            world.execute(compile_plan(plan, duration_s=0.5))
            self.typed_log.append({"stage": 1})
            return plan
        except (ContractError, KeyError, ValueError, TypeError) as e:
            err1 = f"{type(e).__name__}: {e}"
        try:
            text = getattr(self, "_last_text", "")
            plan = json.loads(text[text.find("{"): text.rfind("}") + 1])
            outs, ins = typed_slots(plan)
        except Exception as e:  # noqa: BLE001 — the node part itself is invalid: nothing to wire
            self.typed_log.append({"stage": 1, "error": err1[:200], "typed": f"nodes invalid: {str(e)[:150]}"})
            raise ContractError(err1) from e
        node_ids = lambda x: x.split(".")[0]  # noqa: E731
        if getattr(self, "typed_dag", False):
            # T2: an input may only be driven by a node declared before it (SSA-like order), so the wiring is a DAG
            # by construction: the 20/28 'cycle in IR graph' failures of T cannot occur.
            order = {}
            for x in [s["id"] for s in plan.get("sources", [])] + [lw["id"] for lw in plan.get("laws", [])] + [m["id"] for m in plan.get("media", [])]:
                order.setdefault(x, len(order))
            props = {i: {"enum": [o for o in outs if order[node_ids(o)] < order[node_ids(i)]] or ["__none__"]} for i in ins}
        else:
            props = {i: {"enum": [o for o in outs if node_ids(o) != node_ids(i)] or outs} for i in ins}
        schema2 = {"type": "object", "additionalProperties": False, "properties": props, "required": list(ins)}
        nodes = {k: v for k, v in plan.items() if k != "routes"}
        prior = [] if getattr(self, "typed_lite", False) else [{"role": "assistant", "content": text[:6000]}]  # Tl: nodes only
        msgs = [{"role": "system", "content": SYSTEM + (self.PLAN_RULES if rules else "")}, {"role": "user", "content": brief},
                *prior,
                {"role": "user", "content": "Keep these sources, laws and media exactly:\n" + json.dumps(nodes)
                 + "\nNow choose the wiring: for every input port listed in the schema, the output port that should drive it,"
                   " so that the brief's causal story holds."}]
        retries = 2 if getattr(self, "typed_cycle", False) else 0
        for attempt in range(retries + 1):
            schema2 = {"type": "object", "additionalProperties": False, "properties": props, "required": list(ins)}
            body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens, "messages": msgs,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "wiring", "schema": schema2, "strict": True}}}
            data = self._post("/chat/completions", body)
            self.calls += 1
            u = data.get("usage") or {}  # stage-2 tokens count too (first run 12-12 missed them; noted in RESULTS)
            self.usage["prompt"] += int(u.get("prompt_tokens", 0))
            self.usage["completion"] += int(u.get("completion_tokens", 0))
            try:
                wiring = json.loads(data["choices"][0]["message"]["content"])
            except Exception as e:  # noqa: BLE001
                self.typed_log.append({"stage": 2, "error": err1[:200], "typed": "wiring not JSON"})
                raise ContractError(f"typed wiring not JSON: {e}") from e
            plan2 = dict(nodes, routes=[[src, dst] for dst, src in wiring.items()])
            try:
                world.execute(compile_plan(plan2, duration_s=0.5))
                break
            except (ContractError, KeyError, ValueError, TypeError) as e:
                banned = _cycle_choices(wiring) if (attempt < retries and "cycle" in str(e)) else {}
                if not banned:
                    self.typed_log.append({"stage": 2, "error": err1[:200], "attempts": attempt + 1,
                                           "typed": f"still invalid: {type(e).__name__}: {str(e)[:150]}"})
                    raise ContractError(f"typed wiring failed: {e}") from e
                # Tc: remove exactly the choices that closed a cycle from those inputs' types, then decode again
                for i, src in banned.items():
                    keep = [o for o in props[i]["enum"] if o != src]
                    props[i] = {"enum": keep or props[i]["enum"]}
        self.typed_log.append({"stage": 2, "error": err1[:200], "typed": "fixed", "attempts": attempt + 1})
        return plan2

    def plan_cps(self, brief: str, *, rules: bool = False, schema: bool = True) -> dict:
        """Condition C: the compact plan surface (genesis.compact) under a GBNF grammar, lowered to the same plan_v2
        and judged by the unchanged IR gate. Same information as condition D, fewer tokens."""
        from . import compact
        msgs = [{"role": "system", "content": compact.system_cps() + (self.PLAN_RULES if rules else "")},
                {"role": "user", "content": brief}]
        extra = {"grammar": compact.gbnf()} if schema else {}
        text = self.chat(msgs, max_tokens=self.max_tokens, temperature=self.temperature, extra=extra)
        self._last_text = text
        self.cps_log = getattr(self, "cps_log", [])
        try:
            plan = compact.from_compact(text)
            compile_plan(plan)
        except ContractError as e:
            self.cps_log.append({"ok": False, "error": str(e)[:200]})
            raise
        self.cps_log.append({"ok": True})
        return plan

    def planner(self, *, rules: bool = False, repair: int = 0, schema: bool = True, typed: bool = False, cps: bool = False):
        if cps:
            return lambda brief: self.plan_cps(brief, rules=rules, schema=schema)
        if typed:
            return lambda brief: self.plan_typed(brief, rules=rules, schema=schema)
        if not repair:
            return lambda brief: self.infer({"task": "plan_v2", "brief": brief}, rules=rules, schema=schema)["plan"]

        def plan_with_repair(brief: str) -> dict:
            from . import world
            msgs = [{"role": "system", "content": SYSTEM + (self.PLAN_RULES if rules else "")}, {"role": "user", "content": brief}]
            self.repair_log.append({"attempts": 0, "errors": []})
            for attempt in range(repair + 1):
                self.repair_log[-1]["attempts"] = attempt + 1
                try:
                    plan = self.infer({"task": "plan_v2", "brief": brief}, schema=schema, messages=msgs)["plan"]
                    world.execute(compile_plan(plan, duration_s=0.5))  # dry run: catches runtime wiring errors
                    return plan
                except (ContractError, KeyError, ValueError, TypeError) as e:
                    err = f"{type(e).__name__}: {e}"
                    self.repair_log[-1]["errors"].append(err[:300])
                    if attempt == repair:
                        raise ContractError(f"after {repair} repairs: {err}") from e
                    msgs = msgs + [{"role": "assistant", "content": getattr(self, "_last_text", "")[:6000]},
                                   {"role": "user", "content": f"That plan failed: {err[:500]}. Return a corrected complete plan_v2 JSON."}]
        return plan_with_repair

    # transport ----------------------------------------------------------------
    def _post(self, path, body):
        if self.chat_template_kwargs and path.endswith("/chat/completions"):
            body = dict(body, chat_template_kwargs=self.chat_template_kwargs)
        lora = os.environ.get("RENAT_LORA")
        if lora and path.endswith("/chat/completions"):  # adapter routing: llama-server per-request LoRA scales
            body = dict(body, lora=[{"id": int(i), "scale": float(s)} for i, s in (x.split(":") for x in lora.split(","))])
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        return self._send(req)

    def _get(self, path):
        return self._send(urllib.request.Request(self.base_url + path))

    def _send(self, req):
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError) as e:
            raise ContractError(f"backend unreachable: {e}") from e


def manifest_template(which: str) -> ModelManifest:
    """Pinned-field templates; weights hash/revision MUST be filled from the actual download before use."""
    if which == "nemotron-bolt-74b":
        return ModelManifest("ext-nemotron-3.5-bolt-74b-a9b", "external", "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@<revision>",
                             "hybrid Mamba-Transformer MoE 74B/A9B", "model-bundled", "OpenMDW-1.1", None, "llama.cpp",
                             "native 2-bit 24GB build", ["text", "image", "video"], {"vram_gb": 24, "ram_gb": 64},
                             notes="revision + per-file sha256 must be pinned at download; license file captured")
    if which == "qwen3.8-27b":
        return ModelManifest("ext-qwen3.8-27b", "external", "Qwen/Qwen3.8-27B@<revision>", "dense VL 27B", "model-bundled",
                             "Apache-2.0", None, "llama.cpp", "Q4_K_M GGUF", ["text", "image"], {"vram_gb": 20, "ram_gb": 32},
                             notes="use the official Qwen org repo only; third-party GGUF must be hash-matched or self-converted")
    raise ContractError(f"unknown template {which}")
