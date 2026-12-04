"""RENAT core: one intelligence, many surfaces (chat app, HTTP API, CLI, SDK,
Renat Table adapter). Memory and works live on disk, outside any model, so a
model can be swapped or rolled back without losing the conversation or the work.

    from renat.core import Renat
    r = Renat.open("~/.renat", "hf:/path/Qwen3-0.6B+/path/adapter")
    r.plan("10초짜리 ... 브리프")      # -> plan + simulation verdict
    r.render(work_id)                   # -> wav/mp4 + measured report
    r.chat(conv_id, "자유 대화")
"""
from __future__ import annotations

import json
import os
import time
import uuid

from .bench import parse_plan
from .principles import CARDS, simulate
from .prompt import SYSTEM, cards_block

CUES = {
    "allocation": "나눠 독차지 뺏 양보 예산 몫 자리 시장 승자 한정",
    "kuramoto": "박자 리듬 맞 어긋 동기 같이 깜빡 시계 맞물",
    "lotka_volterra": "쫓 쫓기 번갈 포식 먹이 사냥 순환 굶 여우 토끼",
    "sir": "번지 퍼지 옮 전염 소문 불씨 꺼지 사그라",
    "damped": "떨림 출렁 여운 흔들 멈추 가라앉 튕 종",
    "decay": "반으로 절반 반감 반토막 줄어 옅어 희미",
    "diffusion": "스며 번지 퍼지 잉크 배어 가운데 고여 머무",
    "hysteresis": "기억 지나온 켜지면 꺼지 올라갈 내려올 이력 과거",
}


def retrieve_cards(text: str, k: int = 3):
    def grams(s):
        s = s.replace(" ", "")
        return {s[i:i + 2] for i in range(len(s) - 1)}
    g = grams(text)
    scored = []
    for cid, c in CARDS.items():
        cg = grams(CUES[cid] + c["text_ko"])
        scored.append((len(g & cg), cid))
    scored.sort(reverse=True)
    return [cid for _, cid in scored[:k]]


class Store:
    def __init__(self, root):
        self.root = os.path.expanduser(root)
        for d in ("conversations", "works"):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)

    def append(self, conv_id, rec):
        rec = {"t": time.time(), **rec}
        with open(os.path.join(self.root, "conversations", f"{conv_id}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def history(self, conv_id):
        p = os.path.join(self.root, "conversations", f"{conv_id}.jsonl")
        return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

    def conversations(self):
        d = os.path.join(self.root, "conversations")
        return sorted((f[:-6] for f in os.listdir(d) if f.endswith(".jsonl")),
                      key=lambda c: -os.path.getmtime(os.path.join(d, c + ".jsonl")))

    def save_work(self, work):
        d = os.path.join(self.root, "works", work["work_id"])
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, "work.json.tmp")
        json.dump(work, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(d, "work.json"))  # atomic: a crash never leaves half a work
        return d

    def load_work(self, work_id):
        return json.load(open(os.path.join(self.root, "works", work_id, "work.json"), encoding="utf-8"))

    def works(self):
        d = os.path.join(self.root, "works")
        out = []
        for w in os.listdir(d):
            p = os.path.join(d, w, "work.json")
            if os.path.exists(p):
                out.append(json.load(open(p, encoding="utf-8")))
        return sorted(out, key=lambda w: -w["created"])


def default_cond(pid, plan_cond=None):
    base = {"kuramoto": {"w": 1.0}, "lotka_volterra": {"g": 0.6, "d": 0.8}, "sir": {"gamma": 0.5},
            "damped": {"f": 1.0}, "decay": {"target_half_life": 2.0}}.get(pid, {})
    return {**base, **(plan_cond or {})}


class Renat:
    def __init__(self, store: Store, backend):
        self.store, self.backend = store, backend

    @classmethod
    def open(cls, root="~/.renat", spec=None):
        from .model import from_spec
        return cls(Store(root), from_spec(spec) if spec else None)

    def identity(self):
        ident = self.backend.identity() if self.backend else {"backend": None}
        return {"name": "RENAT AI", "version": "0.1", **ident}

    # ---- creative planning (the trained skill)
    def plan(self, brief, duration=None, cond=None, conv_id=None, cards=None):
        brief = brief.strip().removeprefix("/plan").strip()
        cond = {**_cond_from(brief), **(cond or {})}
        cards = cards or retrieve_cards(brief)
        user = f"{cards_block(cards)}\n\n브리프: {brief}"
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        outs, meta = self.backend.chat([msgs], max_new_tokens=200)
        raw = outs[0]
        plan = parse_plan(raw)
        verdict = {"parsed": plan is not None}
        dur = duration or _duration_from(brief) or 10.0
        if plan and plan.get("principle") in CARDS and isinstance(plan.get("params"), dict):
            c = default_cond(plan["principle"], cond)
            try:
                obs, m, _ = simulate(plan["principle"], plan["params"], c, dur)
                verdict.update({"observed_regime": obs, "requested_regime": plan.get("regime"),
                                "regime_holds": obs == plan.get("regime"), "sim": m, "cond": c})
            except Exception as e:  # report, never hide
                verdict["error"] = repr(e)
        work = {"work_id": uuid.uuid4().hex[:12], "created": time.time(), "brief": brief, "cards": cards,
                "plan": plan, "raw": raw, "verdict": verdict, "duration": dur, "model": self.identity(),
                "renders": []}
        self.store.save_work(work)
        if conv_id:
            self.store.append(conv_id, {"role": "user", "content": brief, "kind": "brief"})
            self.store.append(conv_id, {"role": "assistant", "content": raw, "kind": "plan", "work_id": work["work_id"]})
        return work

    def render(self, work_id, seed=1):
        from .render import render
        w = self.store.load_work(work_id)
        if not w["plan"] or w["plan"].get("principle") not in CARDS:
            raise ValueError("work has no renderable plan")
        d = os.path.join(self.store.root, "works", work_id)
        _, rep = render(w["plan"], w["verdict"].get("cond", {}), w["duration"], d, seed=seed, name=f"render-s{seed}")
        w["renders"].append(rep)
        self.store.save_work(w)
        return rep

    # ---- conversation with memory
    def chat(self, conv_id, text, max_new_tokens=300):
        if _looks_like_brief(text):
            w = self.plan(text, conv_id=conv_id)
            return {"kind": "plan", "work": w}
        hist = self.store.history(conv_id)[-12:]
        recent = self.store.works()[:3]
        mem = "; ".join(f"[{w['work_id']}] {w['brief'][:40]}" for w in recent)
        sys_msg = ("너는 RENAT AI다. 다매체 창작과 연구를 돕는다. 모르는 것은 모른다고 말하고, 실행하지 않은 결과를 실행한 것처럼 말하지 않는다."
                   + (f" 최근 작품: {mem}" if mem else ""))
        msgs = [{"role": "system", "content": sys_msg}] + \
               [{"role": h["role"], "content": h["content"]} for h in hist if h["role"] in ("user", "assistant")] + \
               [{"role": "user", "content": text}]
        outs, _ = self.backend.chat([msgs], max_new_tokens=max_new_tokens)
        self.store.append(conv_id, {"role": "user", "content": text})
        self.store.append(conv_id, {"role": "assistant", "content": outs[0], "model": self.identity()})
        return {"kind": "chat", "content": outs[0]}


def _duration_from(text):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*초짜리", text)
    return float(m.group(1)) if m else None


def _cond_from(text):
    import re
    c = {}
    for key, pat in (("w", r"w\s*=\s*±?\s*([\d.]+)"), ("g", r"g\s*=\s*([\d.]+)"), ("d", r"\bd\s*=\s*([\d.]+)"),
                     ("gamma", r"gamma\s*=\s*([\d.]+)"), ("f", r"f\s*=\s*([\d.]+)\s*Hz"),
                     ("target_half_life", r"([\d.]+)\s*초(?:마다| 지날 때마다|에 한 번씩)")):
        m = re.search(pat, text)
        if m:
            c[key] = float(m.group(1))
    return c


def _looks_like_brief(text):
    return text.strip().startswith("/plan") or "초짜리" in text
