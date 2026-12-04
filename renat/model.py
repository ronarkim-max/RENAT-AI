"""Swappable model backends. The rest of RENAT talks only to `Backend.chat`.

- HFBackend: local transformers weights, optional RENAT LoRA adapter (RENAT AI 0.1).
- OllamaBackend: a model served by a local Ollama (e.g. a merged RENAT GGUF).
Model identity is always reported, so external weights are never shown as RENAT's own.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request


class Backend:
    name = "abstract"

    def chat(self, batch_messages, max_new_tokens=200):
        raise NotImplementedError

    def identity(self) -> dict:
        return {"backend": self.name}


class HFBackend(Backend):
    name = "hf"

    def __init__(self, base_path, adapter_path=None, threads=None, dtype="float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.base_path, self.adapter_path = base_path, adapter_path
        self.tok = AutoTokenizer.from_pretrained(base_path)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(base_path, dtype=getattr(torch, dtype))
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def identity(self):
        return {"backend": self.name, "base": os.path.basename(self.base_path.rstrip("/")),
                "adapter": self.adapter_path, "renat_weights": bool(self.adapter_path)}

    def encode(self, msgs, add_generation_prompt=True):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            enable_thinking=False)

    def chat(self, batch_messages, max_new_tokens=200):
        texts = [self.encode(m) for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True)
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        res = [self.tok.decode(g, skip_special_tokens=True) for g in gen]
        meta = {"wall_s": time.time() - t0, "prompt_tokens": int(enc["attention_mask"].sum()),
                "new_tokens": int((gen != self.tok.pad_token_id).sum())}
        return res, meta


    def sample(self, msgs, n=4, max_new_tokens=200, temperature=0.7, top_p=0.95, seed=0):
        """n sampled answers for one prompt (shared prefix, one generate call)."""
        self.torch.manual_seed(seed)
        enc = self.tok([self.encode(msgs)], return_tensors="pt")
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                      top_p=top_p, num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True) for g in gen], {"wall_s": time.time() - t0}


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(self, model, host="http://127.0.0.1:11434"):
        self.model, self.host = model, host

    def identity(self):
        return {"backend": self.name, "model": self.model,
                "renat_weights": self.model.startswith("renat")}

    def chat(self, batch_messages, max_new_tokens=200):
        res = []
        t0 = time.time()
        for msgs in batch_messages:
            body = json.dumps({"model": self.model, "messages": msgs, "stream": False, "think": False,
                               "options": {"temperature": 0, "num_predict": max_new_tokens}}).encode()
            req = urllib.request.Request(self.host + "/api/chat", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                res.append(json.loads(r.read())["message"]["content"])
        return res, {"wall_s": time.time() - t0}


def from_spec(spec: str) -> Backend:
    """'hf:<base>[+<adapter>]' or 'ollama:<model>'."""
    kind, _, rest = spec.partition(":")
    if kind == "hf":
        base, _, adapter = rest.partition("+")
        return HFBackend(base, adapter or None)
    if kind == "ollama":
        return OllamaBackend(rest)
    raise ValueError(spec)
