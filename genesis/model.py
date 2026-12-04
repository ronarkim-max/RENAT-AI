"""Intelligence Core contracts: ModelManifest + ModelBackend, with two G0 backends.

- RuleBackend      : deterministic keyword baseline (no weights) — the control condition.
- TinyPlannerBackend: Genesis self-initialized TinyNet (lineage: self-initialized, no external weights).
External backends (llama.cpp / vLLM for Nemotron, Qwen…) plug into the same Protocol at G1;
none is implemented or claimed here.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from .nn import TinyNet, featurize
from .util import ContractError

LINEAGES = ("external", "renat-derived", "renat-modified-architecture", "self-initialized")
PLAN_LAWS = ("resource_competition", "fixed_budget", "constant_playback")
PLAN_SCHEMA = {"law_kind": PLAN_LAWS, "smoothing_s": (0.0, 0.5)}


@dataclass
class ModelManifest:
    model_id: str
    lineage: str
    upstream: str | None          # upstream repo/revision, None for self-initialized
    architecture: str
    tokenizer: str
    license: str
    weights_sha256: str | None
    runtime: str
    precision: str
    modality: list[str]
    resource_envelope: dict
    parent: str | None = None
    data_manifest: str | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.lineage not in LINEAGES:
            raise ContractError(f"lineage must be one of {LINEAGES}")
        if self.lineage == "external" and not self.upstream:
            raise ContractError("external model needs pinned upstream revision")
        if self.lineage == "self-initialized" and self.upstream:
            raise ContractError("self-initialized model must not declare external upstream weights")
        if not self.license or self.license.lower() in ("unknown", "?"):
            raise ContractError("license must be confirmed")
        if self.weights_sha256 is None and self.lineage != "external":
            raise ContractError("RENAT weights must be hashed")

    def to_dict(self) -> dict:
        return asdict(self)


class ModelBackend(Protocol):
    manifest: ModelManifest

    def capabilities(self) -> dict: ...
    def load(self) -> None: ...
    def infer(self, request: dict) -> dict: ...
    def cancel(self) -> None: ...
    def unload(self) -> None: ...
    def health(self) -> dict: ...


def validate_plan(plan: dict) -> dict:
    """Structured-output gate: model output must pass schema before reaching the executor."""
    if set(plan) != set(PLAN_SCHEMA):
        raise ContractError(f"plan keys must be {sorted(PLAN_SCHEMA)}")
    if plan["law_kind"] not in PLAN_LAWS:
        raise ContractError("plan.law_kind invalid")
    lo, hi = PLAN_SCHEMA["smoothing_s"]
    s = float(plan["smoothing_s"])
    if not (lo <= s <= hi) or not np.isfinite(s):
        raise ContractError("plan.smoothing_s out of range")
    return {"law_kind": plan["law_kind"], "smoothing_s": round(s, 3)}


class _Base:
    def __init__(self):
        self.loaded = False
        self.cancelled = False
        self.calls = 0
        self.latency_ms: list[float] = []

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def cancel(self):
        self.cancelled = True

    def health(self):
        lat = sorted(self.latency_ms)
        p95 = lat[int(0.95 * (len(lat) - 1))] if lat else None
        return {"loaded": self.loaded, "calls": self.calls, "p95_ms": p95}

    def infer(self, request: dict) -> dict:
        if not self.loaded:
            raise ContractError("backend not loaded")
        if self.cancelled:
            self.cancelled = False
            return {"status": "cancelled"}
        if request.get("task") != "plan_rai":
            raise ContractError(f"unsupported task {request.get('task')!r}")
        t0 = time.perf_counter()
        plan = validate_plan(self._plan(request["intent"]))
        self.latency_ms.append((time.perf_counter() - t0) * 1000)
        self.calls += 1
        return {"status": "ok", "plan": plan}


class RuleBackend(_Base):
    """Keyword baseline. Intentionally simple — the bar the learned model must beat."""

    manifest = ModelManifest("renat-rule-baseline-0", "self-initialized", None, "keyword-rules", "none",
                             "self-generated", "n/a-no-weights", "python", "n/a", ["text"],
                             {"ram_mb": 1}, notes="control condition, no weights")

    def capabilities(self):
        return {"tasks": ["plan_rai"], "modalities": ["text"], "trainable": False}

    def _plan(self, intent):
        s = intent.lower()
        if any(w in s for w in ("경쟁", "compete")):
            kind = "resource_competition"
        elif any(w in s for w in ("독립", "separate")):
            kind = "fixed_budget"
        else:
            kind = "constant_playback"
        smooth = 0.0 if any(w in s for w in ("급격", "sudden")) else 0.15
        return {"law_kind": kind, "smoothing_s": smooth}


class TinyPlannerBackend(_Base):
    def __init__(self, net: TinyNet, manifest: ModelManifest):
        super().__init__()
        manifest.validate()
        self.net, self.manifest = net, manifest

    def capabilities(self):
        return {"tasks": ["plan_rai"], "modalities": ["text"], "trainable": True,
                "arch": self.net.cfg["arch"]}

    def _plan(self, intent):
        cls, reg = self.net.predict(featurize(intent)[None, :])
        return {"law_kind": PLAN_LAWS[int(cls[0])], "smoothing_s": float(np.clip(reg[0, 0], 0.0, 0.5))}
