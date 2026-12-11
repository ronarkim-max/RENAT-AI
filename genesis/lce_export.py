"""Export an invented law (genesis.invent) as an LCE-01 module directory that Renat Table V2 can admit and run.

module.py  — stateful block step (init/step/reset/snapshot/restore/health/dispose), generated from the expression
             tree of a closed grammar (no free-form code);
module.json — manifest (ports u -> y at control rate, numpy dependency, no permissions), hash per LCE-01;
fixture.json — expected outputs computed by the reference interpreter (genesis.invent.simulate), so the module is
             checked against the interpreter in the conformance run (sandboxed).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import invent
from .modules import manifest_hash
from .util import sha256_file


def _module_py(law: dict, cls: str) -> str:
    fs = ",\n                ".join(invent.to_py(f) for f in law["f"])
    out = invent.to_py(law["out"])
    n = law["n"]
    return f'''"""Invented law (genesis.invent): s' = s + dt*{law["scale"]}*f(s,u), y = g(s). Generated from a closed grammar."""
import math

import numpy as np


def _frac(x):
    return x - math.floor(x)


def _sign(x):
    return 0.0 if x == 0 else math.copysign(1.0, x)


class {cls}:
    def init(self, params, seed):
        # speed: time multiplier (12-11, from listening: a law's own pace can be wrong for a piece)
        self.speed = float((params or {{}}).get("speed", 1.0))
        self.s = [0.1 + 0.01 * i for i in range({n})]
        return {{"ready": True}}

    def step(self, inputs, n, rate_hz):
        if rate_hz <= 0:
            raise ValueError("rate_hz required")
        dt = 1.0 / rate_hz  # at the 100 Hz design rate this is the interpreter's dt = 0.01
        uu = inputs.get("u", np.zeros(n))
        if len(uu) != n:
            raise ValueError("u block length != n")
        y = np.empty(n)
        s = self.s
        for k in range(n):
            u = float(uu[k])
            d = [
                {fs}
            ]
            s = [s[i] + dt * self.speed * {law["scale"]} * d[i] for i in range({n})]
            if not all(math.isfinite(x) and abs(x) <= 1e6 for x in s):
                raise ValueError("state diverged")
            y[k] = {out}
        self.s = s
        return {{"y": y}}

    def reset(self):
        self.s = [0.1 + 0.01 * i for i in range({n})]
        return {{"reset": True}}

    def snapshot(self):
        return {{"s": list(self.s)}}

    def restore(self, state):
        self.s = [float(x) for x in state["s"]]
        return {{"restored": True}}

    def health(self):
        return {{"ok": all(math.isfinite(x) for x in self.s)}}

    def dispose(self):
        return {{"disposed": True}}
'''


def export(law: dict, out_dir: str | Path, name: str, meta: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cls = "InventedLaw"
    (out / "module.py").write_text(_module_py(law, cls), "utf-8")
    t = np.arange(invent.N) * invent.DT
    cases = []
    for dn in ("ramp", "sine"):
        u = invent.DRIVES[dn](t)
        y = invent.simulate(law, u)
        if y is None:
            raise ValueError("law diverges under reference drive")
        cases.append({"id": f"reference_{dn}", "params": {}, "inputs": {"u": [round(float(x), 9) for x in u]}, "n": invent.N,
                      "rate_hz": 100, "expect": {"y": [{"check": "finite"}, {"check": "final_approx", "value": float(y[-1]), "atol": 1e-6}]}})
    fixture = {"id": f"invented.{name}", "description": "Interpreter reference: final value under ramp and sine drives.", "cases": cases}
    (out / "fixture.json").write_text(json.dumps(fixture, indent=1), "utf-8")
    port = lambda pid, d, opt=False: {"id": pid, "direction": d, "type": "signal", "unit": "1", "time_domain": "control",  # noqa: E731
                                      "rate_hz": None, "timestamp": "sample-index", "latency_s": 0, "buffering": "block",
                                      **({"optional": True} if opt else {})}
    man = {"lce": "01-draft.2",
           "module": {"id": name if name.startswith("renat.invented.") else f"renat.invented.{name}", "version": "0.1.0", "hash": "0" * 64, "title": f"Invented law {name}"},
           "source": {"files": [{"path": "module.py", "sha256": sha256_file(out / "module.py")}], "entrypoint": f"module:{cls}",
                      "runtime": "python3", "abi": "renat-module-py/0"},
           "capabilities": ["law.invented", "signal.dynamics"], "project_revision": None,
           "dependencies": {"lock": [{"name": "numpy", "version": ">=1.26", "platform": "any", "sha256": None, "license": "BSD-3-Clause"}]},
           "rights": {"license": "repository license", "author": "RENAT AI Genesis (law-invention search)",
                      "provenance": json.dumps(meta or {}, sort_keys=True)[:400], "trust": "first-party"},
           "permissions": {"network": False, "filesystem": "none", "subprocess": False, "devices": []},
           "resources": {"cpu_s": 10, "mem_mb": 256, "wall_s": 30}, "side_effects": [],
           "ports": [port("u", "in", True), port("y", "out")],
           "parameters": [{"id": "speed", "type": "number", "default": 1.0, "range": [0.05, 4.0], "unit": "1", "update": "rebuild",
                           "modulatable": False, "smoothing_s": 0}],
           "lifecycle": {"supports": ["init", "step", "reset", "snapshot", "restore", "health", "dispose"],
                         "modes": ["offline", "batch"], "deterministic": True, "seed": "unused", "state_migration": "reset",
                         "state_schema": {"s": "state vector"}},
           "tests": [{"id": "fixture.json", "kind": "fixture"}], "evidence": []}
    man["module"]["hash"] = manifest_hash(man)
    (out / "module.json").write_text(json.dumps(man, indent=1), "utf-8")
    return out
