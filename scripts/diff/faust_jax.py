"""Faust -> JAX (Flax linen) via DawDreamer's libfaust (Faust 2.85, `-lang jax`). Used by DIFF-1 reverse design.
Runs only in the isolated venv /home/claude/venv-diff (dawdreamer GPL-3.0 used locally for research, not distributed)."""
import importlib.util
import tempfile

import jax
import jax.numpy as jnp


def compile_dsp(dsp: str, name="DSP"):
    from dawdreamer.faust import createLibContext, destroyLibContext
    from dawdreamer.faust.box import boxFromDSP, boxToSource
    createLibContext()
    try:
        src = boxToSource(boxFromDSP(dsp), "jax", name, ["-a", "jax/minimal.py"])
    finally:
        destroyLibContext()
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False); f.write(src); f.close()
    spec = importlib.util.spec_from_file_location(name, f.name); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return getattr(mod, name)


class Program:
    def __init__(self, dsp, sr=16000, dur=0.5):
        self.cls = compile_dsp(dsp)
        self.sr, self.T = sr, int(sr * dur)
        self.model = self.cls(sample_rate=sr)
        x = jnp.zeros((self.model.getNumInputs(), self.T))
        self.x = x
        self.vars = self.model.init({"params": jax.random.PRNGKey(0)}, x, self.T)
        self.key = {k.split("/")[-1]: k for k in self.vars["params"] if k.startswith("_")}  # "cut" -> "_dawdreamer/cut"
        self.names = sorted(self.key)
        import json as _j
        js = self.model.getJSON(); ui = (js if isinstance(js, dict) else _j.loads(js))["ui"]
        self.rng = {}

        def walk(items):
            for it in items:
                if "items" in it:
                    walk(it["items"])
                elif it.get("type") in ("hslider", "vslider", "nentry"):
                    self.rng[it["shortname"]] = (float(it["min"]), float(it["max"]))
        walk(ui)

    def norm(self, k, v):
        """physical value -> the Flax parameter's normalised [-1, 1] (linear sliders)"""
        lo, hi = self.rng[k]
        return 2.0 * (v - lo) / (hi - lo) - 1.0

    def phys(self, k, u):
        lo, hi = self.rng[k]
        return lo + (u + 1.0) * 0.5 * (hi - lo)

    def render(self, params: dict):
        p = dict(self.vars["params"])
        for k, v in params.items():
            p[self.key[k]] = self.norm(k, v)
        return self.model.apply({"params": p}, self.x, self.T)
