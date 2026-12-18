"""Regression for the LCE export of laws using frac/sign (pre-existing NameError, fixed 12-18)."""
import math
import random

from genesis import invent


def _law(op):
    return {"n": 2, "scale": 2.0, "out": ("var", 1),
            "f": [("sub", ("mul", ("c", 2.0), ("tanh", (op, ("add", ("var", 1), ("u",))))), ("mul", ("c", 1.1), ("var", 0))),
                  ("sub", ("mul", ("c", 1.5), ("tanh", ("var", 0))), ("mul", ("c", 0.9), ("var", 1)))]}


def _run_export(law, us):
    ns = {}
    exec(invent.lce_module_source(law, "t"), ns)
    m = ns["Law"](); return [m.step(u) for u in us]


def _run_ref(law, us):
    s = [0.1 + 0.01 * i for i in range(law["n"])]; out = []
    for u in us:
        d = [float(invent.ev(f, s, u)) for f in law["f"]]
        s = [s[i] + 0.01 * law["scale"] * d[i] for i in range(law["n"])]
        out.append(float(invent.ev(law["out"], s, u)))
    return out


def test_frac_sign_export_runs_and_matches():
    r = random.Random(0); us = [r.uniform(-1, 1) for _ in range(300)]
    for op in ("frac", "sign"):
        a, b = _run_export(_law(op), us), _run_ref(_law(op), us)
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-9, op
