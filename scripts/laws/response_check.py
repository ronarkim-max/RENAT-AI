"""Offline development counterexamples. No E1 data, training or call to the final scorer."""
import hashlib
import json
import numpy as np
from scipy.stats import qmc

from genesis import compose, invent, law_task


def equation(i, expr):
    return ("sub", ("mul", ("c", 1.), ("tanh", expr)), ("mul", ("c", .4), ("var", i)))


def parent(hidden, frequency):
    return dict(n=2, scale=1., out=(("sin", ("mul", ("c", frequency), ("var", 0))) if frequency else ("var", 0)),
                f=[equation(0, ("u",)), equation(1, hidden)])


def fingerprint(law, points):
    """Functional probes of vector field and readout, no simulated trajectory."""
    slow = np.array([[law["scale"]*invent.ev(f, x[:2], x[2]) for f in law["f"]]
                     + [invent.ev(law["out"], x[:2], x[2])] for x in points])
    fast = compose.response_features(law, points)
    np.testing.assert_allclose(fast, slow, rtol=1e-12, atol=1e-12)
    return fast


def inspect(law):
    err = law_task.check_grammar(compose.to_json(law))
    if err:
        raise ValueError(err)
    result = invent.diagnose(law)
    traces = invent._sim_all(law, np.arange(invent.N)*invent.DT)
    result["traces"] = {k: hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()
                        for k, v in traces.items() if v is not None}
    if result["accept"]:
        result["classes"] = law_task.categories(result["desc"])
    return result


def run(frequency=6.):
    points = qmc.Sobol(d=3, scramble=True, rng=np.random.default_rng(1217)).random_base2(3)
    points[:, :2] = 2*points[:, :2]-1
    B = parent(("u",), frequency)
    B["f"][0] = equation(0, ("var", 1))
    report = {"partner": inspect(B), "examples": []}
    u = ("u",)
    variants = [(x, ("neg", x)) for x in (u, ("sin", u), ("sq", u))]
    if frequency:
        # Exploratory challenge: indistinguishable at u = 0, .5 and 1.
        bend = ("mul", ("mul", u, ("sub", u, ("c", .5))), ("sub", u, ("c", 1.)))
        for gain in (4., 12., 32.):
            z = ("mul", ("c", gain), bend)
            variants.append((("add", u, z), ("sub", u, z)))
    for expr, other in variants:
        parents = [parent(expr, frequency), parent(other, frequency)]
        children = [compose.compose(compose.Parts([A, B], np.zeros((2, 9))), 0, 1, 1, 0, 1, 0)
                    for A in parents]
        a, b = map(inspect, parents)
        c, d = map(inspect, children)
        valid = all(r["accept"] for r in (a, b, c, d, report["partner"]))
        collision = (valid and a["traces"] == b["traces"] and a["desc"] == b["desc"]
                     and c["classes"] != d["classes"])
        def distance(fn):
            return float(np.linalg.norm(fn(children[0]) - fn(children[1])))
        # A stronger, cheap baseline discovered after the first challenge.
        off_grid = distance(lambda L: fingerprint(L, [[0., 0., .25]]))
        report["examples"].append(dict(expr=expr, other=other, quarter_distance=off_grid, parents=[a,b], children=[c,d], collision=collision,
            linear_distance=distance(compose.linear), probe_distance=distance(lambda L: fingerprint(L, points)),
            one_probe_distance=distance(lambda L: fingerprint(L, [[0.,0.,.5]]))))
    return report


if __name__ == "__main__":
    invent._RUST = False  # make the audited fallback and replay hashes explicit
    print(json.dumps({"initial": run(0.), "follow_up": run()}, indent=1, allow_nan=False))
