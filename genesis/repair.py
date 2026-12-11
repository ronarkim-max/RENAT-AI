"""Execution-experience learning for the law task (FC-02 x TC-01, 12-11 directive):
task -> proposal -> execute (oracle) -> observe -> diagnose -> repair -> re-execute -> verify -> experience -> data.

The repair is NOT a hand-written fix per failure type: for a failed law, many candidate edits are tried in the
environment (the same simulator and oracle as invent.evaluate) and the ones that actually reach acceptance — and
match the task's behaviour target best, with the smallest edit — are kept. Multi-step repairs advance the oracle
stage one verified step at a time. Every step is recorded with its observation, so the data can be cut into
final-answer rows, failure->repair rows and multi-step trajectory rows over the same episodes.
"""
from __future__ import annotations

import json
import random

import numpy as np

from . import invent, law_task

STAGES = ["diverged", "dead", "not_steerable", "passthrough", "no_descriptor", "unstable_long", "accepted"]
RANK = {s: i for i, s in enumerate(STAGES)}
WHY = {"diverged": "the state diverges (non-finite or |s| > 1e6)",
       "dead": "the output settles to a constant (no movement after the transient)",
       "not_steerable": "different control inputs give nearly the same output (steerability below 0.05)",
       "passthrough": "the output is mostly a linear copy of the input (less than 20% of its variance is the law's own dynamics)",
       "no_descriptor": "the behaviour descriptor is not finite",
       "unstable_long": "it grows without bound over a 4x longer run"}


def observe(law: dict, target_desc) -> tuple[dict, str]:
    """Run the law in the environment; return (diagnosis, observation text for the model)."""
    d = invent.diagnose(law)
    if d["accept"]:
        want, got = law_task.categories(target_desc), law_task.categories(np.array(d["desc"]))
        miss = [f"{k}: wanted {want[k]}, got {got[k]}" for k in want if want[k] != got[k]]
        txt = (f"Oracle: accepted (steerability {d['steer']:.2f}). Behaviour vs target: "
               + ("all six categories match." if not miss else f"{6 - len(miss)}/6 match; " + "; ".join(miss) + "."))
    else:
        bits = [f"rejected at '{d['stage']}': {WHY.get(d['stage'], d['stage'])}"]
        if "steer" in d:
            bits.append(f"steerability {d['steer']:.3f}")
        if "passthrough" in d:
            bits.append(f"passthrough {'yes' if d['passthrough'] else 'no'}")
        txt = "Oracle: " + "; ".join(bits) + ". Revise the law (same JSON format)."
    return d, txt


def _subtrees_with_paths(e, path=()):
    yield path, e
    if e[0] not in ("c", "var", "u"):
        for i, x in enumerate(e[1:], 1):
            yield from _subtrees_with_paths(x, path + (i,))


def _replace(e, path, new):
    if not path:
        return new
    i = path[0]
    return tuple(_replace(x, path[1:], new) if j == i else x for j, x in enumerate(e))


def _edit(law: dict, rng: random.Random) -> tuple[dict, str]:
    """One random local edit of a bounded-form law (stays in the bounded v2 grammar)."""
    n = law["n"]
    L = {"n": n, "f": list(law["f"]), "out": law["out"], "scale": law["scale"]}
    k = rng.random()
    if k < 0.15:
        L["scale"] = rng.choice([1.0, 3.0, 10.0, 30.0])
        return L, "scale"
    if k < 0.45:  # an inner expression of some f_i (the tanh argument)
        i = rng.randrange(n)
        inner = L["f"][i][1][2][1]
        paths = list(_subtrees_with_paths(inner))
        p, sub = rng.choice(paths)
        new = invent.rand_expr(rng, n, rng.choice([0, 1, 2]))
        inner = _replace(inner, p, new)
        A, c = L["f"][i][1][1], L["f"][i][2][1]
        L["f"][i] = ("sub", ("mul", A, ("tanh", inner)), ("mul", c, ("var", i)))
        return L, f"f[{i}] inner"
    if k < 0.6:  # gains: amplitude A or damping c of some f_i
        i = rng.randrange(n)
        A, c, inner = L["f"][i][1][1][1], L["f"][i][2][1][1], L["f"][i][1][2][1]
        if rng.random() < 0.5:
            A = round(min(3.0, max(0.5, A * rng.choice([0.5, 0.7, 1.4, 2.0]))), 2)
        else:
            c = round(min(2.0, max(0.2, c * rng.choice([0.5, 0.7, 1.4, 2.0]))), 2)
        L["f"][i] = ("sub", ("mul", ("c", A), ("tanh", inner)), ("mul", ("c", c), ("var", i)))
        return L, f"f[{i}] gains"
    # the output map
    paths = list(_subtrees_with_paths(L["out"]))
    p, sub = rng.choice(paths)
    L["out"] = _replace(L["out"], p, invent.rand_expr(rng, n, rng.choice([0, 1, 2])))
    return L, "out"


def _score(d, target_desc):
    if not d["accept"]:
        return (RANK[d["stage"]], 0.0, 0.0)
    want, got = law_task.categories(target_desc), law_task.categories(np.array(d["desc"]))
    m = sum(want[k] == got[k] for k in want) / 6
    dist = float(np.linalg.norm(np.array(d["desc"]) - np.array(target_desc)))
    return (RANK["accepted"], m, -dist)


def repair_episode(law: dict, target_desc, rng: random.Random, tries: int = 60, max_steps: int = 3) -> dict:
    """Environment-tested repair. Each step: try `tries` random local edits of the current law, keep the best one
    by (oracle stage, target category match, -descriptor distance), but only if it is strictly better than the
    current law. Stops at acceptance with no better edit found, or after max_steps."""
    steps = []
    cur = law
    d0, obs0 = observe(cur, target_desc)
    cur_score = _score(d0, target_desc)
    steps.append({"law": cur, "stage": d0["stage"], "observation": obs0, "score": list(cur_score)})
    for _ in range(max_steps):
        best = None
        for _ in range(tries):
            cand, kind = _edit(cur, rng)
            d = invent.diagnose(cand)
            s = _score(d, target_desc)
            if best is None or s > best[0]:
                best = (s, cand, kind, d)
        if best is None or best[0] <= cur_score:
            break
        cur_score, cur, kind, d = best
        _, obs = observe(cur, target_desc)
        steps.append({"law": cur, "edit": kind, "stage": d["stage"], "observation": obs, "score": list(cur_score)})
        if d["accept"] and cur_score[1] == 1.0:
            break
    return {"steps": steps, "solved": steps[-1]["stage"] == "accepted", "initial_stage": steps[0]["stage"],
            "final_match": steps[-1]["score"][1] if steps[-1]["stage"] == "accepted" else None}


def law_json(L) -> str:
    def js(e):
        return [js(x) for x in e] if isinstance(e, (list, tuple)) else e
    return json.dumps({"n": L["n"], "f": [js(f) for f in L["f"]], "out": js(L["out"]), "scale": L["scale"]}, separators=(",", ":"))
