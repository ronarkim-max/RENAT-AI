"""TC-01 library learning for law invention (DreamCoder-style abstraction phase).

Mine recurring sub-structures from laws that the oracle already accepted, turn them into new generative primitives
(patterns with holes), and let the generator use them. The question is whether the invention process itself improves:
does search with a learned library reach more behaviour cells, or more novel laws, at the same evaluation budget on
seeds it never mined from? This changes the generation rules rather than recombining a fixed set.

Pattern = a subtree of an accepted expression where every constant and every variable index becomes a hole.
Score = (number of distinct laws containing it) x (size - 1): a compression gain in the MDL sense.
Instantiation fills holes with a random state variable or constant, so the pattern stays inside the closed grammar
(the simulator, the grammar check and the bounded form are unchanged).
"""
from __future__ import annotations

import collections
import json
import random

from . import invent

HOLE_C, HOLE_V = ("?c",), ("?v",)


def _tup(x):
    return tuple(_tup(i) if isinstance(i, list) else i for i in x) if isinstance(x, (list, tuple)) else x


def abstract(e):
    t = e[0]
    if t == "c":
        return HOLE_C
    if t == "var":
        return HOLE_V
    if t == "u":
        return e
    return (t, *[abstract(x) for x in e[1:]])


def psize(p) -> int:
    return 1 + sum(psize(x) for x in p[1:] if isinstance(x, tuple))


def subtrees(e):
    yield e
    if e[0] not in ("c", "var", "u"):
        for x in e[1:]:
            yield from subtrees(x)


def law_exprs(law):
    """Freely generated expressions of a bounded law: the tanh arguments and the output map."""
    out = [f[1][2][1] for f in law["f"]]  # ("sub", ("mul", c, ("tanh", E)), ...)
    return out + [law["out"]]


def mine(laws: list[dict], k: int = 8, min_size: int = 3, max_size: int = 7) -> list[dict]:
    cnt: collections.Counter = collections.Counter()
    for law in laws:
        seen = set()
        for e in law_exprs(law):
            for s in subtrees(e):
                p = abstract(s)
                if min_size <= psize(p) <= max_size:
                    seen.add(p)
        cnt.update(seen)
    scored = sorted(((n * (psize(p) - 1), n, p) for p, n in cnt.items()), key=lambda x: (-x[0], json.dumps(x[2])))
    lib, kept = [], []
    for score, n, p in scored:
        if any(_contains(q, p) or _contains(p, q) for q in kept):  # avoid near-duplicates (one inside another)
            continue
        kept.append(p)
        lib.append({"pattern": p, "laws": n, "size": psize(p), "score": score})
        if len(lib) == k:
            break
    return lib


def _contains(big, small) -> bool:
    return any(s == small for s in subtrees(big)) if isinstance(big, tuple) and big and big[0] not in (HOLE_C[0], HOLE_V[0]) else big == small


def instantiate(p, rng: random.Random, nvars: int):
    if p == HOLE_C:
        return ("c", round(rng.uniform(-2, 2), 2))
    if p == HOLE_V:
        return ("var", rng.randrange(nvars))
    if p[0] == "u":
        return p
    return (p[0], *[instantiate(x, rng, nvars) for x in p[1:]])


class use_library:
    """Context manager: while active, invent.rand_expr draws a library pattern with probability p at inner nodes."""

    def __init__(self, lib: list[dict], p: float = 0.25):
        self.lib, self.p = [x["pattern"] for x in lib], p
        self._orig = None

    def __enter__(self):
        orig = self._orig = invent.rand_expr
        lib, p = self.lib, self.p

        def rand_expr(rng, nvars, depth=3):
            if lib and depth > 0 and rng.random() < p:
                return instantiate(rng.choice(lib), rng, nvars)
            return orig(rng, nvars, depth)
        invent.rand_expr = rand_expr
        return self

    def __exit__(self, *a):
        invent.rand_expr = self._orig


def laws_from_rows(path: str) -> list[dict]:
    laws = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            L = json.loads(json.loads(line)["messages"][-1]["content"])
            laws.append({"n": L["n"], "f": [_tup(f) for f in L["f"]], "out": _tup(L["out"]), "scale": L["scale"]})
    return laws
