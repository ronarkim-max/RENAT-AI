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


# --- library-aware abstraction (second round): known patterns become atoms before mining -------------------------

def match(p, e) -> bool:
    if p == HOLE_C:
        return e[0] == "c"
    if p == HOLE_V:
        return e[0] == "var"
    if not isinstance(e, tuple) or p[0] != e[0] or len(p) != len(e):
        return False
    return all(match(a, b) for a, b in zip(p[1:], e[1:]))


def rewrite(e, pats: list) -> tuple:
    """Replace every occurrence of a known pattern by an atom ("@k",) (top-down, largest pattern first)."""
    for k, p in pats:
        if match(p, e):
            return (f"@{k}",)
    if e[0] in ("c", "var", "u"):
        return e
    return (e[0], *[rewrite(x, pats) for x in e[1:]])


def mine_over(laws: list[dict], lib: list[dict], k: int = 8, min_size: int = 3, max_size: int = 7) -> list[dict]:
    """Mine new patterns where known library patterns count as single atoms; returns only patterns that use an atom
    or are new, each with its expansion rule kept as atoms (expanded at instantiation)."""
    pats = sorted(enumerate(x["pattern"] for x in lib), key=lambda kp: -psize(kp[1]))
    known = {x["pattern"] for x in lib}
    rewritten = [{"f": [("sub", ("mul", ("c", 1.0), ("tanh", rewrite(f[1][2][1], pats))), f[2]) for f in law["f"]],
                  "out": rewrite(law["out"], pats), "n": law["n"]} for law in laws]
    cand = mine(rewritten, k=k + len(lib), min_size=min_size, max_size=max_size)
    out = [x for x in cand if x["pattern"] not in known and x["pattern"][0][:1] != "@"][:k]
    return out


def instantiate_with(p, rng: random.Random, nvars: int, lib_patterns: list):
    """Atoms @k refer to lib_patterns[k]; a referenced pattern may itself hold atoms (deeper layers), expanded
    recursively (layers only refer downwards, so this ends)."""
    if isinstance(p, tuple) and p and isinstance(p[0], str) and p[0].startswith("@"):
        return instantiate_with(lib_patterns[int(p[0][1:])], rng, nvars, lib_patterns)
    if p in (HOLE_C, HOLE_V) or p[0] == "u":
        return instantiate(p, rng, nvars)
    return (p[0], *[instantiate_with(x, rng, nvars, lib_patterns) for x in p[1:]])


class use_layered_library(use_library):
    """L0 patterns plus higher-level patterns whose atoms expand to L0 patterns."""

    def __init__(self, l0: list[dict], l1: list[dict], p: float = 0.25, l2: list[dict] | None = None, depth_cap: bool = False):
        super().__init__(l0 + l1 + (l2 or []), p)
        self.depth_cap = depth_cap  # False keeps the recorded L0+L1 runs reproducible (about 9% exceed the T3 grammar depth)
        self.l0 = self.lib  # atoms index the combined list (L0 first, then L1): layers only refer downwards
        self.all = self.lib

    def __enter__(self):
        orig = self._orig = invent.rand_expr
        allp, l0, p, cap = self.all, self.l0, self.p, self.depth_cap

        def rand_expr(rng, nvars, depth=3):
            if allp and depth > 0 and rng.random() < p:
                e = instantiate_with(rng.choice(allp), rng, nvars, l0)
                if not cap or expr_depth(e) <= depth + 3:
                    return e
            return orig(rng, nvars, depth)
        invent.rand_expr = rand_expr
        return self


# --- expression-hole abstractions (anti-unification): new higher-order operators ----------------------------------
HOLE_E = ("?e",)


def antiunify(a, b):
    """Least general generalisation of two expressions: identical parts kept, differing parts become an expression
    hole ?e (leaf constants and variable indices that differ become ?c / ?v)."""
    if a == b:
        return a
    if a[0] == "c" and b[0] == "c":
        return HOLE_C
    if a[0] == "var" and b[0] == "var":
        return HOLE_V
    if a[0] == b[0] and len(a) == len(b) and a[0] not in ("c", "var", "u"):
        return (a[0], *[antiunify(x, y) for x, y in zip(a[1:], b[1:])])
    return HOLE_E


def n_holes_e(p) -> int:
    if p == HOLE_E:
        return 1
    return sum(n_holes_e(x) for x in p[1:] if isinstance(x, tuple)) if p[0] not in ("c", "var", "u", "?c", "?v") else 0


def concrete_size(p) -> int:
    """Nodes that are not holes (what a pattern actually fixes)."""
    if p in (HOLE_E, HOLE_C, HOLE_V):
        return 0
    return 1 + sum(concrete_size(x) for x in p[1:] if isinstance(x, tuple))


def mine_operators(laws: list[dict], k: int = 8, pairs: int = 20000, seed: int = 0, min_fixed: int = 3, max_holes: int = 3) -> list[dict]:
    """Higher-order operators: anti-unify random pairs of accepted sub-expressions; keep generalisations with 1..3
    expression holes that recur; score = recurrence x (fixed nodes - 1)."""
    rng = random.Random(seed)
    subs = [s for law in laws for e in law_exprs(law) for s in subtrees(e) if 4 <= psize(s) <= 14]
    cnt: collections.Counter = collections.Counter()
    for _ in range(pairs):
        a, b = rng.choice(subs), rng.choice(subs)
        g = antiunify(a, b)
        if 1 <= n_holes_e(g) <= max_holes and concrete_size(g) >= min_fixed:
            cnt[g] += 1
    scored = sorted(((n * (concrete_size(p) - 1), n, p) for p, n in cnt.items()), key=lambda x: (-x[0], json.dumps(x[2])))
    out, kept = [], []
    for score, n, p in scored:
        if any(_contains(q, p) or _contains(p, q) for q in kept):
            continue
        kept.append(p)
        out.append({"pattern": p, "pairs": n, "fixed": concrete_size(p), "holes_e": n_holes_e(p), "score": score})
        if len(out) == k:
            break
    return out


def instantiate_ops(p, rng: random.Random, nvars: int, base_rand, lib_patterns: list):
    if p == HOLE_E:
        return base_rand(rng, nvars, 1)
    if isinstance(p, tuple) and p and isinstance(p[0], str) and p[0].startswith("@"):
        return instantiate(lib_patterns[int(p[0][1:])], rng, nvars)
    if p in (HOLE_C, HOLE_V):
        return instantiate(p, rng, nvars)
    if p[0] in ("c", "var", "u"):
        return p
    return (p[0], *[instantiate_ops(x, rng, nvars, base_rand, lib_patterns) for x in p[1:]])


def expr_depth(e) -> int:
    return 1 + max([expr_depth(x) for x in e[1:] if isinstance(x, tuple)] or [0])


class use_operator_library(use_library):
    """L0 + L1 patterns plus higher-order operators whose expression holes are filled by (recursive) generation."""

    def __init__(self, l0: list[dict], l1: list[dict], ops: list[dict], p: float = 0.25):
        super().__init__(l0 + l1 + ops, p)
        self.l0 = [x["pattern"] for x in l0]

    def __enter__(self):
        orig = self._orig = invent.rand_expr
        allp, l0, p = self.lib, self.l0, self.p

        def rand_expr(rng, nvars, depth=3):
            if allp and depth > 0 and rng.random() < p:
                e = instantiate_ops(rng.choice(allp), rng, nvars, orig, l0)  # holes: plain generation, depth 1
                if expr_depth(e) <= depth + 3:  # stays inside the closed grammar's depth limit (check_grammar)
                    return e
            return orig(rng, nvars, depth)
        invent.rand_expr = rand_expr
        return self
