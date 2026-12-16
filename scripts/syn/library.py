"""INV-3: invent new expression rules from solved problems (DreamCoder-style wake/sleep abstraction, own small code).
Wake: programs that best matched target sounds (search.py records the best program per arm).
Sleep (abstraction): every sub-program of >= 2 operators is turned into a structural pattern by replacing its numbers
with holes; patterns that recur across *different* solutions and compress the corpus most become library macros. Each
macro keeps the observed distribution of its holes (median/spread in log space) and can be instantiated as one unit.
Use: a library-aware program prior (macros replace random sub-trees with probability p) for search and invention.
  python3 scripts/syn/library.py learn <out.json> <eval.json>... [--k 12]
  (import) install(lib, p) patches faust_qd.rsig so every random sub-program may be a macro instance.
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import faust_qd as Q  # noqa: E402

FREQ = ("c", "lfo", "lfn")


def is_op(e):
    return isinstance(e, (list, tuple)) and e and isinstance(e[0], str) and e[0] not in FREQ


def tup(e):
    return tuple(tup(x) for x in e) if isinstance(e, (list, tuple)) else e


def skeleton(e, holes):
    """numbers -> '#k' holes (k in visit order); returns the hashable structure."""
    if isinstance(e, (list, tuple)):
        return tuple(skeleton(x, holes) for x in e)
    if isinstance(e, (int, float)) and not isinstance(e, bool):
        holes.append(float(e)); return f"#{len(holes) - 1}"
    return e


def n_ops(e):
    return (1 if is_op(e) else 0) + sum(n_ops(x) for x in e[1:]) if isinstance(e, (list, tuple)) and e else 0


def subtrees(e):
    if is_op(e):
        yield e
        for x in e[1:]:
            yield from subtrees(x)


def learn(programs, k=12, min_ops=2, groups=None):
    """groups[i] = the task (target) program i solved; a pattern counts once per *task*, so near-copies found by
    several arms for the same target do not look like a recurring rule."""
    occ = defaultdict(set); vals = defaultdict(list); size = {}
    groups = groups or list(range(len(programs)))
    for pi, p in enumerate(programs):
        for st in subtrees(tup(p)):
            m = n_ops(st)
            if m < min_ops:
                continue
            h = []; sk = skeleton(st, h); occ[sk].add(groups[pi]); vals[sk].append(h); size[sk] = m
    scored = sorted(((len(occ[s]) - 1) * (size[s] - 1), s) for s in occ if len(occ[s]) >= 2)[::-1]
    lib, used = [], set()
    for util, s in scored:
        if any(_contains(s, t) or _contains(t, s) for t in used):
            continue  # keep macros non-nested so each is a distinct rule
        H = vals[s]; nh = len(H[0])
        stats = []
        for j in range(nh):
            xs = [h[j] for h in H]
            pos = all(x > 0 for x in xs)
            if pos:
                lx = sorted(math.log(x) for x in xs); stats.append({"log": True, "med": lx[len(lx) // 2], "spread": max(0.15, (lx[-1] - lx[0]) / 4)})
            else:
                xs = sorted(xs); stats.append({"log": False, "med": xs[len(xs) // 2], "spread": max(0.05, (xs[-1] - xs[0]) / 4)})
        lib.append({"skeleton": _jsonable(s), "uses": len(occ[s]), "ops": size[s], "utility": util, "holes": stats})
        used.add(s)
        if len(lib) >= k:
            break
    return lib


def _contains(a, b):
    if a == b:
        return True
    return isinstance(a, tuple) and any(_contains(x, b) for x in a)


def _jsonable(s):
    return [_jsonable(x) for x in s] if isinstance(s, tuple) else s


def instantiate(m, rng=random):
    def fill(s):
        if isinstance(s, list):
            return tuple(fill(x) for x in s)
        if isinstance(s, str) and s.startswith("#"):
            h = m["holes"][int(s[1:])]
            v = math.exp(h["med"] + rng.gauss(0, h["spread"])) if h["log"] else h["med"] + rng.gauss(0, h["spread"])
            return round(v, 3)
        return s
    return fill(m["skeleton"])


def install(lib, p=0.3):
    """library-aware prior: each random sub-program request is a macro instance with probability p."""
    base = Q.rsig if not hasattr(Q, "_rsig_base") else Q._rsig_base
    Q._rsig_base = base

    def rsig(d=0):
        if lib and random.random() < p:
            return instantiate(random.choice(lib))
        return base(d)
    Q.rsig = rsig
    return rsig


if __name__ == "__main__" and sys.argv[1] == "learn":
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 12
    files = [a for a in sys.argv[3:] if a.endswith(".json")]
    progs, grp = [], []
    for f in files:
        for row in json.load(open(f))["items"]:
            for key, v in row.items():
                if key.endswith("_prog"):
                    progs.append(v[0]); grp.append(row["i"])
    n_raw = len(progs); n_tasks = len(set(grp))
    lib = learn(progs, k, groups=grp)
    Path(sys.argv[2]).write_text(json.dumps({"n_programs_raw": n_raw, "n_programs": len(progs), "n_tasks": n_tasks, "sources": files, "macros": lib}, indent=1))
    print(json.dumps({"n_programs": len(progs), "macros": [(m["uses"], m["ops"], json.dumps(m["skeleton"])[:120]) for m in lib]}, indent=1))
