"""T3 evaluation with separated metrics (user 12-11 19:42): grammar, dynamics (oracle stages, steerability, quality),
behaviour-target satisfaction, long-horizon stability, novelty versus the training laws (behavioural and structural)
and versus the built-in laws. Re-scores saved law-eval answers offline (no model call), and runs the search
baselines on the same 60 targets.

  python scripts/t3_score.py score LABEL=law-eval.json ...            -> per-label summary
  python scripts/t3_score.py search --budgets 1,10,100,1000 [--lib]   -> search baseline on the same targets
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from genesis import invent, law_task, library

import os

if os.environ.get("T3V3"):  # grammar v3 run (frac, sign): its own targets/train rows, and the v3 generator for search
    T3 = Path("research/genesis/fc/t3v3-2026-12-11")
    TARGETS, TRAIN = T3 / "t3v3-eval-targets.jsonl", T3 / "t3v3-train-400.jsonl"
    invent.GEN_OPS1[:] = invent.OPS1 + ["frac", "sign"]
else:
    T3 = Path("research/genesis/fc/t3-law-2026-12-11")
    TARGETS = T3 / "t3-law-eval-targets.jsonl"
    TRAIN = T3 / "t3-train-400.jsonl"  # the rows actually trained on
CACHE = T3 / "eval" / "train-law-descs.json"


def picks(n=60, seed=0):
    targets = [json.loads(x) for x in TARGETS.read_text("utf-8").splitlines() if x.strip()]
    return random.Random(seed).sample(targets, min(n, len(targets)))  # same draw as law_task.run_eval


def train_refs():
    laws = library.laws_from_rows(str(TRAIN))
    if CACHE.exists():
        descs = json.loads(CACHE.read_text())
    else:
        descs = [invent.diagnose(L).get("desc") for L in laws]
        CACHE.write_text(json.dumps(descs))
    keys = {json.dumps(_js(L), sort_keys=True) for L in laws}
    shapes = {json.dumps(_shape(L)) for L in laws}
    return np.array([d for d in descs if d is not None]), keys, shapes


def _js(e):
    if isinstance(e, dict):
        return {k: _js(v) for k, v in e.items()}
    return [_js(x) for x in e] if isinstance(e, (list, tuple)) else e


def _shape(L):
    """Structure with every constant and variable index abstracted (same skeleton = structural near-duplicate)."""
    return [_js(library.abstract(f)) for f in L["f"]] + [_js(library.abstract(L["out"]))]


def score_law(L, target, B, TR, keys, shapes, scale_d):
    d = invent.diagnose(L)
    row = {"stage": d["stage"], "accept": d["accept"], "steer": d.get("steer"), "stable_long": d.get("stable_long")}
    if d["accept"]:
        desc = np.array(d["desc"])
        want, got = law_task.categories(target["desc"]), law_task.categories(desc)
        row["category_match"] = sum(want[k] == got[k] for k in want) / len(want)
        row["target_dist"] = float(np.linalg.norm(desc - np.array(target["desc"])) / scale_d)
        row["novelty_builtin"] = float(np.min(np.linalg.norm(B - desc, axis=1)))
        row["novelty_train"] = float(np.min(np.linalg.norm(TR - desc, axis=1)))
        row["copy_of_train"] = json.dumps(_js(L), sort_keys=True) in keys
        row["skeleton_in_train"] = json.dumps(_shape(L)) in shapes
        row["quality"] = row["novelty_builtin"] * min(1.0, d["steer"] * 4) / (1 + 0.02 * sum(invent.size(f) for f in L["f"]))
    return row


def summarize(rows):
    n = len(rows)
    acc = [r for r in rows if r.get("accept")]
    m = lambda k: (round(float(np.mean([r[k] for r in acc])), 4) if acc else None)  # noqa: E731
    stages = {}
    for r in rows:
        stages[r.get("stage", "n/a")] = stages.get(r.get("stage", "n/a"), 0) + 1
    return {"n": n, "parsed": round(sum(r.get("parsed", True) for r in rows) / n, 4),
            "grammar": round(sum(bool(r.get("grammar", True)) for r in rows) / n, 4),
            "accept (oracle)": round(len(acc) / n, 4), "stages": stages,
            "given_accept": {k: m(k) for k in ("category_match", "target_dist", "steer", "quality", "novelty_builtin", "novelty_train")}
            | {"copy_of_train": sum(r["copy_of_train"] for r in acc), "skeleton_in_train": sum(r["skeleton_in_train"] for r in acc)},
            "category_match_all (0 if not accepted)": round(sum(r.get("category_match", 0) for r in rows) / n, 4)}


def setup():
    B = np.array(list(invent.builtin_descriptors().values()))
    TR, keys, shapes = train_refs()
    allt = np.array([t["desc"] for t in picks(10**6)])
    scale_d = float(np.mean([np.linalg.norm(allt[i] - allt[j]) for i in range(0, len(allt), 7) for j in range(1, len(allt), 11)]))
    return B, TR, keys, shapes, scale_d


def cmd_score(args):
    B, TR, keys, shapes, scale_d = setup()
    tg = picks()
    out = {}
    for spec in args.files:
        label, f = spec.split("=", 1)
        rep = json.loads(Path(f).read_text("utf-8-sig"))
        rows = []
        for t, r in zip(tg, rep["rows"]):
            assert t["combo"] == r["combo"], "target order mismatch"
            row = {"parsed": r.get("parsed", False), "grammar": bool(r.get("grammar"))}
            if row["grammar"]:
                L = json.loads(r["answer"])
                L = {"n": int(L["n"]), "f": [law_task._tup(x) for x in L["f"]], "out": law_task._tup(L["out"]), "scale": float(L["scale"])}
                row |= score_law(L, t, B, TR, keys, shapes, scale_d)
            else:
                row["stage"] = "unparsed" if not row["parsed"] else "grammar"
            rows.append(row)
        out[label] = summarize(rows)
    print(json.dumps(out, indent=1))


def cmd_search(args):
    """Best-of-K random generation per target (the system's existing generator, optionally with the L0+L1 library):
    for each budget K, the first K samples of one stream per target; report the accepted law with the best category
    match (ties: nearest descriptor)."""
    B, TR, keys, shapes, scale_d = setup()
    budgets = [int(x) for x in args.budgets.split(",")]
    ctx = None
    if args.lib:
        D = "research/genesis/tc/library-learning-2026-12-11/"
        L0 = library.mine(library.laws_from_rows("research/genesis/fc/t3-law-2026-12-11/t3-law-train.jsonl"))
        L1 = [{"pattern": library._tup(json.loads(x["pattern"]))} for x in json.load(open(D + "library-L1-layered.json"))["L1"]]
        ctx = library.use_layered_library(L0, L1, 0.25)
        ctx.__enter__()
    res = {K: [] for K in budgets}
    for ti, t in enumerate(picks()):
        rng = random.Random(1000 + ti)
        best, kmax = None, max(budgets)
        for k in range(1, kmax + 1):
            L = invent.random_law(rng)
            r = score_law(L, t, B, TR, keys, shapes, scale_d)
            if r["accept"] and (best is None or (r["category_match"], -r["target_dist"]) > (best["category_match"], -best["target_dist"])):
                best = r
            if k in res:
                res[k].append(dict(best) if best else {"accept": False, "stage": "none_accepted"})
        print(ti, file=sys.stderr, flush=True)
    if ctx:
        ctx.__exit__()
    print(json.dumps({f"search{'+lib' if args.lib else ''}@{K}": summarize(v) for K, v in res.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s1 = sp.add_parser("score")
    s1.add_argument("files", nargs="+")
    s2 = sp.add_parser("search")
    s2.add_argument("--budgets", default="1,10,100,1000")
    s2.add_argument("--lib", action="store_true")
    a = ap.parse_args()
    cmd_score(a) if a.cmd == "score" else cmd_search(a)
