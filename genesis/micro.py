"""Micro-model candidate scorer for law invention — the Hullyeah recipe (wrong-nebula/hullyeah, MIT/Apache-2.0,
bench/train_hull_policy.py) applied to TC-01: a 16 -> 32 -> 16 -> 1 MLP distilled offline from the exact oracle,
int8 symmetric per-tensor weights (scale = max|w|/127), inputs at 1/127, hidden activations at 1/32 clipped to
[0, 127], float biases; train and test from disjoint procedural seeds. The exact oracle (invent.evaluate) still
decides every candidate that is evaluated; the scorer only orders/filters which candidates are worth evaluating,
so a wrong score costs speed, never correctness.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import invent

OPS = ["sin", "tanh", "neg", "sq", "abs", "add", "sub", "mul", "max", "min"]


def _walk(e, acc):
    t = e[0]
    acc["nodes"] += 1
    if t in acc:
        acc[t] += 1
    if t == "u":
        acc["u"] += 1
    elif t == "var":
        acc["var"] += 1
    elif t == "c":
        acc["c"] += 1
    else:
        for x in e[1:]:
            _walk(x, acc)


def features(law: dict) -> np.ndarray:
    """16 cheap structural features in roughly [-1, 1] (no simulation)."""
    inner = {k: 0 for k in OPS} | {"u": 0, "var": 0, "c": 0, "nodes": 0}
    for f in law["f"]:
        _walk(f[1][2][1], inner)
    out = {k: 0 for k in OPS} | {"u": 0, "var": 0, "c": 0, "nodes": 0}
    _walk(law["out"], out)
    A = np.mean([f[1][1][1] for f in law["f"]])
    c = np.mean([f[2][1][1] for f in law["f"]])
    nf = max(1, inner["nodes"])
    v = [law["n"] / 3, math.log10(law["scale"]) / 1.5, min(1, inner["u"] / law["n"]), min(1, inner["var"] / (2 * law["n"])),
         min(1, out["u"]), min(1, out["var"] / 2), min(1, out["nodes"] / 10), min(1, inner["nodes"] / (8 * law["n"])),
         (inner["sin"] + inner["tanh"]) / nf, (inner["sq"] + inner["abs"]) / nf, inner["neg"] / nf, (inner["mul"]) / nf,
         (inner["max"] + inner["min"]) / nf, (inner["add"] + inner["sub"]) / nf, A / 3, c / 2]
    return np.clip(np.array(v, dtype=np.float32), -1, 1)


class Int8MLP:
    """Integer inference of the exported scorer (numpy; mirrors what a Rust const-i8 kernel would compute)."""

    def __init__(self, q: dict):
        self.q = {k: (np.array(v, dtype=np.int8) if k.startswith("W") else (np.array(v, dtype=np.float32) if k.startswith("B") and k != "B3" else v))
                  for k, v in q.items()}

    def score(self, x: np.ndarray) -> float:
        q = self.q
        xi = np.clip(np.round(x * 127), -127, 127).astype(np.int32)
        h = (q["W1"].reshape(32, 16).astype(np.int32) @ xi) * (q["S1"] / 127) + q["B1"]
        h = np.clip(np.round(np.maximum(h, 0) * 32), 0, 127).astype(np.int32)
        h2 = (q["W2"].reshape(16, 32).astype(np.int32) @ h) * (q["S2"] / 32) + q["B2"]
        h2 = np.clip(np.round(np.maximum(h2, 0) * 32), 0, 127).astype(np.int32)
        return float((q["W3"].astype(np.int32) @ h2) * (q["S3"] / 32) + q["B3"])

    def nbytes(self) -> int:
        return sum(np.asarray(self.q[k]).nbytes for k in ("W1", "W2", "W3")) + sum(np.asarray(self.q[k]).nbytes for k in ("B1", "B2")) + 4 * 4


def search_with_scorer(budget: int, seed: int, scorer: Int8MLP | None, threshold: float, log=lambda *_: None) -> dict:
    """invent.search with a pre-filter: a candidate whose score is below `threshold` is skipped (not evaluated,
    not counted against the oracle budget, but its generation time is counted in wall-clock). Same archive logic."""
    import random
    import time
    rng = random.Random(seed)
    R = np.array(list(invent.builtin_descriptors().values()))
    archive: dict = {}
    evals = skipped = 0
    t0 = time.perf_counter()
    trace = []
    while evals < budget:
        law = invent.random_law(rng) if len(archive) < 8 or rng.random() < 0.3 else invent.mutate(rng.choice(list(archive.values()))["law"], rng)
        if scorer is not None and scorer.score(features(law)) < threshold:
            skipped += 1
            if skipped > 50 * budget:
                break
            continue
        evals += 1
        r = invent.evaluate(law)
        if r is not None:
            d = r["desc"]
            nov = float(np.min(np.linalg.norm(R - d, axis=1)))
            cell = (min(5, int(d[0] * 6)), min(5, int(d[1] * 6)))
            q = nov * min(1.0, r["steer"] * 4) / (1 + 0.02 * sum(invent.size(f) for f in law["f"]))
            if cell not in archive or q > archive[cell]["quality"]:
                archive[cell] = {"law": law, "quality": q}
        if evals % 200 == 0:
            trace.append({"it": evals, "cells": len(archive), "s": round(time.perf_counter() - t0, 2), "skipped": skipped})
    return {"cells": len(archive), "evals": evals, "skipped": skipped, "seconds": round(time.perf_counter() - t0, 2), "trace": trace}


def prefilter(path: str = "research/genesis/tc/library-learning-2026-12-11/micro-scorer.json", keep: str = "thr_keep90"):
    """invent.search(prefilter=...) callable from an exported scorer."""
    m = json.load(open(path))
    sc, th = Int8MLP(m["q"]), m["report"][keep]["threshold"]
    return lambda law: sc.score(features(law)) >= th
