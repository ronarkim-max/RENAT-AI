"""The adopted law-invention configuration (TC-01, grammar v3), as one call instead of experiment scripts:
Stitch abstractions mined on verified training laws (MIT, absorbed; library.use_stitch_library), optional seeds from
a model's own proposals (T3v3 loop: model -> discovery), optional int8 micro-scorer prefilter (Hullyeah recipe).
Evidence: research/genesis/tc/library-learning-2026-12-11/README.md (SYS-V3: take-off 1,400 -> 400 evaluations,
3.1 -> 1.8 s, more cells; minimal configuration = Stitch + seeds). The exact oracle judges every law."""
from __future__ import annotations

import json
import random
from pathlib import Path

from . import invent, law_task, library, micro

LIB = Path("research/genesis/tc/library-learning-2026-12-11")


def load_proposals(path: str, version: int = 3) -> list[dict]:
    ops = law_task.ops_for(version)
    out = []
    for line in Path(path).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            L = json.loads(law_task._extract(json.loads(line)["answer"]))
        except Exception:  # noqa: BLE001 — raw model text; only grammatical laws become seeds
            continue
        if law_task.check_grammar(L, ops) is None:
            out.append({"n": int(L["n"]), "f": [law_task._tup(f) for f in L["f"]], "out": law_task._tup(L["out"]), "scale": float(L["scale"])})
    return out


def system_search(budget: int, seed: int, *, version: int = 3, stitch: bool = True, proposals: list[dict] | None = None,
                  scorer: bool = False, keep_all: bool = False, log=lambda *_: None) -> dict:
    saved = list(invent.GEN_OPS1)
    invent.GEN_OPS1[:] = invent.OPS1 + (["frac", "sign"] if version == 3 else [])
    try:
        S = json.loads((LIB / ("library-stitch-v3.json" if version == 3 else "library-stitch.json")).read_text())["abstractions"]
        ctx = library.use_stitch_library(S, 0.25) if stitch else library.use_library([], 0.0)
        order = None
        if proposals:
            order = list(proposals)
            random.Random(seed).shuffle(order)
        pf = micro.prefilter(str(LIB / ("micro-scorer-v3.json" if version == 3 else "micro-scorer.json"))) if scorer else None
        with ctx:
            return invent.search(budget, seed, init=order, prefilter=pf, keep_all=keep_all, log=log)
    finally:
        invent.GEN_OPS1[:] = saved
