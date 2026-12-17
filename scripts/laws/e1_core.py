"""E1 shared core (research/genesis/e1-2026-12-17/PREREG-E1.md): composition chains over the 1,061 memory parts.

Program = chain of compositions. Step 1: compose(p_i, a, p_j, b, o, s) (genesis.compose.compose). Step t+1:
compose(L_t, a', p_k, b', o', s') with the executed intermediate law L_t as the first operand (the `grow` path:
L_t becomes a part). One execution = one invent.diagnose call (Rust law-sim) = one simulation.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from genesis import compose as C  # noqa: E402
from genesis import invent, law_task  # noqa: E402
import inv4 as I4  # noqa: E402

SALT = "E1-2026-12"
KEYS = C.KEYS
import os
OUTDIR = Path(os.environ.get("E1_OUT", str(ROOT / "var" / "e1")))


def key(cats):
    return tuple(cats[k] for k in KEYS)


def h50(k):
    """E1 hash split: SHA-256(salt + combo key) -> 'dev' or 'final' (50/50)."""
    hx = hashlib.sha256((SALT + "|" + "|".join(k)).encode()).hexdigest()
    return "final" if int(hx[:8], 16) / 2 ** 32 < 0.5 else "dev"


class Lib:
    """Parts (1,061 memory laws with measured descriptors) loaded once."""

    def __init__(self):
        laws, cats = C.memory_laws(I4.MEM); self.P = C.Parts(laws); self.mem_keys = {key(c) for c in cats}
        self.n = len(self.P.laws)


def compose_law(A, a, B, b, o, s):
    """genesis.compose.compose on two explicit laws (A may be an executed intermediate)."""
    tmp = C.Parts([A, B], np.zeros((2, 9))); return C.compose(tmp, 0, a, 1, b, o, s)


def execute(law):
    """One simulation. -> (stage, desc or None)."""
    try:
        d = invent.diagnose(law)
    except Exception:  # noqa: BLE001
        return "diverged", None
    return d["stage"], (np.asarray(d["desc"], float) if d.get("accept") else None)


def build_chain(lib, steps):
    """steps: [(i,a,j,b,o,s), (a',k,b',o',s'), ...] -> list of laws L1..Ld (symbolic, no simulation)."""
    P = lib.P; i, a, j, b, o, s = steps[0]; L = C.compose(P, i, a, j, b, o, s); out = [L]
    for (a2, k, b2, o2, s2) in steps[1:]:
        L = compose_law(L, a2, P.laws[k], b2, o2, s2); out.append(L)
    return out


def exclusions():
    """Fixed exclusion keys: strict 30 + locked T3v3 49 (I4.excluded), unseen-8 + INV-7 practice 17 (sets7);
    law_task.is_eval_combo is applied separately (is_excluded)."""
    ex, nb = I4.excluded(); s7 = json.load(open(ROOT / "var/inv4/sets7.json"))
    for k in s7["test"] + s7["practice"]:
        ex.add(tuple(k))
    return ex


def is_excluded(cats, ex):
    return key(cats) in ex or law_task.is_eval_combo(json.dumps(cats, sort_keys=True))
