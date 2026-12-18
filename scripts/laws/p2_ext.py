"""S_ext v1 — independent expansion evaluation set (research/genesis/kc1-2026-12-18/SEALED-SEXT.md).
Continuous interval-box targets on the 9-dim descriptor, nested inside OPEN (never locked) category regions,
with a 7th attribute (tone, descriptor dim `lin`) and two hash-chosen half-band constraints.

  nice -n 19 python scripts/laws/p2_ext.py seal      # once; refuses to overwrite; prints counts + sha256 only
  nice -n 19 python scripts/laws/p2_ext.py verify    # recompute from the same inputs, compare sha256 (no content)

Rule (fixed before generation, SEALED-SEXT.md §2):
  anchors  = E1 sets.json dev_new  minus  the 48 P2-S1 exploratory targets (var/p2/stage1/targets.json)  plus  lapx_dev.
             Each anchor is asserted to be outside every locked / sealed set (strict30, T3v3-49 + INV-7 + unseen-8 via
             E1 exclusions, law_task.is_eval_combo, E1 final, lapx_final, S_new, S_inv) -> category regions partition the
             descriptor space, so every S_ext box is region-disjoint from every locked target by construction.
  witnesses = per anchor, the first W_MAX probe programs (file order) of that combination, rebuilt and re-executed once
             (1 simulation each); kept if accepted and the re-executed categories equal the anchor.
  cut points (half-bands) per interval attribute (pace/peak, regularity/ent, gain, step/resp, drift) and category:
             bounded category interval -> midpoint; unbounded -> median of that dimension over ALL kept witnesses of
             that category (pooled over anchors); no witness -> threshold -/+ 0.1.
  candidate box = anchor + lin bit (clean: lin > 0.5 | rich: lin <= 0.5) + an unordered pair of the 5 interval attributes,
             each restricted to its lower or upper half-band  -> 2 x 10 x 4 = 80 candidates per anchor.
  choice   = per anchor, among candidates with >= 1 kept witness inside the box, the one with the smallest
             h = sha256(SALT|anchor|box) ; anchors ordered by sha256(SALT|anchor); the first N_TARGET anchors that have a
             witnessed candidate form S_ext (one target per anchor). Fewer available -> all, reported.
Never prints targets. Never reads var/p2/sealed/p2-sets.json (S_new / S_inv exclude all E1 sets by construction).
"""
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_core as E  # noqa: E402

SALT = "S_EXT-2026-12-18-SEAL"
N_TARGET = 48
W_MAX = 50
ROOT = E.ROOT
SEALED = ROOT / "var/p2/sealed/s-ext-v1.json"
IVAL = {"pace": (0, {"slow": (None, .15), "moderate": (.15, .5), "fast": (.5, None)}),
        "regularity": (1, {"regular": (None, .4), "somewhat": (.4, .75), "irregular": (.75, None)}),
        "gain": (5, {"down": (None, -.3), "loose": (-.3, .3), "up": (.3, None)}),
        "step": (6, {"down": (None, -.3), "flat": (-.3, .3), "up": (.3, None)}),
        "drift": (8, {"down": (None, -.3), "none": (-.3, .3), "up": (.3, None)})}
LIN = 7


def h(*parts):
    return hashlib.sha256((SALT + "|" + "|".join(parts)).encode()).hexdigest()


def anchors():
    sets = json.load(open(ROOT / "var/e1/sets.json"))
    p2s1 = {tuple(k) for k in json.load(open(ROOT / "var/p2/stage1/targets.json"))["targets"]}
    A = sorted({tuple(k) for k in sets["dev_new"]} - p2s1 | {tuple(k) for k in sets["lapx_dev"]})
    # disjointness assertion against locked / sealed sets (in memory only)
    ex = E.exclusions(); locked = {tuple(k) for n in ("final", "lapx_final") for k in sets[n]}
    # S_new / S_inv are disjoint from every E1 sets.json combination by their own construction (p2_sets.build skips
    # `used`), so they are not read here (sealed files stay closed).
    for k in A:
        cats = dict(zip(E.KEYS, k))
        assert k not in locked and not E.is_excluded(cats, ex), "anchor overlaps a locked set"
    return A


def witnesses(lib, A):
    Aset = set(A); progs = {k: [] for k in A}
    for line in open(ROOT / "var/e1/probe.jsonl"):
        r = json.loads(line); k = tuple(r["k"])
        if k in Aset and len(progs[k]) < W_MAX:
            progs[k].append(r["s"])
    W = {k: [] for k in A}; sims = 0
    for k in A:
        for s in progs[k]:
            L = E.build_chain(lib, [tuple(x) for x in s])[-1]; st, d = E.execute(L); sims += 1
            if d is not None and E.key(E.law_task.categories(d)) == k:
                W[k].append([float(x) for x in d])
    return W, sims


def cuts(A, W):
    out = {}
    for att, (dim, tab) in IVAL.items():
        out[att] = {}
        for cat, (lo, hi) in tab.items():
            if lo is not None and hi is not None:
                out[att][cat] = round((lo + hi) / 2, 6); continue
            vals = [d[dim] for k in A for d in W[k] if dict(zip(E.KEYS, k))[att] == cat]
            out[att][cat] = round(float(np.median(vals)), 6) if vals else (round(hi - .1, 6) if lo is None else round(lo + .1, 6))
    return out


def box_of(k, lin_bit, pair, halves, C):
    """-> dict of dim -> (lo, hi) extra constraints (on top of the anchor's six categories)."""
    cats = dict(zip(E.KEYS, k)); con = {LIN: (0.5, None) if lin_bit == "clean" else (None, 0.5)}
    for att, half in zip(pair, halves):
        dim, tab = IVAL[att]; lo, hi = tab[cats[att]]; c = C[att][cats[att]]
        con[dim] = (lo, c) if half == "lower" else (c, hi)
    return con


def inside(d, con):
    for dim, (lo, hi) in con.items():
        if (lo is not None and not d[dim] > lo) or (hi is not None and not d[dim] <= hi):
            return False
    return True


def build():
    lib = E.Lib(); A = anchors(); W, sims = witnesses(lib, A); C = cuts(A, W)
    order = sorted(A, key=lambda k: h(*k)); targets = []; avail = 0
    for k in order:
        cands = []
        for lin_bit in ("clean", "rich"):
            for pair in itertools.combinations(sorted(IVAL), 2):
                for halves in itertools.product(("lower", "upper"), repeat=2):
                    con = box_of(k, lin_bit, pair, halves, C); nw = sum(inside(d, con) for d in W[k])
                    if nw:
                        cands.append((h(*k, lin_bit, *pair, *halves), lin_bit, pair, halves, nw))
        if not cands:
            continue
        avail += 1
        if len(targets) < N_TARGET:
            _, lin_bit, pair, halves, nw = min(cands)
            targets.append({"anchor": list(k), "lin": lin_bit, "pair": list(pair), "halves": list(halves),
                            "box": {str(d): v for d, v in box_of(k, lin_bit, pair, halves, C).items()}, "witnesses_inside": nw,
                            "witnesses_anchor": len(W[k])})
    out = {"rule": "S_ext v1 (SEALED-SEXT.md)", "salt": SALT, "cuts": C, "targets": targets}
    summ = {"anchors": len(A), "anchors_with_witnessed_candidate": avail, "S_ext": len(targets), "witness_sims": sims,
            "witnesses_kept": sum(len(v) for v in W.values()), "anchors_without_kept_witness": sum(not v for v in W.values())}
    return out, summ


def digest(obj):
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")); return blob, hashlib.sha256(blob.encode()).hexdigest()


def seal():
    if SEALED.exists():
        sys.exit(f"refusing to overwrite {SEALED}")
    out, summ = build(); blob, sha = digest(out)
    SEALED.write_text(blob); os.chmod(SEALED, 0o400)
    rep = {**summ, "file": str(SEALED.relative_to(ROOT)), "file_sha256": sha, "targets_sha256": digest(out["targets"])[1]}
    (ROOT / "var/p2/s-ext-summary.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


def verify():
    out, _ = build(); _, sha = digest(out)
    print(json.dumps({"recomputed_sha256": sha, "file_sha256": hashlib.sha256(SEALED.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    {"seal": seal, "verify": verify}[sys.argv[1]]()
