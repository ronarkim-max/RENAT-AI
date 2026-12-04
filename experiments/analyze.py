"""Summarize eval runs with family-level bootstrap CIs and paired differences.

  python experiments/analyze.py runs/B0-locked.jsonl runs/B1-locked.jsonl runs/R-locked.jsonl --ref B1
"""
import argparse
import json
import random
from collections import defaultdict

KEYS = ["valid", "principle", "regime", "lead", "sign", "media", "avoid", "range", "intent", "full"]


def load(p):
    import os
    rs = [json.loads(l) for l in open(p, encoding="utf-8")]
    name = os.path.basename(p).split("-locked")[0].split(".jsonl")[0]  # file name tells runs apart (R vs R2)
    return name, {r["case_id"]: r for r in rs}


def fam_means(recs, key, filt=lambda r: True):
    fam = defaultdict(list)
    for r in recs.values():
        if filt(r):
            fam[r["family_id"]].append(float(r["score"].get(key, 0) or 0))
    return {f: sum(v) / len(v) for f, v in fam.items()}


def boot(vals, n=4000, seed=0):
    rng = random.Random(seed)
    vals = list(vals)
    if not vals:
        return (float("nan"),) * 3
    ms = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return sum(vals) / len(vals), ms[int(0.025 * n)], ms[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default="B1")
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = dict(load(p) for p in a.files)
    common = set.intersection(*[set(r) for r in runs.values()])
    runs = {c: {k: v for k, v in r.items() if k in common} for c, r in runs.items()}
    slices = {
        "all": lambda r: True,
        "seen_principles": lambda r: r["principle"] != "hysteresis",
        "heldout_principle": lambda r: r["principle"] == "hysteresis",
        "correction_variant": lambda r: r["variant"] == "correction",
        "counter_variant": lambda r: r["variant"] == "counter",
    }
    out = {"n_cases": len(common), "conditions": {}, "paired_vs_ref": {}}
    print(f"cases in common: {len(common)}")
    for sname, filt in slices.items():
        print(f"\n== {sname}")
        print("cond  " + "  ".join(f"{k:>16}" for k in KEYS))
        for c, recs in runs.items():
            row = {k: boot(fam_means(recs, k, filt).values()) for k in KEYS}
            out["conditions"].setdefault(c, {})[sname] = row
            print(f"{c:5} " + "  ".join(f"{m:5.2f}[{lo:4.2f},{hi:4.2f}]" for m, lo, hi in row.values()))
        if a.ref in runs:
            for c, recs in runs.items():
                if c == a.ref:
                    continue
                diffs = {}
                for k in ("intent", "regime", "full", "principle", "valid"):
                    fa, fb = fam_means(recs, k, filt), fam_means(runs[a.ref], k, filt)
                    diffs[k] = boot([fa[f] - fb[f] for f in fa if f in fb])
                out["paired_vs_ref"].setdefault(c, {})[sname] = diffs
                print(f"  {c}-{a.ref}: " + "  ".join(f"{k} {m:+.2f}[{lo:+.2f},{hi:+.2f}]" for k, (m, lo, hi) in diffs.items()))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
