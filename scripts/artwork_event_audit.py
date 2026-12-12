"""Adversarial development replay on the two known Table works. No new training."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from genesis import artwork as art
from genesis.artwork_events import propose
from scripts.artwork_pilot import write
from scripts.artwork_sections import CASES


def _anchors(reference, target, cut, step):
    # Evaluation has access to the clean reference. Never feed these events to
    # a detector. A threshold crossing counts once, irrespective of its height.
    area = reference.visual[:, 0]
    on = np.diff(area, prepend=area[0]) > .18*np.ptp(area)
    pictures = np.flatnonzero(on & ~np.roll(on, 1))
    changed, protected, excluded = [], [], []
    for value in pictures:
        x = int(value)
        if 2 <= min(x, x + step) and max(x, x + step) <= cut - 2:
            changed.append((x+step, -step))
        elif cut + 2 <= min(x, x+step) and max(x, x+step) < len(area) - 2:
            protected.append((x, 0))
        else:
            excluded.append(x)
    return changed, protected, excluded


def count(reference, target, cut, step, edits, *, global_delta=None):
    known, rest, excluded = _anchors(reference, target, cut, step)
    changed = {t: d for t, d in known}
    stable = {t for t, _ in rest}
    taken = set()
    fixed = wrong = collateral = other = 0
    if global_delta is not None:
        edits = [dict(picture=t, delta=global_delta) for t in sorted(set(changed) | stable)] if global_delta else []
    for event in edits:
        t, d = event["picture"], event["delta"]
        near = [k for k in [t, t-1, t+1] if (k in changed or k in stable) and k not in taken]
        if not near:
            other += 1
            continue
        k = near[0]
        taken.add(k)
        if k in stable:
            collateral += 1
        elif abs(changed[k] - d) <= 1:
            fixed += 1
        else:
            wrong += 1
    return dict(damaged=len(known), protected=len(rest), excluded=len(excluded), proposed=len(edits),
                fixed=fixed, missed=len(known)-fixed-wrong, wrong=wrong, collateral=collateral, unassigned=other,
                useful_clean=int(fixed > 0 and wrong+collateral+other == 0))


def run(root, prior):
    previous = json.loads(prior.read_bytes())
    rows = []
    controls = []
    for idx, target in ((0, 0), (3, 3)):
        ref, receipt = art.read_study(root/(str(idx)+"-C"))
        for group, (cuts, steps) in CASES.items():
            for fraction in cuts:
                cut = int(len(ref.audio)*fraction)
                for step in steps:
                    value = art.shifted(ref, step)
                    trace = art.Trace(ref.audio, np.concatenate((value.visual[:cut], ref.visual[cut:])))
                    start = time.perf_counter_ns()
                    choice = propose(trace, target)
                    us = (time.perf_counter_ns()-start)//1000
                    old, = [r for r in previous["changes"][group]["observations"]
                            if (r["id"], r["cut"], r["shift"]) == (idx, cut, step)]
                    if old["source"] != receipt["head"]["hash"]:
                        raise ValueError("different prior work")
                    outcome = {method: count(ref, target, cut, step, [], global_delta=old[method]["delta"])
                               for method in ("whole", "sections")}
                    outcome["local"] = count(ref, target, cut, step, choice["proposals"])
                    rows.append(dict(id=idx, cut=cut, shift=step, group=group,
                                     cost_us=us, outcome=outcome, suggested=choice))
        rng = np.random.default_rng(2207+idx)
        shuffles = []
        for iteration in range(150):
            probe = art.Trace(ref.audio, ref.visual[rng.permutation(len(ref.audio))])
            out = propose(probe, target)
            if out["matched"]:
                shuffles.append(dict(trial=iteration, edits=len(out["proposals"])))
        checks = {}
        for name, trace, goal in (("aligned", ref, target), ("open", art.shifted(ref, 4), None),
                                  ("still", art.Trace(ref.audio, np.zeros_like(ref.visual)), target),
                                  ("silent", art.Trace(np.zeros_like(ref.audio), ref.visual), target)):
            checks[name] = propose(trace, goal)
        controls.append(dict(id=idx, trials=150, shuffled_accepted=shuffles, checks=checks))
    totals = {m: {k: sum(r["outcome"][m][k] for r in rows) for k in rows[0]["outcome"][m]}
              for m in ("whole", "sections", "local")}
    return dict(conditions=len(rows), works=2, totals=totals, controls=controls, observations=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--prior", type=Path, default=Path("research/audit-2026-12-12/art-sections.json"))
    args = p.parse_args()
    output = run(args.study, args.prior)
    write(args.result, output)
    print(output["totals"])
    for v in output["controls"]:
        print(v["id"], v["shuffled_accepted"], {k: q["reason"] for k, q in v["checks"].items()})
