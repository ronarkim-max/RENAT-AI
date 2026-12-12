"""Execute development counterexamples locally, retaining every attempted render."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import artwork as art
from genesis.artwork_events import propose
from genesis.util import ContractError
from scripts.artwork_pilot import render, write
from scripts.artwork_relief import WORKS, N, SPLIT, preview, score


def assess(directory, trace, receipt, name):
    cue, desired, _, notes = WORKS[name]
    # Independent output check: use the authored target positions *only here*,
    # and a separate fixed threshold crossing, never peak assignment or model logits.
    if cue == "colour":
        # Raw red-blue difference over the whole screen. No visibility mask.
        x = np.asarray([float(frame[:, :, 0].mean()-frame[:, :, 2].mean())
                        for frame in art.screen_frames(directory, receipt)])
    else:
        x = -trace.visual[:, 0 if cue == "contract" else 1]
    delta = np.diff(x, prepend=x[0])
    hit = np.flatnonzero(delta > np.ptp(x)*.2)
    sound = trace.audio[:, 0]
    heard = np.flatnonzero(np.diff(sound, prepend=sound[0]) > np.ptp(sound)*.2)
    tail = sha256()
    for i, frame in enumerate(art.screen_frames(directory, receipt)):
        if i >= SPLIT:
            tail.update(frame)
    aligned = [t for t, _ in notes if np.any(abs(hit-t-desired) <= 1) and np.any(abs(heard-t) <= 1)]
    return dict(total=len(notes), correct=len(aligned), correct_early=sum(t < SPLIT for t in aligned),
                correct_late=sum(t >= SPLIT for t in aligned), aligned=aligned, attacks=heard.tolist(),
                accents=hit.tolist(), tail=tail.hexdigest(), wav=receipt["media"]["wav"],
                rgb=receipt["media"]["rgb"], head=receipt["head"]["hash"],
                sound=receipt["sound"], visible=receipt["screen"]["visibleFrames"], ms=receipt["ms"],
                ranges=dict(area=float(np.ptp(trace.visual[:, 0])), mean=float(np.ptp(trace.visual[:, 1])),
                            opponent=float(np.ptp(trace.red_blue)) if trace.red_blue is not None else None))


def observe(d, cue, target):
    trace, receipt = art.read_study(d, with_colour=cue == "colour")
    start = perf_counter()
    suggestion = propose(trace, target, cue=cue)
    us = int((perf_counter()-start)*1e6)
    return trace, receipt, suggestion, us


def run(root, name, size):
    cue, target, _, _ = WORKS[name]
    text = score(name)
    before, after = name+"-before", name+"-after"
    render(root, before, text, size=size)
    trace, receipt, decision, us = observe(root/before, cue, target)
    result = dict(name=name, target=target, cue=cue, decision=decision, us=us,
                  before=assess(root/before, trace, receipt, name),
                  default_expansion=propose(trace, target),
                  formula_lag=int(art.LAGS[np.argmax(art.features(trace)[:, 0])]),
                  free_intent=propose(trace, None, cue=cue)["reason"])
    write(root/(name+"-before.json"), result)
    try:
        edit = preview(text, receipt, decision, allowed=range(N))
        if not edit:
            result["abstained"] = True
            return result
        render(root, after, text, edit, size=size)
        next_trace, new, again, _ = observe(root/after, cue, target)
        result["after"] = assess(root/after, next_trace, new, name)
        result["remaining"] = again
        result["checks"] = dict(same_audio=new["media"]["wav"] == receipt["media"]["wav"],
                                same_tail=result["after"]["tail"] == result["before"]["tail"],
                                same_base=new["base"] == receipt["head"], undo=new["replay"]["undoRedo"],
                                changed=receipt["media"]["rgb"] != new["media"]["rgb"],
                                exact_authored_target=edit.split('"')[1] == next(
                                    x for x in score(name, aligned=True).splitlines()
                                    if x.startswith("gesture = ")).split('"')[1])
    except ContractError as exc:
        result["blocked"] = str(exc)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("works", nargs="+", choices=list(WORKS))
    parser.add_argument("--size", type=int, default=160)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    for piece in args.works:
        data = run(args.out, piece, args.size)
        write(args.out/(piece+".json"), data)
        print(piece, data["decision"]["reason"], len(data["decision"]["proposals"]),
              data["before"]["correct"], data.get("after", {}).get("correct"),
              data.get("checks"), data.get("blocked"), flush=True)
