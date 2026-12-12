"""Render a generated gap repair through an offline, disposable Table session."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from scripts import av_texture as task
from scripts.av_relation_eval import decode, observed
from scripts.av_relation_train import load


def predict(model, frames, damaged, mask):
    damaged = damaged.copy()
    damaged.reshape(task.N, -1)[mask] = 0
    v, known, gap, _ = observed(frames, damaged, mask)
    (symbol, clock), (context, rate) = decode(model, v, known, gap)
    visible = task.features(frames, damaged)[1].argmax(1)
    visible[mask] = -1
    return visible, symbol, context, clock, rate


def trial(model, directory, seed, dwell, mode):
    if not 0 <= seed < 100000 or mode not in ("video", "context"):
        raise ValueError("only synthetic development works")
    frames, sounds, _ = task.render(seed, synchronous=True, turns=True, dwell=dwell)
    start = int(np.random.default_rng([seed, 411]).integers(20, 101))
    mask = np.zeros(task.N, bool)
    mask[start:start+24] = True
    damaged = sounds[0].copy()
    damaged.reshape(task.N, -1)[mask] = 0
    visible, symbol, context, clock, rate = predict(model, frames, damaged, mask)
    predicted = symbol if mode == "video" else context
    request = dict(visible=visible.tolist(), gap=start, predicted=predicted.tolist())
    directory.mkdir(parents=True, exist_ok=False)
    adapter = Path(__file__).resolve().with_name("av_table_realize.mjs")
    out = subprocess.run(["node", str(adapter)], cwd=directory,
                         input=json.dumps(request), text=True, stdout=subprocess.PIPE,
                         encoding="utf-8", timeout=90, check=True)
    report = json.loads(out.stdout)
    before, after = [np.fromfile(directory/(name+".f64le"), dtype="<f8")
                     for name in ("before", "after")]
    # Ground truth enters the evaluator only after the edit has been rendered.
    expected = task.features(frames, sounds[0])[1].argmax(1)
    delta = (before != after).reshape(task.N, 2000)
    if not delta[mask].any() or np.sum(delta[~mask]) != report["outside"]:
        raise ValueError("inconsistent render")
    # A fixed sinusoidal palette well below 6 kHz permits integer decimation.
    # Directly inspect the waveform instead of trusting the Act text or labels.
    _, a = task.features(frames, after[::4])
    heard = a.argmax(1)
    intact = int(np.sum(heard[~mask] == expected[~mask]))
    measured = int(np.sum(heard[mask] == expected[mask]))
    report.update(seed=seed, dwell=dwell, mode=mode, gap=start,
                  video_interval=clock, context_interval=rate,
                  video_correct=int(np.sum(symbol == expected[mask])),
                  context_correct=int(np.sum(context == expected[mask])),
                  heard_as_requested=int(np.sum(heard[mask] == predicted)),
                  heard_correct=measured, intact_correct=intact,
                  outside_frames=np.flatnonzero(delta.any(1) & ~mask).tolist(),
                  complete=bool(not report["outside"] and measured == 24 and intact == task.N-24))
    (directory/"result.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report


def batch(model, directory, first, count):
    if not 1 <= count <= 64 or not 0 <= first <= 100000 - count:
        raise ValueError("invalid batch")
    directory.mkdir(exist_ok=False, parents=True)
    rows = [trial(model, directory/str(s), s, 1 + ((s-first) % 4), "context")
            for s in range(first, first+count)]
    return dict(first=first, count=count, complete=sum(r["complete"] for r in rows),
                outside=sum(r["outside"] for r in rows), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=92250)
    p.add_argument("--dwell", type=int, default=2)
    p.add_argument("--mode", choices=["video", "context"], default="context")
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    model, _ = load(args.model)
    if args.batch is not None:
        if args.mode != "context":
            p.error("batch uses context and cycles through intervals 1 to 4")
        result = batch(model, args.directory, args.seed, args.batch)
    else:
        result = trial(model, args.directory, args.seed, args.dwell, args.mode)
    print(json.dumps(result))
