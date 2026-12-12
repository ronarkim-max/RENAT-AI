"""Disjoint eight-example transfer repeats and context coverage selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import av_extend as ext, av_extend_eval as ev, av_unlisted, av_options_train
from genesis.util import sha256_bytes


def cover(context, count):
    """Greedy coverage on heard context only. Does not read response labels."""
    if not 0 < count <= len(context):
        raise ValueError("invalid observation count")
    codes = ev.code(context)
    seen, chosen = set(), []
    options = [set(z.tolist()) for z in codes]
    for _ in range(count):
        gains = [len(s-seen) if i not in chosen else -1 for i, s in enumerate(options)]
        k = int(np.argmax(gains))
        chosen.append(k)
        seen |= options[k]
    return np.array(chosen), len(seen)


def run(path, folder, steps):
    parent, seed = av_options_train.load(path)
    frozen_hash = parent.heads.param_hash()
    folder.mkdir(exist_ok=False, parents=True)
    pool, measured = ext.training_pool(parent, ext.TRAIN)
    # Fix every subset using training contexts only, before scoring.
    groups = [(f"block-{i}", np.arange(8*i, 8*i+8)) for i in range(16)]
    groups += [(f"cover-{n}", cover(pool, n)[0]) for n in (4, 8, 12, 16)]
    test_x, test_y = av_unlisted.batch(ext.DEV, 256)
    truth = test_y[:, 4]
    result = []
    for name, idx in groups:
        x, labels = pool[idx], measured[idx]
        ids = (ext.START + idx).tolist()
        seen = np.unique(ev.code(x))
        missing = ~np.isin(ev.code(test_x), seen)
        row = dict(group=name, ids=ids, triples=len(seen), models={})
        for mode in ext.MODES:
            dest = folder/(name+"-"+mode)
            record = ext.train(parent, dest, mode, (x, labels), len(idx), steps, positions=ids)
            model = ext.load(dest, parent, mode)
            pred = model.predict(test_x)
            stat = ev.accuracy(pred, truth, missing)
            stat.update(final=record["final"][0], train_s=record["train_s"],
                        resume_equal=record["resume_equal"],
                        manifest=record["manifest"]["content_hash"],
                        run=sha256_bytes((dest/"run.json").read_bytes()))
            row["models"][mode] = stat
        result.append(row)
    if frozen_hash != parent.heads.param_hash():
        raise ValueError("parent changed")
    return dict(seed=seed, parent=frozen_hash, steps=steps, works=256,
                setup="16 disjoint blocks of eight, same 256 test works",
                source=sha256_bytes(Path(__file__).read_bytes()),
                train_signals=[sha256_bytes(p.tobytes()) for p in (pool, measured)],
                results=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=256)
    print(json.dumps(run(**vars(p.parse_args()))))
