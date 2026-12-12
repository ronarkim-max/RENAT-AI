"""Check the added completion, old predictions and extra observation costs."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

import numpy as np

from scripts import av_extend as ext, av_options_train, av_unlisted


def code(x):
    ids = x.reshape(len(x), 9, 3, 4).argmax(-1)
    return ids @ np.array([16, 4, 1])


def accuracy(pred, truth, unseen):
    correct = pred == truth
    passing = correct.all(1)
    return dict(works=int(passing.sum()), packets=int(correct.sum()),
                distinct_passing=len({tuple(x) for x in pred[passing]}),
                unseen_correct=int(correct[unseen].sum()), unseen=int(unseen.sum()))


def ridge(x, y, test):
    def design(q):
        q = q.reshape(-1, 12)
        return np.column_stack([q, np.ones(len(q))])
    train = design(x)
    weights = np.linalg.solve(train.T@train+.01*np.eye(13), train.T@np.eye(4)[y.ravel()])
    return (design(test)@weights).argmax(-1).reshape(len(test), 9)


def interactions(options, y, first, budget):
    totals = {}
    for i, candidates in enumerate(options):
        order = np.random.default_rng([first+i, 461]).permutation(9)
        for j, target in enumerate(y[i]):
            name = ("old" if j < 4 else ("additional", "one_change", "independent")[j-4])
            status, reads = av_unlisted.test_case(candidates, target, order, 0, budget)
            row = totals.setdefault(name, Counter())
            row[status] += 1
            row["reads"] += reads
    return totals


def costs(base, extended, example):
    # Compare a frozen feature reused for both predictions with two full passes.
    def shared():
        h, old = base.heads.forward(example)
        p = extended.extra.p
        return old, h @ p["W2"].T + p["b2"]

    def both():
        return base.heads.forward(example)[1], extended.extra.forward(example)[1]

    for a, b in zip(shared(), both()):
        np.testing.assert_array_equal(a, b)
    methods = {"old": lambda: base.heads.forward(example)[1], "shared": shared, "two": both}
    results = {}
    for name, fn in methods.items():
        times, peaks = [], []
        for i in range(-10, 100):
            t = perf_counter_ns()
            fn()
            if i >= 0:
                times.append((perf_counter_ns()-t)/1e3)
        for _ in range(10):
            tracemalloc.start()
            try:
                fn()
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        results[name] = dict(p50_us=round(float(np.median(times)), 2),
                             p95_us=round(float(np.percentile(times, 95)), 2),
                             peak_bytes=int(np.median(peaks)))
    return results


def run(parent_path, folder, material="sine", count=256):
    if not 1 <= count <= 256:
        raise ValueError("invalid size")
    base, seed = av_options_train.load(parent_path)
    digest = base.heads.param_hash()
    pairs = av_unlisted.bounded_tables()
    train_tables = {m.tobytes() for _, m in pairs[ext.START:ext.START+ext.TRAIN]}
    test_tables = {m.tobytes() for _, m in pairs[ext.DEV:ext.DEV+count]}
    if len(train_tables) != ext.TRAIN or len(test_tables) != count or train_tables & test_tables:
        raise ValueError("overlapping tables")
    train_x, train_y = ext.training_pool(base, ext.TRAIN)
    x, y = av_unlisted.batch(ext.DEV, count, material)
    old = base.forward(x).argmax(-1)
    before = (old[:, :, None] == y[:, None, :4]).all(-1).any(1)
    result = dict(seed=seed, count=count, material=material, packets=count*9,
                  training_overlap=0, old_covered=int(before.sum()),
                  before=interactions(old, y, ext.DEV, 3), scores={}, combined={})
    test_codes = code(x)
    for num in (2, 8, 32, 128):
        seen = np.unique(code(train_x[:num]))
        unseen = ~np.isin(test_codes, seen)
        row = dict(triples=len(seen))
        row["ridge"] = accuracy(ridge(train_x[:num], train_y[:num], x), y[:, 4], unseen)
        for mode in ext.MODES:
            model = ext.load(folder/f"{mode}-{num}", base, mode)
            extra = model.predict(x)
            row[mode] = accuracy(extra, y[:, 4], unseen)
            if num == ext.TRAIN:
                candidates = np.concatenate([old, extra[:, None]], axis=1)
                result["combined"][mode] = {
                    str(b): interactions(candidates, y, ext.DEV, b) for b in (2, 3, 4)}
                if mode == "frozen":
                    result["costs"] = costs(base, model, x[:1])
        result["scores"][str(num)] = row
    if digest != base.heads.param_hash() or not np.array_equal(base.forward(x).argmax(-1), old):
        raise ValueError("retention failure")
    result["base_unchanged"] = True
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent_path", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--material", choices=("sine", "ink", "stroke"), default="sine")
    p.add_argument("--count", type=int, default=256)
    print(json.dumps(run(**vars(p.parse_args()))))
