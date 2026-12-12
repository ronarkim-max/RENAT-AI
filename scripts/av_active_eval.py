"""Paired active acquisition trials with opaque, countable sound queries."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

import numpy as np

from genesis.av_active import Decision, INTERVALS, select
from genesis.av_latent import RADIUS
from scripts import av_texture as task
from scripts.av_relation_train import load


class Packets:
    def __init__(self, pcm, mask, *, include_edges=False):
        self.bounds = (INTERVALS, len(mask)) if include_edges else (RADIUS, len(mask)-RADIUS)
        self.mask = mask
        self.pcm = pcm.reshape(len(mask), task.SAMPLES)
        self.reads = []

    def read(self, i):
        if not self.bounds[0] <= i < self.bounds[1] or self.mask[i] or i in self.reads:
            raise ValueError("invalid or repeated request")
        self.reads.append(i)
        sample = self.pcm[i]
        band = task.harmonic_features(sample)[0]
        return None if band.max() < .6 else int(band.argmax())

    def read_many(self, idx):
        if (self.reads or len(idx) == 0 or np.any(idx < self.bounds[0])
                or np.any(idx >= self.bounds[1]) or self.mask[idx].any()
                or np.any(np.diff(idx) <= 0)):
            raise ValueError("invalid or repeated request")
        self.reads.extend(idx.tolist())
        bands = task.harmonic_features(self.pcm[idx].ravel())
        return None if np.any(bands.max(1) < .6) else bands.argmax(1)

    def remaining(self):
        idx = np.flatnonzero(~self.mask[RADIUS:-RADIUS]) + RADIUS
        if self.reads:
            raise ValueError("cannot read twice")
        self.reads.extend(idx.tolist())
        return idx, task.harmonic_features(self.pcm[idx].ravel()).argmax(1)


def fixture(seed, length, dwell, *, track=0):
    if length not in (48, 64, 96, 144):
        raise ValueError("unsupported length")
    f, tracks, _ = task.render(seed, turns=True, synchronous=True, dwell=dwell, variants=track+1)
    start = int(np.random.default_rng([seed, 411]).integers(20, 101))
    left = min(task.N-length, max(0, start - (length-24)//2))
    mask = np.zeros(length, bool)
    mask[start-left:start-left+24] = True
    frames = f[left:left+length]
    pcm = tracks[track].reshape(task.N, -1)[left:left+length].copy()
    truth = task.harmonic_features(pcm[mask].ravel()).argmax(1)
    pcm[mask] = np.nan
    return task.visual_features(frames), pcm, mask, truth


def dense(model, v, mask, source):
    logp, _ = model.predict(v[None])
    positions, labels = source.remaining()
    means = logp[0][:, positions - RADIUS, :]
    choice = int((means * np.eye(4)[labels]).sum(axis=(1, 2)).argmax())
    value = logp[0, choice, mask[RADIUS:-RADIUS]].argmax(-1)
    return Decision(value, choice+1, 1., tuple(source.reads), "checked")


def measure(model, v, mask, source, key, seed):
    if key == "dense":
        return dense(model, v, mask, source)
    if key == "all_video":
        logp, clock = model.predict(v[None])
        choice = int(clock[0].argmax())
        out = logp[0, choice, mask[RADIUS:-RADIUS]].argmax(-1)
        return Decision(out, choice+1, float(np.exp(clock.max())), (), "video")
    if key == "sparse":
        return select(model, v, mask, budget=0, threshold=0.)
    name, budget = key.split("_")
    return select(model, v, mask, source.read, budget=int(budget), strategy=name,
                  seed=[seed, 734])


METHODS = ("sparse", "random_1", "information_1", "random_3", "information_3", "dense")


def evaluate(model, init, first, count, length):
    totals = {name: Counter() for name in METHODS}
    good = {name: set() for name in METHODS}
    failures = []
    for seed in range(first, first+count):
        dwell = (seed-first) % 4+1
        v, pcm, mask, truth = fixture(seed, length, dwell)
        scores = {}
        for key in METHODS:
            source = Packets(pcm, mask)
            result = measure(model, v, mask, source, key, seed)
            if result.reads != tuple(source.reads):
                raise AssertionError("unreported observation")
            hits = int(np.sum(result.candidate == truth))
            scores[key] = (result.accepted and hits == 24)
            s = totals[key]
            s["reads"] += len(result.reads)
            s["queried_clips"] += int(bool(result.reads))
            s["max_reads"] = max(s["max_reads"], len(result.reads))
            s["correct"] += int(scores[key])
            s["wrong"] += int(result.accepted and hits != 24)
            s["abstain"] += int(not result.accepted)
            s["correct_packets"] += hits if result.accepted else 0
            if scores[key]:
                good[key].add(tuple(result.candidate))
            if key == "information_3" and not scores[key]:
                failures.append(dict(seed=seed, dwell=dwell, picked=result.interval,
                                     confidence=round(result.confidence, 5), status=result.status,
                                     reads=result.reads, correct=hits))
        for key in METHODS:
            totals[key]["fixed"] += int(not scores["sparse"] and scores[key])
            totals[key]["lost"] += int(scores["sparse"] and not scores[key])
    for key in METHODS:
        totals[key]["distinct_passing"] = len(good[key])
    return dict(first=first, count=count, length=length, seed=init, results=totals,
                first_failures=failures[:12])


def benchmark(model, length, first):
    # Paired, same fixtures. Include any acoustic analysis actually requested.
    methods = ("all_video", "sparse", "information_3", "dense")
    timings = {k: [] for k in methods}
    memory = {k: [] for k in methods}
    examples = [fixture(i, length, i%4+1) for i in range(first, first+128)]
    for i in range(-8, len(examples)):
        v, pcm, mask, _ = examples[i]
        preds = []
        for k in methods[::1 if i%2 else -1]:
            source = Packets(pcm, mask)
            start = perf_counter_ns()
            out = measure(model, v, mask, source, k, first+i)
            dt = perf_counter_ns() - start
            if i >= 0:
                timings[k].append(dt/1e3)
            if k in ("all_video", "sparse"):
                preds.append(out)
        if preds[0].interval != preds[1].interval:
            raise AssertionError("clock changed")
        np.testing.assert_array_equal(preds[0].candidate, preds[1].candidate)
    for i, (v, pcm, mask, _) in enumerate(examples):
        for k in methods:
            source = Packets(pcm, mask)
            tracemalloc.start()
            try:
                measure(model, v, mask, source, k, first+i)
                memory[k].append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
    return {k: dict(p50_us=round(float(np.median(timings[k])), 2),
                    p95_us=round(float(np.percentile(timings[k], 95)), 2),
                    traced_median_bytes=int(np.median(memory[k])),
                    traced_max_bytes=max(memory[k])) for k in methods}


def run(paths, first, count, lengths):
    if not 1 <= count <= 2048 or first < 0 or first+max(128, count) > 100000:
        raise ValueError("invalid development range")
    results = []
    costs = {}
    for path in paths:
        model, seed = load(path)
        for length in lengths:
            results.append(evaluate(model, seed, first, count, length))
            if path == paths[0]:
                costs[str(length)] = benchmark(model, length, first)
    return dict(threshold=.8, results=results, cost_seed=results[0]["seed"], cost=costs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--first", type=int, default=95000)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--lengths", type=int, nargs="+", default=[144, 64, 48])
    print(json.dumps(run(**vars(p.parse_args()))))
