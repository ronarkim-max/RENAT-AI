"""Evidence budget and false acceptance on generated synchronous scores."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from genesis.av_active import verify, verify_all, INTERVALS
from scripts.av_active_eval import fixture, Packets, measure
from scripts.av_relation_train import load


def examples(seed, length, dwell):
    v, p, mask, truth = fixture(seed, length, dwell)
    _, rotated, other_mask, _ = fixture(seed, length, dwell, track=1)
    np.testing.assert_array_equal(mask, other_mask)
    # Reverse only observable audio. Leave unavailable positions inaccessible.
    reversed_sound = p.copy()
    reversed_sound[~mask] = p[~mask][::-1]
    # Exchange visible packets across two independent works of the same tempo.
    _, separate, separate_mask, _ = fixture(seed-50000, length, dwell)
    independent = p.copy()
    independent[~mask] = separate[~separate_mask]
    return v, mask, truth, dict(matched=p, independent=independent, reversed=reversed_sound,
                                rotated=rotated)


def evaluate(model, init, first, count, length, budget, minimum, *, batch_only=False):
    totals = {}
    bad = []
    for seed in range(first, first+count):
        dwell = (seed-first) % 4+1
        v, mask, truth, scenarios = examples(seed, length, dwell)
        for group, pcm in scenarios.items():
            methods = ("batch_edges",) if batch_only else (
                "confidence", "random", "diverse", "random_edges", "diverse_edges")
            for method in methods:
                edges = method.endswith("_edges")
                src = Packets(pcm, mask, include_edges=edges)
                if method == "batch_edges":
                    r = verify_all(model, v, mask, src.read_many)
                    output, reason = r.symbols, r.reason
                elif method == "confidence":
                    r = measure(model, v, mask, src, "information_3", seed)
                    output = r.candidate if r.accepted else None
                    reason = r.status
                else:
                    r = verify(model, v, mask, src.read, budget=budget, minimum=minimum,
                               strategy=method.split("_")[0], seed=[seed, 735], include_edges=edges)
                    output, reason = r.symbols, r.reason
                if r.reads != tuple(src.reads):
                    raise AssertionError("unreported reads")
                s = totals.setdefault(group, {}).setdefault(method, Counter())
                s["reads"] += len(src.reads)
                s["max_reads"] = max(s["max_reads"], len(src.reads))
                s[reason] += 1
                if output is None:
                    s["abstain"] += 1
                elif group != "matched":
                    s["false_accept"] += 1
                    if method in ("diverse_edges", "batch_edges") and len(bad) < 12:
                        bad.append(dict(seed=seed, group=group, reads=r.reads, dwell=dwell))
                elif np.array_equal(output, truth):
                    s["correct"] += 1
                else:
                    s["wrong"] += 1
    return dict(seed=init, length=length, results=totals, first_false_accepts=bad)


def run(paths, first, count, lengths, budget, minimum, batch_only):
    if first < 50000 or not 0 < count <= 2048 or first+count > 100000:
        raise ValueError("development range required")
    data = []
    for path in paths:
        model, init = load(path)
        for length in lengths:
            data.append(evaluate(model, init, first, count, length, budget, minimum, batch_only=batch_only))
    if batch_only:
        return dict(first=first, count=count, all_causal=True, runs=data)
    return dict(first=first, count=count, budget=budget, minimum=minimum, runs=data)


def audit(model, seed, length, dwell, group):
    """Reinspect a diagnostic case with all causally accessible observations."""
    v, mask, _, cases = examples(seed, length, dwell)
    a = cases[group]
    full = len(mask) - int(mask.sum()) - INTERVALS
    checks = {}
    for amount in (8, full):
        source = Packets(a, mask, include_edges=True)
        result = verify(model, v, mask, source.read, budget=amount, minimum=amount,
                        include_edges=True)
        checks[str(amount)] = dict(status=result.reason, intervals=result.intervals, reads=result.reads)
    same = np.array_equal(a[~mask], cases["matched"][~mask])
    return dict(seed=seed, dwell=dwell, group=group, same_visible_pcm=same, checks=checks)


def benchmark(model, length, first):
    # Match the shape of the information-evaluation benchmark, but here test
    # the cost of refusing inconsistent audio. Include all actual acoustic reads.
    from time import perf_counter_ns
    import tracemalloc

    data = [fixture(i, length, (i-first)%4+1) for i in range(first, first+128)]
    costs = {}
    for method in ("confidence", "random", "diverse", "batch"):
        times, sizes = [], []
        for trace in (False, True):
            for i in range(-8 if not trace else 0, len(data)):
                v, pcm, mask, _ = data[i]
                src = Packets(pcm, mask, include_edges=method != "confidence")
                if trace:
                    tracemalloc.start()
                start = perf_counter_ns()
                try:
                    if method == "batch":
                        verify_all(model, v, mask, src.read_many)
                    elif method == "confidence":
                        measure(model, v, mask, src, "information_3", first+i)
                    else:
                        verify(model, v, mask, src.read, budget=8, minimum=8, strategy=method,
                               seed=[first+i, 735], include_edges=True)
                    if trace:
                        sizes.append(tracemalloc.get_traced_memory()[1])
                    elif i >= 0:
                        times.append((perf_counter_ns()-start)/1e3)
                finally:
                    if trace:
                        tracemalloc.stop()
        costs[method] = dict(p50_us=round(float(np.median(times)), 2),
                             p95_us=round(float(np.percentile(times, 95)), 2),
                             traced_median_bytes=int(np.median(sizes)), traced_max_bytes=max(sizes))
    return costs


def follow_up(folder):
    model, init = load(folder)
    audit_cases = [audit(model, seed, 48, 4, name)
                   for seed, name in ((97219, "matched"), (97227, "matched"), (97227, "reversed"))]
    return dict(seed=init, audit=audit_cases, iterations=128,
                costs={n: benchmark(model, n, 97000) for n in (48, 64)})

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--first", type=int, default=96000)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 48])
    p.add_argument("--budget", type=int, default=6)
    p.add_argument("--minimum", type=int, default=4)
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--batch-only", action="store_true")
    args = vars(p.parse_args())
    diagnostics = args.pop("diagnostics")
    print(json.dumps(follow_up(args["paths"][0]) if diagnostics else run(**args)))
