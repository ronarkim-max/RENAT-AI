"""Paired comparison. Supply an exported av_timing.py from the earlier commit."""
import argparse
import importlib.util
import json
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import av_timing, works, world
from genesis.compile import compile_plan, media_kinds
from scripts.av_timing_dev import accents, decode, noisy_accents


def outcome(observation, lag):
    got = observation["lag_frames"]
    if got is None:
        return "abstain"
    if lag is None:
        return "false_match"
    return "exact" if got == lag else "error_" + str(abs(got - lag))


def compare(reference, first, count, encoded):
    probes = {"base": reference.observe, "candidate": av_timing.observe}
    results = {name: {} for name in probes}
    times = {name: [] for name in probes}
    transitions = Counter()
    mismatches = []
    for i in range(count):
        for label, seed in [("noisy", first + i), ("noisy_control", first + 2*count + i),
                            ("clean_control", first + 4*count + i)]:
            if label == "clean_control":
                plan, lag = accents(seed, None), None
            else:
                plan, lag = noisy_accents(seed, control=label != "noisy")
            doc = compile_plan(plan, seed=seed, duration_s=6)
            res = world.execute(doc)
            frames = res["outputs"]["p.frames"]
            audio = works._mix(res, media_kinds(plan), doc["edges"])
            pairs = [(label, frames, audio, lag)]
            if label == "noisy":
                pairs.append(("reversed", frames, audio[::-1], None))
                if i < encoded:
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / "sample.mp4"
                        world.render_mp4(frames, audio, 24, 22050, path)
                        pairs.append(("decoded", *decode(path), lag))
            for kind, video, pcm, truth in pairs:
                decision = {}
                names = list(probes)
                if i % 2:
                    names.reverse()
                for name in names:
                    start = perf_counter()
                    r = probes[name](video, pcm, 24, 22050)
                    times[name].append((perf_counter() - start) * 1000)
                    decision[name] = outcome(r, truth)
                    results[name].setdefault(kind, Counter())[decision[name]] += 1
                    if decision[name] not in ("abstain", "exact"):
                        mismatches.append([name, kind, seed, truth, r["lag_frames"], r["mode"]])
                if kind == "noisy":
                    transitions[decision["base"] + "/" + decision["candidate"]] += 1
    return dict(first=first, count=count, encoded=encoded, results=results,
                transitions=transitions, mismatches=mismatches,
                ms_p50_p95={k: np.percentile(v, [50, 95]).round(3).tolist() for k, v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path, help="trusted local baseline Python module")
    parser.add_argument("--first", type=int, default=20000)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--encoded", type=int, default=20)
    args = parser.parse_args()
    if args.count <= 0 or not 0 <= args.encoded <= args.count:
        parser.error("require count > 0 and 0 <= encoded <= count")
    spec = importlib.util.spec_from_file_location("previous", args.reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(json.dumps(compare(module, args.first, args.count, args.encoded)))
