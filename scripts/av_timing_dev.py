"""Run with PYTHONPATH=. python scripts/av_timing_dev.py. Self-generated dev data only."""
import copy
import json
import tracemalloc
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import av_timing, works, world
from genesis.compile import compile_plan, media_kinds


def accents(seed, lag):
    """Six seconds. Independently sampled particle births and audio grains."""
    def events(s):
        rng = np.random.default_rng(s)
        a = np.zeros(1200)
        for i in range(100, 1100, 125):
            j = i + rng.integers(50)
            a[j:j + 14] = 1
        return a

    light = events(seed)
    sound = events(seed + 1000) if lag is None else np.roll(light, round(lag * 200 / 24))
    return dict(sources=[dict(id="a", shape="sensor", values=sound.tolist()),
                         dict(id="v", shape="sensor", values=light.tolist()),
                         dict(id="pan", shape="step", t0=3)],
                media=[dict(id="g", type="granular_audio", params=dict(grain_rate_max=360)),
                       dict(id="st", type="stereo_pan"),
                       dict(id="p", type="particle_video", params=dict(life_frames=3, spawn_max=70))],
                routes=[["a.out", "g.density"], ["v.out", "p.density"],
                        ["g.audio", "st.audio"], ["pan.out", "st.pan"]])


def decode(path):
    def read(*args):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), *args, "-"])
    frames = np.frombuffer(read("-an", "-vf", "scale=96:64", "-pix_fmt", "gray", "-f", "rawvideo"),
                           np.uint8).reshape(-1, 64, 96).astype(np.float32) / 255
    audio = np.frombuffer(read("-vn", "-f", "f32le"), "<f4").reshape(-1, 2)
    return frames, audio


def corrected_copy(plan, observation):
    """Only for this generated fixture whose explicit target is zero lag."""
    if observation["status"] != "matched":
        return None
    candidate = copy.deepcopy(plan)
    source = candidate["sources"][0]
    x = np.asarray(source["values"])
    offset = round(observation["lag_ms"] * len(x) / 6000)
    indices = np.arange(len(x)) + offset
    valid = (indices >= 0) & (indices < len(x))
    y = np.zeros_like(x)
    y[valid] = x[indices[valid]]
    source["values"] = y.tolist()
    return candidate


def noisy_accents(seed, *, control=False):
    """Return a fresh plan and its injected frame offset (None for independent events)."""
    rng = np.random.default_rng(seed)
    lag = int(rng.integers(-7, 8))
    if control:
        lag = None
    plan = accents(seed, lag)
    for src in plan["sources"][:2]:
        values = np.asarray(src["values"])
        src["values"] = (values * .75 + rng.uniform(0, .18, len(values))).tolist()
    plan["media"][0]["params"]["grain_rate_max"] = 100
    plan["media"][2]["params"].update(spawn_max=18, life_frames=8)
    return plan, lag


def stress(first=100):
    """Wider lag range, lower event density and independent backgrounds."""
    counts = Counter()
    for seed in range(first, first + 100):
        plan, lag = noisy_accents(seed)
        doc = compile_plan(plan, seed=seed, duration_s=6)
        res = world.execute(doc)
        audio = works._mix(res, media_kinds(plan), doc["edges"])
        frames = res["outputs"]["p.frames"]
        pred = av_timing.observe(frames, audio, 24, 22050)["lag_frames"]
        counts["abstain" if pred is None else "error_" + str(abs(lag - pred))] += 1
        reverse = av_timing.observe(frames, audio[::-1], 24, 22050)
        counts["reverse_abstain" if reverse["lag_frames"] is None else "reverse_match"] += 1
    return counts


def controls(first):
    matches = Counter()
    for seed in range(first, first + 200):
        plan = accents(seed, None)
        doc = compile_plan(plan, seed=seed, duration_s=6)
        res = world.execute(doc)
        audio = works._mix(res, media_kinds(plan), doc["edges"])
        r = av_timing.observe(res["outputs"]["p.frames"], audio, 24, 22050)
        matches[r["status"]] += 1
    return matches


def run():
    counts = Counter()
    times = []
    for seed in range(30):
        for lag in (-5, -2, 0, 2, 5, None):
            plan = accents(seed, lag)
            doc = compile_plan(plan, seed=seed, duration_s=6)
            res = world.execute(doc)
            audio = works._mix(res, media_kinds(plan), doc["edges"])
            start = perf_counter()
            r = av_timing.observe(res["outputs"]["p.frames"], audio, 24, 22050)
            times.append(1000 * (perf_counter() - start))
            found = r["lag_frames"]
            if lag is None:
                counts["control_abstain" if found is None else "control_match"] += 1
            elif found is None:
                counts["abstain_" + r["status"]] += 1
            else:
                counts["error_" + str(abs(found - lag))] += 1
            counts[r["mode"]] += 1
    tracemalloc.start()
    av_timing.observe(res["outputs"]["p.frames"], audio, 24, 22050)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps(dict(peak_traced_bytes=peak, counts=counts, ms_p50_p95=np.percentile(times, [50, 95]).round(3).tolist())))
    print(json.dumps(dict(stress=stress(), replication=stress(500), stress900=stress(900),
                          fresh=stress(3000), controls=controls(2000), fresh_controls=controls(4000))))
    with tempfile.TemporaryDirectory() as td:
        for lag in (-5, 0, 5):
            case = dict(id="accents", brief="paired accents", seed=3, duration_s=6)
            plan = accents(3, lag)
            result = works.render_plan(plan, case, Path(td), probe_timing=True)
            frames, audio = decode(Path(td) / "work.mp4")
            energy = np.mean(audio[:6*22050].reshape(2, -1, 2) ** 2, axis=1)
            decoded = av_timing.observe(frames, audio, 24, 22050)
            corrected = None
            if decoded["lag_frames"]:
                candidate = corrected_copy(plan, decoded)
                works.render_plan(candidate, case, Path(td) / "candidate")
                fixed = decode(Path(td) / "candidate" / "work.mp4")
                corrected = av_timing.observe(*fixed, 24, 22050)
            print(json.dumps(dict(lag=lag, before=result["av_timing"],
                                  decoded=decoded, corrected=corrected,
                                  channel_power=energy.astype(float).round(8).tolist())))


if __name__ == "__main__":
    run()
