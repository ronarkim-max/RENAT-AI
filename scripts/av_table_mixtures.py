"""Generate fresh local Table transfer works. Training uses separate seed ranges."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from genesis.util import sha256_bytes
from scripts import av_stems

SR = 48000
FPS = 24
START = 400000
TRAIN = 230000
KINDS = ("tone", "near", "same", "melody", "linked")
PITCHES = np.array([220., 277.18263, 329.62756, 440., 554.36526])


def curves(seed, kind):
    if not isinstance(seed, int) or seed < 0 or kind not in KINDS:
        raise ValueError("invalid Table scene")
    rng = np.random.default_rng(seed)
    freq = rng.uniform(180, 765, 2)
    while abs(freq[0]-freq[1]) < 130:
        freq = rng.uniform(180, 765, 2)
    if kind == "near":
        freq[1] = freq[0] + rng.choice([-1, 1])*rng.uniform(8, 39)
    if kind == "same":
        freq[1] = freq[0]
    a = [av_stems.pulse_train(rng)[np.arange(72)*200//FPS]*.8 for _ in range(2)]
    if kind == "linked":
        a[1] = a[0].copy()
    out = []
    for i in range(2):
        pitch = np.full(72, freq[i])
        if kind == "melody":
            # Each new sounding phrase can reuse either instrument's pitch.
            onset = np.flatnonzero((a[i] > 0) & (np.roll(a[i], 1) == 0))
            for j in onset:
                pitch[max(0,j-1):] = rng.choice(PITCHES)
        out.append(dict(level=a[i].tolist(), pitch=pitch.tolist(), phase=rng.random()))
    return out


def read(directory):
    panels = np.stack([np.fromfile(directory/f"panel{i}.u8", "u1").reshape(72,48,64)
                       for i in range(2)])
    mix = np.fromfile(directory/"mix.f64le", "<f8")
    refs = np.stack([np.fromfile(directory/f"target{i}.f64le", "<f8") for i in range(2)])
    if (mix.shape != (SR*3,) or not np.isfinite(refs).all() or not np.array_equal(refs.sum(0), mix)
            or np.min(np.ptp(panels.mean((2,3)), axis=1)) <= 0 or not np.all(refs.std(1)>0)):
        raise ValueError("invalid Table render")
    return panels, mix, refs


def render(directory, seed, kind):
    request = json.dumps(dict(curves=curves(seed, kind)), allow_nan=False)
    directory.mkdir(parents=True, exist_ok=False)
    adapter = Path(__file__).resolve().with_name("av_table_mix.mjs")
    env = dict(os.environ, RENAT_TABLE_LIBRARY=str((directory/"library").resolve()))
    started = perf_counter()
    response = subprocess.run(["node", str(adapter)], cwd=directory,
                              input=request, text=True, stdout=subprocess.PIPE,
                              encoding="utf-8", timeout=90, check=True, env=env)
    rep = json.loads(response.stdout)
    if rep["origin"] != "ai:dev-external(codex)" or rep["sr"] != SR or rep["fps"] != FPS:
        raise ValueError("unexpected author or clock")
    data = read(directory)
    return dict(seed=seed, kind=kind, seconds=round(perf_counter()-started, 4),
                sha256=[sha256_bytes(a.tobytes()) for a in data],
                act=sha256_bytes((directory/"score.act").read_bytes()), **rep)


def generate(directory, start=START, count=24, training=False):
    if not 1 <= count <= 200 or (training and start != TRAIN) or (not training and start < START):
        raise ValueError("invalid scene range for split")
    directory.mkdir(parents=True, exist_ok=False)
    with (directory/"manifest.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for k, kind in enumerate(KINDS):
            for seed in range(start+k*1000, start+k*1000+count):
                rep = render(directory/str(seed), seed, kind)
                f.write(json.dumps(rep, separators=(",", ":"))+"\n")
            f.flush()
            print(kind, count, rep["store"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--start", type=int, default=START)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--training", action="store_true")
    generate(**vars(p.parse_args()))
