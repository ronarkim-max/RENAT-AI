"""TC-01 blind pairwise package: render works from two search conditions as short clips and pair them A/B.

Picks works at random (seeded, no cherry-picking) from the elites of two QD runs, renders each executed work as
one MP4 (image tile | light tile | point-cloud tile, mixed audio), shuffles the side per pair, and writes
  out/pairs/pNN-A.mp4, pNN-B.mp4, out/index.html (rating form, local only), out/KEY.json (which side is which).
Only the sha256 of KEY.json is meant to be published before the ratings are in.
  python scripts/tc_blind_pairs.py --a var/qd/random-0.json --b var/qd/map-elites-struct-0.json --n 6 --out var/tc-blind
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from genesis.compile import compile_plan  # noqa: E402
from genesis.world import execute, write_wav  # noqa: E402

H = 64


def _tile_points(pts, T):
    if pts is None:
        return None
    pts = np.asarray(pts, float)
    if pts.ndim == 2:  # (N,3) static
        pts = np.repeat(pts[None], T, 0)
    idx = np.linspace(0, len(pts) - 1, T).astype(int)
    out = np.zeros((T, H, H))
    for t, i in enumerate(idx):
        p = pts[i][:, :2]
        lo, hi = p.min(0), p.max(0)
        q = ((p - lo) / np.maximum(hi - lo, 1e-9) * (H - 3) + 1).astype(int)
        out[t, q[:, 1], q[:, 0]] = 1.0
    return out


def render(plan, path, seed=7, dur=6.0):
    doc = compile_plan(plan, seed=seed, duration_s=dur)
    res = execute(doc)
    fps, sr = doc["world"]["clock"]["frame_rate"], doc["world"]["clock"]["sample_rate"]
    T = int(dur * fps)
    tiles, audio = [], []
    for k, v in res["outputs"].items():
        port = k.split(".", 1)[1]
        v = np.asarray(v)
        if port == "frames":
            f = v[np.linspace(0, len(v) - 1, T).astype(int)]
            f = (f - f.min()) / max(f.max() - f.min(), 1e-9)
            w = f.shape[2] * H // f.shape[1]
            tiles.append(np.stack([np.array(np.kron(x, np.ones((1, 1))))[:: max(1, f.shape[1] // H), :: max(1, f.shape[2] // w)][:H, :w] for x in f]))
        elif port == "light":
            lv = v[np.linspace(0, len(v) - 1, T).astype(int)]
            lv = (lv - lv.min()) / max(lv.max() - lv.min(), 1e-9) if np.ptp(lv) > 0 else np.clip(lv, 0, 1)
            tiles.append(np.repeat(lv[:, None, None], H, 1).repeat(H, 2))
        elif port == "points":
            tiles.append(_tile_points(v, T))
        elif port == "audio":
            a = v.mean(1) if v.ndim == 2 else v
            audio.append(a[: int(dur * sr)])
    tiles = [t for t in tiles if t is not None]
    frames = np.concatenate([t[:, :H] for t in tiles], 2) if tiles else np.zeros((T, H, H))
    frames = np.pad(frames, ((0, 0), (0, 0), (0, (-frames.shape[2]) % 2)))
    a = None
    if audio:
        n = min(len(x) for x in audio)
        a = np.sum([x[:n] for x in audio], 0)
        a = a / max(np.abs(a).max(), 1e-9) * 0.8
    f8 = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    with tempfile.TemporaryDirectory() as td:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{f8.shape[2]}x{H}", "-r", str(fps), "-i", "-"]
        if a is not None:
            write_wav(Path(td) / "a.wav", a, sr)
            cmd += ["-i", str(Path(td) / "a.wav"), "-c:a", "aac", "-b:a", "96k", "-shortest"]
        cmd += ["-vf", f"scale={f8.shape[2]*4}:{H*4}:flags=neighbor,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "23", "-map_metadata", "-1", str(path)]
        subprocess.run(cmd, input=f8.tobytes(), check=True, timeout=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    A, B = (json.loads(Path(x).read_text()) for x in (a.a, a.b))
    ea, eb = rng.sample(sorted(A["elites"]), a.n), rng.sample(sorted(B["elites"]), a.n)
    out = Path(a.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    key = {"conditions": {"X": A["method"], "Y": B["method"]}, "pairs": []}
    for i, (ca, cb) in enumerate(zip(ea, eb)):
        flip = rng.random() < 0.5
        left, right = (("Y", B["elites"][cb]), ("X", A["elites"][ca])) if flip else (("X", A["elites"][ca]), ("Y", B["elites"][cb]))
        render(left[1]["plan"], out / "pairs" / f"p{i:02d}-A.mp4")
        render(right[1]["plan"], out / "pairs" / f"p{i:02d}-B.mp4")
        key["pairs"].append({"pair": i, "A": left[0], "B": right[0]})
    kb = json.dumps(key, indent=1).encode()
    (out / "KEY.json").write_bytes(kb)
    print(json.dumps({"pairs": a.n, "key_sha256": hashlib.sha256(kb).hexdigest()}))


if __name__ == "__main__":
    main()
