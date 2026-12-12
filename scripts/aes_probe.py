"""A1 sensory check (pre-registered in research/genesis/art-2026-12-12/A1-PREREGISTRATION.md): does an external,
pre-trained aesthetic predictor (Audiobox Aesthetics, CC-BY 4.0, vendored in third_party/) actually hear defects in
RENAT's own rendered works, and does it tell an intentionally plain control apart from the law-driven pieces?
  python scripts/aes_probe.py <checkpoint.pt> <out.json>
Each piece is decoded to 16 kHz mono, cut into 10 s windows, and scored clean and with fixed defects."""
import json
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, "third_party")
from audiobox_aesthetics.infer import initialize_predictor  # noqa: E402

SR = 16000
R = "research/genesis/tc/artwork-2026-12-11/render/"
PIECES = {"laws": "piece-laws.mp3", "laws-slowed": "piece-laws-slowed.mp3", "expanded": "piece-expanded.mp3", "control-noise": "piece-control.mp3"}


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def defects(x, rng):
    peak = np.max(np.abs(x)) + 1e-9
    out = {"clean": x}
    out["clip+12dB"] = np.clip(x * 4.0, -peak, peak)
    out["noise-snr10"] = x + rng.normal(0, np.std(x) / np.sqrt(10), x.shape).astype(np.float32)
    d = x.copy()
    for s in range(0, len(d), SR):  # 100 ms dropouts every second
        d[s:s + SR // 10] = 0
    out["dropouts"] = d
    k = np.exp(-2 * np.pi * 1500 / SR)  # one-pole low-pass at 1.5 kHz (muffled)
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc = (1 - k) * v + k * acc
        y[i] = acc
    out["lowpass1.5k"] = y
    out["bitcrush4"] = np.round(x / peak * 7) / 7 * peak
    return out


def main(ckpt, out_path):
    pred = initialize_predictor(ckpt)
    rng = np.random.default_rng(0)
    res = {}
    for name, f in PIECES.items():
        x = decode(R + f)
        for cond, y in defects(x, rng).items():
            wins = [y[i:i + 10 * SR] for i in range(0, len(y) - 10 * SR + 1, 10 * SR)]
            batch = [{"path": torch.tensor(w).unsqueeze(0), "sample_rate": SR} for w in wins]
            scores = pred.forward(batch)
            res[f"{name}/{cond}"] = {ax: [float(s[ax]) for s in scores] for ax in ("CE", "CU", "PC", "PQ")}
            print(name, cond, {ax: round(float(np.mean(v)), 2) for ax, v in res[f"{name}/{cond}"].items()}, flush=True)
    json.dump({"model": "audiobox-aesthetics (CC-BY 4.0)", "windows_s": 10, "scores": res}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
