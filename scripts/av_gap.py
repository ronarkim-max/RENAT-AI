"""Development transfer: restore a missing sound interval in a generated score.

No ground-truth samples enter infer(). The score is known to be synchronous.
Each visible timbre repeats a short packet, so a correct symbol can be rendered
by copying a visible packet. This assumption does not hold for arbitrary music.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from genesis import av_latent as net
from scripts import av_texture as task
from scripts.av_pair_eval import load


def context(x):
    return np.lib.stride_tricks.sliding_window_view(x, 5, axis=0).reshape(len(x)-4, -1)


def ridge(x, labels, gap):
    # Fit a local, disposable readout to visible frames only. Use the same
    # context span and regularization for trained and random representations.
    known = x[~gap]
    z = (x - known.mean(0)) / np.maximum(known.std(0), 1e-6)
    a = np.column_stack([z, np.ones(len(z))])
    s = a[~gap]
    w = np.linalg.solve(s.T @ s + np.eye(s.shape[1])*.1, s.T @ np.eye(4)[labels[~gap]])
    return (a[gap] @ w).argmax(1)


def infer(models, video, damaged, mask):
    if (mask.dtype != bool or mask.shape != (task.N,) or len(video) != task.N or
            not mask.any() or mask[4:-4].all() or mask[:4].any() or mask[-4:].any()):
        raise ValueError("expected interior frame mask")
    # Deleting masked samples here makes even accidental input leakage testable.
    packets = damaged.reshape(task.N, task.SAMPLES).copy()
    packets[mask] = 0
    v, a = task.features(video, packets.ravel())
    symbols = a.argmax(axis=1)
    symbols[mask] = -1
    gap = mask[4:-4]
    labels = symbols[4:-4]
    result = {}
    raw = net.windows(v[None])[0]
    raw9 = np.lib.stride_tricks.sliding_window_view(v, 9, axis=0).reshape(len(gap), -1)
    result["linear"] = ridge(raw9, labels, gap)
    # Use the kernel form of ridge regression to avoid fitting hundreds of
    # terms on ~100 local observations. Kernel trick, degree two, same 9 frames.
    z = (raw9 - raw9[~gap].mean(0)) / np.maximum(raw9[~gap].std(0), 1e-6)
    K = (1 + z @ z[~gap].T / z.shape[1])**2
    beta = np.linalg.solve(K[~gap] + np.eye((~gap).sum())*.1, np.eye(4)[labels[~gap]])
    result["quadratic"] = (K[gap] @ beta).argmax(1)
    for name, model in models.items():
        h, embedding = model.video.forward(raw)
        if getattr(model.video, "meta", {}).get("recipe") == "joint":
            result[name+"_direct"] = embedding[2:-2][gap].argmax(axis=1)
        result[name] = ridge(context(embedding), labels, gap)
        result[name+"_hidden"] = ridge(context(h), labels, gap)
    result["audio_mode"] = np.full(gap.sum(), np.bincount(labels[~gap]).argmax())
    # A palette from intact samples only. A missing symbol remains silent.
    palette = np.zeros((4, task.SAMPLES))
    for k in range(4):
        indices = np.flatnonzero(symbols == k)
        if len(indices):
            palette[k] = packets[indices[0]]
    restored = {}
    for name, pred in result.items():
        copy = packets.copy()
        copy[mask] = palette[pred]
        restored[name] = copy.ravel()
    return restored


def evaluate(paths, first, count, dwell):
    if not 0 < count <= 1024 or first < 0 or first+count >= 100000:
        raise ValueError("invalid development range")
    models = {}
    for path in paths:
        model, seed = load(path)
        name = model.video.meta["recipe"]
        models[name+"_"+str(seed)] = model
        models["init_"+str(seed)] = net.Pair(seed)
    stats = {}
    for seed in range(first, first+count):
        f, tracks, _ = task.render(seed, turns=True, dwell=dwell, synchronous=True)
        clean = tracks[0].reshape(task.N, task.SAMPLES)
        mask = np.zeros(task.N, bool)
        start = int(np.random.default_rng([seed, 411]).integers(20, 101))
        mask[start:start+24] = True
        damaged = clean.copy()
        damaged[mask] = 0
        outputs = infer(models, f, damaged.ravel(), mask)
        target = clean[mask]
        for name, value in outputs.items():
            observed = value.reshape(clean.shape)
            np.testing.assert_array_equal(observed[~mask], clean[~mask])
            diff = observed[mask] - target
            s = stats.setdefault(name, Counter())
            s["packets"] += int(np.all(diff == 0, axis=1).sum())
            s["clips"] += int(np.all(diff == 0))
            s["energy_error"] += float(np.sum(diff**2) / np.sum(target**2))
    for s in stats.values():
        s["energy_error"] = round(s["energy_error"]/count, 6)
    return dict(first=first, count=count, dwell=dwell, masked_packets=24*count, results=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--first", type=int, default=89000)
    parser.add_argument("--dwell", type=int, default=3)
    print(json.dumps(evaluate(**vars(parser.parse_args()))))
