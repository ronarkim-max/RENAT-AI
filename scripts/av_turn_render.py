"""Reversible, synthetic-only MP4 choice and alignment. Never accepts a user work."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from genesis import av_latent as net, world
from scripts import av_texture as task
from scripts.av_pair_eval import load


def decode(path):
    def raw(*args):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
                                        *args, "-"], timeout=30)
    f = np.frombuffer(raw("-an", "-pix_fmt", "gray", "-f", "rawvideo"), np.uint8).reshape(-1, 24, 24)
    a = np.frombuffer(raw("-vn", "-ac", "1", "-ar", str(task.SR), "-f", "f32le"), "<f4")
    if len(f) != task.N or len(a) < task.N*task.SAMPLES:
        raise ValueError("short decode")
    return f.astype(np.float32)/255, a[:task.N*task.SAMPLES]


def render(path, f, a):
    if world.render_mp4(f, a, task.FPS, task.SR, path, scale=1) is None:
        raise RuntimeError("FFmpeg required")
    return task.features(*decode(path))


def choose(model, observed):
    v, a = [np.stack(x) for x in zip(*observed)]
    scores = model.forward(v, a)
    best = int(scores.max(axis=1).argmax())
    return best, int(scores[best].argmax()) - net.RADIUS, float(scores.max())


def shift_copy(audio, measured):
    if abs(measured) > net.RADIUS:
        raise ValueError("outside search")
    n = measured * task.SAMPLES
    result = np.zeros_like(audio)
    if n >= 0:
        result[:len(audio)-n] = audio[n:]
    else:
        result[-n:] = audio[:n]
    return result


def trial(model, seed, dwell):
    f, tracks, injected = task.render(seed, variants=4, turns=True, dwell=dwell)
    order = np.random.default_rng([seed, 8801]).permutation(4)
    # The model sees decoded candidates in random order. Only this generated
    # score has an explicit objective of zero lag and a known timbre mapping.
    with TemporaryDirectory() as tmp:
        observations = [render(Path(tmp)/f"{i}.mp4", f, tracks[j]) for i, j in enumerate(order)]
        index, lag, similarity = choose(model, observations)
        original = tracks[order[index]]
        fixed = shift_copy(original, lag)
        again = render(Path(tmp)/"candidate.mp4", f, fixed)
        _, after, score_after = choose(model, [again])
    rule_ok = int(order[index]) == 0
    return dict(seed=seed, dwell=dwell, injected=injected, measured=lag, after=after,
                mapping_ok=rule_ok, similarity=round(similarity, 5), after_score=round(score_after, 5),
                exact=rule_ok and injected == lag, restored=rule_ok and injected == lag and after == 0,
                padded_frames=abs(lag))


def run(path, first, count, dwell):
    if first < 0 or not 1 <= count <= 256 or first+count >= 100000:
        raise ValueError("invalid development range")
    model, seed = load(path)
    if model.video.meta["recipe"] not in ("turns", "rates", "joint"):
        raise ValueError("turn model required")
    rows = [trial(model, first+i, dwell) for i in range(count)]
    return dict(recipe=model.video.meta["recipe"], init=seed, count=count,
                exact=sum(x["exact"] for x in rows), restored=sum(x["restored"] for x in rows),
                zero_before=sum(x["injected"] == 0 for x in rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--first", type=int, default=87000)
    parser.add_argument("--dwell", type=int, default=3)
    print(json.dumps(run(**vars(parser.parse_args()))))

