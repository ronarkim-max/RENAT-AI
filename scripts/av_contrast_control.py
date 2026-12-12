"""Unregistered development control. Synchronous synthetic gratings only. CPU, no external inputs."""
import json
import tempfile
from pathlib import Path

import numpy as np

from genesis.av_active import verify_all
from genesis.av_latent import RADIUS
from genesis.av_relation import Relation, orientation_frames
from scripts import av_relation_train as trainer
from scripts import av_texture as render
from scripts.av_active_eval import Packets


def examples():
    # 12 independent works per dwell, never in 100000..100511. Same 24 masked frames across variants.
    for seed in list(range(73000, 73048)) + list(range(76000, 76048)):
        dwell = 1 + seed % 4
        frames, tracks, _ = render.render(seed, turns=True, dwell=dwell, synchronous=True)
        n = len(frames)
        t = np.arange(n)
        mask = (t >= 60) & (t < 84)
        pcm = tracks[0].reshape(n, -1).copy()
        truth = render.harmonic_features(pcm[mask].ravel()).argmax(1)
        pcm[mask] = np.nan
        # An exposure envelope keeps orientation, clock, and soundtrack unchanged.
        gain = .625 + .375 * np.cos(2 * np.pi * t / 31)
        changed = .5 + (frames - .5) * gain[:, None, None]
        if seed < 76000:
            conditions = (("original", frames), ("fade", changed))
        else:
            # Disjoint confirmation: different frequency, 8-bit rounding and sensor noise.
            rng = np.random.default_rng([seed, 808])
            envelope = .55 + .35 * np.cos(2 * np.pi * t / 19 + .6)
            noisy = .45 + (frames - .5) * envelope[:, None, None] + rng.normal(0, .009, frames.shape)
            conditions = (("new_quantized", np.round(np.clip(noisy, 0, 1) * 255) / 255),)
        for kind, image in conditions:
            yield kind, dwell, render.visual_features(image), pcm, mask, truth
            yield kind + "_normalized", dwell, render.visual_features(orientation_frames(image)), pcm, mask, truth


def evaluate(model, cases):
    totals = {}
    for kind, dwell, v, pcm, mask, truth in cases:
        key = f"{kind}/" + ("untrained_dwell_3" if dwell == 3 else "seen_dwells")
        r = totals.setdefault(key, dict(works=0, symbols=0, correct=0, complete=0, emitted=0,
                                        wrong_emitted=0, checked_correct=0, oracle_clock_correct=0))
        lp, clock = model.predict(v[None])
        preds = lp[0, :, mask[RADIUS:-RADIUS], :].argmax(-1)
        choice = preds[:, int(clock[0].argmax())]
        r["works"] += 1
        r["symbols"] += len(truth)
        r["correct"] += int((choice == truth).sum())
        r["complete"] += int(np.array_equal(choice, truth))
        r["oracle_clock_correct"] += int((preds[:, dwell - 1] == truth).sum())
        packets = Packets(pcm, mask, include_edges=True)
        result = verify_all(model, v, mask, packets.read_many)
        if result.symbols is not None:
            r["emitted"] += 1
            r["wrong_emitted"] += int(not np.array_equal(result.symbols, truth))
            r["checked_correct"] += int(np.array_equal(result.symbols, truth))
    return totals


def run():
    cases = list(examples())
    results = {}
    for seed in (17, 29, 41):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch) / "synthetic"
            report = trainer.train(folder, seed=seed, steps=500, count=512)
            model, _ = trainer.load(folder)
            results[str(seed)] = dict(parameters=report["n_params"], parameter_bytes=report["param_bytes"],
                                      initial=evaluate(Relation(seed), cases), trained=evaluate(model, cases))
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
