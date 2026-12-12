"""Development comparisons on generated material, never on registered holdouts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from genesis import av_relation as net
from genesis.av_latent import RADIUS
from scripts import av_texture as task
from scripts.av_binding_eval import record
from scripts.av_relation_train import load
from scripts.av_turn_eval import known_rule


def polynomial(x):
    i, j = np.triu_indices(x.shape[-1])
    return np.concatenate([np.ones((*x.shape[:-1], 1)), x, x[..., i]*x[..., j]], axis=-1)


def fit_controls():
    # Same directional observations, same training renders. Give the regressions
    # both the SIMULATED true interval and offset for training. At evaluation
    # choose the interval by agreement with the surviving acoustic packets.
    gram = np.eye(28)*1e-4
    cross = np.zeros((28, 4))
    for seed in range(100000, 100512):
        d = (1, 2, 4)[(seed-100000) % 3]
        v, a, offset = task.example(seed, turns=True, dwell=d)
        pairs, _ = net.observations(v[None])
        x = polynomial(pairs[0, d-1])
        y = np.eye(4)[a[offset:offset+len(x)].argmax(-1)]
        gram += x.T @ x
        cross += x.T @ y
    return np.linalg.solve(gram[:7, :7], cross[:7]), np.linalg.solve(gram, cross)


def select(values, visible, gap):
    """Infer which interval agrees with sound outside the gap (no updates)."""
    ok = ~gap
    if not ok.any() or np.any(visible[ok] < 0):
        raise ValueError("missing visible labels")
    # Values are log probabilities for the learned model, indicator regression
    # scores for controls. Higher agreement gives the preferred interval.
    choice = (values[:, ok] * np.eye(4)[visible[ok]]).sum(axis=(1, 2)).argmax()
    return values[choice, gap].argmax(-1), int(choice) + 1


def observed(frames, damaged, mask):
    if (mask.dtype != bool or mask.shape != (task.N,) or len(frames) != task.N
            or not mask.any() or mask[:RADIUS].any() or mask[-RADIUS:].any()
            or mask[RADIUS:-RADIUS].all()):
        raise ValueError("expected an interior gap and surviving samples")
    packets = damaged.reshape(task.N, task.SAMPLES).copy()
    packets[mask] = 0
    v, a = task.features(frames, packets.ravel())
    code = a.argmax(1)
    code[mask] = -1
    palette = np.zeros((4, task.SAMPLES))
    for k in range(4):
        indices = np.flatnonzero(code == k)
        if len(indices):
            palette[k] = packets[indices[0]]
    return v, code[RADIUS:-RADIUS], mask[RADIUS:-RADIUS], palette


def decode(model, video, visible, gap):
    logits, clock = model.predict(video[None])
    d = int(clock[0].argmax())
    return ((logits[0, d, gap].argmax(-1), d+1), select(logits[0], visible, gap))


def gap_outputs(models, controls, frames, damaged, mask, seed):
    v, visible, gap, palette = observed(frames, damaged, mask)
    pairs, _ = net.observations(v[None])
    x = polynomial(pairs[0])
    predictions = {}
    linear, quadratic = controls
    predictions["linear"] = select(x[..., :7] @ linear, visible, gap)
    predictions["quadratic"] = select(x @ quadratic, visible, gap)
    # Purely visual estimates cannot consult the remaining timbre sequence.
    order = np.random.default_rng([seed, 54]).permutation(len(v))
    for key, model in models.items():
        (video, picked), audio = decode(model, v, visible, gap)
        predictions[key+"_video"] = video, picked
        if not key.startswith("init"):
            predictions[key+"_context"] = audio
            predictions[key+"_shuffled"] = decode(model, v[order], visible, gap)[0]
    return predictions, palette


def gap_evaluation(models, controls, first, count, dwell):
    stats, distinct, passing, observed_symbols = {}, {}, {}, set()
    for seed in range(first, first+count):
        f, tracks, _ = task.render(seed, turns=True, dwell=dwell, synchronous=True)
        clean = tracks[0].reshape(task.N, task.SAMPLES)
        mask = np.zeros(task.N, dtype=bool)
        start = int(np.random.default_rng([seed, 411]).integers(20, 101))
        mask[start:start+24] = True
        damaged = clean.copy()
        damaged[mask] = 0
        outputs, palette = gap_outputs(models, controls, f, damaged.ravel(), mask, seed)
        oracle = known_rule(task.features(f, damaged.ravel())[0], dwell)
        outputs["known_rule"] = oracle[mask].argmax(-1), dwell
        target = clean[mask]
        truth = task.features(f, tracks[0])[1][mask].argmax(-1)
        observed_symbols.add(tuple(truth))
        for name, (symbols, chosen) in outputs.items():
            s = stats.setdefault(name, Counter())
            copy = damaged.copy()
            copy[mask] = palette[symbols]
            np.testing.assert_array_equal(copy[~mask], clean[~mask])
            diff = copy[mask] - target
            success = bool(np.all(diff == 0))
            s["symbols"] += int(np.sum(symbols == truth))
            s["packets"] += int(np.all(diff == 0, axis=1).sum())
            s["clips"] += int(success)
            s["intervals"] += int(chosen == dwell)
            s["energy_error"] += float(np.sum(diff**2) / np.sum(target**2))
            distinct.setdefault(name, set()).add(tuple(symbols))
            if success:
                passing.setdefault(name, set()).add(tuple(symbols))
    for name, s in stats.items():
        s["energy_error"] = round(s["energy_error"]/count, 6)
        s["distinct_answers"] = len(distinct[name])
        s["distinct_passing"] = len(passing.get(name, set()))
    return dict(first=first, count=count, dwell=dwell, masked_packets=count*24,
                distinct_targets=len(observed_symbols), results=stats)

def binding(models, first, count, dwell):
    totals = {}
    for seed in range(first, first+count):
        f, tracks, lag = task.render(seed, variants=4, turns=True, dwell=dwell)
        rng = np.random.default_rng([seed, 9001])
        order = rng.permutation(4)
        truth = int(np.flatnonzero(order == 0)[0])
        v, a = [np.stack(z) for z in zip(*(task.features(f, tracks[j]) for j in order))]
        shuffled = v[:, rng.permutation(len(f))]
        for key, model in models.items():
            record(totals.setdefault(key, Counter()), model.scores(v, a), truth, lag)
            if not key.startswith("init"):
                s = totals.setdefault(key+"_shuffled", Counter())
                record(s, model.scores(shuffled, a), truth, lag)
    return dict(first=first, count=count, dwell=dwell, results=totals)


def run(paths, count, first, dwells, mode):
    if not 0 < count <= 1024 or first < 0 or first + count > 100000:
        raise ValueError("invalid development range")
    models = {}
    for path in paths:
        model, seed = load(path)
        key = "relation_" + str(seed)
        if key in models:
            raise ValueError("duplicate seed")
        models[key] = model
        models["init_"+str(seed)] = net.Relation(seed)
    if mode == "binding":
        return {str(d): binding(models, first, count, d) for d in dwells}
    controls = fit_controls()
    return {str(d): gap_evaluation(models, controls, first, count, d) for d in dwells}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--first", type=int, default=92000)
    p.add_argument("--dwells", type=int, nargs="+", default=[3])
    p.add_argument("--mode", choices=["gap", "binding"], default="gap")
    print(json.dumps(run(**vars(p.parse_args()))))
