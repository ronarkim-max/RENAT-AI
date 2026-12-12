"""CPU-only analytic renderer -> Experience manifest -> two local TinyNets.

No external weights or source media. Each run requires a new output directory.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import av_latent as net, works, world
from genesis.compile import compile_plan, media_kinds
from genesis.experience import ExperienceRegistry
from genesis.nn import TinyNet
from genesis.util import sha256_bytes, sha256_obj
from scripts import av_texture
from scripts.av_timing_dev import accents


def simulation(seed, regular=False):
    """Random irregular pulses with independent backgrounds, one known delay."""
    rng = np.random.default_rng(seed)
    lag = int(rng.integers(-7, 8))
    plan = accents(seed, 0)
    pressure = np.zeros(1200)
    i = 100
    while i < 1080:
        pressure[i:i + rng.integers(9, 22)] = rng.uniform(.55, 1.)
        i += int(rng.integers(70, 161))
    if regular:
        pressure.fill(0)
        period = int(rng.integers(100, 146))
        jitter = int(rng.integers(25, 66))
        for start in range(90, 1080, period):
            i = start + int(rng.integers(jitter))
            pressure[i:i + rng.integers(10, 20)] = rng.uniform(.6, .95)
    shift = round(lag * 200 / 24)
    # Onsets are interior. No circular samples or zero-padding cues in noise.
    for src, off in zip(plan["sources"], (shift, 0)):
        density = np.interp(np.arange(1200) - off, np.arange(1200), pressure)
        src["values"] = np.clip(density + rng.uniform(0, rng.uniform(.08, .25), len(density)), 0, 1).tolist()
    plan["media"][0]["params"].update(grain_rate_max=int(rng.integers(75, 180)))
    plan["media"][2]["params"].update(spawn_max=int(rng.integers(12, 35)), life_frames=int(rng.integers(4, 15)))
    doc = compile_plan(plan, seed=seed, duration_s=6)
    res = world.execute(doc)
    audio = works._mix(res, media_kinds(plan), doc["edges"])
    video = res["outputs"]["p.frames"]
    return (*net.features(video, audio), lag + net.RADIUS)


def manifest_data(folder, count, recipe):
    if not 16 <= count <= 4096:
        raise ValueError("development run size outside bounds")
    start = 100000
    def example(i):
        if recipe in ("rates", "joint"):
            return av_texture.example(i, turns=True, dwell=(1, 2, 4)[(i-start) % 3])
        if recipe == "turns":
            return av_texture.example(i, turns=True)
        if recipe == "texture" or (recipe in ("mixed", "replay") and i % 2):
            return av_texture.example(i)
        return simulation(i, recipe != "irregular")

    data = tuple(np.stack(a) for a in zip(*(example(i) for i in range(start, start + count))))
    v, a, labels = data
    if (not all(np.isfinite(x).all() for x in data) or np.any(v.std(1)[:, 0] <= 0)
            or np.any(a.std((1, 2)) <= 0) or not np.all((labels > 0) & (labels < net.REJECT-1))):
        raise ValueError("invalid simulated observations")
    registry = ExperienceRegistry(folder / "experience.jsonl")
    record = registry.append(dict(
        id=f"av-simulation-{start}-{count}", kind="evidence", origin="simulation",
        task="estimate audio offset from rendered accents", family="synthetic-av-v1", recipe=recipe,
        split="train", rights=dict(license="self-generated", consent=True, uses=["analysis", "train"]),
        verification=dict(status="passed", checks=["finite", "nonconstant", "interior-offset"]),
        seeds=[start, start+count], hashes=[sha256_bytes(x.tobytes()) for x in data]))
    registry.verify()
    manifest = registry.training_manifest()
    if manifest["records"] != [record["hash"]] or manifest["excluded"]:
        raise ValueError("not eligible")
    return data, manifest


def update(pair, data, seed, recipe):
    v, a, labels = data
    rng = np.random.default_rng([seed, pair.video.step])
    if recipe in ("mixed", "replay"):
        # Alternate homogeneous batches so all negatives are from the same family.
        if len(labels) < 32:
            raise ValueError("need at least 16 examples per family")
        family = pair.video.step % 2 if recipe == "mixed" else int(pair.video.step % 5 == 4)
        idx = rng.choice(np.arange(family, len(labels), 2), size=16, replace=False)
    else:
        idx = rng.choice(len(labels), size=16, replace=False)
    # One quarter mismatched across works, preserving both marginal streams.
    src = idx.copy()
    src[:4] = np.roll(src[:4], 1)
    y = labels[idx].copy()
    y[:4] = net.REJECT
    sound = a[src]
    if recipe in ("hard", "texture", "mixed", "replay", "turns", "rates", "joint"):
        # Same work, opposite time direction. Flip BOTH subframe and frame axes.
        sound[:2] = a[idx[:2], ::-1, ::-1]
    loss, gv, ga = pair.forward(v[idx], sound, y, symbol_weight=.5 if recipe == "joint" else 0.)
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in [*gv.values(), *ga.values()]):
        raise ValueError("non-finite training step")
    pair.video.adam_step(gv)
    pair.audio.adam_step(ga)
    return float(loss)


def hashes(pair):
    return [t.param_hash() for t in (pair.video, pair.audio)]


def train(folder, count, steps, seed, recipe):
    folder.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    data, manifest = manifest_data(folder, count, recipe)
    pair = net.Pair(seed)
    initial = hashes(pair)
    modules = [Path(__file__), Path(net.__file__), Path(world.__file__), Path(works.__file__)]
    if recipe in ("mixed", "replay", "texture", "turns", "rates", "joint"):
        modules.append(Path(av_texture.__file__))
    code = {p.name: sha256_bytes(p.read_bytes()) for p in modules}
    meta = dict(arch=net.ARCH, recipe=recipe, seed=seed, data=manifest["content_hash"], code=sha256_obj(code))
    started_train = perf_counter()
    losses = []
    for step in range(steps):
        loss = update(pair, data, seed, recipe)
        if step == 0 or (step + 1) % 50 == 0:
            losses.append([step+1, loss])
    elapsed = perf_counter() - started_train
    final = hashes(pair)
    if not all(i != j for i, j in zip(initial, final)):
        raise ValueError("training did not change both towers")
    checkpoints = {}
    restored = net.Pair(seed)
    for name in ("video", "audio"):
        path = folder / (name + ".npz")
        checkpoints[name] = getattr(pair, name).save(path, dict(meta, modality=name))
        setattr(restored, name, TinyNet.load(path, checkpoints[name]))
    update(restored, data, seed, recipe)
    update(pair, data, seed, recipe)
    if hashes(pair) != hashes(restored):
        raise ValueError("resume diverged")
    result = dict(meta=meta, code=code, count=count, manifest=manifest, initial=initial, final=final,
                  checkpoints=checkpoints, steps=steps, losses=losses, resume_equal=True,
                  n_params=sum(w.size for t in (pair.video, pair.audio) for w in t.p.values()),
                  generate_s=round(started_train-started, 3), train_s=round(elapsed, 3))
    (folder / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--recipe", choices=["irregular", "regular", "hard", "texture", "mixed", "replay", "turns", "rates", "joint"], default="irregular")
    args = parser.parse_args()
    print(json.dumps(train(args.folder, args.count, args.steps, args.seed, args.recipe)))

