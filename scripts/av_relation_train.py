"""Train a shared relation model on paired signals without supplying offsets."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import av_latent, av_relation as net, nn
from genesis.util import sha256_bytes, sha256_obj
from scripts import av_pair_train, av_texture


def update(model, video, audio, seed):
    if model.symbol.step != model.clock.step:
        raise ValueError("step mismatch")
    rng = np.random.default_rng([seed, model.symbol.step])
    idx = rng.choice(len(video), 8, replace=False)
    return model.step(video[idx], audio[idx])


def params(model):
    return [t.param_hash() for t in (model.symbol, model.clock)]


def load(folder):
    run = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    meta = run["meta"]
    if meta["arch"] != net.ARCH:
        raise ValueError("incompatible model")
    model = net.Relation(meta["seed"])
    for key in ("symbol", "clock"):
        t = nn.TinyNet.load(folder/(key+".npz"), run["checkpoints"][key])
        if (t.meta != dict(meta, role=key) or t.cfg != getattr(model, key).cfg
                or t.step != run["steps"]):
            raise ValueError("wrong weights")
        setattr(model, key, t)
    if params(model) != run["final"]:
        raise ValueError("wrong parameter digest")
    return model, meta["seed"]


def train(folder, seed=17, count=512, steps=500):
    if not 1 <= steps <= 10000:
        raise ValueError("invalid training length")
    folder.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    # Reuse the same eligible examples as the contrastive comparison. Discard
    # simulated offset labels. No teacher, oracle interval or negative pairing.
    (v, a, _), manifest = av_pair_train.manifest_data(folder, count, "rates")
    model = net.Relation(seed)
    source = [Path(m.__file__) for m in (net, av_latent, nn, av_pair_train, av_texture)]
    code = {p.name: sha256_bytes(p.read_bytes()) for p in [Path(__file__), *source]}
    meta = dict(arch=net.ARCH, seed=seed, data=manifest["content_hash"],
                recipe="latent-interval-offset", code=sha256_obj(code))
    initial = params(model)
    losses = []
    train_time = perf_counter()
    for step in range(steps):
        loss, gate = update(model, v, a, seed)
        if step == 0 or (step+1) % 50 == 0:
            losses.append([step+1, loss, gate])
    elapsed = perf_counter() - train_time
    final = params(model)
    if not all(a0 != a1 for a0, a1 in zip(initial, final)):
        raise ValueError("model unchanged")
    hashes = {}
    restored = net.Relation(seed)
    for key in ("symbol", "clock"):
        path = folder/(key+".npz")
        hashes[key] = getattr(model, key).save(path, dict(meta, role=key))
        setattr(restored, key, nn.TinyNet.load(path, hashes[key]))
    update(restored, v, a, seed)
    update(model, v, a, seed)
    if params(restored) != params(model):
        raise ValueError("resume diverged")
    weights = [w for t in (model.symbol, model.clock) for w in t.p.values()]
    result = dict(meta=meta, code=code, count=count, manifest=manifest, steps=steps,
                  losses=losses, initial=initial, final=final, checkpoints=hashes,
                  n_params=sum(w.size for w in weights), param_bytes=sum(w.nbytes for w in weights),
                  generate_s=round(train_time-started, 3), train_s=round(elapsed, 3), resume_equal=True)
    (folder/"run.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=17)
    print(json.dumps(train(**vars(p.parse_args()))))
