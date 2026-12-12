"""Common provenance, digest and deterministic resume checks for tiny A/V studies."""
import json
from pathlib import Path
from time import perf_counter

from genesis import nn
from genesis.util import sha256_bytes, sha256_obj


def params(model, roles):
    return [getattr(model, name).param_hash() for name in roles]


def load(folder, *, arch, factory, roles):
    run = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    meta = run["meta"]
    if meta["arch"] != arch:
        raise ValueError("incompatible model")
    model = factory(meta["seed"])
    for key in roles:
        t = nn.TinyNet.load(folder/(key+".npz"), run["checkpoints"][key])
        if (t.meta != dict(meta, role=key) or t.cfg != getattr(model, key).cfg
                or t.step != run["steps"]):
            raise ValueError("wrong weights")
        setattr(model, key, t)
    if params(model, roles) != run["final"]:
        raise ValueError("wrong parameter digest")
    return model, meta["seed"]


def train(folder, seed, count, steps, *, arch, factory, roles, recipe, data, update, sources):
    if not 1 <= steps <= 10000:
        raise ValueError("invalid training length")
    folder.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    arrays, manifest = data(folder, count)
    model = factory(seed)
    source = [Path(nn.__file__), *(Path(f) for f in sources)]
    code = {p.name: sha256_bytes(p.read_bytes()) for p in [Path(__file__), *source]}
    meta = dict(arch=arch, seed=seed, data=manifest["content_hash"],
                recipe=recipe, code=sha256_obj(code))
    initial = params(model, roles)
    losses = []
    train_time = perf_counter()
    for step in range(steps):
        losses_now = update(model, *arrays, seed)
        if step == 0 or (step+1) % 50 == 0:
            losses.append([step+1, *losses_now])
    elapsed = perf_counter() - train_time
    final = params(model, roles)
    if not all(a0 != a1 for a0, a1 in zip(initial, final)):
        raise ValueError("model unchanged")
    hashes = {}
    restored = factory(seed)
    for key in roles:
        path = folder/(key+".npz")
        hashes[key] = getattr(model, key).save(path, dict(meta, role=key))
        setattr(restored, key, nn.TinyNet.load(path, hashes[key]))
    update(restored, *arrays, seed)
    update(model, *arrays, seed)
    if params(restored, roles) != params(model, roles):
        raise ValueError("resume diverged")
    weights = [w for name in roles for w in getattr(model, name).p.values()]
    result = dict(meta=meta, code=code, count=count, manifest=manifest, steps=steps,
                  losses=losses, initial=initial, final=final, checkpoints=hashes,
                  n_params=sum(w.size for w in weights), param_bytes=sum(w.nbytes for w in weights),
                  generate_s=round(train_time-started, 3), train_s=round(elapsed, 3), resume_equal=True)
    (folder/"run.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result
