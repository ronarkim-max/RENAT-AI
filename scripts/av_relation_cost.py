"""Matched inference time, parameter costs and allocation peaks on audiovisual controls."""
import argparse
import json
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from genesis import av_relation as rel
from genesis import av_latent
from scripts import av_texture
from scripts.av_pair_eval import load as load_pair
from scripts.av_relation_eval import fit_controls, polynomial, select
from scripts.av_relation_train import load


def run(folder, reference):
    model, _ = load(folder)
    pair, _ = load_pair(reference)
    _, quad = fit_controls()
    f, tracks, _ = av_texture.render(92000, turns=True, dwell=3, synchronous=True)
    v, a = av_texture.features(f, tracks[0])
    batch = v[None]
    mask = np.zeros(len(v), bool)
    mask[50:74] = True
    interior = slice(rel.RADIUS, -rel.RADIUS)
    gap = mask[interior]
    known = a.argmax(1)[interior]
    known[gap] = -1

    def relation():
        logits, gate = model.predict(batch)
        return logits[0, gate[0].argmax(), gap].argmax(-1)

    def quadratic():
        x, _ = rel.observations(batch)
        return select(polynomial(x[0]) @ quad, known, gap)[0]

    def direct():
        _, out = pair.video.forward(av_latent.windows(batch))
        return out[0, mask[2:-2]].argmax(-1)

    def binding():
        return model.scores(batch, a[None])

    def contrastive():
        return pair.forward(batch, a[None])

    functions = dict(relation=relation, quadratic=quadratic, direct=direct,
                     relation_binding=binding, contrastive_binding=contrastive)
    samples = {name: [] for name in functions}
    sizes = {name: [] for name in functions}
    for i in range(110):
        # Alternate order. Exclude tracemalloc and preprocessing from timings.
        for name in list(functions)[::1 if i % 2 else -1]:
            begin = perf_counter_ns()
            functions[name]()
            if i >= 10:
                samples[name].append((perf_counter_ns()-begin)/1e3)
    for i in range(10):
        for name, fn in functions.items():
            tracemalloc.start()
            try:
                fn()
                sizes[name].append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
    result = {}
    for name in functions:
        result[name] = dict(p50_us=round(float(np.median(samples[name])), 2),
                            p95_us=round(float(np.percentile(samples[name], 95)), 2),
                            peak_traced_bytes=int(np.median(sizes[name])))
    return dict(iterations=100, warmup=10, memory_iterations=10, result=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("reference", type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
