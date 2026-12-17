"""Exploratory fixed-hidden neural regression. Independent calibration and panel seeds."""
import json
import time
import numpy as np
from scripts import response_study as study


def pre(r, x):
    h = study.history(x)
    return np.concatenate([np.einsum("btl,blc->btc", np.tanh(s*h), r)
                           for s in (.5, 1.5, 2.5, 3.5)], axis=-1)


def post(r, x):
    v = np.einsum("btl,blc->btc", study.history(x), r)
    return np.concatenate([v, np.tanh(v*.5), np.tanh(v), np.tanh(v*2)], axis=-1)


def post_poly(r, x):
    v = np.einsum("btl,blc->btc", study.history(x), r)
    return np.concatenate([v**i for i in (1, 3, 5, 7)], axis=-1)


def contrast(r):
    return np.linalg.norm(2*r[..., 0]-r[..., 1], axis=1)/np.maximum(
        1e-9, np.linalg.norm(r[..., 1], axis=1))


def fit(features, data):
    r, x, y = data
    return np.linalg.lstsq(features(r, x).reshape(-1, 8), y.ravel(), rcond=None)[0]


def run():
    start = time.perf_counter()
    normal = study.sample("train", 384)
    study.SPLITS["reversed"] = 900
    reverse = study.sample("reversed", 384)
    alt = fit(post_poly, reverse)
    a, b = fit(pre, normal), fit(post, reverse)
    poly = fit(study.polynomial, normal)
    # Minimize device-level risk on separate calibration devices.
    study.SPLITS.update(same=901, reversed=902)
    r, x, y = [np.concatenate(pair) for pair in zip(study.sample("same", 96),
                                                     study.sample("reversed", 96))]
    k = contrast(r)
    errors = [np.array(study.metric(y, p)["devices"]) for p in (pre(r,x)@a, post(r,x)@b)]
    threshold = min(np.linspace(0, 1, 101), key=lambda t: np.mean(np.where(k>t, *errors)))
    alt_errors = [np.array(study.metric(y, p)["devices"]) for p in
                  (study.polynomial(r,x)@poly, post_poly(r,x)@alt)]
    alt_t = min(np.linspace(0, 1, 101), key=lambda t: np.mean(np.where(k>t, *alt_errors)))
    out = dict(pre=a.tolist(), post=b.tolist(), threshold=float(threshold), alt_t=float(alt_t),
               fit_seconds=time.perf_counter()-start, panels={})
    for i, name in enumerate(("same", "motion", "nonlinearity", "reversed")):
        study.SPLITS[name] = 960+i
        r, x, y = study.sample(name, 256)
        mask = contrast(r)[:, None] > threshold
        p, q = pre(r,x)@a, post(r,x)@b
        metrics = study.baselines(r,x,y,poly)
        metrics["paired_poly"] = study.metric(y, np.where(contrast(r)[:, None] > alt_t,
                                                         study.polynomial(r,x)@poly, post_poly(r,x)@alt))
        for key, pred in dict(pre=p, post=q, mixed=np.where(mask,p,q)).items():
            metrics[key] = study.metric(y,pred)
        out["panels"][name] = dict(metrics=metrics, pre_count=int(mask.sum()))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
