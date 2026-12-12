"""Ordered development comparisons on synthesized signals with fixed clocks."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import tracemalloc

import numpy as np

from genesis import av_separate as net, world
from scripts import av_stems as scenes, av_separate_train as train

DEV = 300000


def scores(estimate, reference):
    """Return ordered SI-SDR and physical SNR in dB for each stem.

    Use the zero-mean convention for SI-SDR. Explicitly floor undefined
    (zero estimate) at -120 dB, ceiling at +120 dB. No reassignment.
    """
    if (estimate.shape != reference.shape or reference.ndim != 2 or reference.shape[0] != 2
            or not np.isfinite(estimate).all() or not np.isfinite(reference).all()):
        raise ValueError("invalid ordered estimates")
    s = reference - reference.mean(axis=1, keepdims=True)
    y = estimate - estimate.mean(axis=1, keepdims=True)
    power = (s*s).sum(1)
    if not np.all(power > 0):
        raise ValueError("empty reference")
    t = s * ((s*y).sum(1)/power)[:, None]
    proj, error = (t*t).sum(1), ((y-t)**2).sum(1)
    ratio = np.divide(proj, error, out=np.where(proj > 0, 1e12, 0.), where=error > 0)
    snr = (reference**2).sum(1) / np.maximum(((reference-estimate)**2).sum(1), 1e-20)
    return 10*np.log10(np.clip(np.stack([ratio, snr]), 1e-12, 1e12))


def decode(pixels, mix, path):
    """Actually encode and re-open the same two panels and mono signal."""
    if path.exists():
        raise FileExistsError(path)
    pair = np.concatenate(pixels, axis=2)
    if not world.render_mp4(pair, mix, scenes.FPS, scenes.SR, path, scale=1):
        raise RuntimeError("ffmpeg unavailable")

    def extract(*args):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1",
                                        "-i", str(path), *args, "-"], timeout=30)
    raw = extract("-an", "-pix_fmt", "gray", "-f", "rawvideo")
    frames = np.frombuffer(raw, np.uint8).reshape(pair.shape).astype(np.float32)/255
    audio = np.frombuffer(extract("-vn", "-ac", "1", "-f", "f32le"), "<f4")
    if len(audio) < len(mix) or len(audio) >= len(mix)+1024:
        raise ValueError("unexpected codec duration")
    return np.stack(np.split(frames, 2, axis=2)), audio[:len(mix)].astype(float)


def cue(x, channel="brightness", shift=0):
    return x[..., 3*net.OFFSETS.index(shift)+["brightness", "motion", "lower"].index(channel)]


def direct(x, envelopes, channel="brightness", shift=0, gain=12, local=0):
    y = cue(x, channel, shift)
    direction = net.unit(y, -1)[0]
    return net.sigmoid(gain*((direction[0]-direction[1]) @ envelopes)[None, :]
                       + local*(y[0]-y[1])[:, None])


def prior(x, spec, channel):
    y = cue(x, channel)
    return np.broadcast_to(net.sigmoid(2*(y[0]-y[1]))[:, None], spec.shape)


def fit_control(count=32):
    """Stronger than plain correlation: choose 1 of 135 fixed combinations.

    Fit only on the first training works (no development metrics involved).
    Optimize the same weighted cross-entropy as the learned model.
    """
    choices, totals = [], []
    for ch in ("brightness", "motion", "lower"):
        for shift in (-1, 0, 1, 2, 3):
            for gain in (6, 12, 24):
                for local in (0, .75, 1.5):
                    choices.append((ch, shift, gain, local))
                    totals.append(0.)
    if not 1 <= count <= scenes.LIMIT-scenes.START:
        raise ValueError("training seeds only")
    for idx in range(count):
        x, a, target = train.example(scenes.START+idx)
        for i, choice in enumerate(choices):
            m = np.clip(direct(x, a, *choice), 1e-12, 1-1e-12)
            totals[i] -= (target[0]*np.log(m) + target[1]*np.log1p(-m)).sum()/count
    i = int(np.argmin(totals))
    return dict(count=count, trials=len(choices), best=choices[i], loss=totals[i])


def reference_mask(stems):
    p = np.stack([np.abs(net.stft(s))**2 for s in stems])
    return np.divide(p[0], p.sum(0), out=np.full_like(p[0], .5), where=p.sum(0)>0)


def one(seed, kind, models, control, *, codec=False):
    if seed < DEV:
        raise ValueError("use development scenes")
    panels, mix, stems = scenes.scene(seed, kind)
    if codec:
        with TemporaryDirectory() as tmp:
            panels, mix = decode(panels, mix, Path(tmp)/"scene.mp4")
    spec = net.stft(mix)
    x = net.visual(panels, len(mix))
    envelopes = net.sound(spec)
    shuffled = panels[:, np.random.default_rng(seed+701).permutation(panels.shape[1])]
    observed = dict(mix=np.repeat(mix[None], 2, 0))
    for name in ("brightness", "motion"):
        observed[name] = net.reconstruct(mix, spec, prior(x, spec, name))
    for name, args in (("correlation", ()), ("tuned", control["best"])):
        observed[name] = net.reconstruct(mix, spec, direct(x, envelopes, *args))
    for i, (model, init) in enumerate(models):
        if i == 0:
            observed["shuffled"] = model.separate(shuffled, mix)
            observed["initial"] = net.Separator(init).separate(panels, mix)
        observed[f"learned{init}"] = model.separate(panels, mix)
    observed["reference"] = net.reconstruct(mix, spec, reference_mask(stems))
    residual = max(abs(y.sum(0)-mix).max() for k, y in observed.items() if k != "mix")
    return dict(seed=seed, residual=float(residual),
                metrics={k: scores(y, stems).round(7).tolist() for k, y in observed.items()})


def paired(delta):
    rng = np.random.default_rng(101)
    boot = delta[rng.integers(0, len(delta), (2000, len(delta)))].mean(1)
    return dict(mean=round(float(delta.mean()), 4),
                ci=np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
                p10_p50_p90=np.percentile(delta, [10, 50, 90]).round(4).tolist(),
                negative=int((delta < -1e-6).sum()), positive=int((delta > 1e-6).sum()))


def summary(rows):
    metrics = {k: np.asarray([r["metrics"][k] for r in rows]) for k in rows[0]["metrics"]}
    result = {}
    for k, m in metrics.items():
        delta = (m[:, 0] - metrics["mix"][:, 0]).mean(1)
        result[k] = dict(si_sdr_i=paired(delta), si_sdr=round(float(m[:, 0].mean()), 4),
                         snr=round(float(m[:, 1].mean()), 4),
                         both_improve=int(np.all(m[:, 0]-metrics["mix"][:, 0] > 1e-6, 1).sum()))
        if k.startswith("learned"):
            result[k]["vs_tuned"] = paired((m[:, 0]-metrics["tuned"][:, 0]).mean(1))
    return dict(n=len(rows), max_residual=max(r["residual"] for r in rows), methods=result)


def profile(model, control, runs=50):
    panels, mix, _ = scenes.scene(DEV+48000)
    def baseline():
        spec = net.stft(mix)
        x = net.visual(panels, len(mix))
        return net.reconstruct(mix, spec, direct(x, net.sound(spec), *control["best"]))
    methods = dict(tuned=baseline, learned=lambda: model.separate(panels, mix))
    out = {}
    for key, fn in methods.items():
        fn()
        tracemalloc.start()
        fn()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        out[key] = dict(traced_peak=peak, ms=[])
    for i in range(runs):
        for key in tuple(methods)[::1 if i%2 else -1]:
            start = perf_counter()
            methods[key]()
            out[key]["ms"].append(round(1000*(perf_counter()-start), 4))
    for record in out.values():
        record["p50_p95"] = np.percentile(record["ms"], [50, 95]).round(4).tolist()
    return out


def run(folders, start, count, difficult, codec, out):
    if (start < DEV or not 1 <= count <= 2000 or not 0 <= difficult <= 2000 or
            not 0 <= codec <= 2000):
        raise ValueError("invalid dev range")
    out.mkdir(exist_ok=False, parents=True)
    models = [train.load(f) for f in folders]
    if len({seed for _, seed in models}) != len(models):
        raise ValueError("duplicate initialization")
    control = fit_control()
    result = dict(tuning=control, weights={seed: m.visual.param_hash() for m, seed in models},
                  profile=profile(models[0][0], control), cases={})
    print(control, flush=True)
    for i, kind in enumerate((*scenes.KINDS, "mp4")):
        n = count if i == 0 else codec if kind == "mp4" else difficult
        if not n:
            continue
        rows = []
        with (out/(kind+".jsonl")).open("x", encoding="utf-8") as f:
            for seed in range(start+i*2000, start+i*2000+n):
                r = one(seed, "modal" if kind == "mp4" else kind, models, control, codec=kind=="mp4")
                f.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
                rows.append(r)
        result["cases"][kind] = s = summary(rows)
        print(kind, n, {k: m["si_sdr_i"]["mean"] for k, m in s["methods"].items()}, flush=True)
    (out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--start", type=int, default=DEV)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--difficult", type=int, default=64)
    p.add_argument("--codec", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
