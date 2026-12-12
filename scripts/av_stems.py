"""Self-generated mixtures for development only. No real works or hidden evaluator."""
import numpy as np

from genesis import world
from genesis.compile import compile_plan

START = 210000
LIMIT = START + 1024
SR = 22050
FPS = 24
SECONDS = 3
KINDS = ("modal", "unison", "same-rhythm", "same-video", "granular")


def pulse_train(rng):
    x = np.zeros(200*SECONDS)
    i = rng.integers(8, 60)
    while i < len(x) - 24:
        width = rng.integers(12, 49)
        x[i:i+width] = rng.uniform(.5, 1)
        i += width + rng.integers(18, 81)
    return x


def render(seed, pulse, pitch, decay, granular):
    if granular:
        kind, port = "granular_audio", "density"
        params = dict(freq=pitch, grain_rate_max=200, grain_s=.05, detune_oct=.03)
    else:
        kind, port = "modal_audio", "excite"
        params = dict(freq=pitch, rate_max=80, decay_s=decay)
    plan = dict(sources=[dict(id="s", shape="sensor", values=pulse.tolist())],
                media=[dict(id="a", type=kind, params=params),
                       dict(id="p", type="particle_video",
                            params=dict(width=48, height=32, life_frames=4, spawn_max=24))],
                routes=[["s.out", "a."+port], ["s.out", "p.density"]])
    doc = compile_plan(plan, seed=seed, duration_s=SECONDS)
    out = world.execute(doc)["outputs"]
    return out["p.frames"], out["a.audio"]


def scene(seed, kind="modal"):
    """The scorer alone knows the targets. Order is fixed by the panels."""
    if kind not in KINDS or not isinstance(seed, int) or seed < 0:
        raise ValueError("unknown scene")
    rng = np.random.default_rng(seed)
    pitches = rng.uniform(130, 650, 2)
    while abs(pitches[0]-pitches[1]) < 65:
        pitches = rng.uniform(130, 650, 2)
    pulses = [pulse_train(rng), pulse_train(rng)]
    if kind == "unison":
        pitches[1] = pitches[0]
    if kind in ("same-rhythm", "same-video"):
        pulses[1] = pulses[0]
    panels, stems = zip(*(render(2*seed+k, pulses[k], float(pitches[k]),
                                 rng.uniform(.07, .23), kind == "granular")
                          for k in range(2)))
    video = np.stack(panels)
    if kind == "same-video":
        video[1] = video[0]
    x = np.asarray(stems, dtype=float)
    if x.shape != (2, SR*SECONDS) or video.shape != (2, FPS*SECONDS, 32, 48):
        raise RuntimeError("unexpected render clock")
    rms = np.sqrt((x*x).mean(1))
    if not np.all(rms > 0):
        raise ValueError("empty source")
    x *= (10**(rng.uniform(-2, 2, 2)/20)/rms)[:, None]
    x *= .85 / np.abs(x).sum(0).max()
    return video, x.sum(0), x
