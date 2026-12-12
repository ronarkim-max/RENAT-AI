"""Intent-dependent audiovisual timing critique for rhythmic mesh studies.

Only the decoded sound and pixels reach infer(). No universal quality score. Model
training is opt-in from reviewed, synthetic calibration records. Error estimates
apply to a particular sensing task. No original work or project is ever edited.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import wave

import numpy as np

from .experience import ExperienceRegistry
from .nn import TinyNet
from .util import ContractError, sha256_file

RADIUS = 8
LAGS = np.arange(-RADIUS, RADIUS+1)
SCHEMA = "study-lag-features/1"


@dataclass(frozen=True)
class Trace:
    audio: np.ndarray       # RMS and high-frequency transients per displayed frame
    visual: np.ndarray      # area, brightness and optical change per displayed frame

    def __post_init__(self):
        n = len(self.audio)
        if (self.audio.shape != (n, 2) or self.visual.shape != (n, 3) or n < 4*RADIUS or
                not np.isfinite(self.audio).all() or not np.isfinite(self.visual).all()):
            raise ValueError("incomplete or non-finite observation")


def listen(samples, frames):
    """Frame RMS and rectified spectral flux across both channels, including antiphase."""
    if (samples.ndim != 2 or samples.shape[1] != 2 or not np.isfinite(samples).all()
            or frames <= 0 or len(samples) % frames or len(samples) // frames < 32):
        raise ValueError("expected stereo PCM aligned to complete frames")
    x = np.asarray(samples, dtype=float).reshape(frames, -1, 2)
    level = np.sqrt((x*x).mean((1, 2)))
    mag = np.abs(np.fft.rfft(x*np.hanning(x.shape[1])[None, :, None], axis=1))
    flux = np.maximum(0., np.diff(np.log1p(mag), axis=0, prepend=0.)).mean((1, 2))
    return np.column_stack((level, flux))


def watch(rgb):
    """RGB frames of a mesh on the Table reference renderer's black background."""
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or min(rgb.shape[1:3]) < 8 or rgb.dtype != np.uint8:
        raise ValueError("expected RGB24 frames")
    rows, old = [], None
    for frame in rgb:
        v = frame.astype(np.float32).mean(2)/255
        rows.append([np.sqrt((v > .035).mean()), v.mean(),
                     0. if old is None else np.abs(v-old).mean()])
        old = v
    return np.array(rows)


def read_study(directory: Path):
    """Load the completed receipt and check all four file bindings. No directory discovery."""
    d = Path(directory)
    r = json.loads((d/"observation.json").read_bytes())
    if (r.get("schema") != "renat.study/1" or not r["replay"]["reopened"] or
            not r["replay"]["sameWav"] or r["base"]["workId"] != r["head"]["workId"]):
        raise ContractError("unverified Table study")
    if r["change"] and (not r["replay"]["undoRedo"] or r["base"]["hash"] == r["head"]["hash"]):
        raise ContractError("unverified edit")
    if not r["change"] and r["base"] != r["head"]:
        raise ContractError("missing edit")
    files = {"score": "score.act", "rgb": "screen.rgb", "wav": "master.wav"}
    if r["change"]:
        files["edit"] = "edit.act"
    if any(sha256_file(d/p) != r["media"][k] for k, p in files.items()):
        raise ContractError("changed study media")
    s, a = r["screen"], r["sound"]
    if (s["format"] != "rgb24" or s["visibleFrames"] <= 0 or a["bits"] != 16 or
            a["channels"] != 2 or a["clipped"] or not np.isfinite(a["batchPeakError"])):
        raise ContractError("missing or damaged media")
    with wave.open(str(d/"master.wav"), "rb") as f:
        if (f.getnchannels() != 2 or f.getsampwidth() != 2 or f.getframerate() != a["sr"] or
                f.getnframes()*s["fps"] != a["sr"]*s["frames"]):
            raise ContractError("clock mismatch")
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2) / 32767.
        if len(x) != f.getnframes():
            raise ContractError("truncated wave")
    shape = s["frames"], s["height"], s["width"], 3
    if (d/"screen.rgb").stat().st_size != np.prod(shape):
        raise ContractError("truncated screen")
    pixels = np.memmap(d/"screen.rgb", mode="r", dtype=np.uint8, shape=shape)
    return Trace(listen(x, s["frames"]), watch(pixels)), r


def _rise(signal):
    return np.maximum(0., np.diff(signal, prepend=signal[0]))


def _cos(rows, columns):
    numerator = rows.T @ columns
    denominator = np.linalg.norm(rows, axis=0)[:, None]*np.linalg.norm(columns, axis=0)
    return numerator/np.maximum(denominator, 1e-12)


def features(trace):
    """One row per possible lag. Positive means the picture follows the sound."""
    sound = np.stack([_rise(trace.audio[:, 0]), trace.audio[:, 1]], 1)
    image = np.stack([_rise(trace.visual[:, 0]), _rise(trace.visual[:, 1]), trace.visual[:, 2]], 1)
    # Use the same number of sound frames at every lag. Never wrap a tail around to the beginning.
    center = slice(RADIUS, len(sound)-RADIUS)
    return np.stack([_cos(sound[center], image[RADIUS+k:len(sound)-RADIUS+k]).ravel() for k in LAGS])


def shifted(trace, frames):
    """Delay or advance an observation with endpoint holds, without wrapping."""
    idx = np.clip(np.arange(len(trace.audio))-frames, 0, len(trace.audio)-1)
    return Trace(trace.audio, trace.visual[idx])


def record_calibration(registry, trace, receipt, family, *, rights):
    """Generate relative timing examples from a known synchronous, purpose-made reference only."""
    if (rights.get("license") != "self-generated" or rights.get("consent") is not True or
            "train" not in rights.get("uses", []) or not family or
            receipt["origin"] != "tool:study" or receipt["change"]):
        raise ContractError("expected unedited study")
    rows = np.stack([features(shifted(trace, int(k))) for k in LAGS])
    if np.ptp(trace.visual[:, 0]) < .01 or trace.audio[:, 0].max() < .001:
        raise ContractError("empty calibration")
    return registry.append(dict(
        id="calibration-"+receipt["head"]["hash"], kind="evidence", origin="simulation",
        task=SCHEMA, family=family, split="train", revision=receipt["head"]["hash"],
        media=receipt["media"], features=rows.tolist(), shifts=LAGS.tolist(),
        rights=rights,
        verification=dict(status="passed", checks=["render", "media", "reopen", "known-intervention"])))


def model(seed):
    return TinyNet(2, 1, hidden=8, dim=6, seed=seed)


def train(registry: ExperienceRegistry, seed=17):
    """Fit only to eligible self-generated evidence, never to preferences or critique text."""
    rows = registry.verified_records()
    manifest = registry._manifest(rows)
    eligible = set(manifest["records"])
    selected = [r for r in rows if r["hash"] in eligible and r["task"] == SCHEMA and
                r["origin"] == "simulation" and r["kind"] == "evidence" and
                "train" in r["rights"].get("uses", []) and r["shifts"] == LAGS.tolist()]
    if not selected:
        raise ContractError("no eligible calibration")
    count = len(LAGS)
    raw = np.asarray([r["features"] for r in selected])
    if raw.shape != (len(selected), count, count, 6) or not np.isfinite(raw).all():
        raise ContractError("malformed training observations")
    x = raw.reshape(-1, 6)
    y = np.tile(np.eye(count, dtype=int).ravel(), len(selected))
    # Balance exact positives against the sixteen plausible incorrect lags.
    idx = np.repeat(np.arange(len(y)), np.where(y, count-1, 1))
    net, losses = model(seed), []
    for i in range(240):
        loss, _, g = net.loss_grad(x[idx], y[idx], y[idx, None].astype(float), reg_w=.2)
        if not np.isfinite(loss):
            raise ValueError("calibration diverged")
        if i in (0, 239):
            losses.append(float(loss))
        net.adam_step(g, lr=.012)
    return net, dict(seed=seed, inputs=[r["hash"] for r in selected], families=sorted({r["family"] for r in selected}),
                     loss=losses, parameters=sum(a.size for a in net.p.values()),
                     weight_bytes=sum(a.nbytes for a in net.p.values()), sha256=net.param_hash())


def infer(trace, net):
    """Report disagreement and weaker alternatives. Confidence is a diagnostic, not a probability."""
    x = features(trace)
    _, z = net.forward(x)
    margin = z[:, 1]-z[:, 0]
    base = x[:, 0]
    i, j = int(base.argmax()), int(margin.argmax())
    gap = float(base[i]-np.partition(base, -2)[-2])
    reasons = []
    if trace.audio[:, 0].max() < .001:
        reasons.append("no-audio")
    if np.ptp(trace.visual[:, 0]) < .01:
        reasons.append("no-visible-pulse")
    if base[i] < .38 or gap < .08:
        reasons.append("weak-or-ambiguous")
    if abs(i-j) > 1 or margin[j] <= 0:
        reasons.append("no-consensus")
    return dict(direct=int(LAGS[i]), learned=int(LAGS[j]), match=round(float(base[i]), 6),
                separation=round(gap, 6), logit_margin=round(float(margin[j]), 6),
                reasons=reasons, lag=None if reasons else int(LAGS[j]))


def critique(observation, target):
    """Return a proposal in frames. A request to preserve an intentional lag is as valid as synchrony."""
    if target is not None and (type(target) is not int or abs(target) > RADIUS):
        raise ValueError("unsupported intent")
    lag = observation["lag"]
    if target is None or lag is None:
        return dict(action="abstain", delta=0, reason="open-intent" if target is None else "uncertain")
    error = target-lag
    if abs(error) <= 1:
        return dict(action="keep", delta=0, reason="within-one-frame")
    return dict(action="propose", delta=error, reason="picture-late" if error < 0 else "picture-early")


def delay_edit(criticism, *, current, fps, maximum):
    if criticism["action"] != "propose":
        return ""
    if not np.isfinite([current, fps, maximum]).all() or fps <= 0:
        raise ValueError("invalid clock")
    seconds = current + criticism["delta"]/fps
    if not 0 < seconds <= maximum:
        raise ContractError("timing proposal outside editable range")
    return f"lag.delay_s = {seconds:.12f}\n"
