"""Intent-dependent audiovisual timing critique for rhythmic mesh studies.

Only the decoded sound and pixels reach infer(). No universal quality score. Model
training is opt-in from reviewed, synthetic calibration records. Error estimates
apply to a particular sensing task. No original work or project is ever edited.
"""
from dataclasses import dataclass
import hashlib
import io
import json
import re
from pathlib import Path
import wave

import numpy as np

from .experience import ExperienceRegistry
from .nn import TinyNet
from .util import ContractError, sha256_bytes, sha256_file

RADIUS = 8
LAGS = np.arange(-RADIUS, RADIUS+1)
SCHEMA = "study-lag-features/1"


@dataclass(frozen=True)
class Trace:
    audio: np.ndarray       # RMS and high-frequency transients per displayed frame
    visual: np.ndarray      # area, brightness and optical change per displayed frame

    red_blue: np.ndarray | None = None  # optional observed opponent channel, never a score control

    def __post_init__(self):
        n = len(self.audio)
        if self.red_blue is not None and (self.red_blue.shape != (n,) or not np.isfinite(self.red_blue).all()):
            raise ValueError("invalid colour observation")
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
    return _observe_frames(rgb)


def _observe_frames(frames, opponent=None):
    rows, old = [], None
    for frame in frames:
        if opponent is not None:
            from .art_perception import surface_colour
            _, _, _, colour = surface_colour(frame)
            opponent.append(float((colour[0]-colour[2])/colour.sum()))
        v = frame.astype(np.float32).mean(2)/255
        rows.append([np.sqrt((v > .035).mean()), v.mean(),
                     0. if old is None else np.abs(v-old).mean()])
        old = v
    return np.array(rows)


def screen_frames(directory, receipt):
    """Check the exact bytes measured without mapping several hundred MB into memory.
    Consume the entire iterator before using any accumulated value.
    """
    s = receipt["screen"]
    h, w, count = s["height"], s["width"], s["frames"]
    size = h*w*3
    digest = hashlib.sha256()
    visible = 0
    with (Path(directory)/"screen.rgb").open("rb") as stream:
        for _ in range(count):
            data = stream.read(size)
            if len(data) != size:
                raise ContractError("truncated screen")
            digest.update(data)
            pixels = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
            visible += int(pixels.any())
            yield pixels
        if stream.read(1) or visible != s["visibleFrames"] or digest.hexdigest() != receipt["media"]["rgb"]:
            raise ContractError("changed study screen")


def read_study(directory: Path, *, with_colour=False):
    """Bind a local study to decoded samples and pixels. Hashes are not authorship signatures."""
    d = Path(directory)
    try:
        r = json.loads((d/"observation.json").read_bytes())
        base, head = r["base"], r["head"]
        files, replay = r["media"], r["replay"]
        s, a = r["screen"], r["sound"]
        if (r["schema"] != "renat.study/1" or r["origin"] != "tool:study" or
                replay["reopened"] is not True or replay["sameWav"] is not True or
                not isinstance(r["change"], list) or base["branch"] != head["branch"] or
                not base["branch"] or base["workId"] != head["workId"] or
                base["workId"] != "study-"+files["score"][:16] or
                any(not re.fullmatch("[0-9a-f]{64}", k["hash"]) or
                    type(k["revision"]) is not int or k["revision"] < 1 for k in (base, head))):
            raise ContractError("unverified Table study")
        if r["change"]:
            if (replay["undoRedo"] is not True or base["hash"] == head["hash"] or
                    head["revision"] != base["revision"]+1 or
                    sha256_file(d/"edit.act") != files["edit"]):
                raise ContractError("unverified edit")
        elif (base != head or files["edit"] is not None or replay["undoRedo"] is not None or
              (d/"edit.act").exists()):
            raise ContractError("missing or unexpected edit")
        if sha256_file(d/"score.act") != files["score"]:
            raise ContractError("changed study score")
        if (any(type(s[k]) is not int or s[k] < 1 for k in ("width", "height", "frames", "fps", "visibleFrames"))
                or not all(32 <= s[k] <= 1920 for k in ("width", "height"))
                or s["frames"]*s["height"]*s["width"] > 500_000_000
                or s["format"] != "rgb24" or a["bits"] != 16 or a["channels"] != 2 or
                type(a["sr"]) is not int or type(a["clipped"]) is not int or a["clipped"] != 0
                or type(a["batchPeakError"]) not in (int, float)
                or not np.isfinite(a["batchPeakError"]) or a["batchPeakError"] < 0):
            raise ContractError("missing or damaged media")
        data = (d/"master.wav").read_bytes()
        if sha256_bytes(data) != files["wav"]:
            raise ContractError("changed study audio")
        with wave.open(io.BytesIO(data), "rb") as f:
            if (f.getnchannels() != 2 or f.getsampwidth() != 2 or f.getframerate() != a["sr"] or
                    f.getnframes()*s["fps"] != a["sr"]*s["frames"]):
                raise ContractError("clock mismatch")
            x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2) / 32767.
            if len(x) != f.getnframes():
                raise ContractError("truncated wave")
        extras = [] if with_colour else None
        visual = _observe_frames(screen_frames(d, r), extras)
        return Trace(listen(x, s["frames"]), visual, np.asarray(extras) if with_colour else None), r
    except (KeyError, IndexError, TypeError, OSError, EOFError, wave.Error, json.JSONDecodeError) as err:
        raise ContractError("incomplete Table study") from err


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
    return Trace(trace.audio, trace.visual[idx], None if trace.red_blue is None else trace.red_blue[idx])


def record_calibration(registry, directory, family, *, rights, expected_score):
    """Generate relative timing examples from a known synchronous, purpose-made reference only."""
    if (rights.get("license") != "self-generated" or rights.get("consent") is not True or
            "train" not in rights.get("uses", []) or not family or
            not isinstance(rights.get("uses"), list)):
        raise ContractError("self-generated calibration and training consent required")
    # Never take detached feature arrays or mix the receipt of one work with another work.
    trace, receipt = read_study(directory)
    if receipt["change"] or receipt["media"]["score"] != expected_score:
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
                r["rights"].get("license") == "self-generated" and
                "train" in r["rights"].get("uses", []) and r["shifts"] == LAGS.tolist()]
    if not selected:
        raise ContractError("no eligible calibration")
    for row in selected:
        for other in rows:
            if other["split"] == "train":
                continue
            if row["family"] == other["family"] or any(
                    other.get("media", {}).get(k) == row["media"][k] for k in ("score", "wav", "rgb")):
                raise ContractError("calibration overlaps development or evaluation media")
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


def _estimate(trace, net):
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


def infer(trace, net, *, sections=True):
    """Veto a global change on contradictory local evidence. End frames are exclusive."""
    result = _estimate(trace, net)
    if not sections or result["lag"] is None:
        return result
    length = 8*RADIUS
    n = len(trace.audio)
    if n < length+length//2:
        return result
    offsets = sorted(set(range(0, n-length+1, length//2)) | {n-length})
    windows = []
    for start in offsets:
        stop = start+length
        part = Trace(trace.audio[start:stop], trace.visual[start:stop])
        estimate = _estimate(part, net)
        if estimate["lag"] is not None:
            windows.append(dict(start=start, end=stop, lag=estimate["lag"], match=estimate["match"]))
    result["windows"] = windows
    if any(abs(w["lag"]-result["lag"]) > 1 for w in windows):
        result["reasons"].append("inconsistent-sections")
        result["lag"] = None
    elif len(windows) < 2:
        result["reasons"].append("insufficient-local-evidence")
        result["lag"] = None
    return result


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
