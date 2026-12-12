"""Offline coincidence probe for Genesis renders with intended shared accents.

Positive lag means the sound comes AFTER the picture. A peak is evidence of
coincident activity, never a judgement of intent or permission to edit.
"""
from __future__ import annotations

import numpy as np


def _match(sound, picture, radius):
    # Compare equal lengths at every lag. Centre locally so a constant floor
    # cannot manufacture a match. Count distinct peaks, not just active bins.
    x = picture[radius:-radius]
    peaks = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > x.max() * .2)
    if x.max() < 1e-6 or peaks.sum() < 3:
        return None, "sparse_picture"
    x = x - x.mean()
    x /= np.linalg.norm(x)
    scores = []
    for start in range(2 * radius + 1):
        y = sound[start:start + len(x)]
        y = y - y.mean()
        scores.append(float(x @ y / max(np.linalg.norm(y), 1e-12)))
    best = int(np.argmax(scores))
    peak = scores[best]
    rival = max(v for i, v in enumerate(scores) if abs(i - best) > 1)
    info = dict(correlation=round(peak, 5), margin=round(peak - rival, 5))
    if peak < .70:
        return info, "weak"
    if peak - rival < .12:
        return info, "ambiguous"
    if best in (0, 2 * radius):
        return info, "boundary"
    # Reject a loud isolated coincidence even when the global score is high.
    aligned = sound[best:best + len(x)]
    support = np.count_nonzero(peaks & (aligned[1:-1] > aligned.max() * .2))
    info["paired_peaks"] = int(support)
    if support < 3:
        return info, "sparse_pairs"
    info["lag_frames"] = best - radius
    return info, "matched"


def observe(frames, audio, fps: int, sr: int, *, radius: int = 8) -> dict:
    """Probe normalized grayscale (T,H,W) and mono/stereo PCM on a common origin.

    Search +/- radius frames. Only examine local pixel changes if the cheaper
    global brightness envelope cannot resolve a lag. No resampling or wrap.
    """
    frames, audio = np.asarray(frames), np.asarray(audio)
    if (frames.ndim != 3 or not all(frames.shape[1:]) or audio.ndim not in (1, 2)
            or (audio.ndim == 2 and audio.shape[1] != 2)):
        raise ValueError("expected grayscale frames and mono or stereo audio")
    if (not all(isinstance(v, int) for v in (sr, fps, radius))
            or sr < fps or fps <= 0 or radius < 2):
        raise ValueError("invalid clock or radius")
    # Largest n for which floor(n * sr / fps) samples are available.
    n = min(len(frames), ((len(audio) + 1) * fps - 1) // sr)
    result = dict(frames_used=n, fps=fps, lag_frames=None, lag_ms=None)
    if n < 2 * radius + 12:
        return dict(result, status="short")
    # Integer boundaries stop 22050/24 rounding error accumulating over time.
    edges = np.arange(n + 1) * sr // fps
    # Limit the PCM scratch buffer to 32 video frames, including stereo.
    rms = np.empty(n)
    scratch = np.empty(((32 * sr + fps - 1) // fps, *audio.shape[1:]), dtype=np.float64)
    for i in range(0, n, 32):
        spans = edges[i:i + 33]
        block = audio[spans[0]:spans[-1]]
        power = np.square(block, dtype=np.float64, out=scratch[:len(block)])
        sums = np.add.reduceat(power, spans[:-1] - spans[0], axis=0)
        if audio.ndim == 2:
            sums = sums.mean(axis=1)
        rms[i:i + 32] = np.sqrt(sums / np.diff(spans))
    if not np.isfinite(rms).all():
        raise ValueError("non-finite audio")
    sound = np.maximum(0, np.diff(rms))
    if sound.max() < 1e-4:
        return dict(result, status="quiet")
    level = frames[:n].mean(axis=(1, 2), dtype=np.float64)
    if not np.isfinite(level).all():
        raise ValueError("non-finite frames")
    picture = np.maximum(0, np.diff(level))
    for mode in ("brightness", "two_frame", "motion"):
        if mode == "two_frame":
            # Compare longer visual rises with audio above its local floor.
            width = min(n, 2 * (fps // 3) + 1)
            floor = np.convolve(rms, np.ones(width) / width, mode="same")
            info, status = _match(np.maximum(0, rms - floor)[2:],
                                  np.maximum(0, level[2:] - level[:-2]), radius)
        else:
            if mode == "motion":
                # One frame of scratch space. Detect motion at constant mean luma.
                delta = np.empty(frames.shape[1:], np.float32)
                for i in range(n - 1):
                    np.subtract(frames[i + 1], frames[i], dtype=np.float32, out=delta)
                    np.maximum(0, delta, out=delta)
                    picture[i] = delta.mean()
            info, status = _match(sound, picture, radius)
        report = dict(result, status=status, mode=mode, **(info or {}))
        if status == "matched":
            report["lag_ms"] = round(report["lag_frames"] * 1000 / fps, 3)
        if status not in ("weak", "sparse_picture") or mode == "motion":
            return report
