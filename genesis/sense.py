"""Sensory digest of a rendered work: what the AI can actually observe in the sound, as compact typed text.

Measured from the Table's own render (not from labels, file names or the graph): per-window level, brightness,
noisiness, event density, stereo width, plus the Table's loudness report. Optional external perception (Audiobox
Aesthetics, CC-BY 4.0) is added when its checkpoint is present. Anything not measured here is "not observed";
critics must not claim to have heard it (Artistic Intelligence §3)."""
from __future__ import annotations

import io
import wave

import numpy as np


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr, ch, n, sw = w.getframerate(), w.getnchannels(), w.getnframes(), w.getsampwidth()
        raw = w.readframes(n)
    dt = {2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dt).astype(np.float32) / float(np.iinfo(dt).max)
    return x.reshape(-1, ch), sr


def features(x: np.ndarray, sr: int, win_s: float = 10.0) -> list[dict]:
    mono = x.mean(axis=1)
    out = []
    hop = int(win_s * sr)
    for i in range(0, len(mono) - hop + 1, hop):
        seg, st = mono[i:i + hop], x[i:i + hop]
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        frames = np.lib.stride_tricks.sliding_window_view(seg, 2048)[::1024]
        spec = np.abs(np.fft.rfft(frames * np.hanning(2048), axis=1)) + 1e-12
        f = np.fft.rfftfreq(2048, 1 / sr)
        centroid = float(np.median((spec * f).sum(1) / spec.sum(1)))
        flat = float(np.median(np.exp(np.log(spec).mean(1)) / spec.mean(1)))
        flux = np.maximum(0, np.diff(np.log(spec), axis=0)).sum(1)
        thr = np.median(flux) + 2 * np.std(flux)
        onsets = int(np.sum((flux[1:-1] > thr) & (flux[1:-1] >= flux[:-2]) & (flux[1:-1] >= flux[2:])))
        env = np.sqrt(np.mean(frames ** 2, axis=1))
        corr = float(np.corrcoef(st[:, 0], st[:, 1])[0, 1]) if st.shape[1] == 2 and np.std(st[:, 0]) > 0 and np.std(st[:, 1]) > 0 else 1.0
        out.append({"t": f"{i // sr}-{(i + hop) // sr}s", "rms_db": round(20 * np.log10(rms), 1), "centroid_hz": round(centroid),
                    "flatness": round(flat, 3), "onsets_per_s": round(onsets / win_s, 2),
                    "level_range_db": round(float(20 * np.log10((np.percentile(env, 95) + 1e-9) / (np.percentile(env, 5) + 1e-9))), 1),
                    "lr_corr": round(corr, 3)})
    return out


def aes_scores(x: np.ndarray, sr: int, ckpt: str | None, win_s: float = 10.0) -> list[dict] | None:
    if not ckpt:
        return None
    import sys

    try:
        import torch
    except ImportError:  # this Python has no torch: external perception unavailable here (recorded as None)
        return None
    sys.path.insert(0, "third_party")
    from audiobox_aesthetics.infer import initialize_predictor
    mono = x.mean(axis=1)
    if sr != 16000:  # simple polyphase-free resample by interpolation (measurement use)
        t = np.arange(0, len(mono) / sr, 1 / 16000)
        mono = np.interp(t, np.arange(len(mono)) / sr, mono).astype(np.float32)
    hop = int(win_s * 16000)
    batch = [{"path": torch.tensor(mono[i:i + hop]).unsqueeze(0), "sample_rate": 16000} for i in range(0, len(mono) - hop + 1, hop)]
    pred = aes_scores.pred = getattr(aes_scores, "pred", None) or initialize_predictor(ckpt)
    return [{k: round(float(v), 2) for k, v in s.items()} for s in pred.forward(batch)]


def digest(wav_path: str, loudness: dict | None = None, ckpt: str | None = None) -> tuple[str, dict]:
    x, sr = read_wav(wav_path)
    feats = features(x, sr)
    aes = aes_scores(x, sr, ckpt)
    lines = ["sound (measured from the render; anything else is not observed):"]
    if loudness:
        lines.append(f"  loudness {loudness.get('integrated_lufs')} LUFS, true peak {loudness.get('true_peak_dbtp')} dBTP, "
                     f"L/R correlation {loudness.get('lr_correlation')}, silent blocks {loudness.get('silent_blocks')}")
    for i, f in enumerate(feats):
        a = f" aes CE {aes[i]['CE']} CU {aes[i]['CU']} PC {aes[i]['PC']} PQ {aes[i]['PQ']}" if aes else ""
        lines.append(f"  {f['t']}: level {f['rms_db']} dB, range {f['level_range_db']} dB, brightness {f['centroid_hz']} Hz, "
                     f"noisiness {f['flatness']}, events {f['onsets_per_s']}/s, stereo corr {f['lr_corr']}{a}")
    return "\n".join(lines), {"features": feats, "aes": aes, "loudness": loudness}
