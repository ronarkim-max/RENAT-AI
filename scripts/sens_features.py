"""Explicit sensory channels for what CLAP does not hear (SENS-1): time order, rhythm, space/stereo, dynamics, micro-timbre.
  python3 scripts/sens_features.py <wav_dir> <out.json>
Each clip -> a fixed vector (named fields). Designed to be order-sensitive (reversal/shuffle), stereo-aware and dynamics-aware.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf


def bands(x, sr):
    edges = [60, 250, 1000, 4000, 12000]
    return [ss.sosfilt(ss.butter(2, [lo, hi], btype="band", fs=sr, output="sos"), x) for lo, hi in zip(edges[:-1], edges[1:])]


def env(x, sr, fc=30):
    return np.sqrt(ss.sosfilt(ss.butter(2, fc, fs=sr, output="sos"), x ** 2).clip(0) + 1e-12)


def feats(path):
    x, sr = sf.read(path, always_2d=True)
    L, R = x[:, 0], x[:, -1]; M = 0.5 * (L + R); S = 0.5 * (L - R)
    f = {}
    # space / stereo
    f["lr_corr"] = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 0 and np.std(R) > 0 else 1.0
    f["side_mid_db"] = float(10 * np.log10((np.mean(S ** 2) + 1e-12) / (np.mean(M ** 2) + 1e-12)))
    # dynamics
    e = env(M, sr); edb = 20 * np.log10(e + 1e-9)
    f["crest_db"] = float(20 * np.log10(np.max(np.abs(M)) / (np.sqrt(np.mean(M ** 2)) + 1e-12) + 1e-12))
    f["env_p90_p10_db"] = float(np.percentile(edb, 90) - np.percentile(edb, 10))
    # time order: envelope asymmetry (rise vs fall) and slow trend; segment-to-segment novelty
    d = np.diff(e[:: sr // 200])
    f["rise_fall_skew"] = float((np.mean(np.clip(d, 0, None) ** 3) - np.mean(np.clip(-d, 0, None) ** 3)) / (np.mean(np.abs(d) ** 3) + 1e-12))
    t = np.linspace(-1, 1, len(edb[:: sr // 50])); f["level_trend_db"] = float(np.polyfit(t, edb[:: sr // 50], 1)[0])
    seg = sr // 2; S_ = [np.abs(np.fft.rfft(M[i:i + seg] * np.hanning(seg)))[:2000] for i in range(0, len(M) - seg, seg)]
    S_ = [np.log(s + 1e-6) for s in S_]
    f["novelty"] = float(np.mean([np.linalg.norm(a - b) for a, b in zip(S_[:-1], S_[1:])])) if len(S_) > 1 else 0.0
    f["spectral_trend"] = float(np.polyfit(np.arange(len(S_)), [np.sum(np.exp(s) * np.arange(len(s))) / np.sum(np.exp(s)) for s in S_], 1)[0]) if len(S_) > 2 else 0.0
    # rhythm: modulation spectrum of the envelope (0.5-20 Hz), band energy + peak regularity
    ed = e[:: sr // 100] - np.mean(e[:: sr // 100]); ms = np.abs(np.fft.rfft(ed * np.hanning(len(ed)))); fr = np.fft.rfftfreq(len(ed), 0.01)
    for lo, hi in [(0.5, 2), (2, 6), (6, 20)]:
        f[f"mod_{lo}_{hi}"] = float(np.log(np.sum(ms[(fr >= lo) & (fr < hi)] ** 2) + 1e-9))
    pk = ms[(fr >= 0.5) & (fr < 20)]; f["mod_peakiness"] = float(np.max(pk) / (np.mean(pk) + 1e-12)) if len(pk) else 0.0
    # micro-timbre: per-band level, flatness, roughness proxy (8-30 Hz modulation of high bands)
    for i, b in enumerate(bands(M, sr)):
        f[f"band{i}_db"] = float(10 * np.log10(np.mean(b ** 2) + 1e-12))
    sp = np.abs(np.fft.rfft(M[: sr * 4] * np.hanning(min(len(M), sr * 4)))) + 1e-9
    f["flatness"] = float(np.exp(np.mean(np.log(sp))) / np.mean(sp))
    hb = env(bands(M, sr)[3], sr, 80)[:: sr // 400]; hb = hb - hb.mean(); hs = np.abs(np.fft.rfft(hb)); hf = np.fft.rfftfreq(len(hb), 1 / 400)
    f["roughness"] = float(np.log(np.sum(hs[(hf > 15) & (hf < 75)] ** 2) / (np.sum(hs ** 2) + 1e-12) + 1e-9))
    # space: late/early energy decay after onsets (reverb tail proxy)
    on = ss.find_peaks(np.diff(e[:: sr // 100]), height=np.std(np.diff(e[:: sr // 100])) * 2)[0]
    tails = [np.mean(e[:: sr // 100][o + 20:o + 60]) / (np.mean(e[:: sr // 100][o:o + 5]) + 1e-9) for o in on if o + 60 < len(e[:: sr // 100])]
    f["tail_ratio"] = float(np.median(tails)) if tails else 0.0
    return f


if __name__ == "__main__":
    out = {}
    for p in sorted(Path(sys.argv[1]).glob("*.wav")):
        out[p.stem] = feats(str(p))
    Path(sys.argv[2]).write_text(json.dumps(out))
    print(len(out))
