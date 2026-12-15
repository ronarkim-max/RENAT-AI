"""SENS-1 stimuli: 20 real Table renders (10 random patches, 10 Faust QD elites) x controlled variants, 10 s 48 kHz stereo.
Variants are applied in numpy to the rendered audio so every base gets exactly the same intervention.
  RENAT_TABLE_DIR=<table-main> RENAT_FAUST_TABLE=<table-p0> PYTHONPATH=. /home/claude/venv-diff/bin/python scripts/sens1_stimuli.py <out_dir>
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
SR = 48000
DUR = 10.0


def lp1(x, fc):
    a = np.exp(-2 * np.pi * fc / SR); y = np.zeros_like(x); z = np.zeros(x.shape[1])
    for i in range(len(x)):
        z = (1 - a) * x[i] + a * z; y[i] = z
    return y


def variants(x, rng):
    """x: [n,2] float in [-1,1]. Returns dict name -> [n,2]."""
    n = len(x); V = {}
    mid = x.mean(1, keepdims=True)
    V["mono"] = np.repeat(mid, 2, 1)
    side = rng.standard_normal(n) * 0  # decorrelate: different short delays per channel (Haas-free comb-free: 7 ms / 13 ms all-pass-ish)
    d1, d2 = int(0.007 * SR), int(0.013 * SR)
    w = np.stack([np.concatenate([np.zeros(d1), mid[:-d1, 0]]), np.concatenate([np.zeros(d2), mid[:-d2, 0]])], 1)
    V["wide"] = 0.6 * x + 0.4 * w * np.array([1, -1])
    import scipy.signal as ss
    b, a = ss.butter(2, 0.5 * 2 * 2000 / SR)
    V["darker_1_3oct"] = ss.lfilter(*ss.butter(2, (2 ** (-1 / 3)) * 0.45), x, axis=0) if False else ss.sosfilt(ss.butter(2, 2 ** (-1 / 3) * 8000, fs=SR, output="sos"), x, axis=0)
    V["brighter_1_3oct"] = x + 0.3 * ss.sosfilt(ss.butter(2, 4000, btype="high", fs=SR, output="sos"), x, axis=0)
    V["saturate"] = np.tanh(2.0 * x) / np.tanh(2.0)
    V["reverse"] = x[::-1].copy()
    seg = SR; idx = np.arange(n // seg); rng.shuffle(idx)
    V["shuffle_1s"] = np.concatenate([x[i * seg:(i + 1) * seg] for i in idx] + [x[(n // seg) * seg:]])
    try:
        import librosa
        V["tempo_x2"] = np.stack([np.resize(librosa.effects.time_stretch(x[:, c].astype(np.float32), rate=2.0), n) for c in range(2)], 1)
    except Exception:  # noqa: BLE001
        pass
    t = np.arange(int(1.2 * SR)) / SR
    ir = rng.standard_normal((len(t), 2)) * np.exp(-t / 0.35)[:, None] * 0.05
    wet = np.stack([ss.fftconvolve(x[:, c], ir[:, c])[:n] for c in range(2)], 1)
    V["reverb"] = 0.7 * x + 0.5 * wet
    env = np.sqrt(ss.sosfilt(ss.butter(1, 10, fs=SR, output="sos"), x.mean(1) ** 2) + 1e-9)
    gain = (env / env.max()) ** -0.5; gain = np.clip(gain / np.median(gain), 0.2, 5)
    V["compress"] = x * gain[:, None]
    gain2 = (env / env.max()) ** 0.7; V["expand"] = x * (gain2 / np.median(gain2))[:, None]
    V["clip12"] = np.clip(x * 4.0, -1, 1)
    p = np.sqrt((x ** 2).mean()) / (10 ** 0.5); V["noise10"] = x + rng.standard_normal(x.shape) * p
    out = {}
    for k, v in V.items():
        m = np.abs(v).max()
        out[k] = (v / m * 0.9 if m > 0.9 else v).astype(np.float32)
    return out


def variants_test(x, rng):
    """SENS-2 independent interventions (not used for training): chorus, bitcrush, pitch +3 st, gate, highpass, ping-pong."""
    import scipy.signal as ss
    n = len(x); V = {}
    lfo = (0.004 + 0.002 * np.sin(2 * np.pi * 0.8 * np.arange(n) / SR)) * SR
    idx = np.clip(np.arange(n) - lfo, 0, n - 1).astype(int); V["chorus"] = 0.7 * x + 0.5 * x[idx]
    V["bitcrush"] = np.round(x * 16) / 16
    try:
        import librosa
        V["pitch_up3"] = np.stack([librosa.effects.pitch_shift(x[:, c].astype(np.float32), sr=SR, n_steps=3) for c in range(2)], 1)
    except Exception:  # noqa: BLE001
        pass
    g = (np.sin(2 * np.pi * 4 * np.arange(n) / SR) > 0).astype(float); V["gate4hz"] = x * ss.sosfilt(ss.butter(1, 200, fs=SR, output="sos"), g)[:, None]
    V["highpass"] = ss.sosfilt(ss.butter(2, 400, btype="high", fs=SR, output="sos"), x, axis=0)
    d = int(0.25 * SR); pp = np.zeros_like(x); pp[d:, 0] = x[:-d, 1]; pp[2 * d:, 1] = x[:-2 * d, 0]; V["pingpong"] = 0.7 * x + 0.4 * pp
    out = {}
    for k, v in V.items():
        m = np.abs(v).max(); out[k] = (v / m * 0.9 if m > 0.9 else v).astype(np.float32)
    return out


def main(out, rp=(17500, 17510), nfaust=10, fstart=0, test=False):
    import faust_qd as F
    import wm2_data as D
    import wm2_plan as PL
    Path(out).mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0); bases = []
    # 10 random patches (seeds never used in tests): render with Table main through render_batch
    for sd in range(*rp):
        d = tempfile.mkdtemp(prefix="s1-")
        try:
            w, g, ctrls = PL.make_work(sd, d)
            Path(d, "b.json").write_text(json.dumps([{"out": str(Path(d, "o.wav")), "ops": []}]))
            subprocess.run([D.NODE, "scripts/table/render_batch.ts", w, str(Path(d, "b.json"))], capture_output=True, env=os.environ, timeout=600)
            x, sr = sf.read(Path(d, "o.wav"), always_2d=True)
            bases.append((f"rp{sd}", x[: int(DUR * SR)]))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    # 10 Faust elites (INV-2 archive, most varied cells), rendered by Table claude/v2-p0-03 (fmath)
    arch = json.load(open("research/genesis/inv-2026-12-14/archive-inv2-qd.json"))
    picks = sorted(arch.items(), key=lambda kv: -kv[1]["fit"])[fstart:fstart + 4 * nfaust:4]
    env = dict(os.environ); env["RENAT_TABLE_DIR"] = os.environ.get("RENAT_FAUST_TABLE", "/home/claude/table-p0")
    d = tempfile.mkdtemp(prefix="s1f-")
    items = [{"act": F.act_of(v["faust"]), "out": str(Path(d, f"f{i}.wav"))} for i, (k, v) in enumerate(picks)]
    Path(d, "b.json").write_text(json.dumps(items))
    subprocess.run([D.NODE, "scripts/table/act_batch.ts", str(Path(d, "b.json"))], capture_output=True, env=env, timeout=3600)
    for i in range(len(items)):
        if Path(d, f"f{i}.wav").exists():
            x, sr = sf.read(Path(d, f"f{i}.wav"), always_2d=True); bases.append((f"fq{i}", x[: int(DUR * SR)]))
    shutil.rmtree(d, ignore_errors=True)
    manifest = []
    for name, x in bases:
        if np.sqrt((x ** 2).mean()) < 1e-4:
            continue
        sf.write(Path(out, f"{name}__base.wav"), x.astype(np.float32), SR, subtype="PCM_16"); manifest.append(f"{name}__base.wav")
        for k, v in (variants_test(x, rng) if test else variants(x, rng)).items():
            sf.write(Path(out, f"{name}__{k}.wav"), v, SR, subtype="PCM_16"); manifest.append(f"{name}__{k}.wav")
    Path(out, "manifest.txt").write_text("\n".join(manifest))
    print(len(bases), len(manifest))


if __name__ == "__main__":
    if len(sys.argv) > 2:  # out rp_a rp_b nfaust fstart test
        main(sys.argv[1], (int(sys.argv[2]), int(sys.argv[3])), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "1")
    else:
        main(sys.argv[1])
