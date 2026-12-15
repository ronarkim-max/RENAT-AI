"""SYN-1 data: random Faust programs (INV-2 typed expression trees, full stdlib: feedback loops, physical models,
resonators, reverbs, compressors, time-varying modulation) rendered locally with DawDreamer (Faust LLVM; GPL, local
research use only, never distributed) -> (program tree, stereo log-mel) pairs.
  /home/claude/venv-diff/bin/python scripts/syn/gen.py <out_prefix> <seed> <n> [dur=4]
Writes <out_prefix>.jsonl (one program per line: seed, expr, width, dsp, ok, peak, rms) and <out_prefix>.npy
(float16 [n_ok, 2, 64, T] log-mel of mid and side). Rows failing to compile, silent, or NaN are kept in jsonl with
ok=false and no mel row.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("FQD_LIB", "full")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import faust_qd as Q  # noqa: E402

SR = 48000
N_FFT, HOP, N_MEL = 2048, 1024, 64


def mel_fb(sr=SR, n_fft=N_FFT, n_mel=N_MEL, fmin=30.0, fmax=16000.0):
    def hz2m(f):
        return 2595 * np.log10(1 + f / 700)

    def m2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    pts = m2hz(np.linspace(hz2m(fmin), hz2m(fmax), n_mel + 2)); bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mel, len(bins)))
    for i in range(n_mel):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


FB = mel_fb()
WIN = np.hanning(N_FFT)


def logmel(x):
    n = 1 + (len(x) - N_FFT) // HOP
    fr = np.lib.stride_tricks.as_strided(x, (n, N_FFT), (x.strides[0] * HOP, x.strides[0])) * WIN
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    return np.log(FB @ S.T + 1e-8)  # [mel, T]


def features(a):
    """a: [2, n] stereo -> [2, 64, T] log-mel of mid and side."""
    L, R = a[0], a[-1]
    return np.stack([logmel(0.5 * (L + R)), logmel(0.5 * (L - R))])


def main(prefix, seed, n, dur=4.0, nb=0):
    """nb > 0: neighbourhood mode (SYN-1b): each base program is followed by nb mutants of it (search.mutate), all
    sharing group id g, so training batches can hold near-miss programs as hard negatives."""
    import dawdreamer as daw
    random.seed(seed); eng = daw.RenderEngine(SR, 1024); fp = eng.make_faust_processor("f")
    mels, t0 = [], time.time()
    if nb:
        import search as SE  # noqa: E402  (mutation operators)
    progs = []
    for g in range(n):
        base = (Q.rsig(0), round(random.random(), 3)); progs.append((g, base))
        for _ in range(nb):
            progs.append((g, SE.mutate((SE.tuple_(base[0]), base[1]))))
    with open(prefix + ".jsonl", "w") as fj:
        for i, (g, (expr, width)) in enumerate(progs):
            dsp = Q.program(expr, width)
            row = {"i": i, "g": g, "seed": seed, "expr": expr, "width": width, "ok": False}
            try:
                fp.set_dsp_string(dsp); eng.load_graph([(fp, [])]); eng.render(dur); a = eng.get_audio().astype(np.float64)
                pk = float(np.abs(a).max()); rms = float(np.sqrt(np.mean(a ** 2)))
                row.update(peak=round(pk, 4), rms=round(rms, 5))
                if np.isfinite(a).all() and rms > 1e-3:
                    mels.append(features(a).astype(np.float16)); row["ok"] = True; row["k"] = len(mels) - 1
            except Exception as ex:  # noqa: BLE001
                row["err"] = str(ex)[:120]
            fj.write(json.dumps(row) + "\n")
            if i % 200 == 0:
                print(json.dumps({"i": i, "ok": len(mels), "s": round(time.time() - t0, 1)}), flush=True)
    np.save(prefix + ".npy", np.stack(mels))
    print(json.dumps({"done": n, "ok": len(mels), "s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 4.0, int(sys.argv[5]) if len(sys.argv) > 5 else 0)
