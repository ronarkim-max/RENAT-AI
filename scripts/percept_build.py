"""S-PERCEPT item builder: synthetic clips whose temporal structure is known by construction.

Each clip is 30 s of stereo 16 kHz audio: a harmonic drone (fundamental, filter brightness and level each rise,
fall or stay flat, independently), plucked events whose density rises, falls or stays flat, a narrow or wide
stereo image, and optionally one abrupt section change. The truth comes from the synthesis parameters, never from
a model; nothing here touches locked evaluations. For each clip we write the WAV, the RENAT sensory digest (5 s
windows) and a spectrogram + mid/side image, so text-only and vision perception can be compared on the same sounds.

  python3 scripts/percept_build.py <out_dir> [n=36] [seed=7]
"""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genesis import sense  # noqa: E402

SR, DUR = 16000, 30.0
TRENDS = ("rising", "falling", "flat")


def ramp(kind: str, lo: float, hi: float, t: np.ndarray) -> np.ndarray:
    u = t / DUR
    return {"rising": lo + (hi - lo) * u, "falling": hi - (hi - lo) * u, "flat": np.full_like(t, (lo + hi) / 2)}[kind]


def synth(spec: dict, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(SR * DUR)) / SR
    f0 = 2 ** ramp(spec["pitch"], np.log2(98), np.log2(196), t)            # one octave glide or steady
    cutoff = 2 ** ramp(spec["brightness"], np.log2(300), np.log2(3200), t)
    gain_db = ramp(spec["level"], -34, -12, t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    drone_l = np.zeros_like(t)
    drone_r = np.zeros_like(t)
    wide = spec["width"] == "wide"
    for k in range(1, 25):
        fk = k * f0
        amp = (1 / k) / np.sqrt(1 + (fk / cutoff) ** 4)
        amp = np.where(fk < SR / 2 - 200, amp, 0)
        if spec["section_at"] and k % 2 == 0:  # abrupt timbre change: even harmonics vanish after the boundary
            amp = amp * (t < spec["section_at"])
        pl, pr = rng.uniform(0, 2 * np.pi, 2)
        det = 1.004 if wide else 1.0
        drone_l += amp * np.sin(k * phase + pl)
        drone_r += amp * np.sin(k * phase * det + (pr if wide else pl))
    g = 10 ** (gain_db / 20)
    drone_l, drone_r = drone_l * g * 0.5, drone_r * g * 0.5
    # plucked events: inhomogeneous Poisson, rate rising/falling/flat between 0.3 and 3 per second
    rate = ramp(spec["density"], 0.3, 3.0, t)
    ev_l = np.zeros_like(t)
    ev_r = np.zeros_like(t)
    hits = np.nonzero(rng.random(len(t)) < rate / SR)[0]
    dec = int(1.2 * SR)
    env = np.exp(-np.arange(dec) / (0.25 * SR))
    for h in hits:
        f = rng.choice([523.25, 587.33, 659.25, 783.99, 880.0, 1046.5])
        n = min(dec, len(t) - h)
        s = np.sin(2 * np.pi * f * np.arange(n) / SR) * env[:n] * 0.12
        pan = rng.uniform(0.1, 0.9) if wide else 0.5
        ev_l[h:h + n] += s * np.sqrt(1 - pan)
        ev_r[h:h + n] += s * np.sqrt(pan)
    x = np.stack([drone_l + ev_l, drone_r + ev_r], axis=1)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def write_wav(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def image(path: Path, x: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mono = x.mean(1)
    side = (x[:, 0] - x[:, 1]) / 2
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4), dpi=100, gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    a1.specgram(mono, NFFT=1024, Fs=SR, noverlap=768, cmap="magma", vmin=-120, vmax=-20, scale="dB")
    a1.set_ylim(0, 4000)
    a1.set_ylabel("frequency (Hz)")
    a1.set_title("spectrogram (mono)")
    hop = SR // 4
    lv = [20 * np.log10(np.sqrt(np.mean(mono[i:i + hop] ** 2)) + 1e-9) for i in range(0, len(mono) - hop + 1, hop)]
    sv = [20 * np.log10(np.sqrt(np.mean(side[i:i + hop] ** 2)) + 1e-9) for i in range(0, len(mono) - hop + 1, hop)]
    tt = np.arange(len(lv)) * 0.25
    a2.plot(tt, lv, label="mid level dB")
    a2.plot(tt, sv, label="side level dB")
    a2.set_ylim(-90, 0)
    a2.legend(loc="upper right", fontsize=8)
    a2.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 36
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
    out.mkdir(parents=True, exist_ok=True)
    items, truth = [], {}
    for i in range(n):
        spec = {"pitch": TRENDS[rng.integers(3)], "brightness": TRENDS[rng.integers(3)], "level": TRENDS[rng.integers(3)],
                "density": TRENDS[rng.integers(3)], "width": ("narrow", "wide")[rng.integers(2)],
                "section_at": [None, 10.0, 20.0][rng.integers(3)]}
        cid = f"p{i:02d}"
        x = synth(spec, rng)
        write_wav(out / f"{cid}.wav", x)
        image(out / f"{cid}.png", x)
        feats = sense.features(x, SR, win_s=5.0)
        dig = "sound (measured; anything else is not observed):\n" + "\n".join(
            f"  {f['t']}: level {f['rms_db']} dB, range {f['level_range_db']} dB, brightness {f['centroid_hz']} Hz, "
            f"noisiness {f['flatness']}, events {f['onsets_per_s']}/s, stereo corr {f['lr_corr']}" for f in feats)
        items.append({"id": cid, "digest": dig, "image": f"{cid}.png"})
        truth[cid] = {**spec, "section": "none" if spec["section_at"] is None else ("near 10 s" if spec["section_at"] == 10.0 else "near 20 s")}
    (out / "items.json").write_text(json.dumps(items, indent=1))
    (out / "TRUTH.json").write_text(json.dumps(truth, indent=1))
    print(json.dumps({"n": n, "out": str(out)}))


if __name__ == "__main__":
    main()
