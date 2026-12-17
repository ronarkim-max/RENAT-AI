"""Law -> short audio sketch, so INT results can be listened to and judged (research tooling, deterministic, pure numpy).

No earlier RENAT code turns a genesis.invent law into sound directly (Table works render through
scripts/table/render_wav.ts; genesis.percept/sense only read WAVs), so this is a new, deliberately transparent mapping.
It reuses the law's own simulation (genesis.invent.simulate, DT=0.01, N=600 -> 6 s) and its measurement
(genesis.invent.diagnose -> genesis.law_task.categories), and plays simulated time 1:1 as audio time.

Sketch = 12 s at 22.05 kHz mono, two 6 s halves, separated by a 30 ms fade:
  A  drive "const" (u = 0.5)            -> what `describe` measures pace, regularity, memory and drift on
  B  drive "step"  (u = 0 -> 1 at 2 s)  -> what it measures step on (the pitch moves after the step at 2 s)
Two voices, both read from the law's output y(t):
  drone  sine + soft 2nd harmonic, pitch = y mapped linearly onto MIDI 48..72 (y range over both halves), quiet.
         Slow pitch motion = drift (half A) and step response (half B); a slow law is mostly heard here.
  pluck  one event per upward crossing of the detrended y (linear trend removed per half, as `describe` does) through
         its mean, with hysteresis of 0.15 std. So event rate = the law's own oscillation rate (pace) and inter-onset
         jitter = its spectral irregularity (regularity). Pluck pitch = y at the onset (same mapping), snapped to a
         C major pentatonic; velocity = |dy/dt| at the onset, normalised to 0.35..1. Each pluck = 3 decaying harmonics
         plus a 4 ms noise click (fixed RNG seed), so onsets are audible and machine-detectable.
gain is not rendered (it needs the ramp drive); it is reported in the JSON with the other attributes.
JSON per law: measured categories + raw descriptor (diagnose), the training label if the input had one, and the
rendered event statistics (onset rate in half A, IOI coefficient of variation, pitch span, onset count found back
in the audio by a high-band flux detector).

  python scripts/laws/law_render.py "<law text>" <out_dir>
  python scripts/laws/law_render.py laws.jsonl <out_dir>      (lines with "law", optional "combo"; or plain text lines)
  python scripts/laws/law_render.py selftest [<out_dir>]      (6 laws from var/int1/data/pairs.jsonl, read-only)
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from genesis import invent  # noqa: E402
from genesis.law_task import categories  # noqa: E402
from int1_data import parse  # noqa: E402

SR = 22050
HALF = invent.N * invent.DT  # 6.0 s
PENTA = np.array([0, 2, 4, 7, 9])
ATTRS = ["pace", "regularity", "memory", "gain", "step", "drift"]


def _midi_hz(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


def _snap(m):
    o, r = np.divmod(np.round(m), 12)
    return o * 12 + PENTA[np.argmin(np.abs(PENTA[:, None] - r), axis=0)] if np.ndim(m) else \
        o * 12 + PENTA[np.argmin(np.abs(PENTA - r))]


def onsets(y, hyst=0.15):
    """Upward crossings of detrended y through its mean with hysteresis; returns control-rate indices."""
    k = np.arange(len(y))
    d = y - np.polyval(np.polyfit(k, y, 1), k)
    s = d.std()
    if s < 1e-9:
        return np.array([], int)
    hi, lo, armed, out = hyst * s, -hyst * s, False, []
    for i, v in enumerate(d - d.mean()):
        if v < lo:
            armed = True
        elif v > hi and armed:
            out.append(i)
            armed = False
    return np.array(out, int)


def _half(y, lo, hi, rng):
    n = int(HALF * SR)
    ta = np.arange(n) / SR
    yk = np.interp(ta, np.arange(len(y)) * invent.DT, y)
    m = 48 + 24 * (yk - lo) / (hi - lo + 1e-12)
    ph = 2 * np.pi * np.cumsum(_midi_hz(m)) / SR
    audio = 0.10 * (np.sin(ph) + 0.25 * np.sin(2 * ph))
    on = onsets(y)
    dy = np.abs(np.gradient(y))
    vel = 0.35 + 0.65 * dy[on] / (dy[on].max() + 1e-12) if len(on) else np.array([])
    L = int(0.6 * SR)
    tl = np.arange(L) / SR
    for i, v in zip(on, vel):
        mm = float(_snap(48 + 24 * (y[i] - lo) / (hi - lo + 1e-12)))
        f = float(_midi_hz(mm))
        note = sum(a * np.sin(2 * np.pi * h * f * tl) * np.exp(-tl * (4 + 3 * h)) for h, a in ((1, 1.0), (2, 0.4), (3, 0.2)))
        cl = int(0.004 * SR)
        note[:cl] += 0.6 * rng.standard_normal(cl) * np.exp(-np.arange(cl) / (0.001 * SR))
        s0 = int(i * invent.DT * SR)
        seg = note[: n - s0] * np.minimum(1, tl[: n - s0] / 0.002)
        audio[s0: s0 + len(seg)] += 0.3 * v * seg
    f = int(0.03 * SR)
    audio[:f] *= np.linspace(0, 1, f)
    audio[-f:] *= np.linspace(1, 0, f)
    return audio, on


def audio_onsets(x, sr=SR):
    """Onsets found back in the audio: positive flux of high-band (>~3 kHz) energy, 5 ms hops, 80 ms refractory."""
    hp = np.diff(np.diff(x))
    hop = int(0.005 * sr)
    e = np.sqrt(np.add.reduceat(hp[: len(hp) // hop * hop] ** 2, np.arange(0, len(hp) // hop * hop, hop)))
    fl = np.maximum(np.diff(e), 0)
    thr = 0.3 * fl.max() if fl.max() > 0 else np.inf
    out, last = [], -10 ** 9
    for i in np.flatnonzero(fl > thr):
        if i - last > 16:
            out.append(i)
            last = i
    return len(out)


def render(law_text: str, out_wav: Path, label=None) -> dict:
    law = parse(law_text)
    t = np.arange(invent.N) * invent.DT
    yA, yB = invent.simulate(law, invent.DRIVES["const"](t)), invent.simulate(law, invent.DRIVES["step"](t))
    dg = invent.diagnose(law)
    rec = {"law": law_text, "wav": out_wav.name, "stage": dg["stage"], "accept": dg["accept"]}
    if label is not None:
        rec["label"] = dict(zip(ATTRS, label)) if isinstance(label, list) else label
    if dg.get("desc") is not None:
        rec["desc"] = [round(v, 4) for v in dg["desc"]]
        rec["measured"] = categories(dg["desc"])
    if yA is None or yB is None:
        return rec | {"rendered": False}
    both = np.concatenate([yA, yB])
    lo, hi = float(both.min()), float(both.max())
    rng = np.random.default_rng(0)
    a, onA = _half(yA, lo, hi, rng)
    b, onB = _half(yB, lo, hi, rng)
    x = np.concatenate([a, b])
    x = 0.9 * x / (np.abs(x).max() + 1e-12)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    ioi = np.diff(onA) * invent.DT
    return rec | {"rendered": True, "seconds": round(len(x) / SR, 2),
                  "onset_rate_hz": round(len(onA) / HALF, 3), "onsets_A": int(len(onA)), "onsets_B": int(len(onB)),
                  "ioi_cv": round(float(ioi.std() / ioi.mean()), 3) if len(ioi) > 1 else None,
                  "audio_onsets_A": audio_onsets(a), "y_range": [round(lo, 4), round(hi, 4)]}


def _items(src: str):
    p = Path(src)
    if p.is_file():
        for ln in p.read_text().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith("{"):
                d = json.loads(ln)
                yield d["law"], d.get("combo")
            else:
                yield ln, None
    else:
        yield src, None


def run(src: str, out_dir: str) -> list:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = [render(law, out / f"law_{i:02d}.wav", lab) for i, (law, lab) in enumerate(_items(src))]
    (out / "attributes.json").write_text(json.dumps(recs, indent=1))
    return recs


def selftest(out_dir: str | None = None) -> bool:
    """Render 2 slow, 2 moderate, 2 fast training laws (first accepted, label == measured pace) and check that pace
    shows up in onset rate: every fast > every slow, and mean rate fast > moderate > slow (events and audio)."""
    import tempfile
    pick, want = [], {"slow": 2, "moderate": 2, "fast": 2}
    with open(ROOT / "var/int1/data/pairs.jsonl") as f:
        for ln in f:
            d = json.loads(ln)
            if want.get(d["combo"][0], 0) > 0:
                dg = invent.diagnose(parse(d["law"]))
                if dg["accept"] and categories(dg["desc"])["pace"] == d["combo"][0]:
                    pick.append(d)
                    want[d["combo"][0]] -= 1
            if not any(want.values()):
                break
    out = Path(out_dir or tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    src = out / "selftest_laws.jsonl"
    src.write_text("".join(json.dumps(d) + "\n" for d in pick))
    recs = run(str(src), str(out))
    by = {p: [r for r in recs if r["measured"]["pace"] == p] for p in ("slow", "moderate", "fast")}
    rate = {p: [r["onset_rate_hz"] for r in v] for p, v in by.items()}
    aud = {p: [r["audio_onsets_A"] for r in v] for p, v in by.items()}
    mean = {p: float(np.mean(v)) for p, v in rate.items()}
    amean = {p: float(np.mean(v)) for p, v in aud.items()}
    ok = (min(rate["fast"]) > max(rate["slow"]) and mean["fast"] > mean["moderate"] > mean["slow"]
          and amean["fast"] > amean["moderate"] > amean["slow"] and all(r["rendered"] for r in recs))
    for r in recs:
        print(r["wav"], r["measured"], "rate", r["onset_rate_hz"], "Hz cv", r["ioi_cv"], "audio_onsets", r["audio_onsets_A"])
    print(json.dumps({"rate_hz": rate, "audio_onsets": aud, "ok": ok}))
    return ok


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        sys.exit(0 if selftest(sys.argv[2] if len(sys.argv) > 2 else None) else 1)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for r in run(sys.argv[1], sys.argv[2]):
        print(json.dumps({k: r.get(k) for k in ("wav", "stage", "measured", "onset_rate_hz", "ioi_cv")}))
