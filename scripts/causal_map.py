"""Causal map of a Table work: render one-parameter perturbations with the Table's own engine and measure what each
changes in the sound. The map is ground truth for S-CAUSAL (which edit causes which audible change) and a candidate
representation for the critic. The base work is copied per render; it is never modified.

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/causal_map.py <base_work> <out.json> [workers=2]
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from genesis import art_loop, sense


def summary(wav: str) -> dict:
    x, sr = sense.read_wav(wav)
    f = sense.features(x, sr, win_s=10.0)
    lv = np.array([w["rms_db"] for w in f])
    br = np.array([w["centroid_hz"] for w in f])
    ev = np.array([w["onsets_per_s"] for w in f])
    co = np.array([w["lr_corr"] for w in f])
    t = np.arange(len(f))
    return {"level_db": round(float(lv.mean()), 2), "level_slope_db": round(float(np.polyfit(t, lv, 1)[0] * (len(f) - 1)), 2),
            "level_range_db": round(float(lv.max() - lv.min()), 2), "bright_hz": round(float(br.mean()), 1),
            "bright_slope_oct": round(float(np.polyfit(t, np.log2(np.maximum(br, 1)), 1)[0] * (len(f) - 1)), 3),
            "events_per_s": round(float(ev.mean()), 3), "events_slope": round(float(np.polyfit(t, ev, 1)[0] * (len(f) - 1)), 3),
            "lr_corr": round(float(co.mean()), 4)}


def perturbations(c: tuple) -> list[tuple[str, float]]:
    nid, pid, v, lo, hi = c
    out = []
    if v > 0:
        for tag, nv in (("half", v * 0.5), ("double", v * 2.0)):
            nv = min(max(nv, lo), hi)
            if abs(nv - v) > 1e-9:
                out.append((tag, nv))
    else:
        nv = min(hi, lo + min(1.0, (hi - lo) * 0.1)) if v <= lo else min(hi, max(lo, v + (hi - lo) * 0.1))
        if abs(nv - v) > 1e-9:
            out.append(("raise", nv))
    return out


def job(args):
    base, c, tag, nv = args
    d = tempfile.mkdtemp(prefix="cmap-")
    try:
        w = str(Path(d) / "work")
        shutil.copytree(base, w)
        wav = str(Path(d) / "r.wav")
        ops = [{"op": "setParam", "node": c[0], "param": c[1], "value": nv}]
        r = art_loop.render(w, wav, ops)
        ok = bool(r.get("ok")) and (r.get("commit") or {}).get("ok", False)
        return {"node": c[0], "param": c[1], "from": c[2], "to": nv, "tag": tag, "ok": ok,
                "lufs": (r.get("loudness") or {}).get("integrated_lufs"), "sound": summary(wav) if ok else None,
                "code": (r.get("commit") or {}).get("code")}
    except Exception as e:  # noqa: BLE001
        return {"node": c[0], "param": c[1], "from": c[2], "to": nv, "tag": tag, "ok": False, "error": str(e)[:200]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    base, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    d = tempfile.mkdtemp(prefix="cmap-base-")
    w = str(Path(d) / "work")
    shutil.copytree(base, w)
    r0 = art_loop.render(w, str(Path(d) / "r0.wav"))
    base_sound = summary(str(Path(d) / "r0.wav"))
    v = art_loop.view(w)
    shutil.rmtree(d, ignore_errors=True)
    tasks = [(base, c, tag, nv) for c in art_loop._numeric_controls(v) for tag, nv in perturbations(c)]
    rows = []
    with Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(job, tasks)):
            rows.append(r)
            if i % 10 == 0:
                Path(out).write_text(json.dumps({"base": base_sound, "base_lufs": r0["loudness"]["integrated_lufs"], "rows": rows, "n_tasks": len(tasks)}))
    Path(out).write_text(json.dumps({"base": base_sound, "base_lufs": r0["loudness"]["integrated_lufs"], "rows": rows, "n_tasks": len(tasks)}, indent=1))
    print(json.dumps({"n": len(rows), "ok": sum(r["ok"] for r in rows)}))


if __name__ == "__main__":
    main()
