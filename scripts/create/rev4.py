"""REV-4 (PREREG-REV4.md): REV-1 reconstruction + recovered production layer (allin1 grid, drums, brightness).
  /home/claude/venv-diff/bin/python scripts/create/rev4.py <set: c5|ace> <dem_dir> <a1_dir> <audio_dir> <model_dir> <out_dir> [gt_dir]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")
for d in ("create", "syn"):
    sys.path.insert(0, str(ROOT / d))
sys.path.insert(0, str(ROOT))


def stft_mag(y, sr, n=2048, hop=512):
    from scipy.signal import stft
    f, t, Z = stft(y, sr, nperseg=n, noverlap=n - hop); return f, t, np.abs(Z)


def band_onsets(y, sr, lo, hi, grid_t):
    f, t, M = stft_mag(y, sr); b = (f >= lo) & (f < hi); e = np.log1p(M[b].sum(0) * 100); flux = np.maximum(0, np.diff(e, prepend=e[0]))
    env = np.interp(grid_t, t, flux, left=0, right=0)
    # strongest flux within ±1/2 step of each grid point
    step = np.median(np.diff(grid_t)); w = np.array([flux[(t >= g - step / 2) & (t < g + step / 2)].max() if ((t >= g - step / 2) & (t < g + step / 2)).any() else 0 for g in grid_t])
    thr = np.median(w) + 1.5 * np.median(np.abs(w - np.median(w)))
    hit = (w > thr) & (w >= np.roll(w, 1)) & (w >= np.roll(w, -1)); return hit.astype(float), env


def recover(i, dem, a1, audio, n_steps_cap=None):
    import soundfile as sf
    r = json.load(open(Path(a1) / f"{i}.json")); beats = np.array(r["beats"]); ibi = float(np.median(np.diff(beats))); sps = 4.0 / ibi; t0 = float(beats[0]) % ibi
    mix, sr = sf.read(audio, always_2d=True); mix = mix.mean(1); dur = len(mix) / sr
    n = int((dur - t0) * sps); grid = t0 + np.arange(n) / sps
    dr, dsr = sf.read(Path(dem) / i / "stems" / "drums.wav", always_2d=True); dr = dr.mean(1)
    kick, _ = band_onsets(dr, dsr, 20, 150, grid); snare, _ = band_onsets(dr, dsr, 150, 4000, grid); hat, _ = band_onsets(dr, dsr, 6000, 20000, grid)
    bar = 16; rms = np.array([np.sqrt(np.mean(dr[int(grid[k] * dsr):int(min(dur, grid[min(k + bar, n - 1)]) * dsr) + 1] ** 2)) for k in range(0, n, bar)])
    drop = np.repeat((rms > 0.1 * rms.max()).astype(float), bar)[:n]
    f, t, M = stft_mag(mix, sr); cen = np.log((f[:, None] * M).sum(0) / (M.sum(0) + 1e-9) + 1); c = np.interp(grid, t, cen)
    k = max(1, int(round(4))); c = np.convolve(c, np.ones(k) / k, mode="same"); rank = np.argsort(np.argsort(c)) / max(1, n - 1)
    bright = 0.5 + 0.9 * rank
    return {"sps": sps, "t0": t0, "n": n, "dur": dur, "drums": {"kick": kick.tolist(), "snare": snare.tolist(), "hat": hat.tolist(), "drop": drop.tolist()}, "bright": bright.tolist()}


def main(which, dem, a1, audio_dir, model_dir, out_dir, gt_dir=None):
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    import search as S
    import rev1 as R1
    import rev2 as R2
    from scipy.signal import resample_poly
    SP = S.Space(model_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ids = [f"c5s{s}" for s in range(41, 47)] if which == "c5" else [f"a{k}" for k in range(1, 7)]
    apath = (lambda i: Path(audio_dir) / i[2:] / "final.wav") if which == "c5" else (lambda i: Path(audio_dir) / f"{i}.wav")
    r1 = np.random.default_rng(17); pool = {}
    for role in M.ROLES:
        C = []
        for fam in M.FAMILIES[role]:
            for _ in range(8):
                ins = M.rand_instr(fam, r1); a = P4.render(M.program4(P4.solo_spec(role, ins, r1)), 4.0)
                if np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3:
                    C.append((ins, SP.za_audio(a).numpy()))
        pool[role] = C
    orig = {i: sf.read(apath(i), always_2d=True)[0].T for i in ids}; N = min(int(a.shape[1] / 48000 / 4) for a in orig.values())
    Zo = {i: np.stack([SP.za_audio(w).numpy() for w in R1._windows(orig[i], N)]) for i in ids}; Co = {i: R2.struct_desc(orig[i], N) for i in ids}
    Z = {}; Cc = {}; comp = {}
    for i in ids:
        rec = recover(i, dem, a1, apath(i)); sps, t0, dur = rec["sps"], rec["t0"], rec["dur"]; rdur = dur - t0; ev = {}; lev = {}; inst = {}
        bounds = [k * 4.0 for k in range(int(rdur // 4) + 1)]
        if bounds[-1] < rdur:
            bounds.append(rdur)
        for role in M.ROLES:
            stem = R1.STEM_ROLE[role]; notes = [[s - t0, e - t0, m, a] for s, e, m, a in json.load(open(Path(dem) / i / f"notes_{stem}.json")) if e > t0]
            ev[role] = R1.to_events(notes, rdur, sps, role); ev[role] = {k: v[:rec["n"]] for k, v in ev[role].items()}
            a_, sr_ = sf.read(Path(dem) / i / "stems" / f"{stem}.wav", always_2d=True); a_ = a_.T[:, int(t0 * sr_):]
            seg = [a_[:, int(bounds[k] * sr_):int(bounds[k + 1] * sr_)] for k in range(len(bounds) - 1)]; rms = np.array([np.sqrt(np.mean(w ** 2)) if w.size else 0 for w in seg])
            lev[role] = (rms / (rms.max() + 1e-9)).round(3).tolist()
            segs = [resample_poly(w, 48000, sr_, axis=1) for w in seg]; zs = np.mean([SP.za_audio(segs[k]).numpy() for k in np.argsort(-rms)[:3]], 0)
            inst[role] = min(pool[role], key=lambda c: R1._cos(c[1], zs))[0]
        n = min(rec["n"], *(len(ev[r]["onset"]) for r in M.ROLES))
        for r in M.ROLES:
            ev[r] = {k: v[:n] for k, v in ev[r].items()}
        spec = {"key": {}, "c5": True, "form": (bounds, lev), "steps_per_sec": sps,
                "events": {"bright": rec["bright"][:n], "riser": [0.0] * n, "roles": ev, "drums": {k: v[:n] for k, v in rec["drums"].items()}},
                "instruments": inst, "gains": {**{r: 0.5 for r in M.ROLES}, "drums": 0.0}, "voices_mute": {}, "duck": 0.3, "hall": {"t60": 2.0, "send": 0.2}, "master": 0.9,
                "pans": {"ground": 0.5, "body": 0.5, "motion": 0.4, "air": 0.6}}
        a0 = P4.render(M.program4(spec).replace("ma.tanh, ma.tanh;", "_, _;"), rdur)
        sd = json.loads(json.dumps(spec)); sd["gains"]["drums"] = 0.5; sd["voices_mute"] = {r: 0 for r in M.ROLES}; d0 = P4.render(M.program4(sd).replace("ma.tanh, ma.tanh;", "_, _;"), rdur)
        st = {s: sf.read(Path(dem) / i / "stems" / f"{s}.wav", always_2d=True)[0] for s in ("drums", "bass", "other", "vocals")}
        target = np.sqrt(np.mean(st["drums"] ** 2)) / (np.sqrt(np.mean((st["bass"] + st["other"] + st["vocals"]) ** 2)) + 1e-9)
        g = float(np.clip(0.5 * target * np.sqrt(np.mean(a0 ** 2)) / (np.sqrt(np.mean(d0 ** 2)) + 1e-9), 0.0, 8.0)); spec["gains"]["drums"] = round(g, 4)
        a = P4.render(M.program4(spec), rdur); a = np.concatenate([np.zeros((2, int(t0 * 48000))), a], 1); a = a / (np.abs(a).max() + 1e-9) * 0.9
        sf.write(out / f"{i}_rev4.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
        Z[i] = np.stack([SP.za_audio(w).numpy() for w in R1._windows(a, N)]); Cc[i] = R2.struct_desc(a, N)
        c = {"sps": round(sps, 3), "t0": round(t0, 3), "drum_gain": spec["gains"]["drums"], "drum_hits": {k: int(sum(v)) for k, v in rec["drums"].items() if k != "drop"}}
        if gt_dir:  # component accuracy against truth (C5 only)
            from scipy.stats import spearmanr
            E = json.load(open(Path(gt_dir) / i[2:] / "events.json")); tsps = E["steps_per_sec"]; tr = E["events"]
            for k in ("kick", "snare", "hat"):
                tt = [s / tsps for s, v in enumerate(tr["drums"][k]) if v]; et = [t0 + s / sps for s, v in enumerate(rec["drums"][k]) if v]
                tol = 1.0 / sps; used = set(); tp = 0
                for x in tt:
                    m = [j for j, y in enumerate(et) if j not in used and abs(y - x) <= tol]
                    if m:
                        used.add(m[0]); tp += 1
                P = tp / max(1, len(et)); Rr = tp / max(1, len(tt)); c[f"F_{k}"] = round(2 * P * Rr / (P + Rr), 3) if P + Rr else 0.0
            tb = np.interp(t0 + np.arange(n) / sps, np.arange(len(tr["bright"])) / tsps, tr["bright"]); c["bright_spearman"] = round(float(spearmanr(tb, rec["bright"][:n])[0]), 3)
        comp[i] = c; print(i, c, flush=True)
    R2.IDS = ids; h1, p1 = R2.ident(Z, Zo, N); h2, p2 = R2.ident(Cc, Co, N)
    res = {"set": which, "learned_hits": h1, "chroma_hits": h2, "primary_met": h1 >= 5, "ratio_learned": round(float(np.mean([p1[i]["d_own"] / p1[i]["d_other_min"] for i in ids])), 3),
           "learned": p1, "chroma": p2, "components": comp}
    json.dump(res, open(out / f"rev4_{which}.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k in ("set", "learned_hits", "chroma_hits", "primary_met", "ratio_learned")}))


if __name__ == "__main__":
    main(*sys.argv[1:])
