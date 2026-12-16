"""REV-2 (research/genesis/rev-2026-12-17/PREREG-REV2.md).
a: python3 scripts/create/rev2.py a <rev1b_dir> <ace_wav_dir> <out.json>
b: /home/claude/venv-diff/bin/python scripts/create/rev2.py b <rev_out_dir_ace> <ace_wav_dir> <model_dir> <rev1b_dir> <out_dir>"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev1 as R1  # noqa: E402

IDS = [f"a{i}" for i in range(1, 7)]


def struct_desc(a, n_win):
    import librosa
    y = a.mean(0).astype(np.float32); out = []
    for k in range(n_win):
        w = y[int(k * 4 * 48000):int((k + 1) * 4 * 48000)]
        c = librosa.feature.chroma_stft(y=w, sr=48000).mean(1); c = c / (np.linalg.norm(c) + 1e-9)
        o = librosa.onset.onset_strength(y=w, sr=48000); o = np.array([b.mean() for b in np.array_split(o, 16)]); o = o / (np.linalg.norm(o) + 1e-9)
        out.append(np.concatenate([c, o]))
    return np.stack(out)


def ident(Zr, Zo, n_win):
    def dist(A, B):
        return float(np.mean([R1._cos(A[k], B[k]) for k in range(n_win)]))
    res = {}; hits = 0
    for i in IDS:
        own = dist(Zr[i], Zo[i]); oth = [dist(Zr[i], Zo[j]) for j in IDS if j != i]; ok = own < min(oth); hits += ok
        res[i] = {"d_own": round(own, 4), "d_other_min": round(min(oth), 4), "d_other_mean": round(float(np.mean(oth)), 4), "identified": bool(ok)}
    return hits, res


def part_a(rev1b, ace, out):
    import soundfile as sf
    orig = {i: sf.read(Path(ace) / f"{i}.wav", always_2d=True)[0].T for i in IDS}; n = min(int(a.shape[1] / 48000 / 4) for a in orig.values())
    Zo = {i: struct_desc(orig[i], n) for i in IDS}; res = {"n_windows": n}
    for tag in ("recon", "randinst"):
        Zr = {i: struct_desc(sf.read(Path(rev1b) / f"{i}_{tag}.wav", always_2d=True)[0].T, n) for i in IDS}
        h, r = ident(Zr, Zo, n); res[tag] = {"hits": h, "pieces": r}
    res["primary_met"] = res["recon"]["hits"] >= 5
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({"recon": res["recon"]["hits"], "randinst": res["randinst"]["hits"], "met": res["primary_met"]}))


def mutate(p, M, role, rng):
    q = dict(p)
    if rng.random() < 0.2:
        fam = str(rng.choice(M.FAMILIES[role])); base = M.rand_instr(fam, rng); base.update({k: v for k, v in q.items() if k not in ("family",)}); q = base; q["family"] = fam
    for k, v in list(q.items()):
        if k in ("family", "ratio"):
            continue
        if k == "voices":
            q[k] = int(np.clip(v + rng.integers(-1, 2), 1, 6))
        elif isinstance(v, float) and v > 0:
            q[k] = float(v * math.exp(rng.normal(0, 0.3)))
    for k in ("s", "lfo_amt", "chorus", "width", "drive"):
        q[k] = float(np.clip(q[k], 0.0, 1.0))
    return q


def part_b(rev_dir, ace, model_dir, rev1b, out_dir):
    import soundfile as sf
    sys.path.append("/usr/local/lib/python3.13/site-packages")
    root = Path(__file__).resolve().parents[1]
    for d in ("create", "syn"):
        sys.path.insert(0, str(root / d))
    sys.path.insert(0, str(root))
    import music4 as M
    import piece4 as P4
    import search as S
    SP = S.Space(model_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(23); sps = 8.0
    # REV-1's shared pool, regenerated identically (same seed and order), as the evolution start
    r1 = np.random.default_rng(17); pool = {}
    for role in M.ROLES:
        C = []
        for fam in M.FAMILIES[role]:
            for _ in range(8):
                ins = M.rand_instr(fam, r1); a = P4.render(M.program4(P4.solo_spec(role, ins, r1)), 4.0)
                if np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3:
                    C.append((ins, SP.za_audio(a).numpy()))
        pool[role] = C

    def zdemo(role, ins):
        a = P4.render(M.program4(P4.solo_spec(role, ins, np.random.default_rng(0))), 4.0)
        return SP.za_audio(a).numpy() if np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3 else None
    orig = {i: sf.read(Path(ace) / f"{i}.wav", always_2d=True)[0].T for i in IDS}; n_win = min(int(a.shape[1] / 48000 / 4) for a in orig.values())
    Zo = {i: np.stack([SP.za_audio(w).numpy() for w in R1._windows(orig[i], n_win)]) for i in IDS}; Zr = {}; res = {"pieces": {}}
    for i in IDS:
        dur = orig[i].shape[1] / 48000; d = Path(rev_dir) / i; bounds = [k * 4.0 for k in range(int(dur // 4) + 1)]; ev = {}; lev = {}; inst = {}; trace = {}
        for role in M.ROLES:
            stem = R1.STEM_ROLE[role]; ev[role] = R1.to_events(json.load(open(d / f"notes_{stem}.json")), dur, sps, role)
            sa, ssr = sf.read(d / "stems" / f"{stem}.wav", always_2d=True); sa = sa.T
            if ssr != 48000:
                from scipy.signal import resample_poly
                sa = resample_poly(sa, 48000, ssr, axis=1)
            W = R1._windows(sa, len(bounds) - 1); rms = np.array([np.sqrt(np.mean(w ** 2)) if w.size else 0 for w in W])
            lev[role] = (rms / (rms.max() + 1e-9)).round(3).tolist(); zs = np.mean([SP.za_audio(W[k]).numpy() for k in np.argsort(-rms)[:3]], 0)
            best = min(pool[role], key=lambda c: R1._cos(c[1], zs)); bp, bf = best[0], R1._cos(best[1], zs); tr = [round(bf, 4)]
            for g in range(3):
                for _ in range(12):
                    q = mutate(bp, M, role, rng); z = zdemo(role, q)
                    if z is not None and R1._cos(z, zs) < bf:
                        bp, bf = q, R1._cos(z, zs)
                tr.append(round(bf, 4))
            inst[role] = bp; trace[role] = tr
        nst = len(ev["body"]["onset"])
        spec = {"key": {}, "c5": True, "form": (bounds, lev), "steps_per_sec": sps, "events": {"bright": [0.5] * nst, "riser": [0.0] * nst, "roles": ev},
                "instruments": inst, "gains": {r: 0.5 for r in M.ROLES}, "voices_mute": {}, "duck": 0.3, "hall": {"t60": 2.0, "send": 0.2}, "master": 0.9,
                "pans": {"ground": 0.5, "body": 0.5, "motion": 0.4, "air": 0.6}}
        a = P4.render(M.program4(spec), dur); a = a / (np.abs(a).max() + 1e-9) * 0.9
        sf.write(out / f"{i}_inv.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
        Zr[i] = np.stack([SP.za_audio(w).numpy() for w in R1._windows(a, n_win)])
        res["pieces"][i] = {"families": {r: inst[r]["family"] for r in M.ROLES}, "stem_fit_trace": trace}; print(i, res["pieces"][i], flush=True)
    h, r = ident(Zr, Zo, n_win)
    for i in IDS:
        res["pieces"][i].update(r[i])
    res["primary_hits"] = h; res["primary_met"] = h >= 5; res["mean_d_own"] = round(float(np.mean([r[i]["d_own"] for i in IDS])), 4)
    json.dump(res, open(out / "rev2b.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != "pieces"}))


if __name__ == "__main__":
    if sys.argv[1] == "a":
        part_a(*sys.argv[2:5])
    else:
        part_b(*sys.argv[2:7])
