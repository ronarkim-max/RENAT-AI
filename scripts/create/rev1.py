"""REV-1 (research/genesis/rev-2026-12-17/PREREG-REV1.md).
A:  python scripts/create/rev1.py calib <c5gt_dir> <rev_out_dir> <out.json>
B:  /home/claude/venv-diff/bin/python scripts/create/rev1.py recon <rev_out_dir_ace> <ace_wav_dir> <model_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

ROLES = ["ground", "body", "motion", "air"]


def true_notes(events_json):
    E = json.load(open(events_json)); sps = E["steps_per_sec"]; out = {}
    for r in ROLES:
        R = E["events"]["roles"][r]; notes = []
        for s, on in enumerate(R["onset"]):
            if on:
                for v in R["note"][s]:
                    if v and v > 0:
                        notes.append((s / sps, float(v)))
        out[r] = notes
    return out


def est_notes(stem_dir):
    out = {}
    for f in sorted(Path(stem_dir).glob("notes_*.json")):
        out[f.stem[6:]] = [(float(n[0]), float(n[2])) for n in json.load(open(f))]
    return out


def f1(ref, est, tol=0.05):
    if not ref and not est:
        return 1.0, 0, 0, 0
    used = set(); tp = 0; est_s = sorted(range(len(est)), key=lambda i: est[i][0])
    for t, p in sorted(ref):
        for i in est_s:
            if i in used:
                continue
            if abs(est[i][0] - t) <= tol and abs(est[i][1] - p) <= 0.5:
                used.add(i); tp += 1; break
    P = tp / max(1, len(est)); R = tp / max(1, len(ref)); return (2 * P * R / (P + R) if P + R else 0.0), tp, len(ref), len(est)


def calib(gt_dir, rev_dir, out):
    res = {}
    for d in sorted(Path(gt_dir).glob("s*")):
        T = true_notes(d / "events.json"); E = est_notes(Path(rev_dir) / f"c5{d.name}")
        allT = [n for r in ROLES for n in T[r]]; allE = [n for k, v in E.items() if k != "drums" for n in v]
        u = f1(allT, allE); per = {}
        for r in ROLES:
            per[r] = max(((k, f1(T[r], v)[0]) for k, v in E.items()), key=lambda x: x[1]) if E else (None, 0)
        # octave-tolerant variant (pitch class), as a diagnostic
        u_pc = f1([(t, p % 12) for t, p in allT], [(t, p % 12) for t, p in allE])
        res[d.name] = {"union_f1": round(u[0], 3), "tp_ref_est": u[1:], "union_f1_pitchclass": round(u_pc[0], 3), "best_stem_per_role": {r: [per[r][0], round(per[r][1], 3)] for r in ROLES}}
        print(d.name, res[d.name], flush=True)
    res["mean_union_f1"] = round(float(np.mean([v["union_f1"] for k, v in res.items() if k.startswith("s")])), 3)
    json.dump(res, open(out, "w"), indent=1); print(res["mean_union_f1"])


# ---------------- B: reconstruction of ACE pieces in RENAT's own instruments ----------------
STEM_ROLE = {"ground": "bass", "body": "other", "motion": "other", "air": "vocals"}  # fixed before any result was seen
WIN = 4.0


def _windows(a, n):
    return [a[:, int(k * WIN * 48000):int((k + 1) * WIN * 48000)] for k in range(n)]


def _cos(a, b):
    return float(1 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def to_events(notes, dur, sps, role):
    """Basic Pitch notes [(start, end, midi, amp)] -> music4 role events on a sps grid.
    body keeps up to 3 simultaneous pitches; motion keeps the highest sounding 'other' pitch; the rest keep the loudest."""
    n = int(round(dur * sps)); nv = 3 if role == "body" else 1
    on = np.zeros(n); held = np.zeros(n); note = [[0.0] * 3 for _ in range(n)]; act = [[] for _ in range(n)]
    for s, e, m, amp in notes:
        a, b = int(s * sps), max(int(s * sps) + 1, int(e * sps))
        for k in range(a, min(b, n)):
            act[k].append((m, amp, k == a))
    for k in range(n):
        if not act[k]:
            continue
        if role == "motion":
            sel = sorted(act[k], key=lambda x: -x[0])[:1]
        else:
            sel = sorted(act[k], key=lambda x: -x[1])[:nv]
        sel = sorted(sel, key=lambda x: x[0]); held[k] = 1; on[k] = 1 if any(x[2] for x in sel) else 0
        for v in range(3):
            note[k][v] = float(sel[min(v, len(sel) - 1)][0])
        if k > 0 and not on[k] and [x[0] for x in sel] != [x for x in note[k - 1][:len(sel)]]:
            on[k] = 1
    return {"onset": on.tolist(), "held": held.tolist(), "note": note}


def recon(rev_dir, ace_dir, model_dir, out_dir, c5_dir="var/create/c5"):
    sys.path.append("/usr/local/lib/python3.13/site-packages")
    for d in ("create", "syn"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / d))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    import search as S
    SP = S.Space(model_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ids = [f"a{i}" for i in range(1, 7)]; sps = 8.0; rng = np.random.default_rng(17)
    # one shared instrument pool per role (same for every piece): candidates from all of the role's families
    pool = {}
    for role in M.ROLES:
        C = []
        for fam in M.FAMILIES[role]:
            for _ in range(8):
                ins = M.rand_instr(fam, rng); a = P4.render(M.program4(P4.solo_spec(role, ins, rng)), 4.0)
                if np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3:
                    C.append((ins, SP.za_audio(a).numpy()))
        pool[role] = C; print(role, len(C), "candidates", flush=True)
    orig = {i: sf.read(Path(ace_dir) / f"{i}.wav", always_2d=True)[0].T for i in ids}
    n_win = min(int(a.shape[1] / 48000 / WIN) for a in orig.values())
    Zo = {i: np.stack([SP.za_audio(w).numpy() for w in _windows(orig[i], n_win)]) for i in ids}
    res = {"n_windows": n_win, "pieces": {}}; Zr = {}; Zrand = {}
    for i in ids:
        dur = orig[i].shape[1] / 48000; d = Path(rev_dir) / i; ev = {}; lev = {}; inst = {}; inst_rand = {}
        bounds = [k * WIN for k in range(int(dur // WIN) + 1)]
        for role in M.ROLES:
            stem = STEM_ROLE[role]; notes = json.load(open(d / f"notes_{stem}.json"))
            ev[role] = to_events(notes, dur, sps, role)
            sa, ssr = sf.read(d / "stems" / f"{stem}.wav", always_2d=True); sa = sa.T
            if ssr != 48000:
                from scipy.signal import resample_poly
                sa = resample_poly(sa, 48000, ssr, axis=1)
            rms = np.array([np.sqrt(np.mean(w ** 2)) if w.size else 0 for w in _windows(sa, len(bounds) - 1)])
            lev[role] = (rms / (rms.max() + 1e-9)).round(3).tolist()  # the stem's own energy arc becomes the role's level arc
            loud = np.argsort(-rms)[:3]; zs = np.mean([SP.za_audio(_windows(sa, len(bounds) - 1)[k]).numpy() for k in loud], 0)
            inst[role] = min(pool[role], key=lambda c: _cos(c[1], zs))[0]; inst_rand[role] = pool[role][int(rng.integers(len(pool[role])))][0]
        nst = len(ev["body"]["onset"])
        base = {"key": {}, "c5": True, "form": (bounds, lev), "steps_per_sec": sps,
                "events": {"bright": [0.5] * nst, "riser": [0.0] * nst, "roles": ev}, "gains": {r: 0.5 for r in M.ROLES}, "voices_mute": {},
                "duck": 0.3, "hall": {"t60": 2.0, "send": 0.2}, "master": 0.9, "pans": {"ground": 0.5, "body": 0.5, "motion": 0.4, "air": 0.6}}
        for tag, I in (("recon", inst), ("randinst", inst_rand)):
            spec = dict(base, instruments=I); a = P4.render(M.program4(spec), dur); a = a / (np.abs(a).max() + 1e-9) * 0.9
            sf.write(out / f"{i}_{tag}.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
            Z = np.stack([SP.za_audio(w).numpy() for w in _windows(a, n_win)]); (Zr if tag == "recon" else Zrand)[i] = Z
        res["pieces"][i] = {"instruments": {r: inst[r]["family"] for r in M.ROLES}, "notes": {r: int(sum(ev[r]["onset"])) for r in M.ROLES}}
        print(i, res["pieces"][i], flush=True)
    c5 = sorted(Path(c5_dir).glob("s*/final.wav")); c5ref = sf.read(c5[int(rng.integers(len(c5)))], always_2d=True)[0].T
    Zc = np.stack([SP.za_audio(w).numpy() for w in _windows(c5ref, n_win)])

    def dist(Za, Zb):
        return float(np.mean([_cos(Za[k], Zb[k]) for k in range(n_win)]))
    hits = 0; hits_rand = 0
    for i in ids:
        own = dist(Zr[i], Zo[i]); oth = {j: dist(Zr[i], Zo[j]) for j in ids if j != i}
        ownR = dist(Zrand[i], Zo[i]); othR = {j: dist(Zrand[i], Zo[j]) for j in ids if j != i}
        ok = own < min(oth.values()); okR = ownR < min(othR.values()); hits += ok; hits_rand += okR
        res["pieces"][i].update({"d_own": round(own, 4), "d_other_min": round(min(oth.values()), 4), "d_other_mean": round(float(np.mean(list(oth.values()))), 4),
                                 "identified": bool(ok), "d_ref_c5_to_orig": round(dist(Zc, Zo[i]), 4),
                                 "randinst_d_own": round(ownR, 4), "randinst_identified": bool(okR)})
    res["primary_hits"] = int(hits); res["primary_met"] = bool(hits >= 5); res["diag_randinst_hits"] = int(hits_rand)
    json.dump(res, open(out / "rev1b.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != "pieces"}))


if __name__ == "__main__":
    if sys.argv[1] == "calib":
        calib(*sys.argv[2:5])
    elif sys.argv[1] == "recon":
        recon(*sys.argv[2:6])
