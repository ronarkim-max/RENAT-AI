"""REV-3: staged loss decomposition with full ground truth (PREREG-REV3.md).
render: /home/claude/venv-diff/bin/python scripts/create/rev3.py render <c5gt_dir> <out_dir>   -> per-role true stems
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")
for d in ("create", "syn"):
    sys.path.insert(0, str(ROOT / d))
sys.path.insert(0, str(ROOT))


def full_spec(d):
    s = json.load(open(d / "spec.json")); e = json.load(open(d / "events.json")); s["events"] = e["events"]; return s


def render_roles(gt_dir, out_dir):
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    for d in sorted(Path(gt_dir).glob("s*")):
        spec = full_spec(d); o = Path(out_dir) / d.name; o.mkdir(parents=True, exist_ok=True); tot = None
        full = M.program4(spec).replace("ma.tanh, ma.tanh;", "_, _;")
        dry = [ln for ln in full.split("\n") if ln.startswith("dry = (")][0]
        names = {r: ("ground_out" if r == "ground" else r + "_sig") for r in M.ROLES}; names["drums"] = "drums"; names["rise"] = "rise"
        for r in names:  # every signal still computed (ducking keys intact); only the target reaches the output
            line = dry
            for x, nm in names.items():
                if x != r:
                    line = line.replace(f"place({nm},", f"place(0*{nm},")
            a = P4.render(full.replace(dry, line), M.DUR)
            sf.write(o / f"{r}.wav", a.T.astype(np.float32), 48000, subtype="FLOAT"); tot = a if tot is None else tot + a
        mix = sf.read(d / "final.wav", always_2d=True)[0].T
        lin = float(np.sqrt(np.mean((np.tanh(tot[:, :mix.shape[1]]) - mix) ** 2)) / np.sqrt(np.mean(mix ** 2)))
        print(d.name, "relative residual of tanh(sum of role stems) vs final mix:", round(lin, 4), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render_roles(sys.argv[2], sys.argv[3])


# ---------------- part 2: stages ----------------
ROLES5 = ["ground", "body", "motion", "air", "drums"]
DEM = ["bass", "drums", "other", "vocals"]


def sisdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean(); a = (est @ ref) / (ref @ ref + 1e-12); t = a * ref
    return float(10 * np.log10((t @ t) / (((est - t) @ (est - t)) + 1e-12) + 1e-12))


def stages(gt_dir, roles_dir, dem_dir, oracle_dir, out):
    import soundfile as sf
    from scipy.signal import resample_poly
    import rev1 as R1
    res = {}
    for d in sorted(Path(gt_dir).glob("s*")):
        r = {"sep_sisdr": {}, "trans_oracle_f1": {}}; T = R1.true_notes(d / "events.json")
        dem = {s: sf.read(Path(dem_dir) / f"c5{d.name}" / "stems" / f"{s}.wav", always_2d=True)[0].mean(1) for s in DEM}
        for role in ROLES5:
            ref = resample_poly(sf.read(Path(roles_dir) / d.name / f"{role}.wav", always_2d=True)[0].mean(1), 441, 480); n = min(len(ref), *(len(v) for v in dem.values()))
            if np.sqrt(np.mean(ref ** 2)) < 1e-5:
                r["sep_sisdr"][role] = None; continue
            best = max(((s, sisdr(ref[:n], dem[s][:n])) for s in DEM), key=lambda x: x[1]); r["sep_sisdr"][role] = [best[0], round(best[1], 1)]
        for role in ROLES5[:4]:
            est = [(float(x[0]), float(x[2])) for x in json.load(open(Path(oracle_dir) / f"{d.name}_{role}" / "notes.json"))]
            r["trans_oracle_f1"][role] = round(R1.f1(T[role], est)[0], 3)
        allE = [(float(x[0]), float(x[2])) for role in ROLES5[:4] for x in json.load(open(Path(oracle_dir) / f"{d.name}_{role}" / "notes.json"))]
        r["trans_oracle_union_f1"] = round(R1.f1([n for role in ROLES5[:4] for n in T[role]], allE)[0], 3)
        res[d.name] = r; print(d.name, r, flush=True)
    res["mean_trans_oracle_union_f1"] = round(float(np.mean([v["trans_oracle_union_f1"] for k, v in res.items() if k.startswith("s")])), 3)
    json.dump(res, open(out, "w"), indent=1); print("mean oracle-separation union F1", res["mean_trans_oracle_union_f1"])


def arms(gt_dir, roles_dir, dem_dir, oracle_dir, model_dir, out_dir):
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    import search as S
    import rev1 as R1
    import rev2 as R2
    SP = S.Space(model_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    r1 = np.random.default_rng(17); pool = {}
    for role in M.ROLES:  # REV-1's pool, regenerated identically
        C = []
        for fam in M.FAMILIES[role]:
            for _ in range(8):
                ins = M.rand_instr(fam, r1); a = P4.render(M.program4(P4.solo_spec(role, ins, r1)), 4.0)
                if np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3:
                    C.append((ins, SP.za_audio(a).numpy()))
        pool[role] = C
    dirs = sorted(Path(gt_dir).glob("s*")); ids = [d.name for d in dirs]; N = 16
    orig = {d.name: sf.read(d / "final.wav", always_2d=True)[0].T for d in dirs}
    Zo = {i: np.stack([SP.za_audio(w).numpy() for w in R1._windows(orig[i], N)]) for i in ids}; Co = {i: R2.struct_desc(orig[i], N) for i in ids}
    Z = {}; C = {}
    for d in dirs:
        spec = full_spec(d); sps = spec["steps_per_sec"]; dur = M.DUR; i = d.name
        arms_ = {"R0": json.loads(json.dumps(spec))}
        sp = json.loads(json.dumps(spec)); rs = {}
        for role in M.ROLES:
            st = sf.read(Path(roles_dir) / i / f"{role}.wav", always_2d=True)[0].T; W = R1._windows(st, N); rms = np.array([np.sqrt(np.mean(w ** 2)) for w in W])
            zs = np.mean([SP.za_audio(W[k]).numpy() for k in np.argsort(-rms)[:3]], 0); sp["instruments"][role] = min(pool[role], key=lambda c: R1._cos(c[1], zs))[0]
        arms_["R-timbre"] = sp
        sp = json.loads(json.dumps(spec))
        for role in M.ROLES:
            sp["events"]["roles"][role] = R1.to_events(json.load(open(Path(oracle_dir) / f"{i}_{role}" / "notes.json")), dur, sps, role)
        arms_["R-trans"] = sp
        sp = json.loads(json.dumps(spec))
        for role in M.ROLES:
            sp["events"]["roles"][role] = R1.to_events(json.load(open(Path(dem_dir) / f"c5{i}" / f"notes_{R1.STEM_ROLE[role]}.json")), dur, sps, role)
        arms_["R-sep+trans"] = sp
        sp = json.loads(json.dumps(spec)); bounds = [k * 4.0 for k in range(N + 1)]; lev = {}
        for role in M.ROLES:
            st = sf.read(Path(dem_dir) / f"c5{i}" / "stems" / f"{R1.STEM_ROLE[role]}.wav", always_2d=True)[0].T; rms = np.array([np.sqrt(np.mean(w ** 2)) for w in R1._windows(st, N)]) if False else None
            a_, sr_ = sf.read(Path(dem_dir) / f"c5{i}" / "stems" / f"{R1.STEM_ROLE[role]}.wav", always_2d=True); a_ = a_.T
            seg = [a_[:, int(k * 4 * sr_):int((k + 1) * 4 * sr_)] for k in range(N)]; rms = np.array([np.sqrt(np.mean(w ** 2)) for w in seg])
            lev[role] = (rms / (rms.max() + 1e-9)).round(3).tolist()
        sp["form"] = [bounds, lev]; arms_["R-arr"] = sp
        for tag, s in arms_.items():
            a = P4.render(M.program4(s), dur); sf.write(out / f"{i}_{tag}.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
            Z.setdefault(tag, {})[i] = np.stack([SP.za_audio(w).numpy() for w in R1._windows(a, N)]); C.setdefault(tag, {})[i] = R2.struct_desc(a, N)
        print(i, "rendered", flush=True)
    R2.IDS = ids; res = {}
    for tag in Z:
        h1, p1 = R2.ident(Z[tag], Zo, N); h2, p2 = R2.ident(C[tag], Co, N)
        res[tag] = {"learned_space_hits": h1, "chroma_onset_hits": h2, "learned": p1, "chroma": p2}; print(tag, h1, h2, flush=True)
    json.dump(res, open(out / "rev3arms.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] in ("stages", "arms"):
    (stages if sys.argv[1] == "stages" else arms)(*sys.argv[2:])


def cumul(gt_dir, dem_dir, model_dir, out_dir):
    """Diagnostic added after the preregistered arms (NOT preregistered): compounding.
    R-all: REV-1's full pipeline applied to C5 (Demucs notes + pool instruments chosen from Demucs stems + Demucs arcs +
    REV-1's fixed globals: no drums, flat brightness, no riser, fixed hall/pans/duck).
    R-all+globals: the same, but with the true global channels (drums, brightness, riser, hall, pans, duck, gains)."""
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    import search as S
    import rev1 as R1
    import rev2 as R2
    SP = S.Space(model_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); r1 = np.random.default_rng(17); pool = {}
    for role in M.ROLES:
        C = []
        for fam in M.FAMILIES[role]:
            for _ in range(8):
                ins = M.rand_instr(fam, r1); a = P4.render(M.program4(P4.solo_spec(role, ins, r1)), 4.0)
                if np.isfinite(a).all() and np.sqrt(np.mean(a ** 2)) > 1e-3:
                    C.append((ins, SP.za_audio(a).numpy()))
        pool[role] = C
    dirs = sorted(Path(gt_dir).glob("s*")); ids = [d.name for d in dirs]; N = 16
    orig = {d.name: sf.read(d / "final.wav", always_2d=True)[0].T for d in dirs}
    Zo = {i: np.stack([SP.za_audio(w).numpy() for w in R1._windows(orig[i], N)]) for i in ids}; Co = {i: R2.struct_desc(orig[i], N) for i in ids}; Z = {}; Cc = {}
    for d in dirs:
        i = d.name; spec = full_spec(d); sps = 8.0; dur = M.DUR; ev = {}; lev = {}; inst = {}; bounds = [k * 4.0 for k in range(N + 1)]
        for role in M.ROLES:
            stem = R1.STEM_ROLE[role]; ev[role] = R1.to_events(json.load(open(Path(dem_dir) / f"c5{i}" / f"notes_{stem}.json")), dur, sps, role)
            a_, sr_ = sf.read(Path(dem_dir) / f"c5{i}" / "stems" / f"{stem}.wav", always_2d=True); a_ = a_.T
            seg = [a_[:, int(k * 4 * sr_):int((k + 1) * 4 * sr_)] for k in range(N)]; rms = np.array([np.sqrt(np.mean(w ** 2)) for w in seg])
            lev[role] = (rms / (rms.max() + 1e-9)).round(3).tolist()
            from scipy.signal import resample_poly
            segs = [resample_poly(w, 48000, sr_, axis=1) for w in seg]; zs = np.mean([SP.za_audio(segs[k]).numpy() for k in np.argsort(-rms)[:3]], 0)
            inst[role] = min(pool[role], key=lambda c: R1._cos(c[1], zs))[0]
        nst = len(ev["body"]["onset"])
        fixed = {"key": {}, "c5": True, "form": (bounds, lev), "steps_per_sec": sps, "events": {"bright": [0.5] * nst, "riser": [0.0] * nst, "roles": ev}, "instruments": inst,
                 "gains": {r: 0.5 for r in M.ROLES}, "voices_mute": {}, "duck": 0.3, "hall": {"t60": 2.0, "send": 0.2}, "master": 0.9, "pans": {"ground": 0.5, "body": 0.5, "motion": 0.4, "air": 0.6}}
        glob_ = json.loads(json.dumps(spec)); glob_["form"] = [bounds, lev]; glob_["instruments"] = inst
        for r in M.ROLES:  # transcribed events re-gridded to the true step rate so the true drum/brightness tables stay aligned
            glob_["events"]["roles"][r] = R1.to_events(json.load(open(Path(dem_dir) / f"c5{i}" / f"notes_{R1.STEM_ROLE[r]}.json")), dur, spec["steps_per_sec"], r)
        for tag, s in (("R-all", fixed), ("R-all+globals", glob_)):
            a = P4.render(M.program4(s), dur); a = a / (np.abs(a).max() + 1e-9) * 0.9; sf.write(out / f"{i}_{tag}.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
            Z.setdefault(tag, {})[i] = np.stack([SP.za_audio(w).numpy() for w in R1._windows(a, N)]); Cc.setdefault(tag, {})[i] = R2.struct_desc(a, N)
        print(i, flush=True)
    R2.IDS = ids; res = {}
    for tag in Z:
        h1, p1 = R2.ident(Z[tag], Zo, N); h2, p2 = R2.ident(Cc[tag], Co, N); res[tag] = {"learned_space_hits": h1, "chroma_onset_hits": h2, "learned": p1, "chroma": p2}; print(tag, h1, h2, flush=True)
    json.dump(res, open(out / "rev3cumul.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "cumul":
    cumul(*sys.argv[2:])
