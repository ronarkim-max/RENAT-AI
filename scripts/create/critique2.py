"""CREATE critique v2 (research/genesis/create-2026-12-15/PREREG-CRITIQUE-V2.md): technical rules that protect any listener,
plus checks relative to the piece's OWN form (its planned loudness and its planned timbre trajectory). Conventions of v1
(harsh / bassy / mono) are reported as observations only. v1 (piece.critique) is unchanged and its results keep their label."""
import json

import numpy as np

import piece as P


def plan_energy(lev, k):
    return [sum(lev[r][j] for r in P.ROLES) for j in range(k)]


def stem_peaks(spec, bounds):
    """render each role alone once; peak of each stem per section (cause of an overload, not just the symptom)."""
    out = {}
    for r in P.ROLES:
        sp = json.loads(json.dumps(spec)); sp["hall"]["send"] = 0.0
        for o in P.ROLES:
            sp["voices"][o]["mute"] = 1 if o == r else 0
        a = P.render(P.program(sp)); out[r] = [float(np.abs(a[:, int(bounds[j] * P.SR):int(bounds[j + 1] * P.SR)]).max()) for j in range(len(bounds) - 1)]
    return out


def realised_embeddings(a, bounds, SP):
    import gen as G
    Z = []
    for j in range(len(bounds) - 1):
        c = 0.5 * (bounds[j] + bounds[j + 1]); s = int((c - 2.0) * P.SR); x = a[:, max(0, s):max(0, s) + 4 * P.SR]
        Z.append(SP.za_audio(x).numpy())
    return np.stack(Z)


def critique(st, spec, a, SP, planned):
    bounds, lev = P.FORMS[spec["form"]]; k = len(bounds) - 1; pe = plan_energy(lev, k); f, obs = [], []
    for j, s in enumerate(st):
        if s["near_clip"] > 1e-3 or s["peak"] > 0.985:
            f.append({"rule": "T1", "section": j, "issue": f"overload in section {j} (peak {s['peak']})", "fix": ("stem_peak", j)})
        if s["rms_db"] < -40 and pe[j] > 0.8:
            f.append({"rule": "T2", "section": j, "issue": f"section {j} nearly silent ({s['rms_db']} dB) though the form plans sound", "fix": ("sect_gain", j)})
        if s["centroid_hz"] > 4500 and s["rms_db"] > -26:
            obs.append(f"section {j}: loud and bright (centroid {s['centroid_hz']} Hz)")
        if s["low_share"] > 0.75:
            obs.append(f"section {j}: low end over 75%")
        if s["side_mid_db"] < -25:
            obs.append(f"section {j}: almost mono")
    rng = (max(pe) - min(pe)) / (max(pe) + 1e-9); loud = [s["rms_db"] for s in st]
    f1 = None
    if rng >= 0.3:
        r = float(np.corrcoef(pe, loud)[0, 1]) if np.std(loud) > 1e-6 else 0.0; f1 = round(r, 3)
        if r < 0.3:
            f.append({"rule": "F1", "section": None, "issue": f"planned loudness not realised (r = {r:.2f}; plan {np.round(pe, 2).tolist()}, measured {loud})", "fix": ("follow_plan", None)})
    rho = None
    if k >= 3:
        from scipy.stats import spearmanr
        R = realised_embeddings(a, bounds, SP); Pl = np.stack(planned)
        iu = np.triu_indices(k, 1)
        dp = (1 - Pl @ Pl.T)[iu]; R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9); dr = (1 - R @ R.T)[iu]
        rho = float(spearmanr(dp, dr)[0]) if len(dp) > 1 else None
        if rho is not None and not np.isnan(rho) and rho < 0.3:
            f.append({"rule": "F2", "section": None, "issue": f"planned timbre trajectory not realised (Spearman {rho:.2f})", "fix": ("none", None)})
    return f, obs, {"F1_r": f1, "F2_rho": None if rho is None or np.isnan(rho) else round(rho, 3), "plan_energy_range": round(rng, 3)}


def revise(spec, findings, st):
    spec = json.loads(json.dumps(spec)); done = []; bounds, lev = P.FORMS[spec["form"]]
    for fd in findings:
        kind = fd["fix"][0]
        if kind == "stem_peak" and "stem_peak" not in " ".join(done):
            pk = stem_peaks(spec, bounds); j = fd["fix"][1]; r = max(P.ROLES, key=lambda q: pk[q][j] * spec["voices"][q]["gain"])
            spec["voices"][r]["gain"] = round(spec["voices"][r]["gain"] * 0.6, 4); done.append(f"stem_peak: {r} ×0.6 (highest stem peak in section {j})")
        elif kind == "sect_gain":
            sg = spec.setdefault("sect_gain", [1.0] * (len(bounds) - 1)); j = fd["fix"][1]; sg[j] = round(min(8.0, sg[j] * 2.0), 3)
            done.append(f"sect_gain: section {j} ×2")
        elif kind == "follow_plan" and "gamma" not in " ".join(done):
            spec["gamma"] = round(spec.get("gamma", 1.0) * 1.8, 3); done.append(f"gamma {spec['gamma']} (planned loudness contrast)")
    return spec, done
