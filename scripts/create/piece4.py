"""CREATE-4 pieces (PREREG-CREATE4.md). Material: processed instruments (music4 families); RENAT chooses each role's
instrument by QD in its learned sound space (brightness x flux cells of 4 s demo renders, most novel vs memory).
Form: CREATE-3's shared learned form plane (form_qd). Time: music4 events/automation (agent scaffold rules).
Staging v2 (RMS target with -6 dBFS stem peak cap); technical critique T1 only (master trimmed on overload).
  /home/claude/venv-diff/bin/python scripts/create/piece4.py <out_root> <model_dir> <seed> [<seed> ...]"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")
sys.path.insert(0, str(ROOT / "create")); sys.path.insert(0, str(ROOT / "syn")); sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

import form_qd as FQ  # noqa: E402
import gen as G  # noqa: E402
import music4 as M  # noqa: E402
import piece as P  # noqa: E402
import search as S  # noqa: E402


def render(dsp, dur):
    import dawdreamer as daw
    eng = daw.RenderEngine(48000, 1024); fp = eng.make_faust_processor("p"); fp.set_dsp_string(dsp); eng.load_graph([(fp, [])]); eng.render(dur)
    return eng.get_audio().astype(np.float64)


def solo_spec(role, ins, rng, dur=4.0):
    """a 4 s demo of one instrument playing that role's part over one chord bar pattern."""
    old = M.DUR; M.DUR = dur
    form = ([0.0, dur], {r: [1.0 if r == role else 0.0] for r in M.ROLES}); key = {"root": 45, "mode": "minor", "bpm": 120}
    ev, br, ri, _ = M.compose_events(np.random.default_rng(0), form, key, 8.0, {r: 1.0 for r in M.ROLES}); M.DUR = old
    full = {r: ins if r == role else M.rand_instr(M.FAMILIES[r][0], np.random.default_rng(1)) for r in M.ROLES}
    return {"form": form, "steps_per_sec": 8.0, "events": {"bright": br, "riser": ri, "roles": {r: {k: v.tolist() for k, v in ev[r].items()} for r in M.ROLES}},
            "instruments": full, "gains": {r: 0.5 for r in M.ROLES}, "voices_mute": {r: (1 if r == role else 0) for r in M.ROLES}, "duck": 0.0,
            "hall": {"t60": 1.5, "send": 0.0}, "master": 0.9, "pans": {r: 0.5 for r in M.ROLES}}


def material(seed, SP, n_per_family=16):
    rng = np.random.default_rng(seed); log = []; pick = {}; Zr = {}; desc = {}
    for role in M.ROLES:
        C = []
        for fam in M.FAMILIES[role]:
            for _ in range(n_per_family):
                ins = M.rand_instr(fam, rng); a = render(M.program4(solo_spec(role, ins, rng)), 4.0)
                if not np.isfinite(a).all() or np.sqrt(np.mean(a ** 2)) < 1e-3:
                    continue
                d = P.describe(G.features(a)); z = SP.za_audio(a); C.append({"ins": ins, "desc": d, "z": z.numpy(), "nov": float(1 - (SP.train_za @ z).max())})
        cen = np.array([c["desc"]["centroid"] for c in C]); flx = np.array([c["desc"]["flux"] for c in C])
        bc = np.digitize(cen, np.quantile(cen, [.33, .66])); bf = np.digitize(flx, np.quantile(flx, [.33, .66])); arch = {}
        for i, c in enumerate(C):
            k = (int(bc[i]), int(bf[i]))
            if k not in arch or c["nov"] > C[arch[k]]["nov"]:
                arch[k] = i
        el = [C[i] for i in arch.values()]; j = int(rng.integers(len(el)))  # a QD elite cell drawn at random: spread, not a fixed taste
        pick[role] = el[j]["ins"]; Zr[role] = el[j]["z"]; desc[role] = el[j]["desc"]
        log.append({"who": "renat", "what": f"{role}: {len(C)} instrument candidates ({'/'.join(M.FAMILIES[role])}) -> {len(el)} QD elites (brightness x flux, most novel per cell); cell drawn at random", "family": pick[role]["family"]})
    return {"seed": seed, "rng": rng, "pick": pick, "Zr": Zr, "desc": desc, "log": log}


def main(out_root, md, seeds):
    SP = S.Space(md); mats = [material(s, SP) for s in seeds]
    pops = []
    for m in mats:
        r2 = np.random.default_rng(10_000 + m["seed"]); C = []
        for _ in range(3000):
            b, l = FQ.random_form(r2); tr = FQ.trajectory(b, l, m["Zr"])
            if tr is not None:
                C.append((b, l, *tr))
        pops.append(C)
    F = np.concatenate([np.stack([c[2] for c in C]) for C in pops]); mu = F.mean(0)
    _, sv, Vt = np.linalg.svd(F - mu, full_matrices=False); B = Vt[:2]
    Pall = (F - mu) @ B.T; grid = 6; qs = [np.quantile(Pall[:, d], np.linspace(0, 1, grid + 1)[1:-1]) for d in range(2)]
    taken = []
    for m, C in zip(mats, pops):
        P2 = (np.stack([c[2] for c in C]) - mu) @ B.T; cells = {}
        for i, c in enumerate(C):
            key = (int(np.digitize(P2[i, 0], qs[0])), int(np.digitize(P2[i, 1], qs[1]))); q = c[3] + 0.5 * c[4]
            if key not in cells or q > cells[key][0]:
                cells[key] = (q, i)
        keys = list(cells)
        key = keys[int(np.argmax([min(np.hypot(k[0] - t[0], k[1] - t[1]) for t in taken) for k in keys]))] if taken else max(keys, key=lambda k: cells[k][0])
        taken.append(key); b, l = C[cells[key][1]][0], C[cells[key][1]][1]
        rng = m["rng"]; mode = str(rng.choice(list(M.MODES))); bpm = int(rng.integers(84, 129)); root = int(rng.integers(40, 52))
        sps = bpm / 60 * 4; key_ = {"root": root, "mode": mode, "bpm": bpm, "c5": bool(os.environ.get("CREATE5"))}
        ev, br, ri, info = M.compose_events(rng, (b, l), key_, sps, {r: 1.0 for r in M.ROLES})
        drums = key_.pop("drums", None)
        spec = {"seed": m["seed"], "key": key_, "c5": key_["c5"], "form": (b, l), "steps_per_sec": sps,
                "events": {"bright": br.tolist(), "riser": ri.tolist(), "roles": {r: {k: v.tolist() for k, v in ev[r].items()} for r in M.ROLES},
                           **({"drums": {k: v.tolist() for k, v in drums.items()}} if drums else {})},
                "instruments": m["pick"], "gains": {r: 0.5 for r in M.ROLES}, "voices_mute": {}, "duck": round(float(rng.uniform(0.2, 0.6)), 3),
                "hall": {"t60": round(float(rng.uniform(1.5, 4.5)), 2), "send": round(float(rng.uniform(0.15, 0.35)), 3)}, "master": 0.9,
                "pans": {"ground": 0.5, "body": round(float(rng.uniform(0.35, 0.65)), 3), "motion": round(float(rng.uniform(0.25, 0.75)), 3), "air": round(float(rng.uniform(0.25, 0.75)), 3)}}
        log = m["log"] + [{"who": "renat", "what": f"form: cell {key} of the shared learned plane, {len(b) - 1} sections", "bounds": b, "levels": l},
                          {"who": "agent", "what": f"scaffold (common practice): {mode} on midi {root}, {bpm} bpm, progressions {info['progressions']}, brightness shapes {info['shapes']}"}]
        stems = {}
        for r in M.ROLES:  # staging v2: RMS target where active, capped so the stem alone stays under -6 dBFS
            sp = json.loads(json.dumps(spec, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))); sp["voices_mute"] = {o: (1 if o == r else 0) for o in M.ROLES}; sp["hall"]["send"] = 0.0; sp["duck"] = 0.0; sp["gains"]["drums"] = 0.0
            a = render(M.program4(sp).replace("ma.tanh, ma.tanh;", "_, _;"), M.DUR); act = [k for k in range(len(b) - 1) if l[r][k] > 0.5]
            rms = np.mean([np.sqrt(np.mean(a[:, int(b[k] * 48000):int(b[k + 1] * 48000)] ** 2)) for k in act]) if act else 1e-4; pk = float(np.abs(a).max()) + 1e-9
            g = min(0.5 * 10 ** (-24 / 20) / (rms + 1e-9), 0.5 * 0.5 / pk); spec["gains"][r] = round(float(np.clip(g, 0.01, 8.0)), 4)
            stems[r] = {"rms_db": round(20 * np.log10(rms + 1e-12), 1), "peak": round(pk, 3)}
        if spec["events"].get("drums"):  # the drum kit staged like a role: RMS -22 dB where it plays, peak cap -6 dBFS
            sp = json.loads(json.dumps(spec)); sp["voices_mute"] = {o: 0 for o in M.ROLES}; sp["hall"]["send"] = 0.0; sp["gains"]["drums"] = 0.5
            a = render(M.program4(sp).replace("ma.tanh, ma.tanh;", "_, _;"), M.DUR); on = np.abs(a).max(0) > 1e-4
            rms = float(np.sqrt(np.mean(a[:, on] ** 2))) if on.any() else 1e-4; pk = float(np.abs(a).max()) + 1e-9
            spec["gains"]["drums"] = round(float(np.clip(min(0.5 * 10 ** (-22 / 20) / rms, 0.5 * 0.5 / pk), 0.01, 8.0)), 4); stems["drums"] = {"rms_db": round(20 * np.log10(rms), 1), "peak": round(pk, 3)}
        log.append({"who": "agent", "what": "staging v2 (RMS -24 dB where active, stem peak cap -6 dBFS)", "stems": stems})
        for rnd in range(3):
            a = render(M.program4(spec), M.DUR); st = P.sect_stats(a, b)
            if max(s["peak"] for s in st) <= 0.985:
                break
            spec["master"] = round(spec["master"] * 0.8, 3); log.append({"who": "agent", "what": f"T1 overload: master x0.8 -> {spec['master']}"})
        out = Path(out_root) / f"s{m['seed']}"; out.mkdir(parents=True, exist_ok=True)
        import soundfile as sf
        sf.write(out / "final.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
        spec2 = {k: v for k, v in spec.items() if k != "events"}; (out / "spec.json").write_text(json.dumps(spec2, indent=1, default=float))
        (out / "events.json").write_text(json.dumps({"steps_per_sec": spec["steps_per_sec"], "key": spec["key"], "events": spec["events"]}, default=float))  # ground truth for REV-1
        (out / "decisions.json").write_text(json.dumps({"decisions": log, "sections": st}, indent=1, default=float))
        print(json.dumps({"out": str(out), "sections": len(b) - 1, "peak": max(s["peak"] for s in st), "rms": [s["rms_db"] for s in st]}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
