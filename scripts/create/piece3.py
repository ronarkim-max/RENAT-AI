"""CREATE-3: CREATE-2's pipeline (material by RENAT's library prior + QD sound archive, roles, stem gain staging, technical
critique) with one change: the FORM is not a named template fixed per seed. All pieces' materials are made first; then each
piece's candidate forms (3-6 sections, any boundaries and role levels) are placed in one shared learned behaviour plane
(PCA of trajectory features over the pooled population), an archive keeps the best coherence+contrast per cell, and the
pieces take cells far apart from each other. Every decision is logged with who made it.
  /home/claude/venv-diff/bin/python scripts/create/piece3.py <out_root> <model_dir> <library.json> <seed> [<seed> ...]
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")
sys.path.insert(0, str(ROOT / "create")); sys.path.insert(0, str(ROOT / "syn")); sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

import form_qd as FQ  # noqa: E402
import gen as G  # noqa: E402
import library as LIBM  # noqa: E402
import piece as P  # noqa: E402
import search as S  # noqa: E402


def material(seed, SP, R, lib, n_cand=160):
    rng = np.random.default_rng(seed); random.seed(seed); log = []
    LIBM.install(lib, 0.5); C = []
    for _ in range(n_cand):
        e, w = S.rand_prog(); a = R(e, w)
        if a is None or not np.isfinite(a).all() or np.sqrt(np.mean(a ** 2)) < 2e-3 or np.abs(a).max() > 50:
            continue
        m = G.features(a); d = P.describe(m); z = SP.za_audio(a); nov = float(1 - (SP.train_za @ z).max())
        C.append({"expr": S.tuple_(e), "width": w, "desc": d, "z": z, "novelty": nov})
    S.Q.rsig = S.BASE_RSIG
    cen = np.array([c["desc"]["centroid"] for c in C]); flx = np.array([c["desc"]["flux"] for c in C])
    bc = np.digitize(cen, np.quantile(cen, [.25, .5, .75])); bf = np.digitize(flx, np.quantile(flx, [.25, .5, .75])); arch = {}
    for i, c in enumerate(C):
        k = (int(bc[i]), int(bf[i]))
        if k not in arch or c["novelty"] > C[arch[k]]["novelty"]:
            arch[k] = i
    elites = [C[i] for i in arch.values()]
    log.append({"who": "renat", "what": f"material: {len(lib)} invented macros as prior; {len(C)} valid candidates -> {len(elites)} QD elites (brightness x flux), most novel vs memory"})
    zs = {k: np.array([e["desc"][k] for e in elites]) for k in ("centroid", "flux", "steady", "side")}
    nz = {k: (v - v.mean()) / (v.std() + 1e-9) for k, v in zs.items()}
    fit = {"ground": -nz["centroid"] + nz["steady"], "body": -np.abs(nz["centroid"]) + 0.5 * nz["steady"],
           "motion": nz["flux"] - 0.3 * nz["steady"], "air": nz["centroid"] + 0.5 * nz["side"]}
    nov = np.array([e["novelty"] for e in elites]); pick, used = {}, set()
    for role in P.ROLES:
        sc = fit[role] + 1.5 * (nov - nov.mean()) / (nov.std() + 1e-9)
        for i in np.argsort(-sc):
            if i not in used:
                pick[role] = int(i); used.add(int(i)); break
    log.append({"who": "renat", "what": "roles = best (role fit [agent rule] + 1.5 x novelty [renat space]) among elites"})
    return {"seed": seed, "rng": rng, "elites": elites, "pick": pick, "Zr": {r: elites[i]["z"].numpy() for r, i in pick.items()}, "log": log}


def main(out_root, md, libp, seeds):
    SP = S.Space(md); R = S.Renderer(); lib = json.loads(Path(libp).read_text())["macros"]
    mats = [material(s, SP, R, lib) for s in seeds]
    # forms: one shared learned plane over the pooled candidate population of all pieces
    pops = []
    for m in mats:
        rng = np.random.default_rng(10_000 + m["seed"]); C = []
        for _ in range(3000):
            b, l = FQ.random_form(rng); tr = FQ.trajectory(b, l, m["Zr"])
            if tr is not None:
                C.append((b, l, *tr))
        pops.append(C)
    F = np.concatenate([np.stack([c[2] for c in C]) for C in pops]); mu = F.mean(0)
    _, sv, Vt = np.linalg.svd(F - mu, full_matrices=False); B = Vt[:2]; expl = float((sv[:2] ** 2).sum() / (sv ** 2).sum())
    Pall = (F - mu) @ B.T; grid = 6; qs = [np.quantile(Pall[:, d], np.linspace(0, 1, grid + 1)[1:-1]) for d in range(2)]
    archives = []
    for C in pops:
        P2 = (np.stack([c[2] for c in C]) - mu) @ B.T; cells = {}
        for i, c in enumerate(C):
            key = (int(np.digitize(P2[i, 0], qs[0])), int(np.digitize(P2[i, 1], qs[1]))); q = c[3] + 0.5 * c[4]
            if key not in cells or q > cells[key][0]:
                cells[key] = (q, i)
        archives.append((cells, P2))
    taken = []
    for j, (m, (cells, P2)) in enumerate(zip(mats, archives)):
        keys = list(cells)
        if taken:  # the cell of this piece's archive farthest from every cell already taken
            d = [min(np.hypot(k[0] - t[0], k[1] - t[1]) for t in taken) for k in keys]; key = keys[int(np.argmax(d))]
        else:
            key = max(keys, key=lambda k: cells[k][0])
        taken.append(key); b, l, feat, contrast, coher = pops[j][cells[key][1]]
        m["form"] = (b, l); m["log"] += [
            {"who": "renat", "what": f"form archive: {len(pops[j])} candidate forms in a learned 2-D behaviour plane (PCA {expl:.2f} of variance, shared by all pieces), {len(cells)}/{grid * grid} cells occupied; best coherence+contrast per cell"},
            {"who": "agent", "what": f"cell choice rule: far from the cells of earlier pieces (spread), cell {key}; intent-to-region mapping not learned yet"},
            {"who": "renat", "what": f"form: {len(b) - 1} sections at {b}, contrast {contrast:.3f}, coherence {coher:.3f}", "levels": l}]
    for m in mats:
        out = Path(out_root) / f"r{m['seed']}"; out.mkdir(parents=True, exist_ok=True); rng = m["rng"]; elites, pick = m["elites"], m["pick"]
        P.FORMS["searched"] = m["form"]
        spec = {"seed": m["seed"], "form": "searched", "frame_v3": True, "duck": round(float(rng.uniform(0.3, 0.8)), 3), "master": 0.9, "norm": {r: 1.0 for r in P.ROLES},
                "hall": {"t60": round(float(rng.uniform(1.5, 6)), 2), "send": round(float(rng.uniform(0.15, 0.45)), 3)},
                "voices": {r: {"expr": elites[i]["expr"], "src": "invented", "gain": 1.0, "pan": round(float(rng.uniform(0.2, 0.8)), 3),
                               "pan_depth": round(float(rng.uniform(0, 0.3)), 3), "pan_rate": round(float(10 ** rng.uniform(-2, -0.5)), 4),
                               "measured": elites[i]["desc"]} for r, i in pick.items()}}
        log = m["log"] + [{"who": "agent", "what": "duck amount, pan, hall drawn at random (not yet decided by RENAT)"}, {"who": "agent", "what": "frame v3 revise: a quiet section raises its own role levels; a role at full level in every section is lowered"}]
        meas = P.stage_gains(spec, out); log.append({"who": "agent", "what": "stem-measured gain staging (CREATE-1 rule)", "stems_db": meas})
        import soundfile as sf
        crit = []; v2 = os.environ.get("CREATE_CRITIQUE") == "v2"
        if v2:
            import critique2 as C2
            b_, l_ = m["form"]; planned = []
            for j in range(len(b_) - 1):
                v = sum(l_[r][j] * m["Zr"][r] for r in P.ROLES); planned.append(v / (np.linalg.norm(v) + 1e-9))
            log.append({"who": "agent", "what": "critique v2 (PREREG-CRITIQUE-V2): technical T1/T2 + form-relative F1/F2; harsh/bassy/mono are observations only"})
        for rnd in range(4):
            dsp = P.program(spec); a = P.render(dsp); st = P.sect_stats(a, P.FORMS["searched"][0])
            if v2:
                fds, obs, meas = C2.critique(st, spec, a, SP, planned)
                crit.append({"round": rnd, "sections": st, "findings": [x["issue"] for x in fds], "observations": obs, "measures": meas, "v1_findings": [x["issue"] for x in P.critique(st, spec)]})
            else:
                fds = P.critique(st, spec); crit.append({"round": rnd, "sections": st, "findings": [x["issue"] for x in fds]})
            if not fds or rnd == 3 or (v2 and all(x["fix"][0] == "none" for x in fds)):
                break
            spec, done = (C2.revise(spec, fds, st) if v2 else P.revise(spec, fds, st)); crit[-1]["revisions"] = done
        (out / "final.dsp").write_text(dsp); sf.write(out / "final.wav", a.T.astype(np.float32), P.SR, subtype="PCM_16")
        spec["form_def"] = {"bounds": m["form"][0], "levels": m["form"][1]}
        (out / "spec.json").write_text(json.dumps(spec, indent=1, default=float))
        (out / "decisions.json").write_text(json.dumps({"decisions": log, "critique": crit}, indent=1, default=float))
        print(json.dumps({"out": str(out), "sections": len(m["form"][0]) - 1, "bounds": m["form"][0], "final_findings": crit[-1]["findings"]}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]])
