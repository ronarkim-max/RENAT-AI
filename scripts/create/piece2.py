"""CREATE-2: the same piece frame as CREATE-1 (written by the development agent: one Faust program, four roles,
sectioned form, sidechain, space, hall, technical critique), but the *choices* inside it are made by RENAT components,
and every decision is logged with who made it:
  [agent]  rule or structure written by the development agent (Claude)
  [renat]  chosen by RENAT's own learned/searching components (SYN m2 sound space, INV-3 invented library, search)
- material: candidate sound programs come from the INV-3 library prior (rules RENAT abstracted from its own solved
  problems) plus memory; each is rendered (4 s), embedded in the m2 space, and a quality-diversity archive over
  (brightness, flux) keeps the most novel valid sound per cell; roles take the most novel elite that fits the role.
- arrangement: section level matrices are searched (no renders) to maximise adjacent-section contrast in the learned
  space while keeping every section near the piece centre (coherence).
  /home/claude/venv-diff/bin/python scripts/create/piece2.py <out_dir> <seed> <model_dir> <library.json>
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")  # torch from the system interpreter (same 3.13 ABI)
sys.path.insert(0, str(ROOT / "create")); sys.path.insert(0, str(ROOT / "syn")); sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import gen as G  # noqa: E402
import library as LIBM  # noqa: E402
import piece as P  # noqa: E402
import search as S  # noqa: E402


def main(out, seed, md, libp, n_cand=160):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed); random.seed(seed)
    log = [{"who": "agent", "what": "frame: one Faust program, 4 roles, 4 sections, sidechain, pan, hall, technical critique (CREATE-1 code)"}]
    SP = S.Space(md); R = S.Renderer(); lib = json.loads(Path(libp).read_text())["macros"]
    LIBM.install(lib, 0.5)
    log.append({"who": "renat", "what": f"material prior = {len(lib)} macros RENAT abstracted from its own solved sound-matching problems (INV-3), p=0.5"})
    C = []
    for i in range(n_cand):
        e, w = S.rand_prog(); a = R(e, w)
        if a is None or not np.isfinite(a).all() or np.sqrt(np.mean(a ** 2)) < 2e-3 or np.abs(a).max() > 50:
            continue
        m = G.features(a); d = P.describe(m); z = SP.za_audio(a)
        nov = float(1 - (SP.train_za @ z).max())
        C.append({"expr": S.tuple_(e), "width": w, "desc": d, "z": z, "novelty": nov})
    S.Q.rsig = S.BASE_RSIG
    # quality-diversity archive over (brightness, flux): keep the most novel valid sound per cell
    cen = np.array([c["desc"]["centroid"] for c in C]); flx = np.array([c["desc"]["flux"] for c in C])
    bc = np.digitize(cen, np.quantile(cen, [.25, .5, .75])); bf = np.digitize(flx, np.quantile(flx, [.25, .5, .75]))
    arch = {}
    for i, c in enumerate(C):
        k = (int(bc[i]), int(bf[i]))
        if k not in arch or c["novelty"] > C[arch[k]]["novelty"]:
            arch[k] = i
    elites = [C[i] for i in arch.values()]
    log.append({"who": "renat", "what": f"{len(C)} valid candidates -> {len(elites)} quality-diversity elites (4x4 brightness x flux), most novel per cell vs RENAT's memory"})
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
    log.append({"who": "renat", "what": "roles = best (role fit [agent rule] + 1.5 x novelty [renat space]) among elites",
                "novelty": {r: round(elites[i]["novelty"], 4) for r, i in pick.items()}})
    # arrangement search in the learned space (no renders): contrast between neighbours, coherence to the centre
    Zr = {r: elites[i]["z"].numpy() for r, i in pick.items()}
    best = None
    for trial in range(400):
        # one base form per piece (seed), searched only in its levels: with a free choice the contrast objective picked
        # the same form for all 6 CREATE-2 pieces (homogenisation by the objective, 12-16)
        form = ["accumulate", "arch", "contrast"][seed % 3]; bounds, lev = P.FORMS[form]
        L = {r: np.clip(np.array(lev[r]) + rng.normal(0, 0.35, 4) * (trial > 2), 0, 1) for r in P.ROLES}
        if any(sum(L[r][k] for r in P.ROLES) < 0.4 for k in range(4)):
            continue
        sec = [sum(L[r][k] * Zr[r] for r in P.ROLES) for k in range(4)]; sec = [s / (np.linalg.norm(s) + 1e-9) for s in sec]
        cen = np.mean(sec, 0); cen /= np.linalg.norm(cen) + 1e-9
        contrast = np.mean([1 - sec[k] @ sec[k + 1] for k in range(3)]); coher = min(sec[k] @ cen for k in range(4))
        obj = contrast + 0.5 * coher
        if best is None or obj > best[0]:
            best = (obj, form, {r: [round(float(x), 3) for x in L[r]] for r in P.ROLES}, round(float(contrast), 4), round(float(coher), 4))
    form = best[1]; P.FORMS["searched"] = (P.FORMS[form][0], best[2])
    log.append({"who": "renat", "what": f"section levels searched in the learned space (400 trials): base form {form}, contrast {best[3]}, coherence {best[4]}", "levels": best[2]})
    spec = {"seed": seed, "form": "searched", "duck": round(float(rng.uniform(0.3, 0.8)), 3), "master": 0.9, "norm": {r: 1.0 for r in P.ROLES},
            "hall": {"t60": round(float(rng.uniform(1.5, 6)), 2), "send": round(float(rng.uniform(0.15, 0.45)), 3)},
            "voices": {r: {"expr": elites[i]["expr"], "src": "invented", "gain": 1.0, "pan": round(float(rng.uniform(0.2, 0.8)), 3),
                           "pan_depth": round(float(rng.uniform(0, 0.3)), 3), "pan_rate": round(float(10 ** rng.uniform(-2, -0.5)), 4),
                           "measured": elites[i]["desc"]} for r, i in pick.items()}}
    log.append({"who": "agent", "what": "duck amount, pan, hall drawn at random (not yet decided by RENAT)"})
    meas = P.stage_gains(spec, out); log.append({"who": "agent", "what": "stem-measured gain staging (CREATE-1 rule)", "stems_db": meas})
    import soundfile as sf
    crit = []
    for rnd in range(4):
        dsp = P.program(spec); a = P.render(dsp); st = P.sect_stats(a, P.FORMS["searched"][0])
        fds = P.critique(st, spec); crit.append({"round": rnd, "sections": st, "findings": [x["issue"] for x in fds]})
        if not fds or rnd == 3:
            break
        spec, done = P.revise(spec, fds, st); crit[-1]["revisions"] = done
    (out / "final.dsp").write_text(dsp); sf.write(out / "final.wav", a.T.astype(np.float32), P.SR, subtype="PCM_16")
    (out / "piece.act").write_text(P.Q.act_of(dsp).replace(f"duration={P.Q.DUR}", f"duration={int(P.DUR)}"))
    spec["voices"] = {r: {k: v for k, v in vv.items()} for r, vv in spec["voices"].items()}
    (out / "spec.json").write_text(json.dumps(spec, indent=1, default=float)); (out / "decisions.json").write_text(json.dumps({"decisions": log, "critique": crit}, indent=1, default=float))
    print(json.dumps({"out": str(out), "form_base": form, "renat_decisions": sum(d["who"] == "renat" for d in log), "agent_decisions": sum(d["who"] == "agent" for d in log), "final_findings": crit[-1]["findings"]}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
