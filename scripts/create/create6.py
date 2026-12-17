"""CREATE-6 (PREREG-CREATE6.md): RENAT skeleton (melody + bass) + AMT accompaniment, rendered by RENAT's own engine
with the same instruments as the C5 original; vs the C5 rule arrangement of the same 30 s.
  /home/claude/venv-diff/bin/python scripts/create/create6.py <c5gt_dir> <amt_out_dir> <out_dir> <t_start> <seconds>"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")
for d in ("create", "syn"):
    sys.path.insert(0, str(ROOT / d))
sys.path.insert(0, str(ROOT))


def midi_notes(path):
    sys.path.append("/home/claude/venv-a1/lib/python3.13/site-packages")  # mido only (pure python)
    import mido
    mf = mido.MidiFile(path); out = []; tempo = 500000
    for tr in mf.tracks:
        t = 0.0; on = {}; prog = {}; tempo = 500000
        for m in tr:
            t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
            if m.type == "set_tempo":
                tempo = m.tempo
            elif m.type == "program_change":
                prog[m.channel] = m.program
            elif m.type == "note_on" and m.velocity > 0:
                on[(m.channel, m.note)] = t
            elif m.type in ("note_off", "note_on") and (m.channel, m.note) in on:
                s = on.pop((m.channel, m.note)); out.append((s, t, m.note, 128 if m.channel == 9 else prog.get(m.channel, 0)))
    return out


def to_role_events(notes, n, sps, poly):
    on = np.zeros(n); held = np.zeros(n); note = [[0.0] * 3 for _ in range(n)]; act = [[] for _ in range(n)]
    for s, e, p, _ in notes:
        a = int(round(s * sps)); b = max(a + 1, int(round(e * sps)))
        for k in range(a, min(b, n)):
            act[k].append((p, k == a))
    for k in range(n):
        if act[k]:
            sel = sorted(act[k])[-poly:] if poly == 1 else sorted(act[k])[:poly]; held[k] = 1; on[k] = float(any(x[1] for x in sel))
            for v in range(3):
                note[k][v] = float(sel[min(v, len(sel) - 1)][0])
    return {"onset": on.tolist(), "held": held.tolist(), "note": note}


def main(gt, amt_dir, out_dir, t0, sec):
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    import rev3 as R3
    t0 = float(t0); sec = float(sec); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); info = {}
    for d in sorted(Path(gt).glob("s*")):
        spec = R3.full_spec(d); sps = spec["steps_per_sec"]; n = len(spec["events"]["bright"]); a0 = int(t0 * sps); a1 = a0 + int(sec * sps)
        gen = [x for x in midi_notes(str(Path(amt_dir) / f"acc_{d.name}_gen.mid")) if x[0] < sec]
        pitched = [x for x in gen if x[3] != 128]; drums = [x for x in gen if x[3] == 128]
        med = np.median([p for _, _, p, _ in pitched]) if pitched else 60
        body = [x for x in pitched if x[2] < med]; motion = [x for x in pitched if x[2] >= med]
        amt = json.loads(json.dumps(spec))
        for role, notes, poly in (("body", body, 3), ("motion", motion, 1)):
            ev = to_role_events([(s + t0, e + t0, p, i) for s, e, p, i in notes], n, sps, poly)
            for k in ("onset", "held", "note"):
                amt["events"]["roles"][role][k][a0:a1] = ev[k][a0:a1]
        if amt["events"].get("drums"):
            for k, ps in (("kick", (35, 36)), ("snare", (37, 38, 39, 40)), ("hat", (42, 44, 46, 51, 53))):
                tab = amt["events"]["drums"][k]
                for s in range(a0, a1):
                    tab[s] = 0
                for st, _, p, _ in drums:
                    if p in ps:
                        tab[min(a1 - 1, a0 + int(round(st * sps)))] = 1
        for tag, sp in (("c5", spec), ("amt", amt)):
            sp2 = json.loads(json.dumps(sp)); sp2["form"] = [[b - t0 for b in sp2["form"][0]], sp2["form"][1]]
            for r in M.ROLES:
                for k in ("onset", "held", "note"):
                    sp2["events"]["roles"][r][k] = sp2["events"]["roles"][r][k][a0:]
            for k in ("bright", "riser"):
                sp2["events"][k] = sp2["events"][k][a0:]
            if sp2["events"].get("drums"):
                sp2["events"]["drums"] = {k: v[a0:] for k, v in sp2["events"]["drums"].items()}
            a = P4.render(M.program4(sp2), sec); sf.write(out / f"{d.name}_{tag}.wav", a.T.astype(np.float32), 48000, subtype="PCM_16")
        info[d.name] = {"amt_notes_body": len(body), "amt_notes_motion": len(motion), "amt_drum_hits": len(drums), "amt_instruments": sorted({i for *_, i in gen})}
        print(d.name, info[d.name], flush=True)
    json.dump(info, open(out / "create6_render.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
