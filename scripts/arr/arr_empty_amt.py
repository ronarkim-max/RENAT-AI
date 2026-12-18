# UNREVIEWED / INCOMPLETE: subagent stopped mid-task 12-18 16:26 by user stop. Not validated; do not use results without review.
"""ARR-EMPTY, AMT arm (eval only, approval APPROVED-ITEMS §10): build control MIDIs (the ART-1 songs' own ground + air
notes, bars 0..17, 96 BPM; programs as CREATE-6: air 80, ground 38) and score AMT outputs against the same excerpt.
  python arr_empty_amt.py ctrl  <out_dir> [pdmx_root]
  python arr_empty_amt.py score <amt_out_dir> <out.json>
AMT outputs are evaluation data only; never training data for RENAT (Lakh rights)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "art1"))
import art1_prep as A  # noqa: E402

ROOT = HERE.parents[1]; NB = A.EX0 + A.EXN; SPQ = 60.0 / A.BPM; CTRL_PROG = {3: 80, 0: 38}; SEEDS = (7100, 7200)


def ctrl(out, root="/home/claude/data/pdmx"):
    import mido
    st = json.load(open(ROOT / "var/art1/stimuli.json")); out = Path(out); out.mkdir(parents=True, exist_ok=True); items = []
    for s in st["songs"]:
        g = A.role_notes(str(Path(root) / s["name"])); mf = mido.MidiFile(ticks_per_beat=480)
        for ch, r in ((0, 3), (1, 0)):
            tr = mido.MidiTrack(); mf.tracks.append(tr)
            if ch == 0:
                tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(A.BPM), time=0))
            tr.append(mido.Message("program_change", channel=ch, program=CTRL_PROG[r], time=0)); ev = []
            for on, off, p in g[A.ROLES[r]]:
                if on < 4 * NB:
                    ev += [(int(on * 480), 1, p), (int(min(off, 4 * NB) * 480), 0, p)]
            ev.sort(key=lambda e: (e[0], e[1])); t = 0
            for tk, kind, p in ev:
                tr.append(mido.Message("note_on" if kind else "note_off", channel=ch, note=int(p), velocity=80 if kind else 0, time=tk - t)); t = tk
        name = f"art1song{s['k']}_ctrl.mid"; mf.save(out / name)
        for sd in SEEDS:
            items.append({"id": f"ae_k{s['k']}_s{sd}", "mode": "accomp", "seconds": round(4 * NB * SPQ, 3), "controls_midi": f"D:/renat-models/amt/ctrl-arrempty/{name}",
                          "control_programs": [80, 38], "top_p": 0.95, "seed": sd + s["k"]})
    (out / "amt-items.json").write_text(json.dumps(items, indent=1)); print(len(items), "items")


def score(d, out):
    """gen-only MIDI -> notes in the excerpt window (bars 8..17 at 96 BPM), split by program: control programs (80, 38:
    AMT continuing/doubling the given parts) vs new instruments (the accompaniment proper). Drums = channel 9."""
    import mido
    d = Path(d); res = {}
    for f in sorted(d.glob("ae_k*_gen.mid")):
        mf = mido.MidiFile(str(f)); t = 0.0; prog = {}; cnt = {"ctrl_prog": 0, "new_pitched": 0, "drums": 0}; progs = set()
        for m in mf:  # iterating a MidiFile yields delta times in seconds (tempo map honoured)
            t += m.time
            if m.type == "program_change":
                prog[m.channel] = m.program
            if m.type == "note_on" and m.velocity > 0 and A.EX0 * 4 * SPQ <= t < NB * 4 * SPQ:
                if m.channel == 9:
                    cnt["drums"] += 1; progs.add("drums")
                elif prog.get(m.channel, 0) in (80, 38):
                    cnt["ctrl_prog"] += 1
                else:
                    cnt["new_pitched"] += 1; progs.add(prog.get(m.channel, 0))
        cnt["new_total"] = cnt["new_pitched"] + cnt["drums"]; cnt["new_instruments"] = sorted(map(str, progs)); res[f.name[:-8]] = cnt
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"ctrl": ctrl, "score": score}[sys.argv[1]](*sys.argv[2:])
