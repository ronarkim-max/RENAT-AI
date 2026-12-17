"""CREATE-6: RENAT's own skeleton (ground = bass line, motion/air = top line) from C5 truth events -> control MIDI for AMT.
  /home/claude/venv-a1/bin/python scripts/create/amt_controls.py <c5gt_dir> <out_dir> <t_start> <seconds>"""
import json
import sys
from pathlib import Path

import mido


def role_notes(R, sps, t0, t1):
    out = []; cur = None
    for s, on in enumerate(R["onset"]):
        t = s / sps
        held = R["held"][s]
        if cur and (on or not held):
            out.append((cur[0], t, cur[1])); cur = None
        if on and held and R["note"][s][0] > 0:
            cur = (t, int(round(R["note"][s][0])))
    return [(a - t0, min(b, t1, a + 4.0) - t0, p) for a, b, p in out if t0 <= a < t1]  # AMT max note duration is 10 s


def write(tracks, path):
    mf = mido.MidiFile(ticks_per_beat=480); tempo = 500000  # 120 bpm: 1 s = 960 ticks
    for ch, (prog, notes) in enumerate(tracks):
        tr = mido.MidiTrack(); mf.tracks.append(tr); tr.append(mido.MetaMessage("set_tempo", tempo=tempo)); tr.append(mido.Message("program_change", program=prog, channel=ch, time=0))
        evs = sorted([(a, 1, p) for a, b, p in notes] + [(b, 0, p) for a, b, p in notes], key=lambda x: (x[0], x[1])); last = 0
        for t, on, p in evs:
            tick = int(round(t * 960)); tr.append(mido.Message("note_on" if on else "note_off", note=max(0, min(127, p)), velocity=80 if on else 0, channel=ch, time=tick - last)); last = tick
    mf.save(path)


def main(gt, out, t0, sec):
    t0 = float(t0); sec = float(sec); Path(out).mkdir(parents=True, exist_ok=True); items = []
    for d in sorted(Path(gt).glob("s*")):
        E = json.load(open(d / "events.json")); sps = E["steps_per_sec"]; R = E["events"]["roles"]
        bass = role_notes(R["ground"], sps, t0, t0 + sec); top = role_notes(R["air"], sps, t0, t0 + sec)
        if len(top) < 8:
            top = role_notes(R["motion"], sps, t0, t0 + sec)
        while bass and min(p for _, _, p in bass) < 28:
            bass = [(a, b, p + 12) for a, b, p in bass]
        p = Path(out) / f"{d.name}_ctrl.mid"; write([(80, top), (38, bass)], p)
        items.append({"id": f"acc_{d.name}", "mode": "accomp", "seconds": sec, "controls_midi": f"D:/renat-models/amt/ctrl/{d.name}_ctrl.mid", "control_programs": [80, 38], "top_p": 0.95, "seed": int(d.name[1:])})
        print(d.name, len(top), len(bass))
    items += [{"id": f"unc{k}", "mode": "uncond", "seconds": sec, "top_p": 0.95, "seed": k} for k in range(3)]
    json.dump(items, open(Path(out) / "amt-items.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
