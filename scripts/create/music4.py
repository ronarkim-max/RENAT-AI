"""CREATE-4 (research/genesis/create-2026-12-15/PREREG-CREATE4.md): processed instruments + note events + automation
within sections. The musical scaffold (scales, progressions, step grid, variation rules) is an AGENT rule set absorbed
from common practice; instrument parameters are chosen by RENAT (QD in its learned sound space, see piece4.py).
Everything is precomputed in Python as step tables and compiled into one Faust program."""
import math

import numpy as np

SR = 48000
DUR = 64.0
ROLES = ["ground", "body", "motion", "air"]
MODES = {"minor": [0, 2, 3, 5, 7, 8, 10], "dorian": [0, 2, 3, 5, 7, 9, 10], "major": [0, 2, 4, 5, 7, 9, 11],
         "mixolydian": [0, 2, 4, 5, 7, 9, 10], "phrygian": [0, 1, 3, 5, 7, 8, 10]}
PROGS = {"minor": [[0, 5, 2, 6], [0, 3, 4, 0], [0, 5, 3, 4], [0, 6, 5, 6]], "dorian": [[0, 3, 0, 3], [0, 6, 3, 0], [1, 4, 0, 0]],
         "major": [[0, 4, 5, 3], [0, 5, 3, 4], [1, 4, 0, 5], [0, 3, 4, 3]], "mixolydian": [[0, 6, 3, 0], [0, 3, 6, 0]],
         "phrygian": [[0, 1, 0, 6], [0, 1, 6, 5]]}
FAMILIES = {"ground": ["bass", "pad"], "body": ["pad", "keys"], "motion": ["pluck", "bell", "perc"], "air": ["lead", "pad", "bell"]}


def tbl(vals):
    return "waveform{" + ",".join(f"{v:.4g}" for v in vals) + "}"


def rand_instr(family, rng):
    u = lambda a, b: float(rng.uniform(a, b))  # noqa: E731
    lg = lambda a, b: float(math.exp(rng.uniform(math.log(a), math.log(b))))  # noqa: E731
    p = {"family": family, "voices": int(rng.integers(2, 6)), "detune": lg(0.002, 0.02), "cut": lg(300, 6000),
         "q": u(0.6, 4.0), "fenv": u(0.5, 4.0), "a": lg(0.002, 0.3), "d": lg(0.05, 1.2), "s": u(0.2, 0.9),
         "r": lg(0.05, 1.5), "lfo": lg(0.05, 4.0), "lfo_amt": u(0.0, 0.5), "chorus": u(0.0, 0.8), "width": u(0.2, 1.0),
         "drive": u(0.0, 0.6), "ratio": float(rng.choice([1.0, 2.0, 3.0, 3.5, 1.414, 2.76])), "index": u(0.5, 6.0)}
    if family == "pad":
        p.update(a=lg(0.2, 1.5), r=lg(0.6, 2.5), s=u(0.6, 1.0), cut=lg(400, 4000))
    if family in ("pluck", "perc"):
        p.update(a=lg(0.001, 0.01), s=0.0, d=lg(0.06, 0.6), r=lg(0.05, 0.4))
    if family == "bass":
        p.update(cut=lg(150, 1200), voices=int(rng.integers(1, 3)), chorus=0.0)
    return p


def osc_bank(p, f):
    n = p["voices"]; d = p["detune"]
    if p["family"] == "lead":
        parts = [f"os.pulsetrain({f}*(1+{d:.5f}*{k - (n - 1) / 2:.2f})*(1+0.004*os.osc(5.2)), 0.35)" for k in range(n)]
    elif p["family"] in ("bell", "keys"):
        parts = [f"os.osc({f}*(1+{d * 0.3:.5f}*{k - (n - 1) / 2:.2f}) + {p['index']:.3f}*fenv*{f}*{p['ratio']:.3f}*os.osc({f}*{p['ratio']:.3f}))" for k in range(min(n, 2))]
    elif p["family"] == "bass":
        parts = [f"os.sawtooth({f}*(1+{d:.5f}*{k:.2f}))" for k in range(n)] + [f"1.5*os.osc({f}*0.5)"]
    else:
        parts = [f"os.sawtooth({f}*(1+{d:.5f}*{k - (n - 1) / 2:.2f}))" for k in range(n)]
    return "(" + "+".join(parts) + f")/{len(parts)}"


def voice_dsp(name, p, f, g, bright):
    """one processed voice: oscillators -> filter with its own envelope and LFO and the section's brightness curve ->
    amplitude ADSR -> soft drive -> chorus. f, g, bright: Faust signal names."""
    fam = p["family"]
    if fam == "perc":
        body = (f"(no.noise*en.ar(0.001,{p['d'] * 0.5:.3f},{g}) : fi.resonbp(max(200,min(12000,{p['cut'] * 2:.1f}*{bright})),{p['q'] + 1:.2f},1))"
                f" + 0.8*os.osc({f}*0.25*(1+3*en.ar(0,0.04,{g})))*en.ar(0.001,{p['d']:.3f},{g})")
        return f"{name}_dry = {body};"
    lines = [f"{name}_fenv = en.adsr(0.001,{p['d']:.3f},0,{p['r']:.3f},{g});",
             f"{name}_cut = max(60, min(16000, {p['cut']:.1f}*(1+{p['fenv']:.3f}*{name}_fenv)*{bright}*(1+{p['lfo_amt']:.3f}*os.osc({p['lfo']:.3f}))));",
             f"{name}_osc = {osc_bank(p, f).replace('fenv', name + '_fenv')};",
             f"{name}_amp = en.adsr({p['a']:.4f},{p['d']:.3f},{p['s']:.3f},{p['r']:.3f},{g});",
             f"{name}_dry0 = {name}_osc : fi.resonlp({name}_cut,{p['q']:.3f},1) : *({name}_amp) : *(1+{p['drive']:.3f}*2) : ma.tanh;",
             f"{name}_dry = {name}_dry0 <: _, de.fdelay(4096, 480*(1+0.4*os.osc(0.27))) :> *(1/(1+{p['chorus']:.3f})) , *(0) : + ;"]
    # keep the chorus mix honest: dry + chorus*amount
    lines[-1] = f"{name}_dry = {name}_dry0 <: _, (de.fdelay(4096, 480*(1+0.4*os.osc(0.27))) : *({p['chorus']:.3f})) :> /(1+{p['chorus']:.3f});"
    return "\n".join(lines)


def degree_midi(root, mode, deg, octave=0):
    sc = MODES[mode]; o, k = divmod(deg, 7); return root + 12 * (o + octave) + sc[k]


def compose_events(rng, form, key, steps_per_sec, levels_density):
    """-> per role: per-step arrays note (midi, 0 = none), onset (0/1), held (0/1); plus brightness and riser tables.
    Agent rules (common practice): chord per bar, bass on roots, pad holds triads, motion arpeggiates chord tones
    with a 16-step motif varied per bar, air plays a sparse contour melody; density follows the section level and a
    ramp inside the section; brightness follows a per-section curve; a riser before a boundary that gains energy."""
    bounds, lev = form; root, mode, bpm = key["root"], key["mode"], key["bpm"]
    n = int(DUR * steps_per_sec); step_s = 1.0 / steps_per_sec; bar_steps = 16
    sec_of = np.searchsorted(np.array(bounds[1:]), (np.arange(n) + 0.5) * step_s, side="right").clip(0, len(bounds) - 2)
    progs = [PROGS[mode][int(rng.integers(len(PROGS[mode])))] for _ in range(len(bounds) - 1)]
    out = {r: {"note": np.zeros((n, 3)), "onset": np.zeros(n), "held": np.zeros(n)} for r in ROLES}
    motif = {r: (rng.random(16) < {"ground": .3, "body": .15, "motion": .55, "air": .2}[r]).astype(float) for r in ROLES}
    for r in ROLES:
        motif[r][0] = 1
    shape = [str(rng.choice(["up", "down", "arc", "walk"])) for _ in range(len(bounds) - 1)]
    bright = np.ones(n); riser = np.zeros(n)
    for s in range(n):
        j = sec_of[s]; a, b = bounds[j], bounds[j + 1]; x = ((s + 0.5) * step_s - a) / max(1e-6, b - a)
        bright[s] = {"up": 0.5 + 0.9 * x, "down": 1.4 - 0.9 * x, "arc": 0.5 + 0.9 * math.sin(math.pi * x), "walk": 1.0}[shape[j]]
    walk = np.cumsum(rng.normal(0, 0.03, n)); bright = np.where(np.array([shape[j] == "walk" for j in sec_of]), np.exp(walk - walk.mean()).clip(0.4, 1.6), bright)
    for j in range(1, len(bounds) - 1):
        e0 = sum(lev[r][j - 1] for r in ROLES); e1 = sum(lev[r][j] for r in ROLES)
        if e1 > e0 + 0.3:
            s1 = int(bounds[j] * steps_per_sec); s0 = max(0, s1 - int(2.5 * steps_per_sec)); riser[s0:s1] = np.linspace(0, 1, s1 - s0) ** 2
    for bar0 in range(0, n, bar_steps):
        j = sec_of[bar0]; prog = progs[j]; chord = prog[(bar0 // bar_steps) % len(prog)]
        var = {r: motif[r].copy() for r in ROLES}
        if rng.random() < 0.35:  # per-bar variation of the motion motif: rotate or thin or fill
            k = int(rng.integers(1, 4)); var["motion"] = np.roll(var["motion"], k)
        for i in range(bar_steps):
            s = bar0 + i
            if s >= n:
                break
            jj = sec_of[s]; a, b = bounds[jj], bounds[jj + 1]; x = ((s + 0.5) * step_s - a) / max(1e-6, b - a)
            for r in ROLES:
                L = lev[r][jj]
                if L <= 0:
                    continue
                dens = min(1.0, L * levels_density[r] * (0.6 + 0.6 * x))  # density ramps up inside the section
                hit = var[r][i] > 0 and rng.random() < dens + 0.25
                if r == "ground":
                    if hit:
                        out[r]["note"][s, 0] = degree_midi(root, mode, chord, -1 if rng.random() < .8 else 0); out[r]["onset"][s] = 1
                elif r == "body":
                    if i == 0 or (hit and i % 8 == 0):
                        for v, dd in enumerate([0, 2, 4]):
                            out[r]["note"][s, v] = degree_midi(root, mode, chord + dd, 0)
                        out[r]["onset"][s] = 1
                elif r == "motion":
                    if hit:
                        out[r]["note"][s, 0] = degree_midi(root, mode, chord + int(rng.choice([0, 2, 4, 7])), 1); out[r]["onset"][s] = 1
                else:
                    if hit and rng.random() < 0.7:
                        prev = out[r]["note"][max(0, s - 1), 0] or degree_midi(root, mode, chord + 4, 1)
                        step = int(rng.choice([-2, -1, 1, 2, 0]))
                        deg = int(round((prev - root - 12) / 12 * 7)) + step
                        out[r]["note"][s, 0] = degree_midi(root, mode, max(0, min(13, deg)), 1); out[r]["onset"][s] = 1
    if key.get("c5"):  # CREATE-5 (agent rules, common practice): a drum kit on the grid, gated by the motion role's level, a fill
        # in the last bar of a section, and a one-beat drop-out (silence) of everything before an energy rise
        kick, snare, hat = np.zeros(n), np.zeros(n), np.zeros(n); pat = int(rng.integers(3))
        K = [[0, 8], [0, 6, 8], [0, 10]][pat]; S = [4, 12]; H = [2, 6, 10, 14] if rng.random() < 0.5 else list(range(0, 16, 2))
        for s in range(n):
            j = sec_of[s]; L = lev["motion"][j]
            if L <= 0.25:
                continue
            i = s % bar_steps; last_bar = (bounds[j + 1] * steps_per_sec - s) <= bar_steps
            kick[s] = i in K; snare[s] = i in S or (last_bar and i >= 12 and rng.random() < 0.7); hat[s] = (i in H) and L > 0.5
        drop = np.ones(n)
        for j in range(1, len(bounds) - 1):
            if sum(lev[r][j] for r in ROLES) > sum(lev[r][j - 1] for r in ROLES) + 0.3:
                s1 = int(bounds[j] * steps_per_sec); drop[max(0, s1 - 4):s1] = 0.0
        key["drums"] = {"kick": kick, "snare": snare, "hat": hat, "drop": drop}
    hold = {"ground": 3, "body": 14, "motion": 1, "air": 5}
    for r in ROLES:  # fill held notes forward from each onset for that role's typical length
        cur = np.zeros(3); left = 0
        for s in range(n):
            if out[r]["onset"][s]:
                cur = out[r]["note"][s].copy(); left = hold[r]
            if left > 0:
                out[r]["note"][s] = cur; out[r]["held"][s] = 1; left -= 1
            elif s > 0:
                out[r]["note"][s] = out[r]["note"][s - 1]  # keep the pitch through the release
    return out, bright, riser, {"progressions": progs, "shapes": shape}


def program4(spec):
    """spec: key, steps_per_sec, form (bounds, lev), instruments {role: params}, events (from compose_events), duck,
    hall, master, gains. -> Faust source."""
    import piece as P
    bounds, lev = spec["form"]; sps = spec["steps_per_sec"]; ev = spec["events"]; n = len(ev["bright"])
    L = ['import("stdfaust.lib");', "t = ba.time/48000;", f"stp = int(min({n - 1}, t*{sps:.5f}));",
         f"ph = t*{sps:.5f} - int(t*{sps:.5f});",
         f"bright = ({tbl(ev['bright'])}, stp) : rdtable : si.smoo;", f"riser = ({tbl(ev['riser'])}, stp) : rdtable : si.smoo;"]
    for r in ROLES:
        p = spec["instruments"][r]; E = ev["roles"][r]
        L.append(f"{r}_held = ({tbl(E['held'])}, stp) : rdtable;"); L.append(f"{r}_on = ({tbl(E['onset'])}, stp) : rdtable;")
        L.append(f"{r}_g = {r}_held * (({r}_on == 0) | (ph > 0.06));")
        nv = 3 if r == "body" else 1; sigs = []
        for v in range(nv):
            col = [x[v] for x in E["note"]]
            L.append(f"{r}_m{v} = ({tbl(col)}, stp) : rdtable;")
            L.append(f"{r}_f{v} = ba.midikey2hz(max(1,{r}_m{v})) : si.smooth({0.999 if p['family'] == 'lead' else 0.0});")
            L.append(voice_dsp(f"{r}{v}", p, f"{r}_f{v}", f"{r}_g", "bright")); sigs.append(f"{r}{v}_dry")
        g = spec["gains"][r] * spec["voices_mute"].get(r, 1)
        L.append(f"{r}_env = {P.env_expr(bounds, [x * g for x in lev[r]])};")
        band = {"ground": "fi.lowpass(2, 220)", "body": "fi.highpass(2, 180) : fi.lowpass(2, 3200)", "motion": "fi.highpass(2, 600)", "air": "fi.highpass(2, 2500)"}[r] if spec.get("c5") else "_"
        L.append(f"{r}_sig = (({'+'.join(sigs)})/{nv} : {band}) * {r}_env * drop;")
    dr = ev.get("drums")
    if dr:
        L.append(f"drop = ({tbl(dr['drop'])}, stp) : rdtable : si.smoo;")
        for nm in ("kick", "snare", "hat"):
            L.append(f"{nm}_on = ({tbl(dr[nm])}, stp) : rdtable;"); L.append(f"{nm}_t = {nm}_on * (ph < 0.06) : ba.impulsify;")
        g = spec["gains"].get("drums", 0.5)
        L.append("kick = os.osc(45 + 110*en.ar(0, 0.04, kick_t)) * en.ar(0.001, 0.32, kick_t);")
        L.append("snare = (no.noise : fi.resonbp(1900, 1.2, 1)) * en.ar(0.001, 0.14, snare_t) + 0.4*os.osc(190)*en.ar(0.001, 0.07, snare_t);")
        L.append("hat = (no.noise : fi.highpass(3, 7500)) * en.ar(0.001, 0.035, hat_t);")
        L.append(f"drums = (kick*1.0 + snare*0.55 + hat*0.25) * {g:.4f} * drop;")
    else:
        L.append("drop = 1.0;"); L.append("drums = 0.0;")
    L.append(f"duck(x, key) = x * (1 - {spec['duck']:.3f} * min(1, an.amp_follower(0.08, key)*4));")
    L.append("ground_out = duck(ground_sig, motion_sig + drums);")
    L.append("rise = no.noise * riser * 0.25 : fi.resonbp(300 + 6000*riser, 2, 1);")
    L.append("place(x, p) = x*sqrt(1-p), x*sqrt(p);")
    pans = spec["pans"]
    L.append("dry = (" + ", ".join(f"place({'ground_out' if r == 'ground' else r + '_sig'}, {pans[r]:.3f})" for r in ROLES) + ", place(rise, 0.5), place(drums, 0.5)) :> _, _;")
    h = spec["hall"]
    L.append(f"hall = re.zita_rev1_stereo(0, 200, 3000, {h['t60']:.2f}, {h['t60'] * 0.8:.2f}, 48000);")
    L.append(f"master(l, r) = l, r <: (_, _), (hall : *({h['send']:.3f}), *({h['send']:.3f})) :> *({spec['master']:.3f}), *({spec['master']:.3f}) : ma.tanh, ma.tanh;")
    L.append("process = dry : master;")
    return "\n".join(L)
