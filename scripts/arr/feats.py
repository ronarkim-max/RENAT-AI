"""ARR-1 features: a multitrack MIDI -> per-bar texture frame per role (PREREG-ARR1.md).
Roles: non-drum tracks ranked by median pitch -> ground (lowest), body, motion, air (highest); extra tracks merge into the
nearest role by median pitch; drums (channel 10) separate. Per role and bar: active, density bucket, polyphony bucket,
register bucket, 16-step onset mask (later clustered)."""
import numpy as np

ROLES = ["ground", "body", "motion", "air", "drums"]


def read(path):
    import mido
    mf = mido.MidiFile(path); tpb = mf.ticks_per_beat; notes = {}; progs = {}; ts = []
    for tr in mf.tracks:
        t = 0; on = {}
        for m in tr:
            t += m.time
            if m.type == "time_signature":
                ts.append((t, m.numerator, m.denominator))
            elif m.type == "program_change":
                progs.setdefault(m.channel, m.program)
            elif m.type == "note_on" and m.velocity > 0:
                on[(m.channel, m.note)] = t
            elif m.type in ("note_off", "note_on"):
                k = (m.channel, m.note)
                if k in on:
                    notes.setdefault((id(tr), m.channel), []).append((on.pop(k) / tpb, t / tpb, m.note)); 
    return notes, progs, ts, tpb


def frames(path, max_bars=128):
    notes, progs, ts, _ = read(path)
    if ts and any((n, d) != (4, 4) for _, n, d in ts):
        return None
    tracks = [(k, v) for k, v in notes.items() if len(v) >= 8]
    drums = [v for k, v in tracks if k[1] == 9]; pitched = [(np.median([p for _, _, p in v]), v) for k, v in tracks if k[1] != 9]
    if len(pitched) < 2:
        return None
    pitched.sort(key=lambda x: x[0]); n = len(pitched)
    if n <= 4:
        names = {2: ["ground", "air"], 3: ["ground", "body", "air"], 4: ["ground", "body", "motion", "air"]}[n]
        groups = {r: [] for r in ROLES}
        for (mp, v), r in zip(pitched, names):
            groups[r] += v
    else:
        groups = {r: [] for r in ROLES}; qs = np.quantile([mp for mp, _ in pitched], [0.25, 0.5, 0.75])
        for mp, v in pitched:
            groups[ROLES[int(np.digitize(mp, qs))]] += v
    for v in drums:
        groups["drums"] += v
    end = max(e for v in groups.values() for _, e, _ in v); nb = min(max_bars, int(end // 4))
    if nb < 16:
        return None
    F = np.zeros((nb, len(ROLES), 5), dtype=np.int32); M = np.zeros((nb, len(ROLES)), dtype=np.int32)
    for ri, r in enumerate(ROLES):
        if not groups[r]:
            continue
        on = np.array([s for s, _, _ in groups[r]]); off = np.array([e for _, e, _ in groups[r]]); pit = np.array([p for _, _, p in groups[r]])
        for b in range(nb):
            sel = (on >= 4 * b) & (on < 4 * b + 4)
            sounding = (on < 4 * b + 4) & (off > 4 * b)
            if not sounding.any():
                continue
            steps = np.unique(np.clip(((on[sel] - 4 * b) * 4).astype(int), 0, 15)); mask = int(sum(1 << int(s) for s in steps))
            dens = int(np.digitize(sel.sum(), [1, 3, 6, 11]))                       # 0,1-2,3-5,6-10,11+
            poly = int(np.digitize(len(on[sel]) / max(1, len(steps)), [1.5, 2.5])) if sel.any() else 0
            reg = int(np.clip((np.median(pit[sounding]) - 24) // 12, 0, 6)) if r != "drums" else 0
            F[b, ri] = [1, dens, poly, reg, 0]; M[b, ri] = mask
    return F, M
