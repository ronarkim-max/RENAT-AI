"""ARR-6 bar features for every time signature (draft prereg: research/genesis/arr-2026-12-17/PREREG-ARR6-draft.md).

Generalises feats.frames (ARR-1). For a song that is entirely 4/4 (or has no time-signature event) the output F and M
are identical to ARR-1's (checked by `parity`). Differences only matter for other meters:
  - bars follow the MIDI time-signature events (bar length L = num*4/den quarters; a bar cut short by a time-signature
    change mid-bar is kept and flagged `partial`); no event before the first one -> 4/4, as ARR-1 assumed;
  - the 16-step onset mask M is proportional to the bar (step = floor((onset - bar_start) * 16 / L)), so k-means and
    arr_train.py work unchanged; for L = 4 this is exactly ARR-1's 16th-note grid;
  - Mq: the absolute 16th-note onset mask (bit = floor((onset - bar_start) * 4), up to 63), meter-independent rhythm;
  - density bucket uses the onset count scaled to a 4-quarter bar (count * 4 / L); unchanged for L = 4;
  - polyphony uses the absolute 16th grid (same as ARR-1 for L = 4);
  - meter: per-bar id into METERS (the model can condition on it), barq: bar length in quarters.
Roles, track filter (>= 2 pitched tracks with >= 8 notes), register buckets, >= 16 bars, <= 128 bars: as ARR-1.

Licence rule (fixed): only PDMX rows with license_conflict == False.  Split: ARR-1's path hash (90/5/5) and the whole
folk genre held out as OOD.  Leakage guard: a train song whose PDMX dedup group (best_unique_arrangement) also has a
val/test/OOD member is flagged `leak` (merge puts it in split "trainleak", which arr_train.py ignores).  best_path is
kept in the list for reference only: its groups are far too coarse (one group of 934 songs in the >=2-track set).

  python feats6.py list    <PDMX.csv> <list.tsv> [min_tracks=2 min_bars=16 maxn=0]
  python feats6.py extract <list.tsv> <pdmx_root> <out_dir> [workers=4 chunk=2000 deadline_s=0 limit=0]
  python feats6.py merge   <out_dir> <out.npz> [meters=all|44 leak=split|keep]
  python feats6.py parity  <arr1.npz> <pdmx_root> [n=50]
`extract` is resumable: finished chunk files are skipped; each chunk is written atomically."""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feats import ROLES, read  # noqa: E402  (same MIDI reader as ARR-1)

METERS = ["4/4", "3/4", "2/4", "2/2", "6/8", "3/8", "12/8", "9/8", "6/4", "3/2", "5/4", "5/8", "7/8", "4/2", "short", "other"]
MID = {m: i for i, m in enumerate(METERS)}
HOLD_GENRE = "folk"


def meter_id(num, den):
    """Fixed vocabulary; 'short' = any other bar of <= 1 quarter (MuseScore exports pickups/irregular measures this way)."""
    m = f"{num}/{den}"
    return MID[m] if m in MID else MID["short"] if num * 4 / den <= 1 else MID["other"]


def bar_grid(ts, tpb, end, max_bars):
    """-> list of (start, length, num, den, partial) in quarters, complete bars only (bar end <= last note-off)."""
    ev = {}
    for t, n, d in sorted(ts, key=lambda x: x[0]):
        ev[t] = (n, d) if n > 0 and d > 0 else (4, 4)           # last event at a tick wins
    ev = sorted((t / tpb, n, d) for t, (n, d) in ev.items())
    if not ev or ev[0][0] > 0:
        ev.insert(0, (0.0, 4, 4))
    out = []; t = 0.0; i = 0
    while len(out) < max_bars:
        while i + 1 < len(ev) and ev[i + 1][0] <= t:
            i += 1
        n, d = ev[i][1], ev[i][2]; L = n * 4 / d
        nxt = ev[i + 1][0] if i + 1 < len(ev) else float("inf")
        e = min(t + L, nxt)
        if e > end:
            break
        out.append((t, e - t, n, d, e < t + L)); t = e
    return out


def frames6(path, max_bars=128):
    """-> (dict of per-bar arrays, None) or (None, reject reason)."""
    notes, progs, ts, tpb = read(path)
    tracks = [(k, v) for k, v in notes.items() if len(v) >= 8]
    drums = [v for k, v in tracks if k[1] == 9]; pitched = [(np.median([p for _, _, p in v]), v) for k, v in tracks if k[1] != 9]
    if len(pitched) < 2:
        return None, "pitched<2"
    pitched.sort(key=lambda x: x[0]); n = len(pitched); groups = {r: [] for r in ROLES}
    if n <= 4:
        names = {2: ["ground", "air"], 3: ["ground", "body", "air"], 4: ["ground", "body", "motion", "air"]}[n]
        for (mp, v), r in zip(pitched, names):
            groups[r] += v
    else:
        qs = np.quantile([mp for mp, _ in pitched], [0.25, 0.5, 0.75])
        for mp, v in pitched:
            groups[ROLES[int(np.digitize(mp, qs))]] += v
    for v in drums:
        groups["drums"] += v
    end = max(e for v in groups.values() for _, e, _ in v)
    bars = bar_grid(ts, tpb, end, max_bars); nb = len(bars)
    if nb < 16:
        return None, "bars<16"
    F = np.zeros((nb, len(ROLES), 5), dtype=np.int32); M = np.zeros((nb, len(ROLES)), dtype=np.int32)
    Mq = np.zeros((nb, len(ROLES)), dtype=np.int64)
    for ri, r in enumerate(ROLES):
        if not groups[r]:
            continue
        on = np.array([s for s, _, _ in groups[r]]); off = np.array([e for _, e, _ in groups[r]]); pit = np.array([p for _, _, p in groups[r]])
        for b, (s, L, _, _, _) in enumerate(bars):
            sel = (on >= s) & (on < s + L)
            sounding = (on < s + L) & (off > s)
            if not sounding.any():
                continue
            rel = on[sel] - s
            prop = (rel * 4).astype(int) if L == 4 else (rel * 16 / L).astype(int)       # L == 4: ARR-1's exact expression
            steps = np.unique(np.clip(prop, 0, 15)); mask = int(sum(1 << int(x) for x in steps))
            qsteps = np.unique(np.clip((rel * 4).astype(int), 0, 62)); qmask = int(sum(1 << int(x) for x in qsteps))
            cnt = sel.sum() if L == 4 else sel.sum() * 4.0 / L
            dens = int(np.digitize(cnt, [1, 3, 6, 11]))                                  # 0,1-2,3-5,6-10,11+ per 4 quarters
            poly = int(np.digitize(len(rel) / max(1, len(qsteps)), [1.5, 2.5])) if sel.any() else 0
            reg = int(np.clip((np.median(pit[sounding]) - 24) // 12, 0, 6)) if r != "drums" else 0
            F[b, ri] = [1, dens, poly, reg, 0]; M[b, ri] = mask; Mq[b, ri] = qmask
    meter = np.array([meter_id(n_, d_) for _, _, n_, d_, _ in bars], np.int8)
    barq = np.array([L for _, L, _, _, _ in bars], np.float32); partial = np.array([p for *_, p in bars], np.int8)
    return {"F": F, "M": M, "Mq": Mq, "meter": meter, "barq": barq, "partial": partial}, None


def split_of(path):  # identical to arr1.split_of
    h = int(hashlib.sha1(path.encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"


# ---------------------------------------------------------------- list
def make_list(csv_path, out, min_tracks="2", min_bars="16", maxn="0"):
    min_tracks, min_bars, maxn = int(min_tracks), float(min_bars), int(maxn)
    csv.field_size_limit(10 ** 9); rows = []; n_all = n_clean = 0
    for row in csv.DictReader(open(csv_path, newline="")):
        n_all += 1
        if row["license_conflict"] != "False":                                   # licence rule: never relaxed
            continue
        n_clean += 1
        if row["mid"] in ("NA", "") or row["n_tracks"] in ("NA", ""):
            continue
        if int(float(row["n_tracks"])) >= min_tracks and float(row["song_length.bars"] or 0) >= min_bars:
            rows.append((row["mid"], row["genres"].split("-")[0], row["best_path"], row["best_unique_arrangement"]))
    hold = [r for r in rows if r[0] and r[1] == HOLD_GENRE]; rest = [r for r in rows if r[1] != HOLD_GENRE]
    rest.sort(key=lambda r: hashlib.sha1(r[0].encode()).hexdigest())
    if maxn > 0:
        rest = rest[:maxn]
    todo = [(r, "ood") for r in hold] + [(r, split_of(r[0])) for r in rest]   # same order and splits as arr1.build
    held = set()
    for (m, g, gp, ga), s in todo:
        if s != "train":
            held.add(ga)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["mid", "genre", "split", "best_path", "best_unique_arrangement", "leak"])
        for (m, g, gp, ga), s in todo:
            w.writerow([m, g, s, gp, ga, int(s == "train" and ga in held)])
    cnt = {}
    for (_, _, gp, ga), s in todo:
        cnt[s] = cnt.get(s, 0) + 1
    nleak = sum(1 for (m, g, gp, ga), s in todo if s == "train" and ga in held)
    print(json.dumps({"csv_rows": n_all, "licence_clean": n_clean, "listed": len(todo), "by_split": cnt, "train_leak": nleak}))


# ---------------------------------------------------------------- extract
def _one(args):
    p, root = args
    try:
        return frames6(str(Path(root) / p))
    except Exception as e:  # noqa: BLE001
        return None, "error:" + type(e).__name__


def _save_chunk(path, recs, reasons, secs):
    keys = ["F", "M", "Mq", "meter", "barq", "partial"]
    if recs:
        arr = {k: np.concatenate([r[3][k] for r in recs]) for k in keys}
    else:
        arr = {"F": np.zeros((0, 5, 5), np.int32), "M": np.zeros((0, 5), np.int32), "Mq": np.zeros((0, 5), np.int64),
               "meter": np.zeros(0, np.int8), "barq": np.zeros(0, np.float32), "partial": np.zeros(0, np.int8)}
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, **arr, lens=np.array([len(r[3]["F"]) for r in recs], np.int64), split=np.array([r[1] for r in recs], "U9"),
                        names=np.array([r[0] for r in recs], "U80"), genre=np.array([r[2] for r in recs], "U40"),
                        leak=np.array([r[4] for r in recs], np.int8), reasons=json.dumps(reasons), secs=secs)
    os.replace(tmp, path)


def extract(list_path, root, out_dir, workers="4", chunk="2000", deadline_s="0", limit="0"):
    from multiprocessing import Pool
    workers, chunk, deadline_s, limit = int(workers), int(chunk), float(deadline_s), int(limit)
    rows = list(csv.DictReader(open(list_path, newline=""), delimiter="\t"))
    if limit > 0:
        rows = rows[:limit]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); nch = (len(rows) + chunk - 1) // chunk
    t0 = time.time(); done = 0
    print(f"extract: {len(rows)} songs, {nch} chunks of {chunk}, {workers} workers", flush=True)
    with Pool(workers) as pool:
        for k in range(nch):
            path = out / f"chunk_{k:05d}.npz"
            if path.exists():
                continue
            if deadline_s and time.time() - t0 > deadline_s:
                print(f"deadline reached before chunk {k}; rerun to resume", flush=True); break
            part = rows[k * chunk:(k + 1) * chunk]; tc = time.time(); recs = []; reasons = {}
            for r, (res, why) in zip(part, pool.imap(_one, [(r["mid"], root) for r in part], chunksize=8)):
                if res is None:
                    reasons[why] = reasons.get(why, 0) + 1
                else:
                    recs.append((r["mid"], r["split"], r["genre"], res, int(r["leak"])))
            secs = time.time() - tc; _save_chunk(path, recs, reasons, secs); done += len(part)
            el = time.time() - t0; rate = done / el
            print(f"chunk {k + 1}/{nch} kept {len(recs)}/{len(part)} {secs:.0f}s  {rate:.1f} songs/s  "
                  f"ETA {(len(rows) - k * chunk - len(part)) / max(rate, 1e-9) / 60:.0f} min  rejects {reasons}", flush=True)


# ---------------------------------------------------------------- merge
def merge(out_dir, out, meters="all", leak="split"):
    files = sorted(Path(out_dir).glob("chunk_*.npz")); parts = [np.load(f) for f in files]
    keys = ["F", "M", "Mq", "meter", "barq", "partial"]; songs = ["lens", "split", "names", "genre", "leak"]
    A = {k: np.concatenate([p[k] for p in parts]) for k in keys + songs}
    starts = np.concatenate([[0], np.cumsum(A["lens"])[:-1]])
    keep = np.ones(len(A["lens"]), bool)
    if meters == "44":
        keep = np.array([(A["meter"][a:a + n] == 0).all() and not A["partial"][a:a + n].any() for a, n in zip(starts, A["lens"])])
    rows = np.concatenate([np.arange(a, a + n) for a, n in zip(starts[keep], A["lens"][keep])]) if keep.any() else np.zeros(0, int)
    R = {k: A[k][rows] for k in keys}; R.update({k: A[k][keep] for k in songs})
    if leak == "split":
        R["split"] = np.where((R["leak"] == 1) & (R["split"] == "train"), "trainleak", R["split"])
    reasons = {}
    for p in parts:
        for k, v in json.loads(str(p["reasons"])).items():
            reasons[k] = reasons.get(k, 0) + v
    np.savez_compressed(out, **R, meters=np.array(METERS))
    print(json.dumps({"chunks": len(files), "songs": int(keep.sum()), "bars": int(len(rows)),
                      "by_split": {s: int((R["split"] == s).sum()) for s in np.unique(R["split"])},
                      "by_meter_bars": {METERS[i]: int((R["meter"] == i).sum()) for i in range(len(METERS))},
                      "rejects": reasons, "cpu_s_sum": float(sum(float(p["secs"]) for p in parts))}))


# ---------------------------------------------------------------- parity
def parity(arr1, root, n="50"):
    D = np.load(arr1); starts = np.concatenate([[0], np.cumsum(D["lens"])[:-1]]); n = int(n)
    idx = np.random.default_rng(0).choice(len(D["lens"]), n, replace=False); ok = 0; bad = []
    for i in idx:
        a, l = starts[i], D["lens"][i]; r, why = frames6(str(Path(root) / str(D["names"][i])))
        same = r is not None and np.array_equal(r["F"], D["F"][a:a + l]) and np.array_equal(r["M"], D["M"][a:a + l])
        ok += same
        if not same:
            bad.append((str(D["names"][i]), why))
    print(json.dumps({"checked": n, "identical_F_and_M": int(ok), "mismatch": bad[:10]}))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    kw = [a.split("=", 1)[1] if "=" in a and not a.startswith(("/", ".")) else a for a in args]
    {"list": make_list, "extract": extract, "merge": merge, "parity": parity}[cmd](*kw)
