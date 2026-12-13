"""WM-2 data: many procedurally generated Table works (scripts/table/random_patch.ts) -> graph + rendered sound summary,
plus k random single-parameter edits per work (causal deltas). All renders by Table's own engine.

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm2_data.py <out.jsonl> <seed_from> <seed_to> [edits=3] [workers=2]
Rows: {"seed", "graph": {"nodes": {id: {"module", "params", "domain"}}, "edges": [[a, ap, b, bp]]}, "renders": [{"ops", "sound", "lufs"}]}
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genesis import art_loop, sense  # noqa: E402

DUR, WIN = 15, 5.0  # 15 s works, 5 s windows (3 windows): half the render cost of the 30 s pilot


def summary(wav):
    """Same 7(+1) features as scripts/causal_map.summary, on WIN-second windows."""
    x, sr = sense.read_wav(wav)
    f = sense.features(x, sr, win_s=WIN)
    lv = np.array([w["rms_db"] for w in f]); br = np.array([w["centroid_hz"] for w in f])
    ev = np.array([w["onsets_per_s"] for w in f]); co = np.array([w["lr_corr"] for w in f])
    t = np.arange(len(f))
    return {"level_db": round(float(lv.mean()), 2), "level_slope_db": round(float(np.polyfit(t, lv, 1)[0] * (len(f) - 1)), 2),
            "level_range_db": round(float(lv.max() - lv.min()), 2), "bright_hz": round(float(br.mean()), 1),
            "bright_slope_oct": round(float(np.polyfit(t, np.log2(np.maximum(br, 1)), 1)[0] * (len(f) - 1)), 3),
            "events_per_s": round(float(ev.mean()), 3), "events_slope": round(float(np.polyfit(t, ev, 1)[0] * (len(f) - 1)), 3),
            "lr_corr": round(float(co.mean()), 4)}

NODE = art_loop.NODE
EDITABLE = {"oscillator": {"freq", "amp"}, "noise": {"rate", "amp"}, "filter": {"freq", "q", "gain_db"}, "shaper": {"drive", "level"},
            "delay": {"delay_s", "feedback", "mix"}, "map_range": {"out_min", "out_max"},
            "envelope": {"attack_s", "decay_s", "sustain", "release_s"}, "chance": {"rate_hz", "probability", "length_s"},
            "place": {"x", "y", "room_w", "room_d", "absorb", "tail"}}


def editable(ctrls, g):
    """Parameters that can audibly matter: a per-module whitelist, mix gains only for connected inputs, not the output stage."""
    used = {(b, bp) for _, _, b, bp in g["edges"]}
    out = []
    for c in ctrls:
        nid, pid = c[0], c[1]
        m = g["nodes"].get(nid, {}).get("module")
        if nid in ("spk", "sl", "sr"):
            continue
        if m == "mix" and pid.startswith("g") and (nid, "in" + pid[1:]) in used:
            out.append(c)
        elif pid in EDITABLE.get(m, ()):
            out.append(c)
    return out


def graph_of(view):
    c = view["content"]
    mods = {h: m["id"].replace("renat.prim.", "") for h, m in c["modules"].items()}
    nodes = {nid: {"module": mods.get(n["module"], n["module"]), "params": n.get("params", {}), "domain": n.get("domain")}
             for nid, n in c["nodes"].items()}
    edges = [[e["from"]["node"], e["from"]["port"], e["to"]["node"], e["to"]["port"]] for e in c["edges"].values()] \
        if isinstance(c["edges"], dict) else [[e["from"]["node"], e["from"]["port"], e["to"]["node"], e["to"]["port"]] for e in c["edges"]]
    return {"nodes": nodes, "edges": edges}


def render(base, ops):
    d = tempfile.mkdtemp(prefix="wm2r-")
    try:
        w = str(Path(d) / "w")
        shutil.copytree(base, w)
        wav = str(Path(d) / "r.wav")
        args = [w, wav]
        if ops:
            Path(wav + ".ops.json").write_text(json.dumps(ops))
            args.append(wav + ".ops.json")
        art_loop._node("scripts/table/render_fast.ts", *args)  # same audio as render_wav.ts, without the 2nd loudness pass (7.5x faster)
        return summary(wav), None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def render_many(base, ops_list):
    """All variants of one work in ONE Node process (scripts/table/render_batch.ts): same audio, no per-render start-up."""
    d = tempfile.mkdtemp(prefix="wm2b-")
    try:
        items = [{"out": str(Path(d) / f"v{i}.wav"), "ops": ops} for i, ops in enumerate(ops_list)]
        Path(d, "batch.json").write_text(json.dumps(items))
        p = subprocess.run([NODE, "scripts/table/render_batch.ts", base, str(Path(d, "batch.json"))], capture_output=True, text=True,
                           env=os.environ, timeout=1800)
        res = {}
        for line in p.stdout.splitlines():
            try:
                r = json.loads(line)
                res[r["out"]] = r
            except ValueError:
                pass
        out = []
        for it in items:
            r = res.get(it["out"])
            out.append(summary(it["out"]) if r and r.get("ok") else None)
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def job(args):
    seed, edits = args
    d = tempfile.mkdtemp(prefix="wm2w-")
    try:
        w = str(Path(d) / "w")
        p = subprocess.run([NODE, "scripts/table/random_patch.ts", w, str(seed), str(DUR)], capture_output=True, text=True, env=os.environ, timeout=300)
        if p.returncode:
            return {"seed": seed, "ok": False, "err": p.stderr[-300:]}
        v = art_loop.view(w)
        g = graph_of(v)
        ctrls = editable(art_loop._numeric_controls(v), g)
        rng = np.random.default_rng(seed + 7)
        opsl = []
        for e in range(edits + 1):
            ops = []
            if e and ctrls:
                nid, pid, v0, lo, hi = ctrls[rng.integers(len(ctrls))]
                nv = float(np.clip(v0 * 2 ** rng.uniform(-2, 2), lo, hi)) if v0 > 0 else float(rng.uniform(lo, min(hi, lo + max(1.0, (hi - lo) * 0.25))))
                ops = [{"op": "setParam", "node": nid, "param": pid, "value": round(nv, 6)}]
            opsl.append(ops)
        rows = [({"ops": o, "sound": s, "lufs": None} if s else {"ops": o, "error": "render failed"}) for o, s in zip(opsl, render_many(w, opsl))]
        return {"seed": seed, "ok": True, "graph": g, "renders": rows}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main(out, a, b, edits=3, workers=2):
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["seed"] for l in open(out) if l.strip()}
    todo = [(s, edits) for s in range(a, b) if s not in done]
    with Pool(workers) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(job, todo):
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *(int(x) for x in sys.argv[4:6]))
