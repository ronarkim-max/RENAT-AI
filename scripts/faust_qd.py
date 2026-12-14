"""INV-1: open-ended program search over Faust DSP (Table Faust nodes, rendered by Table) with MAP-Elites.
Question: does program synthesis widen RENAT's expressive range beyond what Table-primitive patches reach, at equal
render budget? Descriptor grid (same summary features as WM-2, 15 s, 5 s windows): brightness x level movement x
event density. Fitness inside a cell = spectral-flux variability (texture activity), penalized for clipping/silence.
  RENAT_TABLE_DIR=<table with Faust> PYTHONPATH=. python3 scripts/faust_qd.py <out_dir> <budget> [seed]
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genesis import art_loop, sense  # noqa: E402

DUR = 15
NODE = art_loop.NODE
# INV-2: FQD_LIB=full uses the whole Faust standard library (Table V2-IMPL-25 links the shared fmath module, so
# sin/tan/exp-based filters, physical models, reverbs and compressors run); default "arith" = INV-1 grammar unchanged.
LIB = os.environ.get("FQD_LIB", "arith")


# ---------------------------------------------------------------- program grammar (typed expression trees)
def rnum(lo, hi, log=False):
    return round(math.exp(random.uniform(math.log(lo), math.log(hi))) if log else random.uniform(lo, hi), 3)


def rfreq():
    base = rnum(30, 2000, True)
    k = random.random()
    if k < 0.4:
        return ("c", base)
    if k < 0.7:
        return ("lfo", base, rnum(0.01, 0.5), rnum(0.02, 8, True))
    return ("lfn", base, rnum(0.01, 0.6), rnum(0.05, 10, True))


def rsig(d=0):
    leaves = ["osc", "saw", "square", "tri", "noise", "ks", "fm", "impulses"]
    ops = ["mul", "add", "lp", "hp", "bp", "dist", "delay", "am", "comb"]
    if LIB == "full":
        leaves = leaves + ["sine", "marimba", "modal", "pluck"]
        ops = ops + ["reson", "rev", "comp", "phaser", "wah"]
    if d >= 3 or random.random() < 0.35:
        t = random.choice(leaves)
        if t == "noise":
            return ("noise",)
        if t == "ks":
            return ("ks", rnum(0.2, 8, True), rnum(0.1, 0.99), rnum(40, 800, True))
        if t == "fm":
            return ("fm", rfreq(), rnum(0.25, 4), rnum(10, 2000, True))
        if t == "impulses":
            return ("imp", rnum(0.3, 20, True))
        if t == "marimba":
            return ("marimba", rnum(0.3, 12, True), rnum(60, 1200, True), rnum(0.1, 0.9))
        if t == "modal":
            return ("modal", rnum(0.3, 12, True), rnum(60, 2000, True), rnum(1.2, 3.1), rnum(0.2, 4, True))
        if t == "pluck":
            return ("pluck", rnum(0.3, 12, True), rnum(40, 900, True), rnum(0.1, 0.9))
        return (t, rfreq())
    t = random.choice(ops)
    if t in ("mul", "add"):
        return (t, rsig(d + 1), rsig(d + 1))
    if t in ("lp", "hp"):
        return (t, rfreq(), rsig(d + 1))
    if t == "bp":
        return (t, rfreq(), rnum(0.5, 30, True), rsig(d + 1))
    if t == "dist":
        return (t, rnum(0.1, 1.0), rsig(d + 1))
    if t == "delay":
        return (t, rnum(0.01, 0.9, True), rnum(0, 0.85), rsig(d + 1))
    if t == "comb":
        return (t, rnum(1, 30, True), rnum(0.3, 0.97), rsig(d + 1))
    if t == "reson":
        return (t, rfreq(), rnum(1, 60, True), rsig(d + 1))
    if t == "rev":
        return (t, rnum(0.5, 8, True), rnum(1000, 9000, True), rnum(0.1, 0.9), rsig(d + 1))
    if t == "comp":
        return (t, rnum(2, 20, True), rnum(-40, -6), rsig(d + 1))
    if t == "phaser":
        return (t, rnum(0.05, 4, True), rnum(0.3, 0.95), rsig(d + 1))
    if t == "wah":
        return (t, rnum(0.1, 6, True), rsig(d + 1))
    return ("am", rsig(d + 1), rnum(0.05, 12, True), rnum(0.2, 1.0))


def lp1(f, x):
    """One-pole lowpass with an arithmetic coefficient (Table's Faust kernels run without math imports: sin/tan/exp
    in coefficient formulas fail to instantiate, so only arithmetic DSP is used here)."""
    return f"({x} : *(1-PP) : (+ ~ *(PP)) with {{ PP = max(0, min(0.9995, 1 - 6.2832*({f})/48000)); }})"


def s2s(e):
    t = e[0]
    if t == "osc":
        return f"os.triangle({f2s(e[1])})"
    if t == "sine":
        return f"os.osc({f2s(e[1])})"
    if t == "marimba":
        return f"((ba.pulse(int(48000/{e[1]}))>0) : pm.marimba({e[2]},1,7000,0.25,{e[3]}))"
    if t == "modal":  # bank of 4 resonant bandpasses excited by impulses (inharmonic ratio e[3])
        r = e[3]
        return (f"((ba.pulse(int(48000/{e[1]}))>0) <: " + ", ".join(f"fi.resonbp({e[2]}*{r}^{k},{40 + 30 * k},0.3)" for k in range(4)) + " :> _)")
    if t == "pluck":
        return f"((ba.pulse(int(48000/{e[1]}))>0) : pm.ks(pm.f2l({e[2]}),{e[3]}))"
    if t == "reson":
        return f"({s2s(e[3])} : fi.resonbp(max(30,min(15000,{f2s(e[1])})),{e[2]},1) : *(0.5))"
    if t == "rev":
        return f"({s2s(e[4])} <: _, (_ <: re.zita_rev1_stereo(0,200,{e[2]},{e[1]},{e[1]},48000) :> *(0.5)) : *(1-{e[3]}), *({e[3]}) :> _)"
    if t == "comp":
        return f"({s2s(e[3])} : co.compressor_mono({e[1]},{e[2]},0.005,0.1))"
    if t == "phaser":
        return f"({s2s(e[3])} : pf.phaser2_mono(4,0,1000,400,1.5,1500,0.5,{e[1]},{e[2]},0))"
    if t == "wah":
        return f"({s2s(e[2])} : ve.autowah({min(1.0, e[1] / 6)}))"
    if t == "saw":
        return f"os.sawtooth({f2s(e[1])})"
    if t == "square":
        return f"os.square({f2s(e[1])})"
    if t == "tri":
        return f"(os.triangle({f2s(e[1])}) : ef.cubicnl(0.6,0))"
    if t == "noise":
        return "no.noise"
    if t == "ks":
        return f"(ba.pulse(int(48000/{e[1]})) : (+ ~ (de.delay(4096, int(48000/{e[3]})) : *({e[2]}) : (_ <: _*0.5 + mem*0.5))))"
    if t == "fm":
        return f"os.triangle({f2s(e[1])} + {e[3]}*os.triangle({f2s(e[1])}*{e[2]}))"
    if t == "imp":
        return f"(ba.pulse(int(48000/{e[1]})) : (+ ~ (de.delay(512, 40) : *(0.95))))"
    if t == "mul":
        return f"({s2s(e[1])}*{s2s(e[2])})"
    if t == "add":
        return f"({s2s(e[1])}*0.5+{s2s(e[2])}*0.5)"
    if t == "lp" and LIB == "full":
        return f"({s2s(e[2])} : fi.lowpass(2, max(20,min(18000,{f2s(e[1])}))))"
    if t == "hp" and LIB == "full":
        return f"({s2s(e[2])} : fi.highpass(2, max(20,min(18000,{f2s(e[1])}))))"
    if t == "lp":
        return lp1(f2s(e[1]), s2s(e[2]))
    if t == "hp":
        x = s2s(e[2])
        return f"({x} <: _ - {lp1(f2s(e[1]), '_')})"
    if t == "bp":
        x = s2s(e[3])
        return f"({x} <: {lp1(f2s(e[1]) + '*1.4', '_')} - {lp1(f2s(e[1]) + '/1.4', '_')} : *({min(8.0, e[2])}))"
    if t == "dist":
        return f"({s2s(e[2])} : ef.cubicnl({e[1]}, 0))"
    if t == "delay":
        return f"({s2s(e[3])} : (+ ~ (de.delay(96000, int({e[1]}*48000)) : *({e[2]}))))"
    if t == "comb":
        return f"({s2s(e[3])} : (+ ~ (de.delay(8192, int(4800/{e[1]})) : *({e[2]}))))"
    if t == "am":
        return f"({s2s(e[1])}*(1-{e[3]}+{e[3]}*(0.5+0.5*os.lf_triangle({e[2]}))))"
    raise ValueError(t)


def f2s(f):
    if f[0] == "c":
        return f"{f[1]}"
    if f[0] == "lfo":
        return f"({f[1]}*(1+{f[2]}*os.lf_triangle({f[3]})))"
    return f"({f[1]}*(1+{f[2]}*(no.noise : ba.sAndH(ba.pulse(int(48000/{f[3]}))))))"


def program(e, width):
    body = s2s(e)
    return ("import(\"stdfaust.lib\");\nprocess = (" + body + ") : (_ <: _ - " + lp1("20", "_") + ") : *(0.3) : max(-0.95) : min(0.95) <: "
            f"(_ <: _, de.delay(4800, {int(width * 1500)}) : +), (_ <: _, de.delay(4800, {int(width * 1700)}) : -) : *(0.5), *(0.5);")


def mutate(e):
    if random.random() < 0.3:
        return rsig(1)
    if e[0] in ("mul", "add") and random.random() < 0.6:
        i = random.choice([1, 2])
        return tuple(mutate(x) if j == i else x for j, x in enumerate(e))
    if e[0] in ("lp", "hp", "bp", "dist", "delay", "comb") and random.random() < 0.5:
        return e[:-1] + (mutate(e[-1]),)
    if e[0] == "am" and random.random() < 0.5:
        return (e[0], mutate(e[1])) + e[2:]
    # re-draw one numeric parameter
    out = list(e)
    idx = [i for i, x in enumerate(out) if isinstance(x, float)]
    if idx:
        i = random.choice(idx)
        out[i] = round(out[i] * math.exp(random.gauss(0, 0.5)), 3)
    return tuple(out)


def act_of(prog):
    code = prog.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'clock rate=100 duration={DUR} audio=48000\nfx = faust(code="{code}")\nspk = audio_out(gain=0.7)\nfx.out1 -> spk.left\nfx.out2 -> spk.right\n'


def summary(wav):
    x, sr = sense.read_wav(wav)
    f = sense.features(x, sr, win_s=5.0)
    lv = np.array([w["rms_db"] for w in f]); br = np.array([w["centroid_hz"] for w in f])
    ev = np.array([w["onsets_per_s"] for w in f]); co = np.array([w["lr_corr"] for w in f])
    flux = np.array([w.get("flux", 0.0) for w in f])
    clip = float(np.mean(np.abs(x) > 0.999)) if hasattr(x, "shape") else 0.0
    return {"level_db": float(lv.mean()), "level_range_db": float(lv.max() - lv.min()), "bright_hz": float(br.mean()),
            "events_per_s": float(ev.mean()), "lr_corr": float(co.mean()), "flux_var": float(np.std(br) / max(1.0, br.mean())), "clip": clip}


BINS = {"bright": np.geomspace(150, 9000, 9), "range": np.array([0, 0.5, 1.5, 3, 6, 12, 99]), "events": np.array([0, 0.2, 0.6, 1.5, 3, 6, 99])}


def cell(s):
    if s["level_db"] < -60:
        return None
    b = int(np.clip(np.searchsorted(BINS["bright"], s["bright_hz"]) - 1, 0, 7))
    r = int(np.clip(np.searchsorted(BINS["range"], s["level_range_db"]) - 1, 0, 5))
    e = int(np.clip(np.searchsorted(BINS["events"], s["events_per_s"]) - 1, 0, 5))
    return (b, r, e)


def fitness(s):
    return s["flux_var"] - 5 * s["clip"] - (0.5 if s["level_db"] < -45 else 0)


def render_batch(items, d):
    Path(d, "b.json").write_text(json.dumps(items))
    p = subprocess.run([NODE, "scripts/table/act_batch.ts", str(Path(d, "b.json"))], capture_output=True, text=True, env=os.environ, timeout=3600)
    res = {}
    for line in p.stdout.splitlines():
        try:
            r = json.loads(line); res[r["out"]] = r
        except ValueError:
            pass
    return res


def main(out_dir, budget, seed=0, mode="qd"):
    random.seed(seed); np.random.seed(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    archive, log = {}, []
    d = tempfile.mkdtemp(prefix="fqd-")
    n = 0
    try:
        while n < budget:
            items, genos = [], []
            for k in range(min(16, budget - n)):
                if mode == "qd" and archive and random.random() < 0.7:
                    parent = random.choice(list(archive.values()))
                    g, w = mutate(parent["geno"]), min(1.0, max(0.0, parent["width"] + random.gauss(0, 0.2)))
                else:
                    g, w = rsig(), random.random()
                genos.append((g, w))
                items.append({"act": act_of(program(g, w)), "out": str(Path(d, f"{n + k}.wav"))})
            res = render_batch(items, d)
            for (g, w), it in zip(genos, items):
                r = res.get(it["out"], {"ok": False})
                rec = {"i": n, "ok": bool(r.get("ok")), "stage": r.get("stage")}
                if r.get("ok"):
                    s = summary(it["out"])
                    c = cell(s)
                    rec.update({"sound": s, "cell": c})
                    if c is not None:
                        f = fitness(s)
                        k_ = str(c)
                        if k_ not in archive or f > archive[k_]["fit"]:
                            archive[k_] = {"geno": g, "width": w, "fit": f, "sound": s, "i": n, "faust": program(g, w)}
                    os.remove(it["out"])
                log.append(rec)
                n += 1
            Path(out, "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
            Path(out, "archive.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "geno"} for k, v in archive.items()}, indent=1))
            print(json.dumps({"renders": n, "cells": len(archive), "ok_rate": round(sum(x["ok"] for x in log) / len(log), 3)}), flush=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0, sys.argv[4] if len(sys.argv) > 4 else "qd")
