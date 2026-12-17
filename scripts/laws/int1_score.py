"""INT-1 scorer, exactly per research/genesis/int1-2026-12-17/PREREG-INT1.md.

Usage:
    python scripts/laws/int1_score.py <int1.json> <rows.jsonl> [--e1 var/e1/dev3-eval.jsonl] [--pairs var/int1/data/pairs.jsonl]

Inputs
- int1.json: the kernel's summary (R, L0, L1, train0, train1, round1_data, parity, env fields).
- rows.jsonl: one line per search {arm, combo, sseed, hit, sims, parse, valid, hit_law}.
  R and L0 use sseeds 0-4, L1 uses 5-9; 105 dev_new combos x 5 searches per arm.
- E1 reference (READ-ONLY): rows of dev3-eval.jsonl with set == "dev_new" and t1e == false, arms A/A0/B/C.
  Nothing under var/e1 is ever written.

Unit of analysis: the per-combination hit fraction, i.e. hits / searches for that combo and arm (5 searches each).
Every search counts, including searches whose samples never parsed.

Paired one-sided sign-flip permutation test (used for every comparison X vs Y with margin m):
    1. Pair X and Y on the combos present in both (105 for every prereg comparison).
    2. d_i = X_frac_i - Y_frac_i - m             (the margin is subtracted BEFORE sign-flipping)
    3. H0: mean(d) <= 0, i.e. mean(X - Y) <= m.  H1: mean(X - Y) > m.
    4. T_obs = mean(d).
    5. Draw 100,000 sign vectors s in {-1,+1}^n, i.i.d. fair, numpy default_rng(seed=0) (fresh generator per test).
       T*_k = mean(s_k * d).
    6. p = (1 + #{k : T*_k >= T_obs}) / (1 + 100,000).
Primary 1: L0 hit rate >= 0.279 (E1 A + 5 pp)  AND  L0 vs R with m = 0.05 gives p < 0.05.
Primary 2: L1 vs L0 with m = 0.03 gives p < 0.05 (and the point estimate L1 - L0 >= 0.03 holds by construction when p < 0.5).
Secondary (descriptive only, E1 A rows come from a different system): L0 vs E1-A with m = 0.05, and with m = 0.
Novelty: hits whose law string is not in training. The json counts (L1's set also excludes round-1 relabelled laws)
are reported, and re-checked against pairs.jsonl when available (exact string match, as the kernel does).

CPU-light: pure numpy, vectorised in chunks; 100k x 105 runs in well under a second.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

N_PERM = 100_000
ALPHA = 0.05
P1_ABS = 0.279
P1_MARGIN = 0.05
P2_MARGIN = 0.03
EXPECT = {"R": set(range(0, 5)), "L0": set(range(0, 5)), "L1": set(range(5, 10))}
E1_ARMS = ["A", "A0", "B", "C"]
# Qwen2.5-0.5B-Instruct's shipped generation_config.json (public HF/Kaggle file), used only as a fallback label
# when the run did not log its own: temperature/top_p are overridden by INT-1's generate() call, the rest inherited.
QWEN_GENCFG_PUBLIC = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}


def signflip_p(d, n_perm=N_PERM, seed=0, chunk=10_000):
    """One-sided p for H0 mean(d) <= 0; d already has the margin subtracted."""
    d = np.asarray(d, dtype=np.float64)
    t_obs = d.mean()
    rng = np.random.default_rng(seed)
    ge = 0
    tol = 1e-12  # float ties count as >=
    for start in range(0, n_perm, chunk):
        k = min(chunk, n_perm - start)
        s = rng.integers(0, 2, size=(k, d.size), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
        ge += int(np.count_nonzero(s @ d / d.size >= t_obs - tol))
    return (1 + ge) / (1 + n_perm), t_obs


def per_combo(rows):
    acc = defaultdict(list)
    for r in rows:
        acc[tuple(r["combo"])].append(bool(r["hit"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}, acc


def paired(x, y, margin, seed=0):
    keys = sorted(set(x) & set(y))
    xv = np.array([x[k] for k in keys]); yv = np.array([y[k] for k in keys])
    p, t = signflip_p(xv - yv - margin, seed=seed)
    return {"n": len(keys), "diff": float((xv - yv).mean()), "margin": margin, "p": p}


def load_rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def score(j, rows, e1_path=None, pairs_path=None):
    out, warn = [], []
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm"]].append(r)
    for a, seeds in EXPECT.items():
        got = {r["sseed"] for r in arms.get(a, [])}
        nc = len({tuple(r["combo"]) for r in arms.get(a, [])})
        if got != seeds or nc != 105 or len(arms.get(a, [])) != 525:
            warn.append(f"{a}: {len(arms.get(a, []))} rows, {nc} combos, sseeds {sorted(got)} (expected 525 / 105 / {sorted(seeds)})")
    pc = {a: per_combo(arms[a])[0] for a in arms}
    rate = {a: float(np.mean([r["hit"] for r in arms[a]])) for a in arms}
    for a in ("R", "L0", "L1"):
        if a in j and isinstance(j[a], dict) and "hit_rate" in j[a] and a in rate and abs(j[a]["hit_rate"] - rate[a]) > 1e-3:
            warn.append(f"{a}: json hit_rate {j[a]['hit_rate']} != rows {rate[a]:.4f}")

    # E1 references (read-only)
    e1pc, e1rate = {}, {}
    if e1_path and os.path.exists(e1_path):
        e1rows = defaultdict(list)
        with open(e1_path) as f:
            for l in f:
                r = json.loads(l)
                if r.get("set") == "dev_new" and r.get("t1e") is False and r.get("arm") in E1_ARMS:
                    e1rows[r["arm"]].append(r)
        for a in E1_ARMS:
            if e1rows[a]:
                e1pc[a] = per_combo(e1rows[a])[0]; e1rate[a] = float(np.mean([r["hit"] for r in e1rows[a]]))
        if "L0" in pc and "A" in e1pc and set(pc["L0"]) != set(e1pc["A"]):
            warn.append(f"combo sets differ: INT-1 {len(pc['L0'])} vs E1-A {len(e1pc['A'])}, overlap {len(set(pc['L0']) & set(e1pc['A']))}")
    else:
        warn.append(f"E1 file not found: {e1_path}; E1 references and the secondary test are skipped")

    t1 = paired(pc["L0"], pc["R"], P1_MARGIN) if {"L0", "R"} <= set(pc) else None
    t2 = paired(pc["L1"], pc["L0"], P2_MARGIN) if {"L1", "L0"} <= set(pc) else None
    ts = paired(pc["L0"], e1pc["A"], P1_MARGIN) if "L0" in pc and "A" in e1pc else None
    ts0 = paired(pc["L0"], e1pc["A"], 0.0) if "L0" in pc and "A" in e1pc else None
    ts1 = paired(pc["L1"], e1pc["A"], 0.0) if "L1" in pc and "A" in e1pc else None

    p1_abs = rate.get("L0", 0) >= P1_ABS
    p1 = bool(t1 and p1_abs and t1["p"] < ALPHA)
    p2 = bool(t2 and t2["p"] < ALPHA)

    # novelty re-check
    train_laws = None
    if pairs_path and os.path.exists(pairs_path):
        with open(pairs_path) as f:
            train_laws = {json.loads(l)["law"] for l in f if l.strip()}
    nov = {}
    for a in ("R", "L0", "L1"):
        hits = [r for r in arms.get(a, []) if r["hit"]]
        jn = j.get(a, {}).get("hit_laws_novel") if isinstance(j.get(a), dict) else None
        rc = sum(1 for r in hits if r["hit_law"] not in train_laws) if train_laws is not None else None
        uniq = len({r["hit_law"] for r in hits if train_laws is not None and r["hit_law"] not in train_laws}) if train_laws is not None else None
        nov[a] = (len(hits), jn, rc, uniq)

    verdict = "MET" if (p1 and p2) else ("NOT MET (" + "; ".join(
        [f"primary 1 {'met' if p1 else 'failed'}", f"primary 2 {'met' if p2 else 'failed'}"]) + ")")
    out.append(f"**Verdict: {verdict}.**")
    out.append("")
    env = {k: j.get(k) for k in ("mode", "gpu", "torch", "t4_cards_used", "precision", "used_hours", "total_s", "parity", "model_dir") if k in j}
    out.append(f"**Run:** {', '.join(f'{k} {v}' for k, v in env.items())}.")
    for tk in ("train0", "train1"):
        t = j.get(tk)
        if isinstance(t, dict):
            out.append(f"- {tk}: {t.get('steps')} steps, {t.get('seconds')} s, {t.get('tokens_per_s')} tok/s, loss first {t.get('loss_first')} last {t.get('loss_last')}, NaN steps {t.get('nan_steps')}.")
    if isinstance(j.get("round1_data"), dict):
        out.append(f"- round1_data: {j['round1_data']}.")
    out.append("")
    out.append("| arm | searches | hit rate | combos ever hit | mean sims | parse rate | valid rate | hits | novel (json) | novel vs pairs.jsonl (unique) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for a in ("R", "L0", "L1"):
        if a not in arms:
            continue
        rs = arms[a]; sims = sum(r["sims"] for r in rs)
        ever = sum(any(v) for v in per_combo(rs)[1].values())
        h, jn, rc, uq = nov[a]
        out.append(f"| {a} | {len(rs)} | **{rate[a]:.4f}** | {ever} | {sims / len(rs):.1f} | {sum(r['parse'] for r in rs) / max(1, sims):.4f} | "
                   f"{sum(r['valid'] for r in rs) / max(1, sims):.4f} | {h} | {jn if jn is not None else 'n/a'} | {'n/a' if rc is None else f'{rc} ({uq})'} |")
    for a in E1_ARMS:
        if a in e1rate:
            out.append(f"| E1 {a} (ref) | {int(round(len(e1pc[a]) * 5))} | {e1rate[a]:.4f} | {sum(v > 0 for v in e1pc[a].values())} | | | | | | |")
    out.append("")
    out.append("Criteria (PREREG-INT1; paired one-sided sign-flip over per-combo hit fractions, margin subtracted first, 100k perms, seed 0):")
    if t1:
        out.append(f"- **Primary 1:** L0 {rate['L0']:.4f} vs ≥ {P1_ABS} ({'yes' if p1_abs else 'no'}); L0 − R = {t1['diff']*100:+.1f} pp vs margin 5 pp, "
                   f"n={t1['n']}, p = {t1['p']:.4g}. {'MET' if p1 else 'NOT MET'}.")
    if t2:
        out.append(f"- **Primary 2:** L1 − L0 = {t2['diff']*100:+.1f} pp vs margin 3 pp, n={t2['n']}, p = {t2['p']:.4g}. {'MET' if p2 else 'NOT MET'}.")
    if ts:
        out.append(f"- Secondary (descriptive; E1-A is another system): L0 − E1-A = {ts['diff']*100:+.1f} pp; vs margin 5 pp p = {ts['p']:.4g}; "
                   f"vs margin 0 p = {ts0['p']:.4g}." + (f" L1 − E1-A = {ts1['diff']*100:+.1f} pp, margin 0 p = {ts1['p']:.4g}." if ts1 else ""))
    out.append("- Novelty: 'novel (json)' is the kernel's count (L1 also excludes round-1 relabelled laws); the re-check is exact-string vs "
               + ("pairs.jsonl." if train_laws is not None else "pairs.jsonl — NOT AVAILABLE, not re-checked."))

    gc = j.get("generation_config") or (j.get("cfg") or {}).get("generation_config")
    if gc:
        out.append(f"- Sampler: generate(do_sample, temperature=1.0, top_p=1.0); other settings from the model's generation_config, logged in-run: {json.dumps(gc)}.")
    else:
        out.append("- Sampler: INT-1 called generate with temperature 1.0 and top_p 1.0 only, so top_k and repetition_penalty came from "
                   "Qwen2.5-0.5B-Instruct's generation_config: **not logged** in this run. The public file ships "
                   f"top_k {QWEN_GENCFG_PUBLIC['top_k']}, repetition_penalty {QWEN_GENCFG_PUBLIC['repetition_penalty']} (unverified for the Kaggle copy).")

    # per-combo table for combos ever hit
    arm_order = [a for a in ("R", "L0", "L1") if a in pc]
    ever = sorted({k for a in arm_order for k, v in pc[a].items() if v > 0} | ({k for k, v in e1pc.get("A", {}).items() if v > 0 and k in pc.get("L0", {})} if e1pc else set()))
    out.append("")
    out.append(f"Per-combo hit fraction, combos ever hit by any arm ({len(ever)}):")
    out.append("")
    hdr = arm_order + (["E1 A"] if "A" in e1pc else [])
    out.append("| combo | " + " | ".join(hdr) + " |"); out.append("|---|" + "---|" * len(hdr))
    for k in ever:
        cells = [f"{pc[a].get(k, 0):.1f}" for a in arm_order] + ([f"{e1pc['A'].get(k, float('nan')):.1f}"] if "A" in e1pc else [])
        out.append(f"| {' '.join(k)} | " + " | ".join(cells) + " |")
    if warn:
        out.append("")
        out.append("Warnings: " + " | ".join(warn))
    return "\n".join(out), {"t1": t1, "t2": t2, "ts": ts, "ts0": ts0, "p1": p1, "p2": p2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("int1_json"); ap.add_argument("rows_jsonl")
    ap.add_argument("--e1", default="var/e1/dev3-eval.jsonl")
    ap.add_argument("--pairs", default="var/int1/data/pairs.jsonl")
    a = ap.parse_args()
    with open(a.int1_json) as f:
        j = json.load(f)
    md, _ = score(j, load_rows(a.rows_jsonl), a.e1, a.pairs)
    print(md)


if __name__ == "__main__":
    sys.exit(main())
