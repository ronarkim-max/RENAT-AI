"""INT-3 scorer (research/genesis/int3-2026-12-17/PREREG-INT3-draft.md). Same test as int1_score.py (imported, not copied):
per-combination hit fraction, paired one-sided sign-flip, margin subtracted before flipping, 100,000 permutations,
numpy default_rng(seed=0), p = (1 + #{T* >= T_obs}) / (1 + 100,000).

Usage:  python scripts/laws/int3_score.py <int3.json> <rows.jsonl> [--e1 <dev3-eval.jsonl>]   (E1 reference: optional, read-only)

- Primary:    TP vs P, margin 0.03, p < 0.05  (test-time training adds something over pure pool lookup).
- Secondary:  P vs S, margin 0.03 (value of sharing alone); TP vs S, margin 0 (descriptive). No claim without its own threshold.
Rows: arms S, P, TP; 105 combos x sseeds 10-14 = 525 rows per arm; every search counts (round-1 hits count in every arm)."""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from int1_score import ALPHA, E1_ARMS, load_rows, paired, per_combo  # noqa: E402

PRIMARY_MARGIN = 0.03
SECONDARY = [("P", "S", 0.03), ("TP", "S", 0.0)]
ARMS = ("S", "P", "TP")
SEEDS = set(range(10, 15))


def score(j, rows, e1_path=None):
    out, warn = [], []
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm"]].append(r)
    for a in ARMS:
        got = {r["sseed"] for r in arms.get(a, [])}; nc = len({tuple(r["combo"]) for r in arms.get(a, [])})
        if got != SEEDS or nc != 105 or len(arms.get(a, [])) != 525:
            warn.append(f"{a}: {len(arms.get(a, []))} rows, {nc} combos, sseeds {sorted(got)} (expected 525 / 105 / 10-14)")
    # round-1 identity across arms: a search hit in round 1 must be hit in round 1 in every arm, with the same law
    r1 = {}
    for a in ARMS:
        for r in arms.get(a, []):
            if r.get("hit_by") == "r1":
                r1.setdefault((tuple(r["combo"]), r["sseed"]), set()).add((a, r["hit_law"]))
    bad = [k for k, v in r1.items() if len({x[1] for x in v}) != 1 or len(v) != len([a for a in ARMS if a in arms])]
    if bad:
        warn.append(f"round-1 hits differ across arms for {len(bad)} searches")
    if j.get("round1_identical_across_arms") is not True:
        warn.append("kernel did not confirm round1_identical_across_arms")
    pc = {a: per_combo(arms[a])[0] for a in arms}; rate = {a: float(np.mean([r["hit"] for r in arms[a]])) for a in arms}
    t = paired(pc["TP"], pc["P"], PRIMARY_MARGIN) if {"TP", "P"} <= set(pc) else None
    sec = {f"{x}_vs_{y}": paired(pc[x], pc[y], m) for x, y, m in SECONDARY if {x, y} <= set(pc)}
    prim = bool(t and t["p"] < ALPHA)
    out.append(f"**Verdict (primary TP ≥ P + 3 pp): {'MET' if prim else 'NOT MET'}.**")
    env = {k: j.get(k) for k in ("mode", "gpu", "t4_cards_visible", "t4_cards_used", "precision", "used_hours", "parity", "adapter_source", "gen_path") if k in j}
    out.append(f"**Run:** {', '.join(f'{k} {v}' for k, v in env.items())}; adapter sha256 {(j.get('adapter') or {}).get('sha256')}.")
    if isinstance(j.get("round1"), dict):
        r = j["round1"]; out.append(f"- Round 1 (shared): {r.get('samples')} samples, hits {r.get('hits')}, valid {r.get('valid_rate')}, pools {r.get('pool_size')}, sha256 {str(r.get('sha256_sample_log'))[:12]}….")
    for s, v in (j.get("ttt") or {}).items():
        tr = v.get("train") or {}
        out.append(f"- TTT world {s}: own {v.get('own')} + replay {v.get('replay')}, {tr.get('steps')} steps, {tr.get('tokens_per_s')} tok/s, loss {tr.get('loss_first', [None])[:1]}→{tr.get('loss_last', [None])[-1:]}, NaN {tr.get('nan_steps')}.")
    out.append("")
    out.append("| arm | searches | hit rate | combos ever hit | hits r1 / lookup / model | novel hits | r2 valid | r2 mean match | r2 pool-copy | r2 hits with H1 pool law |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        if a not in arms:
            continue
        s = j.get(a, {}); r2 = s.get("round2", {}); hb = s.get("hits_by", {})
        out.append(f"| {a} | {len(arms[a])} | **{rate[a]:.4f}** | {sum(v > 0 for v in pc[a].values())} | {hb.get('r1')} / {hb.get('lookup')} / {hb.get('model')} | {s.get('novel_hits')} | "
                   f"{r2.get('valid_rate')} | {r2.get('mean_matched_attrs_valid')} | {r2.get('pool_copy_rate')} | {r2.get('hits_with_h1_pool_law_frac')} |")
    if e1_path and os.path.exists(e1_path):  # reference only (different seeds and system); read-only
        e1 = defaultdict(list)
        for l in open(e1_path):
            r = json.loads(l)
            if r.get("set") == "dev_new" and r.get("t1e") is False and r.get("arm") in E1_ARMS:
                e1[r["arm"]].append(r["hit"])
        for a in ("A", "A0"):
            if e1[a]:
                out.append(f"| E1 {a} (ref) | {len(e1[a])} | {np.mean(e1[a]):.4f} | | | | | | | |")
    out.append("")
    if t:
        out.append(f"- **Primary:** TP − P = {t['diff']*100:+.1f} pp vs margin 3 pp, n={t['n']}, p = {t['p']:.4g}. {'MET' if prim else 'NOT MET'}.")
    for k, v in sec.items():
        out.append(f"- Secondary {k}: {v['diff']*100:+.1f} pp, margin {v['margin']*100:.0f} pp, n={v['n']}, p = {v['p']:.4g}.")
    if warn:
        out.append(""); out.append("Warnings: " + " | ".join(warn))
    return "\n".join(out), {"primary": t, "primary_met": prim, **sec}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("int3_json"); ap.add_argument("rows_jsonl"); ap.add_argument("--e1", default=None)
    a = ap.parse_args()
    md, _ = score(json.load(open(a.int3_json)), load_rows(a.rows_jsonl), a.e1)
    print(md)


if __name__ == "__main__":
    sys.exit(main())
