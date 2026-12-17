"""E1 step 8: RESULTS-E1.md draft from the final rows, applying PREREG-E1 5.3 / 5.4 mechanically.

  nice -n 19 python3 scripts/laws/e1_final_report.py [--rows-dir var/e1] [--stats-dir var/e1] [--cost var/e1/cost.jsonl]
                                                     [--out draft.md] [--partial-test]

Inputs: final-s1.jsonl, final-s2.jsonl, final-t1e.jsonl (rows-dir), cost.jsonl (e1_cost.py, uncontended re-timing).
It concatenates the three streams into <stats-dir>/final-combined.jsonl, runs `e1_stats.py report` on it for the sets
final, strict30 and lapx_final (T3 and T1E; outputs <stats-dir>/final-stats-<set>.json), then uses e1_stats' own
functions (table, compare, holm) for the comparisons `report` does not produce (strict30 regression vs A, cost
fallback vs A-wall, C-A at the 97.5% level for the 5.4 promotion row). No criterion is computed any other way.

Mechanical reading of 5.3 (component X-Y, X in {B, C}; all six must hold):
  1 delta >= +10pp (T3, E1-final)      2 Holm-adjusted one-sided sign-flip p < 0.05 over the family {B-A, C-B}
  3 two-way cluster bootstrap 97.5% CI lower bound > 0     4 >= 2 of 3 training seeds with a positive seed delta
  5 strict30, X vs A (combination unit): X-A >= -5pp AND one-sided sign-flip p(A-X > 0) >= 0.05 (unadjusted)
  6 cost (cost.jsonl only): median wall per wish of X <= 5 s AND <= 10 x median of A; if not, X-(A-wall:0.85) on
    E1-final must meet 1-4 (its p Holm-adjusted together with the other primary test).
Writing the draft into var/e1 is refused unless pipeline_final.done exists.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e1_stats as ST  # noqa: E402

STREAMS = ("final-s1.jsonl", "final-s2.jsonl", "final-t1e.jsonl")
SETS = ("final", "strict30", "lapx_final")
NCOMB = {"final": 114, "strict30": 30, "lapx_final": 4}
TSEEDS, NSEARCH = 3, 5
EXPECT = {  # (set, t1e) -> arms, from pipeline_final.sh / FINAL-CONFIG
    ("final", False): ["A0", "A", "B", "C", "B-noexec", "C-noexec", "C-shuf", "A-wall:0.85", "mutation-wall:0.85"],
    ("strict30", False): ["A0", "A", "B", "C"], ("lapx_final", False): ["A0", "A", "B", "C"],
    ("final", True): ["A0", "A", "B", "C"], ("lapx_final", True): ["A0", "A", "B", "C"]}
AWALL = "A-wall:0.85"
CONTENDED_ARMS = ("A-wall:0.85", "mutation-wall:0.85")
DISCLOSURE = [
    "The final pipeline was interrupted 3 times by sandbox stops (12-17 18:11, 12-18 around 06:35, 12-18 06:45) and "
    "resumed with skip-finished-keys (commit 0353a45); each run has its own seeded rng, so resumed rows are identical; "
    "duplicate keys: {dups}.",
    "The run logs final-s*.log were overwritten at the restarts; the jsonl result rows were preserved.",
    "The wall-clock arms (A-wall:0.85, mutation-wall:0.85) ran partly while other sandbox jobs shared the CPU, so their "
    "hit rates are a lower bound and are flagged.",
    "The final cost judgement (5.3-6) uses only e1_cost.py's uncontended timing (cost.jsonl); median_s columns from the "
    "evaluation rows are contended and descriptive only.",
]


def load_rows(d):
    rows = []
    for s in STREAMS:
        p = Path(d) / s
        if p.exists():
            rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


def keyof(r):
    return (r["set"], r["arm"], r["tseed"], tuple(r["combo"]), r["sseed"], bool(r.get("t1e")))


def completeness(rows):
    c = Counter((r["set"], bool(r.get("t1e")), r["arm"]) for r in rows); out = []; full = True
    for (s, t), arms in EXPECT.items():
        for a in arms:
            n, e = c.get((s, t, a), 0), NCOMB[s] * TSEEDS * NSEARCH; full &= n == e
            out.append((s, "T1E" if t else "T3", a, n, e))
    return out, full


def run_stats(combined, setname, out):
    subprocess.run([sys.executable, str(HERE / "e1_stats.py"), "report", str(combined), setname, str(out)], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


def cost_medians(path):
    if not Path(path).exists():
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]; res = {}
    for a in ("A", "B", "C"):
        w = [r["wall_s"] for r in rows if r["arm"] == a]
        if w:
            res[a] = {"n": len(w), "median_s": round(statistics.median(w), 3), "contended": sum(bool(r.get("contended")) for r in rows if r["arm"] == a)}
    res["_valid"] = all(res.get(a, {}).get("n") == 20 and res[a]["contended"] == 0 for a in ("A", "B", "C"))
    return res


def go14(v, p_adj):
    return {"1_delta>=10pp": v["delta_pp"] is not None and v["delta_pp"] >= 10, "2_holm_p<0.05": p_adj < 0.05, "3_ci97.5_lo>0": v["ci"][0] > 0,
            "4_seeds>=2of3": sum(x > 0 for x in v["seed_deltas_pp"].values()) >= min(2, len(v["seed_deltas_pp"]))}


def code_check():
    cfg = json.load(open(ROOT / "research/genesis/e1-2026-12-17/FINAL-CONFIG.json")); bad = []
    for f, h in cfg["code_sha256"].items():
        if hashlib.sha256(open(ROOT / f, "rb").read()).hexdigest() != h:
            log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%h %s", "bc4788e..HEAD", "--", f], capture_output=True, text=True).stdout.strip()
            bad.append(f"{f} (commits since FINAL-CONFIG bc4788e: {log[:160] or 'uncommitted change'})")
    return bad


def fmt_rule(ok):
    return "PASS" if ok is True else "FAIL" if ok is False else str(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows-dir", default=str(ROOT / "var/e1")); ap.add_argument("--stats-dir", default=str(ROOT / "var/e1"))
    ap.add_argument("--cost", default=None); ap.add_argument("--out", default=None); ap.add_argument("--partial-test", action="store_true")
    a = ap.parse_args(); rd, sd = Path(a.rows_dir), Path(a.stats_dir); cost_p = a.cost or str(rd / "cost.jsonl")
    if sd.resolve() == (ROOT / "var/e1").resolve() and not (ROOT / "var/e1/pipeline_final.done").exists():
        sys.exit("REFUSED: stats-dir is var/e1 but pipeline_final.done is absent (E1 still running); use --stats-dir /tmp/...")
    sd.mkdir(parents=True, exist_ok=True)

    rows = load_rows(rd); keys = Counter(keyof(r) for r in rows); dups = sum(n - 1 for n in keys.values() if n > 1)
    comp, full = completeness(rows)
    combined = sd / "final-combined.jsonl"
    with open(combined, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    S = {s: run_stats(combined, s, sd / f"final-stats-{s}.json") for s in SETS}
    tabs = {s: ST.table(rows, s) for s in SETS}; T = tabs["final"]; T30 = tabs["strict30"]

    # ---- 5.3 per component ----
    prim = S["final"].get("T3", {}).get("primary", {}); comps = {}
    cost = cost_medians(cost_p)
    for name, X in (("B-A", "B"), ("C-B", "C")):
        if name not in prim:
            comps[name] = None; continue
        v = prim[name]; r = go14(v, v["p_holm"])
        reg = ST.compare(T30, "A", X, 0.95) if X in T30 and "A" in T30 else None   # p_perm = one-sided p(A - X > 0)
        r["5_strict30_no_regression"] = None if reg is None else (-reg["delta_pp"] >= -5 and reg["p_perm"] >= 0.05)
        if cost is None or not cost.get("_valid"):
            r["6_cost"] = "PENDING (no valid uncontended cost.jsonl)"; fb = None
        else:
            mx, ma = cost[X]["median_s"], cost["A"]["median_s"]; ok = mx <= 5 and mx <= 10 * ma; fb = None
            if ok:
                r["6_cost"] = True
            elif AWALL in T and X in T:
                fb = ST.compare(T, X, AWALL, 0.975); other = [w["p_perm"] for k, w in prim.items() if k != name]
                fb["p_holm"] = ST.holm([fb["p_perm"]] + other)[0]; r["6_cost"] = all(go14(fb, fb["p_holm"]).values())
            else:
                r["6_cost"] = False
        vals = list(r.values()); go = False if any(x is False for x in vals) else None if any(not isinstance(x, bool) for x in vals) else True
        comps[name] = {"stats": v, "rules": r, "GO": go, "strict30_A_minus_X": reg, "cost_fallback_vs_Awall": fb}

    # ---- 5.4 promotion ----
    gB = comps.get("B-A") and comps["B-A"]["GO"]; gC = comps.get("C-B") and comps["C-B"]["GO"]
    CA = ST.compare(T, "C", "A", 0.975) if "C" in T and "A" in T else None
    if None in (gB, gC) and not (gB is False and gC is False):
        verdict = "UNDETERMINED (a rule is pending: see table)"
    elif gB and gC:
        verdict = "C promoted (B-A GO, C-B GO)"
    elif gB:
        verdict = "B promoted (B-A GO, C-B NO-GO): decomposition gave no gain"
    elif gC and CA and CA["delta_pp"] >= 10 and CA["ci"][0] > 0:
        verdict = "C promoted (B-A NO-GO, C-B GO, auxiliary C-A meets 1 and 3)"
    else:
        pos = [k for k, c in comps.items() if c and c["stats"]["delta_pp"] and c["stats"]["delta_pp"] > 0]
        verdict = "NO promotion" + (f"; positive but 5.3 not met for {pos}: directional observation only" if pos else "") + " -> section 7 cause analysis"

    if not full:
        verdict = "NOT FINAL — rows incomplete; provisional reading: " + verdict
    # ---- markdown ----
    L = []; P = L.append
    if a.partial_test:
        P("# PARTIAL TEST — not results\n\n> Generated from a copy of incomplete final rows to test the report pipeline. Do not cite any number below.\n")
    P("# RESULTS-E1 (draft, generated by scripts/laws/e1_final_report.py)\n")
    P(f"**Verdict (5.4): {verdict}**\n")
    P(f"Rows: {len(rows)}; duplicate keys: {dups}; complete: {full}. Code sha256 vs FINAL-CONFIG: " + ("unchanged" if not (bad := code_check()) else f"CHANGED {bad}") + "\n")
    P("## Disclosure\n"); [P(f"- {d.format(dups=dups)}") for d in DISCLOSURE]; P("")
    P("## Completeness\n\n| set | tier | arm | rows | expected |\n|---|---|---|---|---|")
    [P(f"| {s} | {t} | {ar} | {n} | {e}{'' if n == e else ' ⚠'} |") for s, t, ar, n, e in comp]
    P("\n## T3 rates per set (combination unit; median_s contended, descriptive only)\n")
    for s in SETS:
        R = S[s].get("T3")
        if not R:
            continue
        P(f"**{s}**\n\n| arm | rate | median s (eval rows) |\n|---|---|---|")
        for ar, v in R["rates"].items():
            P(f"| {ar}{' (contended: lower bound)' if ar in CONTENDED_ARMS else ''} | {v:.4f} | {R['median_s'][ar]} |")
        P("")
    P("## 5.3 GO rules (T3, E1-final)\n\n| component | Δ pp | p perm | p Holm | 97.5% CI | seed Δ pp | 1 | 2 | 3 | 4 | 5 strict30 | 6 cost | GO |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, c in comps.items():
        if not c:
            P(f"| {k} | missing arms | | | | | | | | | | | |"); continue
        v, r = c["stats"], c["rules"]; rv = list(r.values())
        P(f"| {k} | {v['delta_pp']} | {v['p_perm']:.4g} | {v['p_holm']:.4g} | {v['ci']} | {v['seed_deltas_pp']} | " + " | ".join(fmt_rule(x) for x in rv) + f" | {fmt_rule(c['GO'])} |")
    P("\nRule 5 detail (strict30, A − X; one-sided p that X is worse, unadjusted):")
    for k, c in comps.items():
        if c and c["strict30_A_minus_X"]:
            g = c["strict30_A_minus_X"]; P(f"- {k[0]}: A − {k[0]} = {g['delta_pp']} pp, p = {g['p_perm']:.4g}, 95% CI {g['ci']} (n = {g['n_combos']})")
    P("\nRule 6 (cost.jsonl, uncontended re-timing, 20 final combinations × seed 10/0 × A, B, C):")
    if cost is None:
        P("- cost.jsonl absent: PENDING")
    else:
        P(f"- valid: {cost['_valid']}; medians: " + ", ".join(f"{x} {cost[x]['median_s']} s (n {cost[x]['n']}, contended {cost[x]['contended']})" for x in ("A", "B", "C") if x in cost))
        for k, c in comps.items():
            if c and c["cost_fallback_vs_Awall"]:
                fb = c["cost_fallback_vs_Awall"]; P(f"- {k} exceeded the cost limit → {k[0]} − {AWALL}: Δ {fb['delta_pp']} pp, p Holm {fb['p_holm']:.4g}, 97.5% CI {fb['ci']}, seeds {fb['seed_deltas_pp']} (A-wall is contended: its rate is a lower bound, so this comparison favours {k[0]})")
    if CA:
        P(f"\n5.4 row-3 input, C − A at 97.5%: Δ {CA['delta_pp']} pp, CI {CA['ci']}, p {CA['p_perm']:.4g}")
    P("\n## Auxiliary (T3, E1-final; Holm p reported only, not used for promotion)\n\n| comparison | Δ pp | p perm | p Holm (reported only) | 95% CI | seed Δ pp |\n|---|---|---|---|---|---|")
    for k, v in S["final"].get("T3", {}).get("auxiliary", {}).items():
        P(f"| {k} | {v['delta_pp']} | {v['p_perm']:.4g} | {v['p_holm_reported_only']:.4g} | {v['ci']} | {v['seed_deltas_pp']} |")
    P("\nH-X (execution feedback) = B − B-noexec and C − C-noexec only; F all-6 exact 0.17, so these are limited by surrogate quality.\n")
    P("## T1E (neural network alone; same rules 1–4, reported separately from T3)\n")
    for s in ("final", "lapx_final"):
        R = S[s].get("T1E")
        if not R:
            continue
        P(f"**{s}** rates: " + ", ".join(f"{x} {v:.4f}" for x, v in R["rates"].items()))
        for k, v in R["primary"].items():
            P(f"- {k}: Δ {v['delta_pp']} pp, p Holm {v['p_holm']:.4g}, 97.5% CI {v['ci']}, seeds {v['seed_deltas_pp']}, rules 1–4 met: {v['GO_1to4']}")
        P("")
    P("## L-approx (lapx_final; scored separately) — depth of solved searches\n")
    dep = Counter((r["arm"], r.get("depth")) for r in rows if r["set"] == "lapx_final" and not r.get("t1e") and r.get("hit"))
    for ar in EXPECT[("lapx_final", False)]:
        P(f"- {ar}: " + (", ".join(f"depth {d}: {n}" for (x, d), n in sorted(dep.items(), key=str) if x == ar) or "no hits"))
    P("\n## Primary family (e1_stats `report`, T3 final)\n\n```json\n" + json.dumps(prim, indent=1) + "\n```")
    md = "\n".join(L); print(md)
    if a.out:
        Path(a.out).write_text(md + "\n")


if __name__ == "__main__":
    main()
