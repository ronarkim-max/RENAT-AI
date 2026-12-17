"""INT-2 (research/genesis/int2-2026-12-17/PREREG-INT2-draft.md): SOAR's *refinement* operator for laws.
Refinement prompt: target combination + a previous law + its measured combination (per attribute ok / x), -> improved law.
Training pairs by hindsight from EXISTING executed data only (no new simulation):
  traj  consecutive steps of one E1 trajectory (var/e1/data.jsonl, read-only): L1 (achieved a) -> L2 (achieved b)
  edit  two executed E1 laws that differ in exactly one of the 4 fields (scale, f0, f1, out): A (a) -> B (b)
Each related pair with a != b gives two hindsight refinements: "target=b, previous=A(a) -> B" and "target=a, previous=B(b) -> A".
From the target's view the parent is wrong and the child right: SOAR's refinement filter (incorrect parent -> correct child),
with the hindsight label as ground truth. Only combinations in var/int1/data/train_combos.json appear as targets or as
achieved labels; every evaluation set (dev_new, E1 sets.json, exclusions) is asserted absent.
Balance (as SOAR's parent-accuracy bins): per target combination at most CAP pairs, round-robin over the parent's number of
matching attributes (0-2, 3, 4, 5).
  python scripts/laws/int2_data.py export [out_dir=var/int2/data]   -> refine_pairs.jsonl, stats.json
  python scripts/laws/int2_data.py selftest                          -> prompt/parse checks (no simulation)"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import int1_data as D  # noqa: E402  (ser / parse reused)

KEYS = ["pace", "regularity", "memory", "gain", "step", "drift"]
ROOT = Path(__file__).resolve().parents[2]
CAP = 160  # refinement pairs per target combination
FIELDS = ("scale", "f0", "f1", "out")


def target_line(combo):
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(KEYS, combo))


def feedback(prev_combo, target):
    """Measured attributes of the previous law, each marked ok (matches the target) or x (does not)."""
    m = sum(a == b for a, b in zip(prev_combo, target))
    return "measured: " + " ".join(f"{k}={a}({'ok' if a == b else 'x'})" for k, a, b in zip(KEYS, prev_combo, target)) + f" ; {m}/6"


def sample_prompt(combo):
    """Identical to int1_kernel.prompt (the sampling task)."""
    return target_line(combo) + "\nlaw: "


def refine_prompt(target, prev_law, prev_combo):
    return target_line(target) + "\nprevious: " + prev_law + "\n" + feedback(prev_combo, target) + "\nlaw: "


def nmatch(a, b):
    return sum(x == y for x, y in zip(a, b))


def mbin(m):
    return "0-2" if m <= 2 else str(m)


def fields(text):
    return dict(p.split("=", 1) for p in text.split(" ; "))


def collect(train_combos):
    """-> (label: law text -> combo, traj: set of (textA, textB) consecutive-step pairs). Reads var/e1/data.jsonl only."""
    import e1_core as E
    lib = E.Lib(); label = {}; traj = set(); bad = 0
    for line in open(E.OUTDIR / "data.jsonl"):
        row = json.loads(line)
        if row.get("inv") or not row["k"]:
            continue
        laws = E.build_chain(lib, [tuple(s) for s in row["s"]]); txt = [D.ser(L) for L in laws]; ks = [tuple(k) for k in row["k"]]
        if any(k not in train_combos for k in ks):
            bad += 1; continue
        for t, k in zip(txt, ks):
            label.setdefault(t, k)
        for i in range(len(txt) - 1):
            if ks[i] != ks[i + 1] and txt[i] != txt[i + 1]:
                traj.add((txt[i], txt[i + 1]))
    return label, traj, bad


def edit_pairs(label, per_group=6, seed=0):
    """Laws that share 3 of the 4 fields (a one-field edit), with different labels. At most per_group pairs per shared key."""
    r = random.Random(seed); out = set()
    for drop in FIELDS:
        g = defaultdict(list)
        for t in label:
            f = fields(t); g[tuple(f[x] for x in FIELDS if x != drop)].append(t)
        for key in sorted(g):
            ts = sorted(g[key])
            if len(ts) < 2:
                continue
            cand = [(a, b) for i, a in enumerate(ts) for b in ts[i + 1:i + 9] if label[a] != label[b]]
            r.shuffle(cand); out.update(cand[:per_group])
    return out


def build(label, rel, train_combos, cap=CAP, seed=0):
    """Related (A, B, source) -> balanced hindsight refinement pairs (both directions)."""
    r = random.Random(seed); by = defaultdict(lambda: defaultdict(list))
    for a, b, src in rel:
        for p, c in ((a, b), (b, a)):
            tgt, pc = label[c], label[p]
            assert tgt in train_combos and pc in train_combos and tgt != pc
            by[tgt][mbin(nmatch(pc, tgt))].append({"target": list(tgt), "prev": p, "prev_combo": list(pc), "law": c, "src": src})
    pairs = []
    for tgt in sorted(by):
        bins = {k: v[:] for k, v in sorted(by[tgt].items())}
        for v in bins.values():
            v.sort(key=lambda x: (x["prev"], x["law"])); r.shuffle(v)
        got = []
        while len(got) < cap and any(bins.values()):
            for k in list(bins):
                if bins[k] and len(got) < cap:
                    got.append(bins[k].pop())
        pairs += got
    r.shuffle(pairs); return pairs


def export(out_dir=str(ROOT / "var/int2/data"), cap=CAP):
    import e1_core as E
    tc = {tuple(k) for k in json.load(open(ROOT / "var/int1/data/train_combos.json"))}
    S = json.load(open(E.OUTDIR / "sets.json")); held = {tuple(k) for v in S.values() for k in v} | E.exclusions()
    dev = {tuple(k) for k in json.load(open(ROOT / "var/int1/data/dev_new.json"))}
    assert not (tc & held) and not (tc & dev)
    label, traj, bad = collect(tc)
    ed = edit_pairs(label) - traj - {(b, a) for a, b in traj}
    rel = sorted([(a, b, "traj") for a, b in traj] + [(a, b, "edit") for a, b in ed])
    pairs = build(label, rel, tc, cap)
    used = {tuple(p["target"]) for p in pairs} | {tuple(p["prev_combo"]) for p in pairs}
    assert used <= tc and not (used & held) and not (used & dev), "an evaluation combination reached the refinement pairs"
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "refine_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    L = sorted(len(refine_prompt(p["target"], p["prev"], p["prev_combo"])) + len(p["law"]) for p in pairs)
    bins = defaultdict(int); src = defaultdict(int)
    for p in pairs:
        bins[mbin(nmatch(p["prev_combo"], p["target"]))] += 1; src[p["src"]] += 1
    st = {"labelled_laws": len(label), "trajectories_dropped_nontrain": bad, "related_traj": len(traj), "related_edit": len(ed),
          "pairs": len(pairs), "cap_per_target": cap, "targets": len({tuple(p["target"]) for p in pairs}), "by_src": dict(src),
          "by_parent_match_bin": dict(sorted(bins.items())), "chars_prompt_plus_law": {"mean": round(sum(L) / len(L), 1), "p50": L[len(L) // 2], "p95": L[int(.95 * len(L))], "max": L[-1]}}
    st["tokens_est"] = token_lengths(pairs)
    json.dump(st, open(out / "stats.json", "w"), indent=1); print(json.dumps(st, indent=1)); return st


def token_lengths(pairs, n=2000):
    """Token-length ESTIMATE with a local Qwen-family tokenizer (Qwen2.5's own tokenizer is not on this machine)."""
    import glob
    try:
        from transformers import AutoTokenizer
        d = sorted(glob.glob("/mnt/user-data/uploads/renat-models/*/tokenizer.json"))[0]; tok = AutoTokenizer.from_pretrained(str(Path(d).parent))
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    s = random.Random(1).sample(pairs, min(n, len(pairs)))
    P = sorted(len(tok(refine_prompt(p["target"], p["prev"], p["prev_combo"]))["input_ids"]) for p in s)
    Y = sorted(len(tok(p["law"])["input_ids"]) + 1 for p in s); T = sorted(a + b for a, b in zip(P, Y))
    q = lambda v: {"mean": round(sum(v) / len(v), 1), "p95": v[int(.95 * len(v))], "max": v[-1]}  # noqa: E731
    return {"tokenizer": Path(d).parent.name + " (estimate, not Qwen2.5)", "sample": len(s), "prompt": q(P), "law": q(Y), "total": q(T)}


def selftest():
    law = "scale=3 ; f0=(sub (mul 2.01 (tanh (mul 1.08 u))) (mul 0.35 x0)) ; f1=(sub (mul 1.64 (tanh x0)) (mul 1.16 x1)) ; out=(sin (frac x1))"
    D.parse(law)
    t = ("slow", "regular", "medium", "loose", "up", "none"); a = ("moderate", "regular", "short", "loose", "up", "down")
    p = refine_prompt(t, law, a); print(p)
    assert "pace=moderate(x)" in p and "regularity=regular(ok)" in p and "3/6" in p and p.endswith("law: ")
    assert sample_prompt(t) == "target: pace=slow regularity=regular memory=medium gain=loose step=up drift=none\nlaw: "
    lab = {"scale=1 ; f0=a ; f1=b ; out=c": t, "scale=1 ; f0=a ; f1=b ; out=d": a, "scale=2 ; f0=a ; f1=b ; out=d": a}
    assert edit_pairs(lab) == {("scale=1 ; f0=a ; f1=b ; out=c", "scale=1 ; f0=a ; f1=b ; out=d")}
    pr = build(lab, [("scale=1 ; f0=a ; f1=b ; out=c", "scale=1 ; f0=a ; f1=b ; out=d", "edit")], {t, a})
    assert len(pr) == 2 and {tuple(x["target"]) for x in pr} == {t, a}
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(*sys.argv[2:3])
    elif sys.argv[1] == "selftest":
        selftest()
