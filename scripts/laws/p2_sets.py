"""P2 sealed sets (research/genesis/p2-2026-12-18/SEALED-SETS.md): S_new, S_inv (explore / sealed halves), reachable
controls. Deterministic rule, new salt; writes the set content ONLY to var/p2/sealed/ (not committed) and prints
counts + sha256. Never prints the combinations themselves.

  nice -n 19 python scripts/laws/p2_sets.py seal            # once; refuses to overwrite an existing sealed file
  nice -n 19 python scripts/laws/p2_sets.py verify          # recompute from the same inputs, compare sha256 (no output of content)
  python scripts/laws/p2_sets.py power <out.json>           # power simulation used for the sample-size argument (no set content)

Archive (what "reachable" means here) = every category combination observed in
  var/e1/probe.jsonl (600k sims, depth 1-3), var/e1/data.jsonl (E1 training trajectories, every step),
  the 1,061 memory laws (t3v3-train), INT-1 pairs / train_combos, INT-2 refine pairs (targets and prev combos).
Excluded from every P2 set: memory combos, E1 exclusions (strict30 + locked T3v3 49 + unseen-8 + INV-7 practice 17),
law_task.is_eval_combo (25%), E1 sets.json (dev_new, final, lapx_dev, lapx_final), INT training combos.
"""
import collections
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_core as E  # noqa: E402

SALT = "P2-2026-12-18-SEAL"
ROOT = E.ROOT
SEALED = ROOT / "var/p2/sealed/p2-sets.json"
VALS = {"pace": ["fast", "moderate", "slow"], "regularity": ["irregular", "regular", "somewhat"], "memory": ["long", "medium", "short"],
        "gain": ["down", "loose", "up"], "step": ["down", "flat", "up"], "drift": ["down", "none", "up"]}


def h(k, salt=SALT):
    return hashlib.sha256((salt + "|" + "|".join(k)).encode()).hexdigest()


def u01(k, tag):
    return int(h(k, SALT + "/" + tag)[:8], 16) / 2 ** 32


def inputs():
    lib = E.Lib(); ex = E.exclusions()
    probe = collections.Counter()
    for line in open(ROOT / "var/e1/probe.jsonl"):
        probe[tuple(json.loads(line)["k"])] += 1
    data = collections.Counter()
    for line in open(ROOT / "var/e1/data.jsonl"):
        for k in json.loads(line)["k"]:
            data[tuple(k)] += 1
    train = set()
    for line in open(ROOT / "var/int1/data/pairs.jsonl"):
        train.add(tuple(json.loads(line)["combo"]))
    train |= {tuple(k) for k in json.load(open(ROOT / "var/int1/data/train_combos.json"))}
    for line in open(ROOT / "var/int2/data/refine_pairs.jsonl"):
        r = json.loads(line)
        for f in ("target", "prev_combo"):
            if r.get(f):
                train.add(tuple(r[f]))
    sets = json.load(open(ROOT / "var/e1/sets.json")); used = {tuple(k) for v in sets.values() for k in v}
    return lib, ex, probe, data, train, used


def build():
    lib, ex, probe, data, train, used = inputs()
    allk = list(itertools.product(*[VALS[x] for x in E.KEYS]))
    reach_any = lambda k: probe[k] > 0 or data[k] > 0 or k in lib.mem_keys or k in train  # noqa: E731
    elig_new, elig_inv, audit = [], [], collections.Counter()
    for k in allk:
        cats = dict(zip(E.KEYS, k))
        if k in lib.mem_keys:
            audit["memory"] += 1; continue
        if E.is_excluded(cats, ex):
            audit["excluded(E1 exclusions or is_eval_combo)"] += 1; continue
        if k in used:
            audit["E1 sets (dev_new/final/lapx)"] += 1; continue
        if k in train or data[k] > 0:
            audit["training combos (E1 data / INT pairs)"] += 1; continue
        if probe[k] > 0:
            elig_new.append(k); audit["eligible S_new (probe-reachable, untrained)"] += 1
        else:
            elig_inv.append(k); audit["eligible S_inv (unreached in probe+data+train)"] += 1
    # witness check for S_new (a once-observed combination must reproduce): rebuild from the probe program, re-execute
    wit = {}
    for line in open(ROOT / "var/e1/probe.jsonl"):
        r = json.loads(line); k = tuple(r["k"])
        if k in set(elig_new) and k not in wit:
            wit[k] = r["s"]
    s_new, dropped = [], 0
    for k in sorted(elig_new, key=h):
        L = E.build_chain(lib, [tuple(x) for x in wit[k]])[-1]; st, d = E.execute(L)
        if d is not None and E.key(E.law_task.categories(d)) == k:
            s_new.append(k)
        else:
            dropped += 1
    inv_sorted = sorted(elig_inv, key=h)
    s_inv_sealed = [k for k in inv_sorted if u01(k, "inv-split") < 0.5]
    s_inv_explore = [k for k in inv_sorted if u01(k, "inv-split") >= 0.5]
    # reachable controls: for each S_inv target, the Hamming-1 neighbours in dev_new u final (archive-reachable by
    # construction of E1 seal()); one per target, the neighbour with the smallest salted hash. Descriptive only.
    sets = json.load(open(ROOT / "var/e1/sets.json")); pool = {tuple(k) for n in ("dev_new", "final") for k in sets[n]}

    def ctrl(k):
        nb = [k[:i] + (v,) + k[i + 1:] for i, key in enumerate(E.KEYS) for v in VALS[key] if v != k[i]]
        nb = [x for x in nb if x in pool]
        return min(nb, key=lambda x: h(x, SALT + "/ctrl")) if nb else None
    controls = {part: {"|".join(k): (None if ctrl(k) is None else list(ctrl(k))) for k in v}
                for part, v in (("S_inv_sealed", s_inv_sealed), ("S_inv_explore", s_inv_explore))}
    out = {"rule": "P2-SEALED-SETS v1 (SEALED-SETS.md)", "salt": SALT,
           "S_new": [list(k) for k in s_new], "S_inv_sealed": [list(k) for k in s_inv_sealed],
           "S_inv_explore": [list(k) for k in s_inv_explore], "controls": controls}
    summ = {"combos_total": len(allk), "audit": dict(audit), "S_new": len(s_new), "S_new_dropped_witness_fail": dropped,
            "S_inv_sealed": len(s_inv_sealed), "S_inv_explore": len(s_inv_explore),
            "controls_with_neighbour": {p: sum(v is not None for v in c.values()) for p, c in controls.items()},
            "controls_distinct": {p: len({tuple(v) for v in c.values() if v}) for p, c in controls.items()},
            "witness_sims": len(elig_new)}
    return out, summ


def digest(obj):
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return blob, hashlib.sha256(blob.encode()).hexdigest()


def seal():
    if SEALED.exists():
        sys.exit(f"refusing to overwrite {SEALED} (sealed once)")
    out, summ = build(); blob, sha = digest(out)
    SEALED.parent.mkdir(parents=True, exist_ok=True); os.chmod(SEALED.parent, 0o700)
    SEALED.write_text(blob); os.chmod(SEALED, 0o400)
    parts = {p: digest(out[p])[1] for p in ("S_new", "S_inv_sealed", "S_inv_explore", "controls")}
    rep = {**summ, "file": str(SEALED.relative_to(ROOT)), "file_sha256": sha, "part_sha256": parts}
    (ROOT / "var/p2/sets-summary.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


def verify():
    out, _ = build(); _, sha = digest(out)
    have = hashlib.sha256(SEALED.read_bytes()).hexdigest()
    print(json.dumps({"recomputed_sha256": sha, "file_sha256": have, "match": sha == have}))


# ---------------- power (no set content needed) ----------------
def power(out_path, sims=4000, seed=0):
    """Sample-size argument. Unit = target; 3 search seeds per target; one-sided paired sign-flip test at alpha 0.05.
    (1) S_new: base per-target hit rate of the best control ~ Beta fitted to E1-A dev_new RARE stratum (<10 probe obs;
        S_new targets are probe-once) -> rate on 3 seeds; effect +delta. Power vs n and delta.
    (2) S_inv: control reach ~ 0 (unreached in 1.0M sims); test arm reaches target-seed with prob q; outcome = reached in
        >= 1 of 3 seeds; exact one-sided sign test on discordant targets (arm-only vs control-only). Power vs n and q."""
    from math import comb
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    rows = [json.loads(l) for l in open(ROOT / "var/e1/dev3-eval.jsonl")]
    probe = collections.Counter()
    for line in open(ROOT / "var/e1/probe.jsonl"):
        probe[tuple(json.loads(line)["k"])] += 1
    per = collections.defaultdict(list)
    for r in rows:
        if r["set"] == "dev_new" and r["arm"] == "A":
            per[tuple(r["combo"])].append(float(r["hit"] in (True, "True")))
    rare = np.array([np.mean(v) for k, v in per.items() if probe[k] < 10])
    m, v = rare.mean(), rare.var() + 1e-4; kk = max(0.5, m * (1 - m) / v - 1); al, be = max(0.05, m * kk), max(0.05, (1 - m) * kk)
    rng = np.random.default_rng(seed)

    def signflip_p(d, n_perm=2000):
        obs = d.mean(); null = (rng.choice([1.0, -1.0], (n_perm, len(d))) * d).mean(1); return float((null >= obs - 1e-12).mean())
    res_new = {}
    for n in (18, 30, 48, 105):
        for delta in (0.10, 0.20, 0.30, 0.40):
            det = 0
            for _ in range(sims // 4):
                base = rng.beta(al, be, n); xa = rng.binomial(3, base) / 3; xb = rng.binomial(3, np.clip(base + delta, 0, 1)) / 3
                det += signflip_p(xb - xa) < 0.05
            res_new[f"n={n},delta={delta}"] = round(det / (sims // 4), 3)

    def sign_p(nplus, nminus):
        t = nplus + nminus
        return 1.0 if t == 0 else sum(comb(t, i) for i in range(nplus, t + 1)) / 2 ** t
    res_inv = {}
    for n in (40, 79, 80, 159):
        for q in (0.02, 0.05, 0.10, 0.20):
            det = 0
            for _ in range(sims):
                arm = rng.random((n, 3)) < q; ctl = rng.random((n, 3)) < 0.005
                a, c = arm.any(1), ctl.any(1); det += sign_p(int((a & ~c).sum()), int((c & ~a).sum())) < 0.05
            res_inv[f"n={n},q={q}"] = round(det / sims, 3)
    out = {"S_new": {"base_beta_from_E1A_dev_new_rare": [round(al, 3), round(be, 3)], "base_mean": round(float(m), 4), "n_rare_targets": int(len(rare)),
                     "power_signflip_3seeds": res_new},
           "S_inv": {"control_reach_per_seed": 0.005, "power_exact_sign_test_reached_ge1_of_3": res_inv},
           "alpha": 0.05, "sims": sims, "seed": seed}
    Path(out_path).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "power":
        power(sys.argv[2])
    else:
        {"seal": seal, "verify": verify}[sys.argv[1]]()
