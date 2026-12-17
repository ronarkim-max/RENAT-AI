"""E1 driver.
  trainF                                    shared surrogate F (once, frozen)
  train <arm A0|A|B|C> <seed> <tag>         arm models -> var/e1/models/<tag>/<arm>-s<seed>.pt
  eval <set> <arms,> <tag> <tseeds,> <nsearch> <out.jsonl>   T3 (and noexec/shuf/oracle variants), one row per run
  t1e <set> <arms,> <tag> <tseeds,> <nsearch> <out.jsonl>    T1E (0 sims to build K=10, then scored)
Sets: dev_new, unseen8, strict30, final, lapx_dev, lapx_final (final/lapx_final only when E1-final is opened)."""
import json
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch

import e1_core as E
import e1_models as Mm
import e1_search as S
import inv4 as I4

MD = E.OUTDIR / "models"


def wishes(name):
    if name in ("dev_new", "final", "lapx_dev", "lapx_final"):
        if name in ("final", "lapx_final") and not (E.OUTDIR / "FINAL-OPENED").exists():
            raise SystemExit("E1-final is sealed: create var/e1/FINAL-OPENED only at step 7 after the final config commit")
        return [tuple(k) for k in json.load(open(E.OUTDIR / "sets.json"))[name]]
    if name == "dev_sub":  # dev iterations 1-2: fixed 24-combination subset of dev_new (LOG-E1 step 1)
        import hashlib
        D = [tuple(k) for k in json.load(open(E.OUTDIR / "sets.json"))["dev_new"]]
        return sorted(D, key=lambda k: hashlib.sha256("|".join(k).encode()).hexdigest())[:24]
    if name == "unseen8":
        return [tuple(k) for k in json.load(open(E.ROOT / "var/inv4/sets7.json"))["test"]]
    if name == "strict30":
        return [E.key(r["want"]) for r in json.load(open(E.ROOT / I4.BENCH))["rows"]]
    raise SystemExit(name)


def trainF():
    lib = E.Lib(); rows = Mm.load_rows(); net, N, rep = Mm.train_F(lib, rows); MD.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), MD / "F.pt"); pickle.dump(N, open(MD / "F-norm.pkl", "wb")); (MD / "F-report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep))


def loadF():
    net = Mm.Surrogate(); net.load_state_dict(torch.load(MD / "F.pt")); return Mm.FTool(net, pickle.load(open(MD / "F-norm.pkl", "rb")))


def train(arm, seed, tag, epochs=6):
    lib = E.Lib(); rows = Mm.load_rows(); d = MD / tag; d.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if arm in ("A0", "A"):
        M, rep = S.train_A(lib, rows, 1 if arm == "A0" else 2, seed, epochs)
        pickle.dump({"net_sd": M["net"].state_dict(), "rr": M["rr"], "N": M["N"]}, open(d / f"{arm}-s{seed}.pkl", "wb"))
    else:
        N = Mm.desc_norm(lib); R = Mm.step_rows(rows, N); net, rep = Mm.train_step(lib, R, "w" if arm == "B" else "d", seed, epochs)
        M = {"S": net, "N": N}
        if arm == "C":
            G, rg = Mm.train_G(R, seed, epochs); M["G"] = G; rep = {"S": rep, "G": rg, "params": rep["params"] + rg["params"]}
        pickle.dump(M, open(d / f"{arm}-s{seed}.pkl", "wb"))
    rep["wall_s"] = round(time.time() - t0); (d / f"{arm}-s{seed}.json").write_text(json.dumps(rep)); print(arm, seed, json.dumps(rep))


def load(tag, arm, seed, lib):
    M = pickle.load(open(MD / tag / f"{arm}-s{seed}.pkl", "rb"))
    if "net_sd" in M:
        net = I4.make_net(lib.n); net.load_state_dict(M["net_sd"]); net.eval(); M["net"] = net; M["D"] = torch.tensor(M["N"](lib.P.desc))
    if "S" in M:
        M["S"].eval(); M["Ch"] = M["S"].choices(torch.tensor(M["N"](lib.P.desc))).detach()
    return M


def oracle_traj(lib, combos):
    """C-oracle (dev only): a known solution chain from the probes -> its measured intermediate descriptors."""
    want = set(combos); out = {}
    for line in open(E.OUTDIR / "probe.jsonl"):
        r = json.loads(line); k = tuple(r["k"])
        if k in want and k not in out:
            Ls = E.build_chain(lib, [tuple(x) for x in r["s"]]); ds = [E.execute(L)[1] for L in Ls]
            if all(x is not None for x in ds):
                out[k] = ds
    return out


def mutation_wall(lib, want, rng, wall):
    """mutation-wall reference: RENAT's mutation search from the 8 nearest memory laws, same wall clock (no sim cap)."""
    from genesis import invent, law_task
    laws, cats = E.C.memory_laws(I4.MEM); near = sorted(range(len(cats)), key=lambda i: -E.C.match(want, cats[i])); pool = [laws[i] for i in near[:8]]
    saved = list(invent.GEN_OPS1); invent.GEN_OPS1[:] = law_task.ops_for(3); t0 = time.time(); sims = 0
    try:
        while time.time() - t0 < wall:
            cand = invent.mutate(rng.choice(pool), rng)
            if int(cand["n"]) != 2:
                continue
            sims += 1; r = invent.evaluate(cand)
            if r is None:
                continue
            pool.append(cand)
            if E.C.match(want, law_task.categories(r["desc"])) == 1.0:
                return {"hit": True, "sims": sims, "s": time.time() - t0}
    finally:
        invent.GEN_OPS1[:] = saved
    return {"hit": False, "sims": sims, "s": time.time() - t0}


def run_one(arm, M, lib, want, rng, F, other):
    if arm.startswith("mutation-wall"):
        return mutation_wall(lib, want, rng, float(arm.split(":")[1]))
    if arm.startswith("A-wall"):
        return S.arm_A(M, lib, want, rng, grow=True, wall=float(arm.split(":")[1]))
    if arm in ("A0", "A"):
        return S.arm_A(M, lib, want, rng, grow=arm != "A0", wall=other.get("wall"))
    base = arm.split("-")[0]
    if arm.endswith("noexec"):
        return S.arm_BC(base, M, lib, want, rng, execute=False, Ftool=F)
    if arm == "C-shuf":
        return S.arm_BC("C", M, lib, want, rng, shuf_w=other["shuf"])
    if arm == "C-oracle":
        return S.arm_BC("C", M, lib, want, rng, oracle=other.get("oracle"))
    return S.arm_BC(base, M, lib, want, rng)


def evaluate(setname, arms, tag, tseeds, nsearch, out, t1e=False):
    torch.set_num_threads(1)  # inference is tiny; 2+ threads oversubscribe the 2 cores (10-30x slower measured 12-17)
    lib = E.Lib(); W = wishes(setname); F = loadF(); orc = oracle_traj(lib, W) if "C-oracle" in arms else {}
    done = set()  # resume after an interrupted run: each run has its own seeded rng, so skipping finished keys gives identical rows
    if Path(out).exists():
        for line in open(out):
            try:
                d = json.loads(line); done.add((d["set"], d["arm"], d["tseed"], tuple(d["combo"]), d["sseed"], d["t1e"]))
            except Exception:
                pass
    with open(out, "a") as f:
        for ts in tseeds:
            cache = {}
            for arm in arms:
                base = {"B-noexec": "B", "C-noexec": "C", "C-shuf": "C", "C-oracle": "C"}.get(arm, "A" if arm.startswith("A-wall") else arm)
                if base not in cache and not arm.startswith("mutation-wall"):
                    cache[base] = load(tag, base, ts, lib)
                M = cache.get(base)
                for ci, k in enumerate(W):
                    want = dict(zip(E.KEYS, k)); other = {"shuf": dict(zip(E.KEYS, W[(ci + 1) % len(W)])), "oracle": orc.get(k)}
                    for ss in range(nsearch):
                        if (setname, arm, ts, tuple(k), ss, t1e) in done:
                            continue
                        rng = random.Random(7919 * ss + 104729 * ci + 13 * ts)
                        if t1e:
                            o = S.arm_A(M, lib, want, rng, grow=base == "A", Ftool=F, t1e_k=10) if base in ("A0", "A") else S.arm_BC(base, M, lib, want, rng, Ftool=F, t1e_k=10)
                        else:
                            o = run_one(arm, M, lib, want, rng, F, other)
                        f.write(json.dumps({"set": setname, "arm": arm, "tseed": ts, "combo": list(k), "sseed": ss, "t1e": t1e, **{x: (round(y, 3) if isinstance(y, float) else y) for x, y in o.items()}}) + "\n"); f.flush()
                print(setname, ts, arm, flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "trainF":
        trainF()
    elif a[1] == "train":
        train(a[2], int(a[3]), a[4], int(__import__("os").environ.get("E1_EPOCHS", "6")))
    elif a[1] in ("eval", "t1e"):
        evaluate(a[2], a[3].split(","), a[4], [int(x) for x in a[5].split(",")], int(a[6]), a[7], t1e=a[1] == "t1e")
