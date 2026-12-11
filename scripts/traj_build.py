"""Build execution-experience episodes from the T3 model's own proposals (training-split prompts never trained on),
record them in the append-only Experience registry, and derive three training sets over the SAME episodes:
  S1 final-answer SFT     : task -> final verified law
  S2 trajectory SFT       : task -> [first attempt, masked] -> observation -> verified step -> observation -> ... (loss on every verified step)
  S3 failure->repair SFT  : task -> [first attempt, masked] -> observation -> final verified law (loss on the repair only)
The loss-bearing assistant tokens are equalised across the three sets (S1/S3 use more episodes to match S2).
Eval targets (t3-law-eval-targets) are never used."""
import json
import random
import sys
from pathlib import Path

from genesis import invent, law_task, repair
from genesis.experience import ExperienceRegistry

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
T3 = Path("research/genesis/fc/t3-law-2026-12-11")
prom = {}
for line in open(T3 / "t3-untrained-train-split.jsonl", encoding="utf-8"):
    r = json.loads(line)
    L = json.loads(r["messages"][2]["content"])
    prom[r["messages"][1]["content"]] = {"law": L, "combo": r["provenance"]["combo"]}
evc = {json.loads(x)["combo"] for x in open(T3 / "t3-law-eval-targets.jsonl", encoding="utf-8")}
assert not ({v["combo"] for v in prom.values()} & evc), "training prompts must not share combos with eval targets"
reg = ExperienceRegistry(OUT / "experience.jsonl")
done = {r["id"] for r in reg.records()}
rng = random.Random(0)
eps, skipped = [], {"unparsed": 0, "grammar": 0}
for k, line in enumerate(open(T3 / "eval" / "proposals-t3.jsonl", encoding="utf-8")):
    row = json.loads(line)
    a = row["answer"].strip().strip("`")
    a = a[4:] if a.startswith("json") else a
    i, j = a.find("{"), a.rfind("}")
    try:
        L = json.loads(a[i:j + 1])
    except Exception:  # noqa: BLE001
        skipped["unparsed"] += 1
        continue
    if law_task.check_grammar(L):
        skipped["grammar"] += 1
        continue
    L = {"n": int(L["n"]), "f": [law_task._tup(f) for f in L["f"]], "out": law_task._tup(L["out"]), "scale": float(L["scale"])}
    tgt = prom[row["prompt"]]
    tl = tgt["law"]
    tl = {"n": tl["n"], "f": [law_task._tup(f) for f in tl["f"]], "out": law_task._tup(tl["out"]), "scale": float(tl["scale"])}
    td = invent.diagnose(tl)["desc"]
    ep = repair.repair_episode(L, td, random.Random(1000 + k))
    ep.update({"id": f"t3-ep-{k:04d}", "prompt": row["prompt"], "combo": tgt["combo"]})
    eps.append(ep)
    if ep["id"] not in done and ep["solved"]:
        reg.append({"id": ep["id"], "kind": "revision", "origin": "simulation", "task": "law-invention repair",
                    "family": tgt["combo"], "split": "train",
                    "rights": {"license": "self-generated", "consent": True, "uses": ["train", "analysis"]},
                    "verification": {"status": "passed", "verifier": "genesis.invent.diagnose (oracle v2, depth/grammar v2)"},
                    "summary": f"{ep['initial_stage']} -> accepted in {len(ep['steps']) - 1} verified step(s); match {ep['final_match']}",
                    "steps": [{"law": repair.law_json(s["law"]), "stage": s["stage"], "observation": s["observation"],
                               **({"edit": s["edit"]} if "edit" in s else {})} for s in ep["steps"]],
                    "context_origin": {"first_attempt": "model_output (T3 adapter, temperature 0.8): context only, never a loss target"}})
print(json.dumps({"episodes": len(eps), "skipped": skipped, "solved": sum(e["solved"] for e in eps),
                  "multi_step": sum(len(e["steps"]) > 2 for e in eps)}))
man = reg.training_manifest()
recs = [r for r in reg.records() if r["hash"] in set(man["records"])]
SYS = law_task.SYSTEM


def s1(r):
    return {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": next(e["prompt"] for e in eps if e["id"] == r["id"])},
                         {"role": "assistant", "content": r["steps"][-1]["law"]}], "provenance": {"experience": r["hash"], "curator": "environment-repair", "arm": "S1"}}


def traj(r, all_steps):
    p = next(e["prompt"] for e in eps if e["id"] == r["id"])
    st = r["steps"]
    ms = [{"role": "system", "content": SYS}, {"role": "user", "content": p}, {"role": "assistant", "content": st[0]["law"], "loss": False}]
    seq = st[1:] if all_steps else [st[-1]]
    prev = st[0]
    for s in seq:
        ms.append({"role": "user", "content": "Execution result. " + prev["observation"]})
        ms.append({"role": "assistant", "content": s["law"], "loss": True})
        prev = s
    return {"messages": ms, "provenance": {"experience": r["hash"], "curator": "environment-repair", "arm": "S2" if all_steps else "S3"}}


def loss_chars(row):
    ms = row["messages"]
    return sum(len(m["content"]) for i, m in enumerate(ms) if m["role"] == "assistant" and m.get("loss", i == len(ms) - 1))


recs = [r for r in recs if len(r["steps"]) >= 2]  # an initial attempt and at least one verified repair
rng.shuffle(recs)
recs = recs[:int(sys.argv[2])] if len(sys.argv) > 2 else recs  # compute cap on the 6 GB PC (~2.6 h per arm)
S2 = [traj(r, True) for r in recs]
budget = sum(map(loss_chars, S2))
out = {"S2": S2}
for name, f in (("S1", s1), ("S3", lambda r: traj(r, False))):
    rows, tot = [], 0
    pool = recs * 3  # cycle episodes (more epochs over the same episodes) until the loss budget is matched
    for r in pool:
        if tot >= budget:
            break
        x = f(r)
        rows.append(x)
        tot += loss_chars(x)
    out[name] = rows
for name, rows in out.items():
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
print(json.dumps({k: {"rows": len(v), "loss_chars": sum(map(loss_chars, v))} for k, v in out.items()} | {"manifest": man["manifest_hash"][:16], "excluded": man["excluded"]}))
