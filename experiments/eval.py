"""Evaluate a condition on a bench split. Resumable: appends one JSON line per
case and skips cases already in the output file.

  B0  base model, cards in context, zero-shot
  B1  base model, cards + 2 fixed train examples (few-shot)
  R   base + RENAT LoRA adapter, cards, zero-shot
  RN  base + RENAT LoRA adapter, no cards (does knowledge live in the weights?)
  B1S search before train: B1 prompt, 4 samples, the simulator keeps the first sample
      whose own requested regime actually holds (it never sees the gold answer)
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat.bench import build_splits, parse_plan, score  # noqa: E402
from renat.model import HFBackend  # noqa: E402
from renat.prompt import PROMPT_VERSION, messages  # noqa: E402

def self_consistent(text, case):
    """Verifier available at inference time: does the plan's own requested regime hold in simulation?"""
    from renat.principles import CARDS, simulate
    p = parse_plan(text)
    if not p or p.get("principle") not in CARDS or not isinstance(p.get("params"), dict):
        return False
    try:
        return simulate(p["principle"], p["params"], case["cond"], case["duration"])[0] == p.get("regime")
    except Exception:
        return False


SHOT_IDS = ("t001-kuramoto-base", "t003-sir-correction")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["B0", "B1", "R", "RN", "B1S"])
    ap.add_argument("--split", default="locked")
    ap.add_argument("--base", default="/home/claude/models/Qwen3-0.6B")
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--half", action="store_true", help="every other family (balanced half, fixed before results)")
    ap.add_argument("--budget-s", type=float, default=1e9, help="stop cleanly after this many seconds")
    a = ap.parse_args()

    sp = build_splits()
    cases = sp[a.split][: a.limit]
    if a.half:
        fams = sorted({c["family_id"] for c in cases})
        keep = set(fams[::2])
        cases = [c for c in cases if c["family_id"] in keep]
    shots = [c for c in sp["train"] if c["case_id"] in SHOT_IDS] if a.cond in ("B1", "B1S") else []
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["case_id"] for l in open(a.out, encoding="utf-8")}
    todo = [c for c in cases if c["case_id"] not in done]
    print(f"{a.cond} {a.split}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    be = HFBackend(a.base, a.adapter if a.cond in ("R", "RN") else None, threads=os.cpu_count())
    t_start = time.time()
    todo.sort(key=lambda c: len(c["brief"]))
    with open(a.out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            if time.time() - t_start > a.budget_s:
                print("budget reached, stopping (resume later)", flush=True)
                break
            chunk = todo[i: i + a.batch]
            msgs = [messages(c, with_cards=(a.cond != "RN"), shots=shots) for c in chunk]
            if a.cond == "B1S":
                outs, walls = [], 0.0
                for c, m in zip(chunk, msgs):
                    cands, mt = be.sample(m, n=4, max_new_tokens=a.max_new, seed=int(hashlib.sha1(c["case_id"].encode()).hexdigest()[:6], 16))
                    walls += mt["wall_s"]
                    outs.append(next((o for o in cands if self_consistent(o, c)), cands[0]))
                meta = {"wall_s": walls}
            else:
                outs, meta = be.chat(msgs, max_new_tokens=a.max_new)
            for c, o in zip(chunk, outs):
                s = score(c, parse_plan(o))
                rec = {"case_id": c["case_id"], "family_id": c["family_id"], "variant": c["variant"],
                       "principle": c["gold"]["principle"], "cond": a.cond, "output": o, "score": s,
                       "wall_s_batch": meta["wall_s"], "batch": len(chunk), "prompt_version": PROMPT_VERSION,
                       "model": be.identity(), "host": platform.node(), "torch_threads": os.cpu_count()}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {i + len(chunk)}/{len(todo)} {meta['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
