"""Mix SFT row files into one shuffled training file (deterministic). Used for T1e (curriculum + self-distillation replay).
  python scripts/mix_rows.py --seed 0 --out OUT.jsonl IN1.jsonl IN2.jsonl ..."""
import argparse
import hashlib
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("inputs", nargs="+")
a = ap.parse_args()
rows, counts = [], {}
for f in a.inputs:
    with open(f, encoding="utf-8-sig") as fh:
        rs = [json.loads(x) for x in fh if x.strip()]
    counts[f] = len(rs)
    rows += rs
random.Random(a.seed).shuffle(rows)
with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"rows": len(rows), "inputs": counts, "sha256": hashlib.sha256(open(a.out, "rb").read()).hexdigest()}))
