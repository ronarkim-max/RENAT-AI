"""DIST-T: trim two SFT row files to the same count (smaller N), seed 0, keeping case balance by shuffling then cutting.
python3 scripts/trim_equal.py <a.jsonl> <b.jsonl> <a_out> <b_out>"""
import json
import random
import sys

a, b, ao, bo = sys.argv[1:5]
A = [l for l in open(a, encoding="utf-8") if l.strip()]
B = [l for l in open(b, encoding="utf-8") if l.strip()]
n = min(len(A), len(B))
for rows, out in ((A, ao), (B, bo)):
    r = list(rows)
    random.Random(0).shuffle(r)
    open(out, "w", encoding="utf-8").writelines(r[:n])
print(json.dumps({"a": len(A), "b": len(B), "n": n}))
