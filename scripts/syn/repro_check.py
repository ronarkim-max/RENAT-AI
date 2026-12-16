"""Does each arm's logged program reproduce its reported distance when rendered fresh?
SYN-3 found that syn2.Compiled.program() wrote back unclamped slider values (fixed 12-16 ~14:20), so earlier logs may not reproduce.
  python scripts/syn/repro_check.py <targets.jsonl> <result.json>[,<result.json>...] <out.json> [arms]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.append("/usr/local/lib/python3.13/site-packages")
import search as S  # noqa: E402

T = {json.loads(l)["i"]: json.loads(l) for l in open(sys.argv[1])}
rows = [r for f in sys.argv[2].split(",") for r in json.load(open(f))["items"]]
arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["RC", "RCS", "retr8", "evoT"]
R = S.Renderer(); out = []
for r in rows:
    t = T[r["i"]]; tgt = R(S.tuple_(t["expr"]), t["width"]); o = {"i": r["i"]}
    for a in arms:
        if a + "_prog" in r:
            e, w = r[a + "_prog"]; o[a] = [r[a], round(S.mss(tgt, R(S.tuple_(e), w)), 4)]
    out.append(o)
json.dump(out, open(sys.argv[3], "w"))
for a in arms:
    pr = [o[a] for o in out if a in o]
    bad = [p for p in pr if abs(p[0] - p[1]) > 0.01 * max(p[0], 0.05)]
    print(a, "n", len(pr), "not reproduced", len(bad), "median reported", sorted(p[0] for p in pr)[len(pr) // 2], "median fresh", sorted(p[1] for p in pr)[len(pr) // 2])
