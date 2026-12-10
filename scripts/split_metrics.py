"""Split a planner's score into (a) validity rate and (b) quality of the valid plans (score and components given
valid), so that 'more plans compile' and 'plans are better' are never conflated.
  python scripts/split_metrics.py LABEL=file1.json[,file2.json...] ...   (bench reports or rft-eval reports)"""
import json
import sys
from pathlib import Path

import numpy as np


def rows_of(path):
    d = json.loads(Path(path).read_text("utf-8-sig"))
    if "rows" in d:
        return d["rows"]
    return d["heldout"]["rows"]


def split(rows):
    v = [r for r in rows if r.get("valid")]
    comp = {k: round(float(np.mean([r.get(k, 0) or 0 for r in v])), 4) if v else None
            for k in ("structure", "media", "causal", "property")}
    return {"n": len(rows), "valid": len(v), "valid_rate": round(len(v) / len(rows), 4),
            "score_all": round(float(np.mean([r.get("score") or 0 for r in rows])), 4),
            "score_given_valid": round(float(np.mean([r["score"] for r in v])), 4) if v else None,
            "components_given_valid": comp}


if __name__ == "__main__":
    out = {}
    for arg in sys.argv[1:]:
        label, files = arg.split("=", 1)
        rows = [r for f in files.split(",") for r in rows_of(f)]
        out[label] = split(rows)
    print(json.dumps(out, indent=1, ensure_ascii=False))
