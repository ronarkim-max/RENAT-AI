"""Summarize Creative Bench V2 runs by condition: validity, failure classes, quality among valid plans, cost.
    python scripts/bv2_conditions.py RUN.json [RUN.json ...]   (reports written by `genesis bench --out`)"""
import collections
import json
import sys


def classify(err: str) -> str:
    if not err:
        return "none"
    if "not JSON" in err:
        return "json_syntax"
    if "duplicate id" in err:
        return "bad_or_duplicate_id"
    if "route source" in err or "route target" in err:
        return "unknown_route_endpoint"
    if err.startswith("KeyError") or "KeyError" in err:
        return "unconnected_law_input(KeyError)"
    if "unconnected" in err:
        return "unconnected_media_input"
    return "other:" + err[:40]


def summarize(path: str) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    rows = d["rows"]
    n = len(rows)
    valid = [r for r in rows if r["valid"]]
    classes = collections.Counter(classify(r.get("error") or "") for r in rows if not r["valid"])
    rep = d.get("backend", {}).get("repair_log", [])
    return {"file": path.split("/")[-1], "conditions": d.get("conditions"), "score": d["summary"]["score"],
            "valid_rate": round(len(valid) / n, 3), "score_given_valid": round(sum(r["score"] for r in valid) / len(valid), 3) if valid else None,
            "components": d["summary"]["components"], "invalid_classes": dict(classes),
            "repairs_used": sum(max(0, x["attempts"] - 1) for x in rep) if rep else None,
            "wall_s": d.get("wall_s"), "tokens": d.get("backend", {}).get("usage")}


if __name__ == "__main__":
    out = [summarize(p) for p in sys.argv[1:]]
    print(json.dumps(out, indent=1, ensure_ascii=False))
