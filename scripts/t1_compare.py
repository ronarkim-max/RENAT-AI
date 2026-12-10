"""FC-02 T1 pre-registered comparison: candidate (base+LoRA) vs base on locked Bench V2 (paired family-cluster
bootstrap, bench.cluster_bootstrap), held-out dev families and the general forgetting probe.
  python scripts/t1_compare.py --base-bench B.json --cand-bench C.json [--base-eval E0.json --cand-eval E1.json]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from genesis import bench  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bench", nargs="+", required=True)
    ap.add_argument("--cand-bench", nargs="+", required=True)
    ap.add_argument("--base-eval")
    ap.add_argument("--cand-eval")
    a = ap.parse_args()
    out = {"bench": []}
    for b, c in zip(a.base_bench, a.cand_bench):
        B, C = json.loads(Path(b).read_text("utf-8-sig")), json.loads(Path(c).read_text("utf-8-sig"))
        assert B["grader_sha256"] == C["grader_sha256"]
        cb = bench.cluster_bootstrap(C["rows"], B["rows"])
        verdict = "improved" if cb["ci95"][0] > 0 else ("worse" if cb["ci95"][1] < 0 else "not shown")
        out["bench"].append({"base": b, "cand": c, "base_score": B["summary"]["score"], "cand_score": C["summary"]["score"],
                             "base_valid": B["summary"]["valid_rate"], "cand_valid": C["summary"]["valid_rate"],
                             "delta": round(cb["delta"], 4), "ci95": [round(x, 4) for x in cb["ci95"]], "families": cb["families"],
                             "verdict": verdict, "conditions": C.get("conditions")})
    if a.base_eval and a.cand_eval:
        E0, E1 = json.loads(Path(a.base_eval).read_text("utf-8")), json.loads(Path(a.cand_eval).read_text("utf-8"))
        dg = E1["general"]["accuracy"] - E0["general"]["accuracy"]
        out["heldout_dev"] = {"base": E0["heldout"]["score"], "cand": E1["heldout"]["score"],
                              "base_valid": E0["heldout"]["valid_rate"], "cand_valid": E1["heldout"]["valid_rate"]}
        out["general_probe"] = {"base": E0["general"]["accuracy"], "cand": E1["general"]["accuracy"], "delta": round(dg, 4),
                                "regression": dg < -0.05}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
