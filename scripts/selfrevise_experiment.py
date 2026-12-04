"""H-G2-01: does self-analysis revision (no access to case properties) raise Creative Bench V2 scores?"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genesis import bench, planners, analyze

cases, refs, lock = bench.load_v2()
out = {"bench": lock["name"], "grader_sha256": lock["grader_sha256"], "planners": {}}
pl = {"null": planners.null_planner, "keyword_contaminated": planners.keyword_planner}
if len(sys.argv) > 1:  # optional seq plans file {case_id: plan}
    seq_plans = json.loads(Path(sys.argv[1]).read_text())
    by_brief = {c["brief"]: seq_plans.get(c["id"]) for c in cases}
    pl["seq_0001"] = lambda b: by_brief[b]
traces = []
for name, p in pl.items():
    t0 = time.time()
    before, after = [], []
    for c in cases:
        try:
            plan = p(c["brief"])
        except Exception:
            plan = None
        before.append(bench.grade(c, plan))
        if plan is None:
            after.append(before[-1]); continue
        r = analyze.revise(plan, seed=c["seed"], duration_s=c["duration_s"])
        after.append(bench.grade(c, r["plan"]))
        traces.append({"planner": name, "case": c["id"], "trace": r["trace"], "before": before[-1]["score"], "after": after[-1]["score"]})
    out["planners"][name] = {"before": bench.summarize(before)["score"], "after": bench.summarize(after)["score"],
                             "before_tiers": bench.summarize(before)["by_tier"], "after_tiers": bench.summarize(after)["by_tier"],
                             "gain_ci": bench.cluster_bootstrap(after, before), "seconds": round(time.time() - t0, 1),
                             "cases_improved": sum(a["score"] > b["score"] + 1e-6 for a, b in zip(after, before)),
                             "cases_worse": sum(a["score"] < b["score"] - 1e-6 for a, b in zip(after, before))}
    print(name, json.dumps(out["planners"][name]), flush=True)
Path("var/g2").mkdir(parents=True, exist_ok=True)
json.dump(out, open("var/g2/selfrevise.json", "w"), indent=1)
json.dump(traces, open("var/g2/selfrevise-traces.json", "w"), indent=1, ensure_ascii=False)
