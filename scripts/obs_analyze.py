"""Judge obs-edit generations with the Table and summarise F vs G.
  RENAT_TABLE_DIR=... python3 scripts/obs_analyze.py <base_work_dir> <task_dir> F.json G.json <out.json>"""
import json
import os
import subprocess
import sys

from scipy.stats import binomtest

from genesis import obs_edit

base, task_dir, fF, fG, out = sys.argv[1:6]
tasks = {json.loads(x)["id"]: json.loads(x) for x in open(os.path.join(task_dir, "tasks.jsonl")) if x.strip()}
res = {}
for cond, f in (("F", fF), ("G", fG)):
    applied = f + ".applied.json"
    if os.path.exists(os.path.join(task_dir, "SEMANTIC")):  # lower rewire/unwire against the task's own content
        content = json.load(open(os.path.join(task_dir, "content.json")))
        g = json.load(open(f))
        for r in g["rows"]:
            if r["ops"]:
                r["ops_semantic"] = r["ops"]
                r["ops"] = obs_edit.lower_semantic(r["ops"], content)
        f = f + ".lowered.json"
        json.dump(g, open(f, "w"))
    subprocess.run(["node", "scripts/table/apply_ops.ts", base, f, applied], check=True)
    gen = {r["id"]: r for r in json.load(open(f))["rows"]}
    rows = []
    for a in json.load(open(applied)):
        ok = a["accepted"] and obs_edit.check(tasks[a["id"]], a["params"], a.get("wires"))
        g = gen[a["id"]]
        rows.append({"id": a["id"], "success": ok, "accepted": a["accepted"], "code": a["code"], "ops": g["ops"],
                     "prompt_tokens": g["prompt_tokens"], "completion_tokens": g["completion_tokens"], "s": g["s"]})
    res[cond] = rows
summ = {}
for c, rows in res.items():
    summ[c] = {"success": sum(r["success"] for r in rows), "accepted": sum(r["accepted"] for r in rows), "n": len(rows),
               "reject_codes": sorted({r["code"] for r in rows if r["code"]}),
               "prompt_tokens_mean": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
               "completion_tokens_mean": round(sum(r["completion_tokens"] for r in rows) / len(rows), 1),
               "s_mean": round(sum(r["s"] for r in rows) / len(rows), 2)}
F = {r["id"]: r["success"] for r in res["F"]}
G = {r["id"]: r["success"] for r in res["G"]}
b, c = sum(G[i] and not F[i] for i in F), sum(F[i] and not G[i] for i in F)
summ["mcnemar"] = {"G_only": b, "F_only": c, "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
json.dump({"summary": summ, "rows": res}, open(out, "w"), indent=1)
print(json.dumps(summ, indent=1))
