"""Re-score archived development outputs. Neither locked inputs nor model access required."""
import collections
import functools
import json
from pathlib import Path

from genesis import invent, law_task


@functools.lru_cache(None)
def observed(text, version):
    try:
        law = json.loads(text)
    except ValueError:
        return None
    if law_task.check_grammar(law, law_task.ops_for(version)):
        return None
    program = {"n": int(law["n"]), "f": [law_task._tup(f) for f in law["f"]],
               "out": law_task._tup(law["out"]), "scale": float(law["scale"])}
    run = invent.evaluate(program)
    return law_task.categories(run["desc"]) if run else None


def score(rows, answers, version):
    targets = [json.loads(r["combo"]) for r in rows]
    results = [observed(a["answer"], version) for a in answers]
    groups = collections.Counter(r["combo"] for r in rows)

    def similarity(x, y):
        return sum(x[k] == y[k] for k in x) / len(x) if y else 0.

    n = len(rows)
    aligned = [similarity(x, y) for x, y in zip(targets, results)]
    null = sum(similarity(x, y) for x in targets for y in results)/(n*n)
    passing = collections.Counter(a["answer"] for a, y in zip(answers, results) if y)
    return dict(passes=sum(passing.values()), exact=aligned.count(1.),
                distinct_pass_texts=len(passing), distinct_pass_behaviours=len({json.dumps(y, sort_keys=True) for y in results if y}),
                largest_pass_cluster=max(passing.values(), default=0),
                aligned=round(sum(aligned)/n, 5), shuffled_expectation=round(null, 5),
                lift=round(sum(aligned)/n-null, 5),
                macro_by_combo=round(sum(a/groups[r["combo"]] for a, r in zip(aligned, rows))/len(groups), 5),
                pass_disagreements=sum(bool(a.get("oracle")) != bool(y) for a,y in zip(answers, results)),
                score_disagreements=sum(abs(a.get("category_match", 0) - s)>1e-7 for a, s in zip(answers, aligned)))


def audit(folder):
    out, order = {}, None
    for path in sorted(folder.glob("harness-*.json")):
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = report["rows"]
        keys = [r["combo"] for r in rows]
        if not rows or (order and order != keys):
            raise ValueError("empty or unpaired targets")
        order = keys
        for r in rows:
            if not r["history"] or r["history"][0]["answer"] != r["answer"]:
                raise ValueError("missing first sample")
        out[path.stem] = {name: score(rows, answers, report["grammar_version"])
                          for name, answers in (("first", rows), ("last", [r["history"][-1] for r in rows]),
                                                ("selected", [r["final"] for r in rows]))}
    counts = collections.Counter(order or [])
    if not counts:
        raise ValueError("no harness logs")
    return dict(n=len(order), combinations=len(counts), frequencies=sorted(counts.values(), reverse=True), arms=out)


if __name__ == "__main__":
    print(json.dumps(audit(Path("research/genesis/fc/traj-2026-12-11/eval")), indent=2))
