"""Rejection-sampling fine-tuning data for T3v3 (expert iteration / ReST / STaR, absorbed, not re-researched): the
model's own proposals on training-split prompts, verified by the exact oracle, kept only when the law is accepted AND
its behaviour matches the prompt's requested categories exactly. Never eval combos (both splits checked).
  python scripts/t3v3_rft_build.py proposals.jsonl out.jsonl"""
import json
import sys
from pathlib import Path

from genesis import invent, law_task

D = Path("research/genesis/fc/t3v3-2026-12-11")
prompt_combo = {}
for x in (D / "t3v3-untrained-train-split.jsonl").read_text("utf-8").splitlines():
    r = json.loads(x)
    prompt_combo[r["messages"][1]["content"]] = json.loads(r["provenance"]["combo"])
eval_combos = {json.loads(x)["combo"] for x in (D / "t3v3-eval-targets.jsonl").read_text("utf-8").splitlines() if x.strip()}
ops = law_task.ops_for(3)
stats = {"rows": 0, "grammar": 0, "accepted": 0, "exact_match": 0, "kept": 0, "dup": 0, "eval_combo": 0}
seen, out = set(), []
for x in Path(sys.argv[1]).read_text("utf-8").splitlines():
    r = json.loads(x)
    stats["rows"] += 1
    want = prompt_combo.get(r["prompt"])
    txt = law_task._extract(r["answer"])
    try:
        law = json.loads(txt)
    except Exception:  # noqa: BLE001
        continue
    if want is None or law_task.check_grammar(law, ops):
        continue
    stats["grammar"] += 1
    L = {"n": int(law["n"]), "f": [law_task._tup(f) for f in law["f"]], "out": law_task._tup(law["out"]), "scale": float(law["scale"])}
    ev = invent.evaluate(L)
    if ev is None:
        continue
    stats["accepted"] += 1
    got = law_task.categories(ev["desc"])
    if got != want:
        continue
    stats["exact_match"] += 1
    key = law_task.combo_key(ev["desc"])
    if key in eval_combos or law_task.is_eval_combo(key) or json.dumps(want, sort_keys=True) in eval_combos:
        stats["eval_combo"] += 1
        continue
    canon = json.dumps(law, sort_keys=True)
    if canon in seen:
        stats["dup"] += 1
        continue
    seen.add(canon)
    out.append({"messages": [{"role": "system", "content": law_task.system_for(3)}, {"role": "user", "content": r["prompt"]},
                             {"role": "assistant", "content": json.dumps(law, separators=(",", ":"))}],
                "provenance": {"source": "t3v3 self-proposal (rejection-sampled)", "combo": key, "curator": "execution-oracle"}})
stats["kept"] = len(out)
Path(sys.argv[2]).write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), "utf-8")
print(json.dumps(stats))
