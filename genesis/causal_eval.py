"""S-CAUSAL: given a work and a wanted audible change, does a model pick the edit that actually causes it?

Truth comes from a causal map (scripts/causal_map.py): one-parameter perturbations rendered by the Table's own
engine and measured. Perception is taken out of the question: the wanted change is stated in words and the measured
sound of the current work is given. Conditions:
  graph - the typed work digest (nodes, params, wiring) only; the model must reason about cause
  map   - the same plus the measured effect of every perturbation (information condition: tests whether the
          model can use evidence it is handed, separating missing information from missing reasoning)
Score: the chosen edit's effect on the target, as a percentile among all mapped edits (1.0 = the best edit,
0.5 = typical, 0 = the most opposite), plus the rate of choosing an edit in the top 10%."""
from __future__ import annotations

import json
import time
from pathlib import Path

TARGETS = {
    "louder": ("level_db", +1, "make the piece louder overall"),
    "level_moves": ("level_range_db", +1, "make the loudness change more over the minute (wider level range)"),
    "brighter": ("bright_hz", +1, "make the sound brighter overall"),
    "darker": ("bright_hz", -1, "make the sound darker overall"),
    "more_events": ("events_per_s", +1, "make the events (bells) more frequent"),
    "wider": ("lr_corr", -1, "make the stereo image wider (less correlated left/right)"),
}
DIRS = {"increase": ("double", "raise"), "decrease": ("half",)}


def edits(cmap: dict) -> list[dict]:
    return [r for r in cmap["rows"] if r.get("ok") and r.get("sound")]


def effect(r: dict, base: dict, metric: str, sign: int) -> float:
    return sign * (r["sound"][metric] - base[metric])


def truth(cmap: dict, target: str) -> list[tuple[float, dict]]:
    metric, sign, _ = TARGETS[target]
    return sorted(((effect(r, cmap["base"], metric, sign), r) for r in edits(cmap)), key=lambda x: -x[0])


def schema(cmap: dict) -> dict:
    pairs = sorted({(r["node"], r["param"]) for r in edits(cmap)})
    return {"type": "object", "additionalProperties": False, "required": ["edit", "direction", "reason"],
            "properties": {"edit": {"enum": [f"{n}.{p}" for n, p in pairs]}, "direction": {"enum": list(DIRS)},
                           "reason": {"type": "string", "maxLength": 240}}}


def map_text(cmap: dict) -> str:
    b = cmap["base"]
    lines = ["measured effect of single edits (rendered by the Table; deltas vs the current work):"]
    for r in edits(cmap):
        d = {k: round(r["sound"][k] - b[k], 3) for k in ("level_db", "level_range_db", "bright_hz", "events_per_s", "lr_corr")}
        lines.append(f"  {r['node']}.{r['param']} {r['from']}->{r['to']}: " + ", ".join(f"{k} {v:+}" for k, v in d.items()))
    return "\n".join(lines)


SYSTEM = ("You edit a modular sound work. Choose ONE parameter edit (which parameter, and whether to increase it about "
          "x2 or decrease it about x0.5) that best produces the wanted change. Reason from the work's structure "
          "(what feeds what) and any evidence given. Reply only with the JSON object.")


def messages(work_digest: str, sound: dict, target: str, cmap: dict | None) -> list[dict]:
    u = [work_digest, "current sound (measured): " + json.dumps(sound), f"wanted change: {TARGETS[target][2]}."]
    if cmap is not None:
        u.insert(2, map_text(cmap))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(u)}]


def score_choice(cmap: dict, target: str, ans: dict | None) -> dict:
    ranked = truth(cmap, target)
    if not ans:
        return {"percentile": None, "top10": False}
    n, p = ans["edit"].rsplit(".", 1)
    cands = [(e, r) for e, r in ranked if r["node"] == n and r["param"] == p and r["tag"] in DIRS[ans["direction"]]]
    if not cands:  # the chosen direction was not mapped (e.g. decrease from 0): count as a no-op edit
        eff = 0.0
    else:
        eff = cands[0][0]
    below = sum(e < eff for e, _ in ranked) + 0.5 * sum(e == eff for e, _ in ranked)
    pct = below / len(ranked)
    return {"percentile": round(pct, 3), "top10": pct >= 0.9, "effect": round(eff, 4), "best": [ranked[0][1]["node"] + "." + ranked[0][1]["param"], ranked[0][1]["tag"]]}


def run(be, items: list[dict], cond: str, out: str) -> dict:
    """items: [{id, work_digest, sound, target, map_path}]"""
    rows = []
    for it in items:
        cmap = json.loads(Path(it["map_path"]).read_text())
        t0 = time.perf_counter()
        try:
            txt = be.chat(messages(it["work_digest"], it["sound"], it["target"], cmap if cond == "map" else None), max_tokens=300,
                          temperature=0.0, extra={"response_format": {"type": "json_schema", "json_schema": {"name": "edit", "schema": schema(cmap), "strict": True}}})
            ans = json.loads(txt)
            rows.append({"id": it["id"], "answer": ans, **score_choice(cmap, it["target"], ans), "s": round(time.perf_counter() - t0, 2)})
        except Exception as e:  # noqa: BLE001
            rows.append({"id": it["id"], "answer": None, "percentile": None, "top10": False, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    ok = [r for r in rows if r.get("percentile") is not None]
    rep = {"cond": cond, "n": len(rows), "mean_percentile": round(sum(r["percentile"] for r in ok) / max(1, len(rows)), 3),
           "top10_rate": round(sum(r["top10"] for r in rows) / max(1, len(rows)), 3), "rows": rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=1))
    return rep
