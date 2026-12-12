"""A2 pilot: does self-critique grounded in the actual sound improve a real work? (Artistic Intelligence §6)

One real Table work is copied per condition and edited for the same number of rounds:
  A  unchanged (zero-cost reference)
  B  metric-driven: random parameter edits, the candidate with the best technical objective is kept
     (development / dynamics / width measured from the render) — no critique, more renders
  C  critique-driven: a critic (RENAT's local model, or a frontier model as a comparison) receives the intent, the
     typed work digest (G2) and the sensory digest of the actual render, writes a critique with evidence windows and
     a judgement per observation (problem / intended / uncertain), and proposes typed setParam edits
Every edit is applied and judged by the Table (Session.commit); every render comes from the Table engine.
Human blind listening decides whether anything improved; automatic measures are reported separately."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

from . import sense, table_digest

NODE = os.environ.get("RENAT_NODE", "node")
CRITIC_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["critique", "ops"], "properties": {
    "critique": {"type": "array", "maxItems": 6, "items": {"type": "object", "additionalProperties": False,
                 "required": ["window", "observation", "judgement", "reason"],
                 "properties": {"window": {"type": "string", "maxLength": 24}, "observation": {"type": "string", "maxLength": 240},
                                "judgement": {"enum": ["problem", "intended", "uncertain"]}, "reason": {"type": "string", "maxLength": 240}}}},
    "ops": {"type": "array", "maxItems": 4, "items": {"type": "object", "additionalProperties": False,
            "required": ["op", "node", "param", "value"],
            "properties": {"op": {"enum": ["setParam"]}, "node": {"type": "string"}, "param": {"type": "string"},
                           "value": {"type": ["number", "string", "boolean"]}}}}}}

CRITIC_SYSTEM = (
    "You are the critic and editor of a generative audiovisual work in Renat Table. You can only know the sound "
    "through the measured sensory digest below; never claim more than it shows. Judge each observation against the "
    "artist's intent: a deviation can be a problem, an intended choice, or uncertain. 'aes' numbers (if present) are "
    "a general-listener production-quality estimate (Audiobox Aesthetics): they flag distortion and noise but do not "
    "measure artistic interest; never optimise them for their own sake. Then propose at most 4 parameter "
    "edits (setParam, ids exactly as in the work) that address the problems you are most confident about. Reply only "
    "with JSON {\"critique\": [...], \"ops\": [...]}.")


def _node(script: str, *args: str) -> dict:
    p = subprocess.run([NODE, script, *args], capture_output=True, text=True, encoding="utf-8", env=os.environ, timeout=900)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as e:
        raise RuntimeError(f"{script} failed: {p.stderr[-400:]}") from e


def render(work: str, out_wav: str, ops: list | None = None) -> dict:
    args = [work, out_wav]
    if ops:
        Path(out_wav + ".ops.json").write_text(json.dumps(ops))
        args.append(out_wav + ".ops.json")
    return _node("scripts/table/render_wav.ts", *args)


def view(work: str) -> dict:
    p = subprocess.run([NODE, "scripts/table/view.ts", work], capture_output=True, text=True, encoding="utf-8", env=os.environ, timeout=300)
    return json.loads(p.stdout)


def objective(meta: dict) -> float:
    """Technical development proxy (condition B only): level and brightness movement across windows, in-window
    dynamics and stereo width. A measurement, not an aesthetic judgement."""
    f = meta["features"]
    import numpy as np
    lv = np.std([x["rms_db"] for x in f])
    br = np.std([np.log2(max(1, x["centroid_hz"])) for x in f])
    rng = np.mean([x["level_range_db"] for x in f])
    width = 1 - np.mean([x["lr_corr"] for x in f])
    clip = 5.0 if (meta.get("loudness") or {}).get("true_peak_dbtp", -10) is not None and (meta["loudness"].get("true_peak_dbtp") or -10) > -1 else 0.0
    return float(lv + 4 * br + 0.2 * rng + 5 * width - clip)


def _numeric_controls(v: dict) -> list[tuple[str, str, float, float, float]]:
    out = []
    for nid, s in (v.get("surfaces") or {}).items():
        for c in s.get("controls", []):
            if c.get("type") == "number" and c.get("editable", True) and not c.get("protected") and "min" in c and "max" in c:
                out.append((nid, c["id"], float(c["value"]), float(c["min"]), float(c["max"])))
    return out


def run(condition: str, base_work: str, out_dir: str, rounds: int = 3, critic=None, intent: str = "", ckpt: str | None = None,
        b_candidates: int = 3, seed: int = 0) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = str(out / "work")
    if Path(work).exists():
        shutil.rmtree(work)
    shutil.copytree(base_work, work)
    log = {"condition": condition, "rounds": []}
    r0 = render(work, str(out / "r0.wav"))
    text, meta = sense.digest(str(out / "r0.wav"), r0["loudness"], ckpt)
    log["rounds"].append({"round": 0, "render": r0, "sense": meta, "objective": objective(meta)})
    rng = random.Random(seed)
    for k in range(1, rounds + 1 if condition != "A" else 1):
        v = view(work)
        if condition == "B":
            ctrls = _numeric_controls(v)
            best = None
            for j in range(b_candidates):
                trial = str(out / f"trial-{k}-{j}")
                shutil.copytree(work, trial)
                nid, pid, val, lo, hi = rng.choice(ctrls)
                span = (hi - lo) if hi - lo < 1e4 else max(1.0, abs(val))
                new = min(hi, max(lo, val + rng.uniform(-0.25, 0.25) * span))
                ops = [{"op": "setParam", "node": nid, "param": pid, "value": round(new, 4)}]
                rr = render(trial, str(out / f"r{k}-{j}.wav"), ops)
                if not rr.get("ok") or not (rr.get("commit") or {}).get("ok"):
                    shutil.rmtree(trial)
                    continue
                _, m = sense.digest(str(out / f"r{k}-{j}.wav"), rr["loudness"], None)
                sc = objective(m)
                if best is None or sc > best[0]:
                    best = (sc, trial, ops, rr, m, j)
                else:
                    shutil.rmtree(trial)
            if best:
                shutil.rmtree(work)
                shutil.move(best[1], work)
                shutil.copy(out / f"r{k}-{best[5]}.wav", out / f"r{k}.wav")
                log["rounds"].append({"round": k, "ops": best[2], "render": best[3], "sense": best[4], "objective": best[0],
                                      "renders_this_round": b_candidates})
            for j in range(b_candidates):
                t = out / f"trial-{k}-{j}"
                if t.exists():
                    shutil.rmtree(t)
        elif condition == "C":
            wd = table_digest.digest(v, kinds=True)
            prev = log["rounds"][-1]
            st, _ = sense.digest(str(out / f"r{k - 1}.wav"), prev["render"]["loudness"], ckpt)
            hist = "".join(f"\nround {x['round']} edits: {json.dumps(x.get('ops'))}" for x in log["rounds"][1:])
            msgs = [{"role": "system", "content": CRITIC_SYSTEM},
                    {"role": "user", "content": f"Intent: {intent}\n\n{st}\n\nThe work:\n{wd}{hist}"}]
            try:
                txt = critic.chat(msgs, max_tokens=900, temperature=0.0,
                                  extra={"response_format": {"type": "json_schema", "json_schema": {"name": "critique", "schema": CRITIC_SCHEMA, "strict": True}}})
                crit = json.loads(txt)
            except Exception as e:  # noqa: BLE001 — recorded as a failed round
                log["rounds"].append({"round": k, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                continue
            rr = render(work, str(out / f"r{k}.wav"), crit["ops"] or None)
            _, m = sense.digest(str(out / f"r{k}.wav"), rr.get("loudness"), ckpt)
            log["rounds"].append({"round": k, "critique": crit["critique"], "ops": crit["ops"], "render": rr, "sense": m,
                                  "objective": objective(m), "prompt_chars": len(msgs[1]["content"])})
        (out / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    (out / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    return log


def critic_messages(intent: str, work_digest: str, sense_text: str, history: list) -> list:
    hist = "".join(f"\nround {x['round']} edits: {json.dumps(x.get('ops'))}"
                   + ("" if (x.get("commit") or {}).get("ok", True) else f" -> REJECTED by the Table ({(x.get('commit') or {}).get('message')}), not applied")
                   for x in history)
    return [{"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": f"Intent: {intent}\n\n{sense_text}\n\nThe work:\n{work_digest}{hist}"}]


def typed_schema(v: dict) -> dict:
    """CRITIC_SCHEMA whose ops can only name editable (node, param) pairs that exist in the work (typed harness,
    as T in Bench V2): an invented id becomes unrepresentable instead of a Table rejection. Ranges stay the Table's check."""
    alts = []
    for nid, srf in sorted((v.get("surfaces") or {}).items()):
        ps = sorted({c["id"] for c in srf.get("controls", []) if c.get("editable", True) and not c.get("protected")})
        if ps:
            alts.append({"type": "object", "additionalProperties": False, "required": ["op", "node", "param", "value"],
                         "properties": {"op": {"enum": ["setParam"]}, "node": {"enum": [nid]}, "param": {"enum": ps},
                                        "value": {"type": ["number", "string", "boolean"]}}})
    sch = json.loads(json.dumps(CRITIC_SCHEMA))
    if alts:
        sch["properties"]["ops"]["items"] = {"anyOf": alts}
    return sch


def critique(critic, msgs, schema: dict | None = None) -> dict:
    if isinstance(msgs, dict):  # {"messages": [...], "schema": {...}} prepared where the Table runs
        schema = schema or msgs.get("schema")
        msgs = msgs["messages"]
    txt = critic.chat(msgs, max_tokens=2000, temperature=0.0,
                      extra={"response_format": {"type": "json_schema", "json_schema": {"name": "critique", "schema": schema or CRITIC_SCHEMA, "strict": True}}})
    return json.loads(txt)
