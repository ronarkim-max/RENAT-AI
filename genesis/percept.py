"""S-PERCEPT: does a model perceive the temporal structure of a sound it is shown?

Items come from scripts/percept_build.py (synthetic clips; truth fixed by construction, kept in TRUTH.json and
never sent to the model). Conditions:
  text  - the RENAT sensory digest (5 s windows of measured numbers) only
  image - a spectrogram + mid/side level image only (needs a vision model: llama-server --mmproj)
  both  - digest and image
The answer is a typed object (json_schema); accuracy is scored per axis against the truth. This measures
perception of absorbed models in RENAT's own sensory representation; it changes no locked evaluation."""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

TR = ["rising", "falling", "flat"]
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["pitch", "brightness", "level", "density", "width", "section"],
          "properties": {"pitch": {"enum": TR}, "brightness": {"enum": TR}, "level": {"enum": TR}, "density": {"enum": TR},
                         "width": {"enum": ["narrow", "wide"]}, "section": {"enum": ["none", "near 10 s", "near 20 s"]}}}
SYSTEM = (
    "You judge a 30-second sound only from what you are shown. It is a drone with plucked events. Report, over the "
    "whole 30 s: pitch = direction of the drone's fundamental (rising/falling/flat); brightness = direction of its "
    "spectral brightness (how much high-harmonic energy), independent of pitch; level = direction of loudness; "
    "density = direction of the number of plucked events per second; width = stereo image narrow (near-mono, L/R "
    "nearly identical) or wide; section = whether the drone's timbre changes abruptly once, and when. Reply only with "
    "the JSON object.")


def messages(item: dict, cond: str, root: Path) -> list[dict]:
    parts: list[dict] = []
    if cond in ("text", "both"):
        parts.append({"type": "text", "text": item["digest"]})
    if cond in ("image", "both"):
        b64 = base64.b64encode((root / item["image"]).read_bytes()).decode()
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    if cond in ("audio", "audio+text"):  # the model hears the clip itself (audio-capable mmproj, e.g. Gemma-4-E4B)
        if cond == "audio+text":
            parts.insert(0, {"type": "text", "text": item["digest"]})
        b64 = base64.b64encode((root / item.get("audio", item["id"] + ".wav")).read_bytes()).decode()
        parts.append({"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})
    parts.append({"type": "text", "text": "Answer for this sound."})
    content = parts if cond != "text" else "\n\n".join(p["text"] for p in parts)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def run(be, items_dir: str, cond: str, out: str) -> dict:
    root = Path(items_dir)
    items = json.loads((root / "items.json").read_text())
    rows = []
    for it in items:
        t0 = time.perf_counter()
        try:
            txt = be.chat(messages(it, cond, root), max_tokens=200, temperature=0.0,
                          extra={"response_format": {"type": "json_schema", "json_schema": {"name": "percept", "schema": SCHEMA, "strict": True}}})
            rows.append({"id": it["id"], "answer": json.loads(txt), "s": round(time.perf_counter() - t0, 2), "error": None})
        except Exception as e:  # noqa: BLE001
            rows.append({"id": it["id"], "answer": None, "s": round(time.perf_counter() - t0, 2), "error": f"{type(e).__name__}: {str(e)[:300]}"})
    rep = {"cond": cond, "rows": rows, "usage": getattr(be, "usage", None)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=1))
    return rep


def score(rep: dict, truth: dict) -> dict:
    axes = list(SCHEMA["properties"])
    acc = {a: 0 for a in axes}
    n = len(rep["rows"])
    for r in rep["rows"]:
        if r["answer"]:
            for a in axes:
                acc[a] += int(r["answer"].get(a) == truth[r["id"]][a])
    return {"n": n, "errors": sum(r["error"] is not None for r in rep["rows"]), **{a: round(acc[a] / n, 3) for a in axes},
            "mean": round(sum(acc.values()) / (n * len(axes)), 3)}
