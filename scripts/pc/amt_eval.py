"""Anticipatory Music Transformer, local offline evaluation (approval 2026-12-17 08:45; amt venv only).
  python amt_eval.py <weights_dir> <code_zip> <items.json> <out_dir>
items: [{"id", "mode": "uncond"|"accomp", "seconds", "controls_midi"?: path, "control_programs"?: [..], "top_p", "seed"}]
Weights load from the local folder only (HF offline); the official code runs from its pinned zip (no install)."""
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"


def main(wdir, code_zip, items, out):
    z = zipfile.ZipFile(code_zip); top = z.namelist()[0].split("/")[0]; sys.path.insert(0, f"{code_zip}/{top}")
    import torch
    from transformers import AutoModelForCausalLM
    from anticipation import ops
    from anticipation.sample import generate
    from anticipation.convert import events_to_midi, midi_to_events
    from anticipation.tokenize import extract_instruments
    from anticipation.config import TIME_RESOLUTION
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(wdir, local_files_only=True).to(dev).eval()
    # fp32 on purpose: fp16 on this Turing GPU produced invalid sampled tokens (runs 9-0035/9-0036 asserted in convert)
    rep = {"device": dev, "load_s": round(time.time() - t0, 1), "n_params": int(sum(p.numel() for p in model.parameters())), "items": []}
    Path(out).mkdir(parents=True, exist_ok=True)
    for it in json.loads(Path(items).read_text(encoding="utf-8")):
        torch.manual_seed(int(it.get("seed", 0))); t1 = time.time(); T = float(it["seconds"]); top_p = float(it.get("top_p", 0.98))
        with torch.no_grad():
            if it["mode"] == "uncond":
                ev = generate(model, start_time=0, end_time=T, top_p=top_p); controls = []
            else:
                allev = midi_to_events(it["controls_midi"]); _, controls = extract_instruments(allev, it["control_programs"])
                ev = generate(model, 0, T, inputs=[], controls=controls, top_p=top_p)
        dt = time.time() - t1
        full = ops.combine(ev, controls) if controls else ev
        events_to_midi(full).save(str(Path(out) / f"{it['id']}.mid")); events_to_midi(ev).save(str(Path(out) / f"{it['id']}_gen.mid"))
        r = {"id": it["id"], "mode": it["mode"], "seconds": T, "gen_s": round(dt, 1), "rt_factor": round(dt / T, 2), "gen_events": len(ev) // 3,
             "instruments": sorted(int(x) for x in ops.get_instruments(ev).keys())}
        rep["items"].append(r); print(json.dumps(r), flush=True)
    (Path(out) / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
