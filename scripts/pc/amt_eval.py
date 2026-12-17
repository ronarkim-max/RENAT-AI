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
    model = AutoModelForCausalLM.from_pretrained(wdir, local_files_only=True)
    # The checkpoint stores the bare GPT2Model (keys without "transformer."); transformers 4.46 then silently leaves the
    # blocks randomly initialised (9-0039: NLL 5-11 nats/token). Load it into model.transformer explicitly and re-tie.
    sd = torch.load(str(Path(wdir) / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    miss, unexp = model.transformer.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".attn.bias") and not k.endswith(".attn.masked_bias")}, strict=False)
    assert not [m for m in miss if not m.endswith(".attn.bias") and not m.endswith(".attn.masked_bias")], miss
    # The Levanter export keeps an UNTIED output embedding ("token_out_embeddings") although config.json says tied;
    # transformers ties lm_head to wte and drops it (9-0040). Use it as lm_head.
    W = sd["token_out_embeddings"]; W = W if W.shape[0] == model.config.vocab_size else W.T
    model.config.tie_word_embeddings = False; model.lm_head = torch.nn.Linear(W.shape[1], W.shape[0], bias=False); model.lm_head.weight = torch.nn.Parameter(W.clone().float())
    model = model.to(dev).eval(); load_info = {"missing": list(miss), "unexpected": list(unexp), "lm_head_from": "token_out_embeddings", "shape": list(W.shape)}
    # fp32 on purpose: fp16 on this Turing GPU produced invalid sampled tokens (runs 9-0035/9-0036 asserted in convert)
    if Path(items).name == "diag":  # weight-loading and likelihood check
        mk = set(model.transformer.state_dict().keys())
        d = {"load_info": load_info, "ckpt_keys": len(sd), "model_keys": len(mk), "missing_in_ckpt": sorted(mk - set(sd))[:20], "unused_in_ckpt": sorted(set(sd) - mk)[:20],
             "transformers": __import__("transformers").__version__, "torch": torch.__version__}
        from anticipation.vocab import AUTOREGRESS
        import glob
        nll = []
        for f in sorted(glob.glob(str(Path(out).parent / "diagmid" / "*.mid")))[:5]:
            ev = midi_to_events(f)[:1020]; x = torch.tensor([AUTOREGRESS] + ev).unsqueeze(0).to(dev)
            with torch.no_grad():
                lo = model(x).logits[0, :-1].log_softmax(-1); nll.append(float(-lo.gather(-1, x[0, 1:, None]).mean()))
        d["nll_nats_per_token"] = nll
        Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / "diag.json").write_text(json.dumps(d, indent=1)); print(json.dumps(d)); return
    rep = {"load_info": load_info, "device": dev, "load_s": round(time.time() - t0, 1), "n_params": int(sum(p.numel() for p in model.parameters())), "items": []}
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
        (Path(out) / f"{it['id']}_tokens.json").write_text(json.dumps({"ev": [int(x) for x in ev], "controls": [int(x) for x in controls]}))
        from anticipation import vocab as VV
        diag = {"n": len(ev), "mod3": len(ev) % 3, "time_ok": sum(VV.TIME_OFFSET <= t < VV.DUR_OFFSET for t in ev[0::3]), "dur_ok": sum(VV.DUR_OFFSET <= t < VV.NOTE_OFFSET for t in ev[1::3]),
                "note_ok": sum(VV.NOTE_OFFSET <= t < VV.REST for t in ev[2::3]), "max_dur_tok": max(ev[1::3]) - VV.DUR_OFFSET if ev else None}
        try:
            events_to_midi(full).save(str(Path(out) / f"{it['id']}.mid")); events_to_midi(ev).save(str(Path(out) / f"{it['id']}_gen.mid")); diag["midi"] = "ok"
        except AssertionError:
            diag["midi"] = "assert"
        r = {"id": it["id"], "mode": it["mode"], "seconds": T, "gen_s": round(dt, 1), "rt_factor": round(dt / T, 2), "gen_events": len(ev) // 3,
             "diag": diag}
        rep["items"].append(r); print(json.dumps(r), flush=True)
    (Path(out) / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
