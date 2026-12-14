"""CLAP audio/text embeddings (laion/larger_clap_music, Apache-2.0) for the sensory track (SENS-1, CTAG-style search).
Local only: no network (HF_HUB_OFFLINE). Pinned by REVISION.json in the model dir (same rule as fusion_train.py).

  python scripts/pc/clap_embed.py --model <dir> --revision <sha> --audio-list list.txt --texts texts.json --out out.json
  list.txt: one WAV path per line. texts.json: ["a slowly breathing metallic drone", ...]
Output: {"audio": {path: [512 floats]}, "text": {text: [...]}, "sim": {path: {text: cosine}}}
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--revision", required=True)
    ap.add_argument("--audio-list", required=True); ap.add_argument("--texts", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rv = Path(a.model, "REVISION.json")
    if not rv.exists() or json.loads(rv.read_text()).get("commit") != a.revision:
        sys.exit(json.dumps({"error": "model revision not pinned or mismatched"}))
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import ClapModel, ClapProcessor
    model = ClapModel.from_pretrained(a.model).eval(); proc = ClapProcessor.from_pretrained(a.model)
    sr_t = proc.feature_extractor.sampling_rate
    paths = [p.strip() for p in Path(a.audio_list).read_text().splitlines() if p.strip()]
    texts = json.loads(Path(a.texts).read_text())
    out = {"audio": {}, "text": {}, "sim": {}}
    with torch.no_grad():
        te = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True))
        te = torch.nn.functional.normalize(te, dim=-1)
        for t, v in zip(texts, te):
            out["text"][t] = v.tolist()
        for p in paths:
            x, sr = sf.read(p, always_2d=True); x = x.mean(1)
            if sr != sr_t:
                x = np.interp(np.arange(0, len(x) / sr, 1 / sr_t), np.arange(len(x)) / sr, x).astype(np.float32)
            ae = model.get_audio_features(**proc(audios=[x], sampling_rate=sr_t, return_tensors="pt"))
            ae = torch.nn.functional.normalize(ae, dim=-1)[0]
            out["audio"][p] = ae.tolist(); out["sim"][p] = {t: float(ae @ v) for t, v in zip(texts, te)}
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps({"n_audio": len(paths), "n_text": len(texts)}))


if __name__ == "__main__":
    main()
