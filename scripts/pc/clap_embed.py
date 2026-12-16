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
import os as _os  # noqa: E402
_os.environ["HF_HUB_OFFLINE"] = "1"; _os.environ["USE_HUB_KERNELS"] = "NO"  # local only (12-16 audit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--revision", required=True)
    ap.add_argument("--audio-list", required=True); ap.add_argument("--texts", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rv = Path(a.model, "REVISION.json")
    if not rv.exists() or json.loads(rv.read_text()).get("commit") != a.revision:
        sys.exit(json.dumps({"error": "model revision not pinned or mismatched"}))
    import numpy as np
    import wave
    import torch
    from transformers import ClapModel, ClapProcessor
    st = Path(a.model, "model.safetensors")
    if not st.exists():
        # Safe loading: the official commit ships only pytorch_model.bin (pickle). Load it with weights_only=True (no code
        # execution), verify its sha256 against REVISION.json, and write a safetensors copy that from_pretrained then uses.
        import hashlib
        binp = Path(a.model, "pytorch_model.bin")
        want = json.loads(rv.read_text())["sha256"]["pytorch_model.bin"]
        h = hashlib.sha256()
        with open(binp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            sys.exit(json.dumps({"error": "pytorch_model.bin sha256 mismatch"}))
        from safetensors.torch import save_file
        sd = torch.load(binp, map_location="cpu", weights_only=True)
        save_file({k: v.contiguous() for k, v in sd.items()}, str(st), metadata={"format": "pt", "source": "pytorch_model.bin@" + a.revision})
        print(json.dumps({"converted_to_safetensors": True, "tensors": len(sd)}), flush=True)
    model = ClapModel.from_pretrained(a.model, use_safetensors=True).eval(); proc = ClapProcessor.from_pretrained(a.model)
    sr_t = proc.feature_extractor.sampling_rate
    paths = [p.strip() for p in Path(a.audio_list).read_text().splitlines() if p.strip()]
    texts = json.loads(Path(a.texts).read_text())
    out = {"audio": {}, "text": {}, "sim": {}}
    with torch.no_grad():
        te = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True))
        te = te if torch.is_tensor(te) else te.pooler_output  # transformers 5.x returns an output object (pooler_output = projected, normalised)
        te = torch.nn.functional.normalize(te, dim=-1)
        for t, v in zip(texts, te):
            out["text"][t] = v.tolist()
        out["errors"] = {}
        for n_done, p in enumerate(paths):
          try:  # one bad file must not lose the whole run (12-15: a zero-length read killed 1,260 s of work)
            with wave.open(p, "rb") as wf:  # 16-bit PCM WAV via the standard library (no extra package on the PC venv)
                sr, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            x = x.reshape(-1, ch).mean(1)
            if len(x) < sr // 10:
                raise ValueError(f"too short: {len(x)} samples, header frames {wf.getnframes()}")
            if sr != sr_t:
                x = np.interp(np.arange(0, len(x) / sr, 1 / sr_t), np.arange(len(x)) / sr, x).astype(np.float32)
            ae = model.get_audio_features(**proc(audio=[x], sampling_rate=sr_t, return_tensors="pt"))
            ae = ae if torch.is_tensor(ae) else ae.pooler_output
            ae = torch.nn.functional.normalize(ae, dim=-1)[0]
            out["audio"][p] = ae.tolist(); out["sim"][p] = {t: float(ae @ v) for t, v in zip(texts, te)}
          except Exception as ex:  # noqa: BLE001
            out["errors"][p] = str(ex)[:200]
          if n_done % 500 == 499:
            Path(a.out).write_text(json.dumps(out)); print(json.dumps({"checkpoint": n_done + 1, "errors": len(out["errors"])}), flush=True)
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps({"n_audio": len(paths), "embedded": len(out["audio"]), "errors": len(out["errors"]), "n_text": len(texts)}))


if __name__ == "__main__":
    main()
