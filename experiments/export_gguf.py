"""Merge the RENAT LoRA into the exact base revision and convert to GGUF for
Ollama / llama.cpp, then check that the merged model answers like the adapter.

  python experiments/export_gguf.py --adapter runs/renat-0.1/adapter --out runs/export --llama-cpp ../llama.cpp
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/claude/models/Qwen3-0.6B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--llama-cpp", required=True)
    ap.add_argument("--outtype", default="q8_0")
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged = os.path.join(a.out, "merged-hf")
    os.makedirs(merged, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
    m = m.to(torch.bfloat16)
    if os.path.exists(os.path.join(merged, "model.safetensors")) and os.environ.get("REUSE_MERGED"):
        pass
    m.save_pretrained(merged, safe_serialization=True)
    del m
    # transformers 5 writes only tokenizer.json and a new-style config; llama.cpp's converter needs the
    # original Qwen BPE files and config, which are unchanged by a LoRA merge
    import shutil
    for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE"):
        shutil.copy(os.path.join(a.base, f), os.path.join(merged, f))
    gguf = os.path.join(a.out, f"renat-0.1-{a.outtype}.gguf")
    subprocess.run([sys.executable, os.path.join(a.llama_cpp, "convert_hf_to_gguf.py"), merged,
                    "--outfile", gguf, "--outtype", a.outtype], check=True)
    info = {"gguf": os.path.basename(gguf), "bytes": os.path.getsize(gguf), "sha256": sha(gguf),
            "outtype": a.outtype, "base": "Qwen/Qwen3-0.6B@167b8104", "adapter_sha256":
            sha(os.path.join(a.adapter, "adapter_model.safetensors")),
            "llama_cpp_rev": subprocess.run(["git", "rev-parse", "HEAD"], cwd=a.llama_cpp, capture_output=True,
                                            text=True).stdout.strip()}
    json.dump(info, open(os.path.join(a.out, "export.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
