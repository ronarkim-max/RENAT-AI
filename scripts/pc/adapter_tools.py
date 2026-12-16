"""Adapter tools for the PC runner (pending approval as an allowlisted pyscript). Local files only, CPU, no network.

  merge-base   : fold one LoRA adapter into the bf16 base and save a full HF checkpoint (standard merge -> GGUF -> quantize
                 path; avoids applying a 16-bit adapter on top of low-bit weights at run time, see quant RESULTS F-028).
  merge-adapters: combine adapters trained on the same base into one adapter with PEFT add_weighted_adapter
                 (ties / dare_ties / linear), so one weight set carries several skills (e.g. T1c planning + T3v3b laws).

  python scripts/pc/adapter_tools.py merge-base --base <hf_dir> --adapter <dir> --out <dir>
  python scripts/pc/adapter_tools.py merge-adapters --base <hf_dir> --adapters a,b --weights 1,1 --method ties --density 0.5 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import os as _os  # noqa: E402
_os.environ["HF_HUB_OFFLINE"] = "1"; _os.environ["USE_HUB_KERNELS"] = "NO"  # local only (12-16 audit)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _load_base(path: str):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True,
                                                local_files_only=True)


def merge_base(a) -> dict:
    from peft import PeftModel
    from transformers import AutoTokenizer
    m = PeftModel.from_pretrained(_load_base(a.base), a.adapter, is_trainable=False)
    m = m.merge_and_unload()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    m.save_pretrained(a.out, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(a.base, local_files_only=True).save_pretrained(a.out)
    for f in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
        if (Path(a.base) / f).exists():
            (Path(a.out) / f).write_bytes((Path(a.base) / f).read_bytes())
    return {"merged": a.adapter, "out": a.out}


def merge_adapters(a) -> dict:
    from peft import PeftModel
    paths = a.adapters.split(",")
    weights = [float(x) for x in a.weights.split(",")]
    m = PeftModel.from_pretrained(_load_base(a.base), paths[0], adapter_name="a0", is_trainable=False)
    for i, p in enumerate(paths[1:], 1):
        m.load_adapter(p, adapter_name=f"a{i}")
    names = [f"a{i}" for i in range(len(paths))]
    kw = {"density": a.density} if a.method in ("ties", "dare_ties", "dare_linear", "magnitude_prune") else {}
    m.add_weighted_adapter(names, weights, "merged", combination_type=a.method, **kw)
    m.set_adapter("merged")
    for n in names:
        m.delete_adapter(n)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    m.save_pretrained(a.out, selected_adapters=["merged"])
    sub = Path(a.out) / "merged"  # PEFT saves non-default adapters in a subfolder
    if sub.exists():
        for f in sub.iterdir():
            f.replace(Path(a.out) / f.name)
        sub.rmdir()
    (Path(a.out) / "RENAT_MERGE.json").write_text(json.dumps({"adapters": paths, "weights": weights, "method": a.method, "density": a.density}))
    return {"merged": paths, "method": a.method, "out": a.out}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("merge-base")
    b.add_argument("--base", required=True)
    b.add_argument("--adapter", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("merge-adapters")
    c.add_argument("--base", required=True)
    c.add_argument("--adapters", required=True)
    c.add_argument("--weights", required=True)
    c.add_argument("--method", default="ties", choices=["linear", "cat", "ties", "dare_ties", "dare_linear", "svd"])
    c.add_argument("--density", type=float, default=0.5)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(merge_base(a) if a.cmd == "merge-base" else merge_adapters(a)))


if __name__ == "__main__":
    main()
