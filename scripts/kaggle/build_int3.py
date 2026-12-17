"""Build INT-3 Kaggle kernels (nothing is uploaded or pushed by this script).

    python scripts/kaggle/build_int3.py <out_dir> [--adapter kernel|dataset] [--lora0 <dir with adapter_config.json + adapter_model.safetensors> [--int1-json <int1.json>]]

<out_dir>/k-smoke, <out_dir>/k-full: private, internet off, NvidiaTeslaT4, model qwen-lm/qwen2.5/transformers/0.5b-instruct/1,
  datasets ronarkim/renat-int1 (existing, unchanged) + ronarkim/renat-unsloth-wheels (existing), and the INT-1 L0 adapter from
  --adapter kernel  (default): kernel_sources ronarkim/renat-int1-full (smoke: ronarkim/renat-int1-smoke). Needs the runner change.
  --adapter dataset          : dataset_sources += ronarkim/renat-int1-lora0 (our own LoRA weights, re-uploaded privately).
--lora0: also build <out_dir>/renat-int1-lora0 = the fallback dataset dir: renat-int1-lora0.tar.gz (lora0/adapter_config.json,
  lora0/adapter_model.safetensors, int1.json) + dataset-metadata.json. A .tar.gz because the runner's Check-DatasetDir does not
  allow .safetensors. Source: `kaggle kernels output ronarkim/renat-int1-full` (runner op "output") -> .../int1/lora0.
The kernel itself accepts either source and logs which one it used (adapter sha256)."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen-lm/qwen2.5/transformers/0.5b-instruct/1"
WHEELS = "ronarkim/renat-unsloth-wheels"
DATA = "ronarkim/renat-int1"
LORA_DS = "ronarkim/renat-int1-lora0"
SRC_KERNEL = {"smoke": "ronarkim/renat-int1-smoke", "full": "ronarkim/renat-int1-full"}

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--adapter", choices=["kernel", "dataset"], default="kernel")
ap.add_argument("--lora0"); ap.add_argument("--int1-json"); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
src = (ROOT / "scripts/kaggle/int3_kernel.py").read_text()
old = 'MODE = os.environ.get("INT3_MODE", "full")'; assert old in src
for mode in ("smoke", "full"):
    d = out / f"k-{mode}"; d.mkdir(exist_ok=True)
    (d / "int3_kernel.py").write_text(src.replace(old, f'MODE = "{mode}"'))
    slug = f"renat-int3-{mode}"
    ds = [DATA, WHEELS] + ([LORA_DS] if a.adapter == "dataset" else [])
    ks = [SRC_KERNEL[mode]] if a.adapter == "kernel" else []
    (d / "kernel-metadata.json").write_text(json.dumps({"id": f"ronarkim/{slug}", "title": slug, "code_file": "int3_kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ds, "competition_sources": [], "kernel_sources": ks, "model_sources": [MODEL]}, indent=1))
if a.lora0:
    L = Path(a.lora0); dd = out / "renat-int1-lora0"; dd.mkdir(exist_ok=True)
    files = ["adapter_config.json", "adapter_model.safetensors"]
    assert all((L / f).exists() for f in files), f"{L} is not a PEFT adapter dir"
    cfg = json.loads((L / "adapter_config.json").read_text()); assert cfg.get("r") == 32 and cfg.get("lora_alpha") == 32, cfg
    with tarfile.open(dd / "renat-int1-lora0.tar.gz", "w:gz") as t:
        for f in files:
            t.add(L / f, arcname=f"lora0/{f}")
        ij = Path(a.int1_json) if a.int1_json else L.parent / "int1.json"
        if ij.exists():  # INT-1's aggregate summary (L0 valid rate -> the prereg's go/no-go); no rows, no locked data
            t.add(ij, arcname="int1.json")
    (dd / "dataset-metadata.json").write_text(json.dumps({"title": "RENAT INT-1 L0 LoRA adapter", "id": LORA_DS, "licenses": [{"name": "Apache 2.0"}]}))
    (dd / "README.md").write_text("RENAT's own LoRA adapter (INT-1 L0) for Qwen2.5-0.5B-Instruct (apache-2.0), trained on RENAT-generated data. Private research dataset.\n")
    print("adapter sha256", hashlib.sha256((L / "adapter_model.safetensors").read_bytes()).hexdigest())
print("built", out, "adapter source:", a.adapter)
