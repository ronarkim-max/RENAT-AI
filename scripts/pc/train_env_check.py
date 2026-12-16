"""Print the training environment facts (torch/CUDA/bitsandbytes/transformers/peft) and, with --base, the model config."""
import json
import sys
import os as _os  # noqa: E402
_os.environ["HF_HUB_OFFLINE"] = "1"; _os.environ["USE_HUB_KERNELS"] = "NO"  # local only (12-16 audit)

out = {"python": sys.version.split()[0]}
try:
    import torch
    out.update(torch=torch.__version__, cuda=torch.cuda.is_available(), cuda_rt=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    if torch.cuda.is_available():
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        out["fp16_matmul_ok"] = bool(torch.isfinite(x @ x).all())
except Exception as e:  # noqa: BLE001
    out["torch_error"] = repr(e)
for m in ("transformers", "peft", "bitsandbytes", "accelerate", "safetensors"):
    try:
        out[m] = __import__(m).__version__
    except Exception as e:  # noqa: BLE001
        out[m] = f"error: {e!r}"[:300]
if "--base" in sys.argv:
    base = sys.argv[sys.argv.index("--base") + 1]
    try:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(base)
        out["config"] = {"model_type": c.model_type, "architectures": getattr(c, "architectures", None)}
    except Exception as e:  # noqa: BLE001
        out["config_error"] = repr(e)[:500]
print(json.dumps(out))
