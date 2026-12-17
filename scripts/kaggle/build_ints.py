"""Build INT-S Kaggle kernels (nothing is uploaded or pushed by this script).
  python scripts/kaggle/build_ints.py <out_dir> [--variation 3b-instruct] [--shape NvidiaTeslaT4] [--penalty matched|1.0]
<out_dir>/k-smoke, <out_dir>/k-full: kernels renat-ints-smoke / renat-ints-full, private, internet off, GPU.
Inputs: the EXISTING private dataset ronarkim/renat-int1 (no new dataset) and two official Kaggle models:
  qwen-lm/qwen2.5/transformers/<variation>/1   the model under test (default 3b-instruct, fp16 ~6.2 GB, one T4)
  qwen-lm/qwen2.5/transformers/0.5b-instruct/1  read only for generation_config.json (INT-1's effective sampler)
The kernel embeds int1_kernel.py's exact source (unchanged; its sha256 is logged by the kernel and printed here).
VERIFY before pushing: the model handles exist with these variation names (Kaggle convention "3b-instruct").
7b-instruct (fp16 ~15.2 GB) does not fit one T4; it needs the T4 x2 shape (the kernel then uses device_map="auto" and
logs 2 cards) and its machine_shape string must be verified; at INT-S size it does not fit 11.5 h (see prereg)."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--variation", default="3b-instruct"); ap.add_argument("--shape", default="NvidiaTeslaT4")
ap.add_argument("--penalty", default="matched", choices=["matched", "1.0"])
a = ap.parse_args(); out = Path(a.out)
MODELS = [f"qwen-lm/qwen2.5/transformers/{a.variation}/1", "qwen-lm/qwen2.5/transformers/0.5b-instruct/1"]
int1 = (ROOT / "scripts/kaggle/int1_kernel.py").read_text()
src = (ROOT / "scripts/kaggle/ints_kernel.py").read_text()
reps = [('MODE = os.environ.get("INTS_MODE", "full")', None), ('VARIATION = "3b-instruct"', f'VARIATION = "{a.variation}"'),
        ('FS_PENALTY = "matched"', f'FS_PENALTY = "{a.penalty}"'), ("INT1_SRC = None", f"INT1_SRC = {int1!r}")]
for old, _ in reps:
    assert src.count(old) == 1, old
for mode in ("smoke", "full"):
    s = src
    for old, new in reps:
        s = s.replace(old, new if new is not None else f'MODE = "{mode}"')
    compile(s, "ints_kernel.py", "exec")
    d = out / f"k-{mode}"; d.mkdir(parents=True, exist_ok=True); (d / "ints_kernel.py").write_text(s)
    slug = f"renat-ints-{mode}"
    (d / "kernel-metadata.json").write_text(json.dumps({"id": f"ronarkim/{slug}", "title": slug, "code_file": "ints_kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": a.shape,
        "dataset_sources": ["ronarkim/renat-int1"], "competition_sources": [], "kernel_sources": [], "model_sources": MODELS}, indent=1))
print("built", out, "variation", a.variation, "shape", a.shape, "penalty", a.penalty, "int1_kernel sha256", hashlib.sha256(int1.encode()).hexdigest())
