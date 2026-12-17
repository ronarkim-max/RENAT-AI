"""Build the Kaggle kernel for ARR-5 (research/genesis/arr-2026-12-17/PREREG-ARR5.md).
Kaggle `kernels push` uploads one code file, so the kernel is scripts/pc/arr_train.py verbatim plus a short Kaggle main.
  python scripts/kaggle/build_arr5.py <out_dir> smoke|full
Writes <out_dir>/kernel-metadata.json and <out_dir>/arr5_kernel.py. Private, internet off, machine_shape NvidiaTeslaT4."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODE = sys.argv[2]; assert MODE in ("smoke", "full")
CFG = {"smoke": dict(max_songs=48, epochs=2, n_plans=20, seeds=[101], samp=[1001], E=96, H=768, NL=2),
       "full": dict(max_songs=None, epochs=30, n_plans=200, seeds=[101, 102, 103], samp=[1001, 1002, 1003, 1004, 1005], E=96, H=768, NL=2)}[MODE]

MAIN = f'''

# ---------------- Kaggle main (ARR-5, mode {MODE}) ----------------
if __name__ == "__main__" and Path("/kaggle").exists():
    import glob, os, platform, subprocess, shutil
    import torch
    T_START = time.time(); SESSION_S = 12 * 3600; DEADLINE_S = SESSION_S - 30 * 60  # stop by itself 30 min before the session limit
    print("ENV python", platform.python_version(), "torch", torch.__version__, "cuda", torch.version.cuda, "gpu",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "tf32", torch.backends.cuda.matmul.allow_tf32,
          "precision FP32", "T4 cards visible", torch.cuda.device_count(), "used 1", flush=True)
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    except Exception as e:
        print("nvidia-smi", e)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False  # float32 throughout (same precision as the PC runs)
    data = sorted(glob.glob("/kaggle/input/**/arr1.npz", recursive=True))[0]; print("data", data, flush=True)
    CFG = {CFG!r}
    for sd in CFG["seeds"]:
        left = DEADLINE_S - (time.time() - T_START)
        if left < 600:
            print("not enough session time for seed", sd, flush=True); break
        out = f"/kaggle/working/arr5/seed{{sd}}"
        run(data, out, CFG["max_songs"], CFG["epochs"], CFG["n_plans"], variant=4, train_seed=sd, samp_seeds=CFG["samp"],
            arch={{"E": CFG["E"], "H": CFG["H"], "NL": CFG["NL"], "cap": 20_000_000, "select": "val", "resume": 1, "deadline_s": int(left), "tag": "arr5"}})
        ck = Path(out) / "ckpt.pt"
        if ck.exists():
            ck.unlink()  # thin output: keep json + selected weights only
    print("ARR5 DONE", round(time.time() - T_START), "s; used_hours", round((time.time() - T_START) / 3600, 3), "; precision FP32 (TF32 off); T4 cards visible",
          torch.cuda.device_count(), "used 1", flush=True)
'''

src = (ROOT / "scripts/pc/arr_train.py").read_text()
assert src.count('\nif __name__ == "__main__":\n') == 1
src = src.replace('\nif __name__ == "__main__":\n', '\nif __name__ == "__main__" and not Path("/kaggle").exists():  # PC CLI entry; Kaggle uses the main below\n')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
(out / "arr5_kernel.py").write_text(src + MAIN)
slug = "renat-arr5-smoke" if MODE == "smoke" else "renat-arr5"
meta = {"id": f"ronarkim/{slug}", "title": slug, "code_file": "arr5_kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["ronarkim/renat-pdmx-arr1"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", out, meta["id"])
