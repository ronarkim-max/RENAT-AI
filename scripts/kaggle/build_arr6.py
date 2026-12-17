"""Build the Kaggle kernels for ARR-6 (research/genesis/arr-2026-12-17/PREREG-ARR6.md). Builds files only; pushing is a
separate, approved step. Modelled on build_arr5.py: the kernel is scripts/pc/arr_train.py verbatim plus a short main.
  python scripts/kaggle/build_arr6.py <out_dir> smoke|s|l
    s = ARR-6S (ARR-4 size), l = ARR-6L (ARR-5 size), smoke = both sizes on 48 songs / 2 epochs.
Writes <out_dir>/kernel-metadata.json and <out_dir>/arr6_kernel.py. Private, internet off, NvidiaTeslaT4.
Inputs: dataset ronarkim/renat-pdmx-arr6 (arr6.npz, rhythm_centers.npy, README: PDMX CC BY 4.0 attribution) and the
existing ronarkim/renat-pdmx-arr1 (arr1.npz, used only for eval_names = ARR-1's val/test/ood song names)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODE = sys.argv[2]; assert MODE in ("smoke", "s", "l"), MODE
SIZES = {"S": dict(E=48, H=192, NL=1), "L": dict(E=96, H=768, NL=2)}
FULL = dict(max_songs=None, epochs=30, n_plans=200, seeds=[101, 102, 103], samp=[1001, 1002, 1003, 1004, 1005])
CFG = {"smoke": dict(max_songs=48, epochs=2, n_plans=20, seeds=[101], samp=[1001], sizes=["S", "L"]),
       "s": dict(FULL, sizes=["S"]), "l": dict(FULL, sizes=["L"])}[MODE]

DATASET_README = """# renat-pdmx-arr6 (private)
Derived bar features (arr6.npz) of the licence-clean subset of PDMX, plus ARR-1's rhythm centres (rhythm_centers.npy).
Source: PDMX: A Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing (Long, Novack, Berg-Kirkpatrick,
McAuley), Zenodo record 15571083 v9, licensed CC BY 4.0. Only rows with license_conflict == False were used.
Changes: MIDI files reduced to per-bar role features by scripts/arr/feats6.py (RENAT AI); no audio, scores or text kept.
Licence of this derived dataset: CC BY 4.0, with the attribution above. sha256 of each file: see RESULTS-ARR6.md.
"""

MAIN = f'''

# ---------------- Kaggle main (ARR-6, mode {MODE}) ----------------
if __name__ == "__main__" and Path("/kaggle").exists():
    import glob, os, platform, subprocess
    import torch
    T_START = time.time(); SESSION_S = 12 * 3600; DEADLINE_S = SESSION_S - 30 * 60  # stop by itself 30 min before the session limit
    print("ENV python", platform.python_version(), "torch", torch.__version__, "cuda", torch.version.cuda, "gpu",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "precision FP32", "T4 cards visible",
          torch.cuda.device_count(), "used 1", flush=True)
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    except Exception as e:
        print("nvidia-smi", e)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False  # float32 throughout
    def one(pat):
        f = sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)); assert len(f) == 1, (pat, f); return f[0]
    data, centers, evn = one("arr6.npz"), one("rhythm_centers.npy"), one("arr1.npz"); print("data", data, centers, evn, flush=True)
    CFG = {CFG!r}; SIZES = {SIZES!r}; skipped = []
    for size in CFG["sizes"]:
        for sd in CFG["seeds"]:
            left = DEADLINE_S - (time.time() - T_START)
            if left < 600:
                print("not enough session time for", size, "seed", sd, flush=True); skipped.append((size, sd)); continue
            out = f"/kaggle/working/arr6{{size.lower()}}/seed{{sd}}"
            run(data, out, CFG["max_songs"], CFG["epochs"], CFG["n_plans"], variant=4, train_seed=sd, samp_seeds=CFG["samp"],
                arch={{**SIZES[size], "cap": 20_000_000, "select": "val", "resume": 0, "deadline_s": int(left), "tag": "arr6" + size.lower()}},
                centers=centers, eval_names=evn)
            ck = Path(out) / "ckpt.pt"
            if ck.exists():
                ck.unlink()  # thin output: json + selected weights only (no cross-session resume on Kaggle)
    print("ARR6 DONE", round(time.time() - T_START), "s; used_hours", round((time.time() - T_START) / 3600, 3),
          "; precision FP32 (TF32 off); T4 cards visible", torch.cuda.device_count(), "used 1; skipped", skipped, flush=True)
'''

src = (ROOT / "scripts/pc/arr_train.py").read_text()
assert src.count('\nif __name__ == "__main__":\n') == 1
src = src.replace('\nif __name__ == "__main__":\n', '\nif __name__ == "__main__" and not Path("/kaggle").exists():  # PC CLI entry; Kaggle uses the main below\n')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
(out / "arr6_kernel.py").write_text(src + MAIN)
slug = {"smoke": "renat-arr6-smoke", "s": "renat-arr6s", "l": "renat-arr6l"}[MODE]
meta = {"id": f"ronarkim/{slug}", "title": slug, "code_file": "arr6_kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["ronarkim/renat-pdmx-arr6", "ronarkim/renat-pdmx-arr1"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
(out / "dataset-README.md").write_text(DATASET_README)
(out / "dataset-metadata.json").write_text(json.dumps({"title": "renat-pdmx-arr6", "id": "ronarkim/renat-pdmx-arr6", "isPrivate": True,
                                                       "licenses": [{"name": "CC-BY-4.0"}], "description": DATASET_README}, indent=1))
print("built", out, meta["id"], "(not pushed)")
