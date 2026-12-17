"""Unsloth OFFLINE install + run smoke (user instruction 12-17 21:10). Kernel ronarkim/renat-unsloth-offline-smoke:
private, internet OFF, one T4. Inputs: private dataset ronarkim/renat-unsloth-wheels (exactly the 27 wheels of
scripts/kaggle/unsloth-offline-lock.txt + that lock file) and the official model qwen-lm/qwen2.5/transformers/0.5b-instruct/1.
Steps: confirm no internet, pip install --no-index --no-deps --require-hashes from the dataset, import unsloth in a fresh
process, 30 LoRA steps (FP16 autocast, LoRA FP32) on fixed synthetic text, log tok/s, peak VRAM, loss, NaN."""
import glob
import json
import os
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

T0 = time.time(); OUT = Path("/kaggle/working/uos"); OUT.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{round(time.time() - T0)}s]", *a, flush=True)


def internet():
    try:
        socket.create_connection(("pypi.org", 443), timeout=5).close(); return True
    except OSError:
        return False


def main():
    import torch
    rep = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "t4_cards_visible": torch.cuda.device_count(), "t4_cards_used": 1,
           "precision": "FP16 autocast + GradScaler, LoRA FP32, base FP16", "internet_reachable": internet()}
    log("ENV", json.dumps(rep))
    tg = sorted(glob.glob("/kaggle/input/**/unsloth-wheels.tar.gz", recursive=True)); wd = OUT / "wheels"
    if tg:
        with tarfile.open(tg[0]) as t:
            t.extractall(wd, filter="data")
    else:
        wd = Path(sorted(glob.glob("/kaggle/input/**/unsloth-offline-lock.txt", recursive=True))[0]).parent
    lock = sorted(wd.rglob("unsloth-offline-lock.txt"))[0]; whl = sorted(wd.rglob("*.whl")); rep["wheels_found"] = len(whl)
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(whl[0].parent), "--no-deps", "--require-hashes", "-r", str(lock)],
                       capture_output=True, text=True)
    rep["install"] = {"rc": r.returncode, "seconds": round(time.time() - t, 1), "stderr_tail": r.stderr[-1500:], "stdout_tail": r.stdout[-800:]}
    log("install", rep["install"]["rc"], rep["install"]["seconds"], "s")
    if r.returncode == 0:
        r2 = subprocess.run([sys.executable, __file__, "run"], capture_output=True, text=True); print(r2.stdout[-3000:], r2.stderr[-3000:], flush=True)
        try:
            rep["run"] = json.loads([l for l in r2.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
        except Exception:
            rep["run"] = {"failed": True, "rc": r2.returncode, "stderr_tail": r2.stderr[-2500:]}
    rep["total_s"] = round(time.time() - T0, 1); rep["used_hours"] = round(rep["total_s"] / 3600, 3)
    json.dump(rep, open(OUT / "uos.json", "w"), indent=1); print(json.dumps(rep, indent=1)[:5000])


def run():
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import transformers
    import peft
    res = {"unsloth": unsloth.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    mdir = Path(sorted(glob.glob("/kaggle/input/**/config.json", recursive=True), key=len)[0]).parent
    model, tok = FastLanguageModel.from_pretrained(str(mdir), max_seq_length=512, dtype=torch.float16, load_in_4bit=False, local_files_only=True)
    model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=2e-4); scaler = torch.amp.GradScaler("cuda"); torch.manual_seed(3407)
    text = " ".join(f"scale=3 ; f0=(sub (mul {i % 7}.1 (tanh x1)) (mul 0.5 x0)) ; f1=(sub u x1) ; out=x{i % 2}" for i in range(400))
    ids = tok(text, return_tensors="pt")["input_ids"][0]; B, S = 4, 512; losses = []; times = []
    torch.cuda.reset_peak_memory_stats(); model.train()
    for step in range(30):
        x = torch.stack([ids[(step * B + j) * 64:(step * B + j) * 64 + S] for j in range(B)]).cuda()
        torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x, labels=x).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.time() - t); losses.append(round(loss.item(), 4))
    w = times[5:]
    res.update({"steps": 30, "losses": losses, "nan_or_inf": sum(1 for v in losses if v != v or abs(v) == float("inf")), "tokens_per_s_after5": round(B * S / (sum(w) / len(w)), 1),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20), "model_dir": str(mdir)})
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    run() if len(sys.argv) > 1 and sys.argv[1] == "run" else main()
