"""ACCEL-1: Unsloth on/off LoRA smoke + torch.compile on/off, single Kaggle T4 (HARDWARE.md, user instruction 12-17 20:20).
Kernel ronarkim/renat-accel-smoke: private; internet ON for this kernel only (user approval 20:20, pip install + public
model/data download only). Each arm runs in its own Python process (Unsloth patches transformers on import).
  python accel_smoke.py            -> orchestrates everything (Kaggle)
  python accel_smoke.py arm <name> -> one arm (base | unsloth | compile)
  python accel_smoke.py dry        -> CPU dry run of the shared loop with a tiny random model (no downloads)"""
import json
import math
import os
import subprocess
import sys
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"; MODEL_REV = "7ae557604adf67be50417f59c2c2f167def9a775"            # apache-2.0
DATA = "yahma/alpaca-cleaned"; DATA_REV = "12567cabf869d7c92e573c7c783905fc160e9639"; DATA_FILE = "alpaca_data_cleaned.json"  # cc-by-4.0
SEED = 3407; STEPS = 60; BS = 4; SEQ = 512; LR = 2e-4; R = 16; ALPHA = 16
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# version-pinned installs (common = both LLM arms; unsloth arm adds UNS). torch/torchvision stay at the image version
COMMON = ["transformers==5.18.0", "peft==0.22.0", "accelerate==1.16.0", "huggingface_hub>=0.34.0,<2", "safetensors"]
UNS = ["unsloth==2026.12.9", "unsloth_zoo==2026.12.7", "trl==1.19.0", "datasets==4.3.0", "bitsandbytes==0.51.0", "torchao==0.15.0"]
OUT = "/kaggle/working/accel" if os.path.exists("/kaggle") else "/tmp/accel"


def pip(pkgs, extra=()):
    import torch
    cons = os.path.join(OUT, "constraints.txt")
    with open(cons, "w") as f:  # never let a dependency replace the image's torch
        f.write(f"torch=={torch.__version__}\n")
        try:
            import torchvision
            f.write(f"torchvision=={torchvision.__version__}\n")
        except Exception:
            pass
    t = time.time(); r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-c", cons, *extra, *pkgs], capture_output=True, text=True)
    return {"pkgs": pkgs, "extra": list(extra), "rc": r.returncode, "seconds": round(time.time() - t, 1), "stderr_tail": r.stderr[-1500:]}


def batches(tok, n):
    """fixed tokens per step: alpaca prompts concatenated (EOS-separated) and cut into SEQ-token rows, fixed order."""
    from huggingface_hub import hf_hub_download
    rows = json.load(open(hf_hub_download(DATA, DATA_FILE, repo_type="dataset", revision=DATA_REV)))
    ids = []
    for r in rows:
        ids += tok(f"### Instruction:\n{r['instruction']}\n### Input:\n{r['input']}\n### Response:\n{r['output']}", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(ids) >= n * BS * SEQ:
            break
    return [ids[i * BS * SEQ:(i + 1) * BS * SEQ] for i in range(n)]


def train(model, data, dev, log):
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # LoRA weights fp32, base fp16 (standard fp16 mixed precision)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    losses, nan_steps, times = [], 0, []
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    model.train()
    for step, flat in enumerate(data):
        x = torch.tensor(flat, device=dev).view(BS, SEQ)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            loss = model(input_ids=x, labels=x).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t); lv = loss.item(); losses.append(round(lv, 4)); nan_steps += int(not math.isfinite(lv))
        if step % 10 == 0:
            log(f"step {step} loss {lv:.4f} {times[-1]:.3f}s")
    warm = times[5:] or times  # dry run has < 6 steps
    return {"losses": losses, "nan_or_inf_steps": nan_steps, "step_s_all": round(sum(times), 2), "step_s_mean_after5": round(sum(warm) / len(warm), 4),
            "tokens_per_s_after5": round(BS * SEQ / (sum(warm) / len(warm)), 1), "tokens_per_s_all": round(BS * SEQ * len(times) / sum(times), 1),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None,
            "trainable_params": sum(p.numel() for p in params), "final_scale": scaler.get_scale() if dev == "cuda" else None}


def arm(name):
    import torch
    t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; log = lambda m: print(f"[{name}] {m}", flush=True)
    torch.manual_seed(SEED); res = {"arm": name, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}
    if name == "compile":
        return compile_bench(dev, log, res)
    if name == "unsloth":
        import unsloth  # noqa: F401  (must be imported before transformers)
        from unsloth import FastLanguageModel
        res["unsloth"] = unsloth.__version__
        model, tok = FastLanguageModel.from_pretrained(MODEL, revision=MODEL_REV, max_seq_length=SEQ, dtype=torch.float16, load_in_4bit=False)
        model = FastLanguageModel.get_peft_model(model, r=R, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS, bias="none",
                                                 use_gradient_checkpointing="unsloth", random_state=SEED)
    else:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float16).to(dev)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
        torch.manual_seed(SEED)
        model = get_peft_model(model, LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
    import transformers
    res["transformers"] = transformers.__version__; res["load_s"] = round(time.time() - t0, 1)
    data = batches(tok, STEPS); res.update(train(model, data, dev, log)); res["arm_total_s"] = round(time.time() - t0, 1)
    return res


def compile_bench(dev, log, res):
    """small fixed-shape transformer: eager vs torch.compile; compile time (first step) separate from steady step time."""
    import torch
    out = {}
    for mode in ("eager", "compile"):
        torch.manual_seed(SEED)
        layer = torch.nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.0, batch_first=True, norm_first=True)
        m = torch.nn.Sequential(*[layer.__class__(512, 8, 2048, dropout=0.0, batch_first=True, norm_first=True) for _ in range(4)], torch.nn.Linear(512, 512)).to(dev)
        opt = torch.optim.AdamW(m.parameters(), 1e-4); scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
        f = torch.compile(m) if mode == "compile" else m
        x = torch.randn(16, 256, 512, device=dev); times = []; err = None
        try:
            for i in range(60 if dev == "cuda" else 3):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    loss = f(x).float().pow(2).mean()
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if dev == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t)
        except Exception as e:
            err = repr(e)[:800]
        st = times[10:] if len(times) > 10 else times[1:]
        out[mode] = {"first_step_s": round(times[0], 3) if times else None, "steady_step_ms": round(1000 * sum(st) / len(st), 3) if st else None,
                     "steps": len(times), "error": err}
        log(f"{mode} {out[mode]}")
    e, c = out["eager"], out["compile"]
    if e["steady_step_ms"] and c["steady_step_ms"] and c["first_step_s"]:
        gain = (e["steady_step_ms"] - c["steady_step_ms"]) / 1000
        out["compile_overhead_s"] = round(c["first_step_s"] - e["first_step_s"], 3)
        out["break_even_steps"] = round(out["compile_overhead_s"] / gain) if gain > 0 else None
    res["compile"] = out
    return res


def main():
    os.makedirs(OUT, exist_ok=True); T0 = time.time(); rep = {"model": MODEL, "model_rev": MODEL_REV, "data": DATA, "data_rev": DATA_REV,
                                                           "config": {"seed": SEED, "steps": STEPS, "bs": BS, "seq": SEQ, "lr": LR, "r": R, "alpha": ALPHA, "targets": TARGETS, "precision": "fp16 autocast + GradScaler, LoRA fp32"}}
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # single T4
    rep["env"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout
    rep["pip_freeze_before"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()

    def run_arm(n):
        t = time.time(); r = subprocess.run([sys.executable, __file__, "arm", n], capture_output=True, text=True); print(r.stdout[-4000:], r.stderr[-4000:], flush=True)
        try:
            d = json.loads([l for l in r.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
        except Exception:
            d = {"arm": n, "failed": True, "rc": r.returncode, "stderr_tail": r.stderr[-3000:]}
        d["process_s"] = round(time.time() - t, 1); return d

    rep["arms"] = {}
    rep["arms"]["compile"] = run_arm("compile")  # image torch only, before any install
    rep["install_common"] = pip(COMMON); rep["arms"]["base"] = run_arm("base")
    rep["install_unsloth"] = pip(UNS)
    if rep["install_unsloth"]["rc"] != 0:  # resolver refused (e.g. xformers wants another torch): no-deps fallback, recorded
        rep["install_unsloth_fallback"] = pip(UNS + ["cut_cross_entropy", "tyro", "hf_transfer", "msgspec", "einops", "sentencepiece", "typer<0.29", "structlog", "json5", "nest-asyncio", "diffusers"], extra=("--no-deps",))
    rep["arms"]["unsloth"] = run_arm("unsloth")
    b, u = rep["arms"]["base"], rep["arms"]["unsloth"]
    rep["wall_incl_install_s"] = {"base": round(rep["install_common"]["seconds"] + b.get("process_s", 0), 1),
                                  "unsloth": round(rep["install_common"]["seconds"] + rep["install_unsloth"]["seconds"] + rep.get("install_unsloth_fallback", {}).get("seconds", 0) + u.get("process_s", 0), 1)}
    if "tokens_per_s_after5" in b and "tokens_per_s_after5" in u:
        rep["speedup_tokens_per_s"] = round(u["tokens_per_s_after5"] / b["tokens_per_s_after5"], 3)
        rep["vram_ratio"] = round(u["peak_vram_mib"] / b["peak_vram_mib"], 3)
        rep["loss_mean_abs_diff"] = round(sum(abs(x - y) for x, y in zip(b["losses"], u["losses"])) / len(b["losses"]), 4)
    rep["total_s"] = round(time.time() - T0, 1)
    rep["used_hours"] = round(rep["total_s"] / 3600, 3); rep["t4_cards_used"] = 1  # CUDA_VISIBLE_DEVICES=0
    rep["precision"] = "FP16 autocast + GradScaler, LoRA FP32 (LLM arms); FP16 autocast (compile arm)"
    json.dump(rep, open(os.path.join(OUT, "accel1.json"), "w"), indent=1); print(json.dumps({k: v for k, v in rep.items() if k != "pip_freeze_before"}, indent=1)[:6000])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "arm":
        print("RESULT " + json.dumps(arm(sys.argv[2])), flush=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "dry":  # CPU: shared loop + compile bench with a tiny random Qwen2 (no download)
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from peft import LoraConfig, get_peft_model
        STEPS, BS, SEQ = 3, 2, 32; globals().update(STEPS=3, BS=2, SEQ=32)
        m = get_peft_model(Qwen2ForCausalLM(Qwen2Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
                           LoraConfig(r=4, lora_alpha=4, target_modules=TARGETS, task_type="CAUSAL_LM"))
        print(train(m, [list(range(64))] * 3, "cpu", print))
        print(compile_bench("cpu", print, {})["compile"]["eager"])
    else:
        main()
