"""QLoRA SFT on GTX 1660 SUPER (Turing CC 7.5, 6 GB, fp16 only) — RENAT-derived adapter over a pinned open base.

FC-02 T1: data are the student's own oracle-verified plans (genesis rft-select). Loss is on assistant tokens only and
the prompt is rendered exactly as llama-server renders it at inference (chat template, enable_thinking=False).

  python scripts/pc/qlora_train.py --base <hf dir> --revision <sha> --data train.jsonl --out <adapter dir>
  python scripts/pc/qlora_train.py --dry-run --data train.jsonl      (data checks only, no torch)

Writes <out>/adapter_model.safetensors, adapter_config.json, train_log.json (loss per step, VRAM peak, seconds) and
RENAT_LINEAGE.json. The adapter is a research candidate: never promoted automatically.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path


def check_data(path):
    rows = [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]
    if not rows:
        raise SystemExit("no examples")
    for r in rows:
        if [m["role"] for m in r["messages"]] != ["system", "user", "assistant"]:
            raise SystemExit("wrong chat format")
        if not (r.get("provenance") or {}).get("curator"):
            raise SystemExit("row without provenance/curator")
        json.loads(r["messages"][2]["content"])  # assistant turn must be a plan_v2 JSON
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=False)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="var/pc/lora-0001")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--seq", type=int, default=1536)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seqs", type=int, default=0, help="smoke test: stop after this many sequences")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = check_data(a.data)
    print(json.dumps({"examples": len(rows)}), flush=True)
    if a.dry_run:
        return
    if not a.revision:
        raise SystemExit("pin --revision (commit sha) of the base model for lineage")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available(), "CUDA GPU required"
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.base)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    cfg = AutoConfig.from_pretrained(a.base)
    multimodal = "ForConditionalGeneration" in " ".join(getattr(cfg, "architectures", None) or [])
    # Qwen3.5 checkpoints are image-text-to-text; load the real class so language weights keep their names
    # (a text-only class would silently re-initialize mismatched weights). Only language-model linears get LoRA.
    Auto = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = Auto.from_pretrained(a.base, quantization_config=bnb, device_map={"": 0}, dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    target = r".*language_model.*\.[a-z_]*proj[a-z_]*" if multimodal else r".*\.[a-z_]*proj[a-z_]*"
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=target))
    lora_names = sorted({n.split(".lora_")[0].split(".")[-1] for n, p in model.named_parameters() if p.requires_grad})
    print(json.dumps({"multimodal": multimodal, "lora_on": lora_names}), flush=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def encode(r):
        prompt = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["messages"][2]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: a.seq]
        labels = ([-100] * len(p_ids) + a_ids)[: a.seq]
        return ids, labels

    data = [encode(r) for r in rows]
    total = math.ceil(len(data) * a.epochs)
    if a.max_seqs:
        total = min(total, a.max_seqs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(total / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 3) * max(0.1, 1 - s / max(1, steps)))
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    log, order, run = [], [], 0.0
    torch.cuda.reset_peak_memory_stats()
    for i in range(total):
        if not order:
            order = list(range(len(data)))
            random.shuffle(order)
        ids, labels = data[order.pop()]
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x, labels=y).loss / a.accum
        scaler.scale(loss).backward()
        run += loss.item()
        if (i + 1) % a.accum == 0 or i + 1 == total:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            log.append({"step": len(log) + 1, "loss": round(run, 4), "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
            run = 0.0
            if not all(math.isfinite(e["loss"]) for e in log[-1:]):
                raise SystemExit("non-finite loss")
    out = Path(a.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    info = {"examples": len(rows), "lora_on": lora_names, "max_len": max(len(d[0]) for d in data), "sequences": total, "optimizer_steps": len(log), "trainable_params": trainable,
            "vram_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20), "seconds": round(time.time() - t0, 1),
            "device": torch.cuda.get_device_name(0), "cc": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__, "args": vars(a), "log": log}
    (out / "train_log.json").write_text(json.dumps(info, indent=1))
    (out / "RENAT_LINEAGE.json").write_text(json.dumps({"lineage": "renat-derived (LoRA)", "base": a.base, "revision": a.revision,
        "data": a.data, "data_source": "self-verified student samples (FC-02 T1)", "precision": "nf4 base + fp32 LoRA, fp16 autocast",
        "status": "research candidate, not promoted"}, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
