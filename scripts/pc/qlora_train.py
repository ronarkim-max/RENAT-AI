"""QLoRA on GTX 1660 SUPER (Turing, CC 7.5, 6 GB, NO bf16) — renat-derived adapter over a pretrained base.

NOT executed in the development environment (no GPU, no model download). Run on the PC after approval.
  pip install torch --index-url https://download.pytorch.org/whl/cu121 ; pip install transformers peft bitsandbytes accelerate
  python scripts/pc/qlora_train.py --base Qwen/Qwen3.5-4B --revision <commit> --data var/g2/export/train.jsonl --out var/pc/lora-0001
  python scripts/pc/qlora_train.py --dry-run --data ...   (validates data/config/VRAM estimate without torch)
Turing-specific choices: fp16 compute + loss scaling (bf16 unsupported), no FlashAttention-2 (sm80+ only) → attn_implementation="sdpa",
gradient checkpointing, batch 1 + grad accumulation, 4-bit NF4 base, LoRA r=16 on attention projections.
Data must come from datasets.export_training_jsonl (signed human curation + locked-bench leak check).
Checkpoints: save every N steps; RENAT requires save→resume equivalence and a held-out eval before any release candidate.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def check_data(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    if not rows:
        raise SystemExit("no curated examples")
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        if roles != ["system", "user", "assistant"] or "provenance" not in r or not r["provenance"].get("curator"):
            raise SystemExit("row without curated provenance / wrong chat format")
        json.loads(r["messages"][2]["content"])  # assistant turn must be a plan_v2 JSON
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B"); ap.add_argument("--revision", default=None)
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="var/pc/lora-0001")
    ap.add_argument("--steps", type=int, default=300); ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    n = check_data(a.data)
    from genesis import compute
    est = compute.qlora_vram_estimate(4.7 if "4B" in a.base else 2.3 if "2B" in a.base else 9.7, seq=a.seq, rank=a.rank)
    print(json.dumps({"examples": n, "vram_estimate": est, "fits_6gb": est["est_vram_gb"] < 5.5}))
    if a.dry_run:
        return
    if not a.revision:
        raise SystemExit("pin --revision (commit sha) of the base model for lineage")
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForLanguageModeling,
                              Trainer, TrainingArguments)
    assert torch.cuda.is_available(), "CUDA GPU required"
    cc = torch.cuda.get_device_capability()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.base, revision=a.revision, quantization_config=bnb, device_map="auto",
                                                 torch_dtype=torch.float16, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    ds = load_dataset("json", data_files=a.data)["train"].map(
        lambda r: tok(tok.apply_chat_template(r["messages"], tokenize=False), truncation=True, max_length=a.seq), remove_columns=["messages", "provenance"])
    args = TrainingArguments(a.out, per_device_train_batch_size=1, gradient_accumulation_steps=8, max_steps=a.steps, learning_rate=1e-4,
                             fp16=True, bf16=False, logging_steps=10, save_steps=100, seed=0, report_to=[], optim="paged_adamw_8bit")
    Trainer(model=model, args=args, train_dataset=ds, data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
    model.save_pretrained(a.out)
    Path(a.out, "RENAT_LINEAGE.json").write_text(json.dumps({"lineage": "renat-derived", "base": a.base, "revision": a.revision,
        "data": a.data, "compute_capability": cc, "precision": "nf4 base + fp16 LoRA", "status": "candidate, not evaluated"}, indent=1))


if __name__ == "__main__":
    main()
