"""Train the RENAT AI 0.1 LoRA adapter (SFT, response-only loss) on the bench
train split. Resumable: state is saved every --save-every optimizer updates and
the run continues from the last saved state.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renat.bench import audit, build_splits, build_train_v02, digest  # noqa: E402
from renat.prompt import PROMPT_VERSION, messages, target_text  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/claude/models/Qwen3-0.6B")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--budget-s", type=float, default=1e9)
    ap.add_argument("--data", default="v0", choices=["v0", "v02"])
    ap.add_argument("--init-adapter", help="continue from a previous RENAT adapter (lineage parent)")
    a = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.run, exist_ok=True)
    state_p = os.path.join(a.run, "state.pt")
    sp = build_splits()
    train = sp["train"] if a.data == "v0" else build_train_v02()
    rng = random.Random(a.seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    n_examples = int(len(train) * a.epochs)
    order = (order * 3)[:n_examples]
    total_updates = n_examples // a.accum

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    resume = os.path.exists(state_p)
    if resume:
        model = PeftModel.from_pretrained(model, os.path.join(a.run, "adapter"), is_trainable=True)
    elif a.init_adapter:
        torch.manual_seed(a.seed)
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        torch.manual_seed(a.seed)
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, total_updates // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: min(1.0, (u + 1) / warm) * max(0.0, 1 - u / total_updates))
    upd = 0
    if resume:
        st = torch.load(state_p, weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        upd = st["update"]
        torch.set_rng_state(st["torch_rng"])
        print(f"resumed at update {upd}/{total_updates}", flush=True)

    manifest_p = os.path.join(a.run, "run_manifest.json")
    if not os.path.exists(manifest_p):
        man = {
            "run_id": os.path.basename(a.run.rstrip("/")),
            "model_parent": "Qwen/Qwen3-0.6B@167b8104f88905a951069f5f95f9776908da5f68",
            "adapter_parent": (a.init_adapter and sha_file(os.path.join(a.init_adapter, "adapter_model.safetensors"))),
            "data": a.data,
            "parent_license": "Apache-2.0",
            "weights_hash": sha_file(os.path.join(a.base, "model.safetensors")),
            "tokenizer_hash": sha_file(os.path.join(a.base, "tokenizer.json")),
            "train_manifest_hash": digest([train[i]["case_id"] for i in order]),
            "split_digest": {k: digest([c["case_id"] for c in v]) for k, v in sp.items()},
            "split_audit": audit(sp),
            "code_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                       cwd=os.path.dirname(__file__)).stdout.strip(),
            "prompt_version": PROMPT_VERSION,
            "seed": a.seed, "optimizer": "AdamW", "lr": a.lr, "schedule": "linear warmup+decay",
            "dtype": "fp32 weights, bf16 autocast", "target_modules": TARGETS, "lora_rank": a.rank,
            "lora_alpha": 2 * a.rank, "lora_dropout": 0.05, "grad_accum": a.accum, "microbatch": 1,
            "examples": n_examples, "updates": total_updates, "loss": "response tokens only",
            "torch": torch.__version__, "threads": os.cpu_count(),
        }
        json.dump(man, open(manifest_p, "w"), indent=1, ensure_ascii=False)

    def encode(case):
        prompt = tok.apply_chat_template(messages(case), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        p_ids = tok(prompt)["input_ids"]
        t_ids = tok(target_text(case) + "<|im_end|>\n")["input_ids"]
        ids = torch.tensor([p_ids + t_ids])
        return ids, torch.tensor(t_ids)

    model.train()
    log = open(os.path.join(a.run, "train_log.jsonl"), "a")
    t0 = time.time()
    while upd < total_updates:
        if time.time() - t0 > a.budget_s:
            print("budget reached", flush=True)
            break
        tu = time.time()
        tot = 0.0
        for k in range(a.accum):
            ids, tgt = encode(train[order[upd * a.accum + k]])
            T = len(tgt)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                # only the logits that predict response tokens are materialized (memory: vocab 152k)
                logits = model(input_ids=ids, logits_to_keep=T + 1).logits[0, :T].float()
            loss = torch.nn.functional.cross_entropy(logits, tgt) / a.accum
            loss.backward()
            tot += float(loss)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sched.step()
        opt.zero_grad()
        upd += 1
        rec = {"update": upd, "loss": tot, "grad_norm": gn, "lr": sched.get_last_lr()[0], "sec": time.time() - tu}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if upd % a.save_every == 0 or upd == total_updates:
            model.save_pretrained(os.path.join(a.run, "adapter"))
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "update": upd,
                        "torch_rng": torch.get_rng_state()}, state_p + ".tmp")
            os.replace(state_p + ".tmp", state_p)
            print(f"saved at update {upd}", flush=True)
    if upd == total_updates:
        ad = os.path.join(a.run, "adapter", "adapter_model.safetensors")
        json.dump({"adapter_hash": sha_file(ad), "updates": upd}, open(os.path.join(a.run, "final.json"), "w"))
        print("done", flush=True)


if __name__ == "__main__":
    main()
