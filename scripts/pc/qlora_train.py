"""QLoRA SFT on GTX 1660 SUPER (Turing CC 7.5, 6 GB, fp16 only) — RENAT-derived adapter over a pinned open base.

FC-02 T1: data are the student's own oracle-verified plans (genesis rft-select). Loss is on assistant tokens only and
the prompt is rendered exactly as llama-server renders it at inference (chat template, enable_thinking=False).

  python scripts/pc/qlora_train.py --base <hf dir> --revision <sha> --data train.jsonl --out <adapter dir>
  python scripts/pc/qlora_train.py --dry-run --data train.jsonl      (data checks only, no torch)

Writes <out>/adapter_model.safetensors, adapter_config.json, train_log.json (loss per step, VRAM peak, seconds) and
RENAT_LINEAGE.json. The adapter is a research candidate: never promoted automatically.
"""
import os

# No code downloaded at run time: transformers would otherwise fetch hub "kernels" (e.g. fla, needs triton, absent on
# Windows) and execute them. Local files only; slow-but-exact torch fallbacks are used for linear attention.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"
# 6 GB card: a fragmented caching allocator ran out with 5.3 GB reserved-but-unallocated on Gemma-4 (step 2)
# (no PYTORCH_CUDA_ALLOC_CONF: on this Windows driver both expandable_segments and max_split_size_mb broke weight loading with "Failed to create GPU mapping")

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
        roles = [m["role"] for m in r["messages"]]
        if "rejected" in r:  # preference row: prompt (system,user) + chosen/rejected assistant turns
            if roles != ["system", "user"]:
                raise SystemExit("wrong preference format")
            json.loads(r["chosen"])
            json.loads(r["rejected"])
        else:
            if roles == ["system", "user", "assistant"]:
                if str((r.get("provenance") or {}).get("representation", "")).startswith("cps"):
                    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
                    from genesis import compact  # skill row in the compact plan surface: must lower to plan_v2
                    compact.from_compact(r["messages"][2]["content"])
                else:
                    json.loads(r["messages"][2]["content"])  # skill row: assistant turn must be a plan_v2 / law JSON
            elif roles == ["user", "assistant"]:
                if "replay" not in (r.get("provenance") or {}).get("source", ""):
                    raise SystemExit("system-less rows are only allowed for replay")
            elif (len(roles) >= 5 and roles[:2] == ["system", "user"] and roles[-1] == "assistant"
                  and all(x == ("assistant" if k % 2 == 0 else "user") for k, x in enumerate(roles[2:]))):
                # execution trajectory: system, task, then assistant action / observation pairs, ending on an action
                for m in r["messages"][2:]:
                    if m["role"] == "assistant" and m.get("loss", True):
                        json.loads(m["content"])  # every trained action must be a law/plan JSON
            else:
                raise SystemExit("wrong chat format")
        if not (r.get("provenance") or {}).get("curator"):
            raise SystemExit("row without provenance/curator")
    return rows


def _cap_fla_stages(stages: int = 1):
    import importlib
    import pkgutil
    import fla.ops
    n = 0
    for m in pkgutil.walk_packages(fla.ops.__path__, "fla.ops."):
        try:
            mod = importlib.import_module(m.name)
        except Exception:  # noqa: BLE001
            continue
        for obj in vars(mod).values():
            for c in getattr(obj, "configs", None) or []:
                if hasattr(c, "num_stages") and c.num_stages > stages:
                    c.num_stages = stages
                    n += 1
    print(json.dumps({"fla_configs_capped": n}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=False)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="var/pc/lora-0001")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=128, help="assistant positions per lm_head chunk")
    ap.add_argument("--cpu-modules", default="",
                    help="comma list of child module names kept on CPU (e.g. Gemma-4 E4B: embed_tokens_per_layer,vision_tower,"
                         "audio_tower,embed_vision,embed_audio — the 2.8B-parameter per-layer embedding table does not fit 6 GB)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compute", choices=["fp16", "fp32"], default="fp16",
                    help="Turing has no bf16; Qwen3.5 was trained in bf16, so fp16 activations may overflow -> fp32 fallback")
    ap.add_argument("--linear-attn", choices=["torch", "fla"], default="torch",
                    help="Gated DeltaNet kernels: exact torch fallback, or flash-linear-attention (triton) with num_stages capped "
                         "because Turing has 64 KB shared memory (fla bwd kernel asked for 72 KB)")
    ap.add_argument("--orpo-lambda", type=float, default=0.2, help="ORPO odds-ratio weight for preference rows")
    ap.add_argument("--init-adapter", default=None, help="continue training this LoRA adapter (same r/targets)")
    ap.add_argument("--cpu-test", action="store_true", help="code-path test on CPU, no quantization (tiny random model)")
    ap.add_argument("--max-seqs", type=int, default=0, help="smoke test: stop after this many sequences")
    ap.add_argument("--save-every", type=int, default=10, help="checkpoint every N optimizer steps to <out>/ckpt (0 = off)")
    ap.add_argument("--die-after-step", type=int, default=0, help=argparse.SUPPRESS)  # resume test only
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = check_data(a.data)
    print(json.dumps({"examples": len(rows)}), flush=True)
    if a.dry_run:
        return
    if not a.revision:
        raise SystemExit("pin --revision (commit sha) of the base model for lineage")
    if a.linear_attn == "torch":
        sys.modules["fla"] = None  # import fails -> transformers uses its exact torch implementation
    else:
        _cap_fla_stages()
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    dev = "cpu" if a.cpu_test else "cuda"
    assert a.cpu_test or torch.cuda.is_available(), "CUDA GPU required"
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.base)
    if a.cpu_test:
        a.compute = "fp32"
    cdt = torch.float16 if a.compute == "fp16" else torch.float32
    cfg = AutoConfig.from_pretrained(a.base)
    multimodal = "ForConditionalGeneration" in " ".join(getattr(cfg, "architectures", None) or [])
    # Qwen3.5 checkpoints are image-text-to-text; load the real class so language weights keep their names
    # (a text-only class would silently re-initialize mismatched weights). Only language-model linears get LoRA.
    Auto = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    if a.cpu_test:
        model = Auto.from_pretrained(a.base, dtype=cdt)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        cpu_mods = [x for x in a.cpu_modules.split(",") if x]
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=cdt,
                                 bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=bool(cpu_mods))
        device_map = {"": 0}
        if cpu_mods:  # explicit placement: named children of the containers; the listed ones on CPU, the rest on GPU 0
            from accelerate import init_empty_weights
            with init_empty_weights():
                skel = Auto.from_config(cfg)
            device_map = {}

            def place(mod, prefix):
                for n_, ch in mod.named_children():
                    full = f"{prefix}.{n_}" if prefix else n_
                    if n_ in cpu_mods:
                        device_map[full] = "cpu"
                    elif any(c in dict(ch.named_modules()) or any(k.split(".")[-1] == c for k in dict(ch.named_modules())) for c in cpu_mods):
                        place(ch, full)
                    else:
                        device_map[full] = 0
            place(skel, "")
            del skel
            print(json.dumps({"device_map_cpu": [k for k, v in device_map.items() if v == "cpu"]}), flush=True)
        model = Auto.from_pretrained(a.base, quantization_config=bnb, device_map=device_map, dtype=cdt)
        # CPU-resident embedding tables COMPUTE on CPU: accelerate's offload hook would otherwise copy the whole table to
        # the GPU at every forward (measured: a 5.25 GiB allocation for Gemma-4's per-layer embedding). Remove the hook,
        # load the real weight from the checkpoint into CPU memory, move only the looked-up rows to the GPU.
        from accelerate.hooks import remove_hook_from_module
        from safetensors import safe_open
        shards = sorted(Path(a.base).glob("*.safetensors"))
        for n_, m_ in model.named_modules():
            if n_.split(".")[-1] in cpu_mods and "embed_tokens" in n_:
                hook = getattr(m_, "_hf_hook", None)
                wmap = getattr(hook, "weights_map", None)
                w_cpu = None
                try:  # reuse accelerate's CPU copy (no second 5.6 GB load)
                    w_cpu = wmap["weight"] if wmap is not None else None
                except Exception:  # noqa: BLE001
                    w_cpu = None
                remove_hook_from_module(m_, recurse=True)
                if w_cpu is not None and getattr(w_cpu, "device", None) is not None and str(w_cpu.device) == "cpu":
                    m_.weight = torch.nn.Parameter(w_cpu if w_cpu.dtype == cdt else w_cpu.to(cdt), requires_grad=False)
                    shards_ = []
                elif m_.weight.device.type == "cpu":
                    shards_ = []
                else:
                    shards_ = shards
                key = n_ + ".weight"
                for sh in shards_:
                    with safe_open(str(sh), framework="pt") as fh:
                        names = set(fh.keys())
                        cand = key if key in names else next((k for k in names if k.endswith(n_.split("model.", 1)[-1] + ".weight")), None)
                        if cand:
                            m_.weight = torch.nn.Parameter(fh.get_tensor(cand).to(cdt), requires_grad=False)
                            break
                m_.register_forward_pre_hook(lambda mod, args: tuple(x.to("cpu") if hasattr(x, "to") else x for x in args))
                m_.register_forward_hook(lambda mod, inp, out: out.to("cuda") if hasattr(out, "to") else out)
                print(json.dumps({"cpu_compute": n_, "weight": list(m_.weight.shape), "device": str(m_.weight.device)}), flush=True)
        # NOT prepare_model_for_kbit_training: it up-casts every non-quantized tensor to fp32, i.e. the tied
        # 248k x 2560 embedding (1.3 GB fp16 -> 2.5 GB) — measured 7.3 GB peak on a 6 GB card (WDDM spill, 86 s/seq).
        for p in model.parameters():
            p.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if multimodal and getattr(getattr(model, "model", None), "visual", None) is not None:
        model.model.visual = torch.nn.Identity()  # text-only training: drop the vision tower from memory
        torch.cuda.empty_cache() if not a.cpu_test else None
    for tower in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):  # Gemma-4: text-only training
        if multimodal and getattr(getattr(model, "model", None), tower, None) is not None:
            setattr(model.model, tower, torch.nn.Identity())
    target = r".*language_model.*\.[a-z_]*proj[a-z_]*" if multimodal else r".*\.[a-z_]*proj[a-z_]*"
    if "gemma" in str(getattr(cfg, "model_type", "")).lower():  # Gemma-4: only the decoder linears (not *_projection_norm)
        target = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    if a.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=target))
    lora_names = sorted({n.split(".lora_")[0].split(".")[-1] for n, p in model.named_parameters() if p.requires_grad})
    print(json.dumps({"multimodal": multimodal, "lora_on": lora_names}), flush=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    qwen_style = "<|im_end|>" in tok.get_vocab()

    def enc1(msgs, answer):
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if qwen_style:
            a_ids = tok(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        else:  # any other chat template (e.g. Gemma-4 <turn|>): the assistant turn exactly as the template closes it
            full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False, enable_thinking=False)
            assert full.startswith(prompt[: len(prompt) - 20]), "chat template does not extend the prompt"
            tail = full[len(prompt):] if full.startswith(prompt) else answer
            a_ids = tok(tail, add_special_tokens=False)["input_ids"]
        return p_ids + a_ids, len(a_ids)

    def encode(r):
        """One example per loss-bearing assistant turn. Multi-turn rows (execution trajectories): each assistant turn is
        encoded with the history exactly as the server renders it at that turn; turns marked "loss": false (e.g. the
        model's own failed first attempt) and every observation/system/user token carry no loss."""
        if "rejected" in r:
            return [("pair", enc1(r["messages"][:2], r["chosen"]), enc1(r["messages"][:2], r["rejected"]))]
        ms = r["messages"]
        out = []
        for i, m in enumerate(ms):
            if m["role"] == "assistant" and m.get("loss", i == len(ms) - 1):
                hist = [{"role": x["role"], "content": x["content"]} for x in ms[:i]]
                out.append(("sft", enc1(hist, m["content"]), None))
        return out

    enc_all = [e for r in rows for e in encode(r)]
    data = [d for d in enc_all if len(d[1][0]) <= a.seq and (d[2] is None or len(d[2][0]) <= a.seq)]
    pref_log = []

    def seq_nll(ids, n_a):
        x = torch.tensor([ids], device=dev)
        y = torch.tensor(ids[-n_a:], device=dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=a.compute == "fp16"):
            out = model(input_ids=x, logits_to_keep=1, output_hidden_states=True)
        # loss only on assistant positions, lm_head applied in checkpointed chunks: the 248k-vocab logits are never
        # held for the whole answer (that alone was ~1 GB at fp32 with its gradient).
        h = out.hidden_states[-1][0, -(n_a + 1):-1]
        tot = 0.0
        for c0 in range(0, n_a, a.chunk):
            tot = tot + torch.utils.checkpoint.checkpoint(_chunk_ce, head, h[c0:c0 + a.chunk], y[c0:c0 + a.chunk], use_reentrant=False)
        return tot / n_a
    head = model.get_output_embeddings()
    tcfg = getattr(cfg, "text_config", cfg)
    softcap = getattr(tcfg, "final_logit_softcapping", None)  # Gemma: logits = cap * tanh(logits / cap) at inference too

    def _chunk_ce(head_, hc, yc):
        with torch.autocast(dev, dtype=torch.float16, enabled=a.compute == "fp16"):
            lg = head_(hc)
        lg = lg.float()
        if softcap:
            lg = softcap * torch.tanh(lg / softcap)
        return torch.nn.functional.cross_entropy(lg, yc, reduction="sum")
    print(json.dumps({"encoded": len(enc_all), "kept": len(data), "max_len": max(len(d[1][0]) for d in enc_all), "pairs": sum(d[0] == "pair" for d in enc_all),
                      "mean_assistant_tokens": round(sum(d[1][1] for d in enc_all) / len(enc_all), 1)}), flush=True)
    total = math.ceil(len(data) * a.epochs)
    if a.max_seqs:
        total = min(total, a.max_seqs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(total / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 3) * max(0.1, 1 - s / max(1, steps)))
    scaler = torch.amp.GradScaler(dev, enabled=a.compute == "fp16")
    model.train()
    log, order, run = [], [], 0.0
    if not a.cpu_test:
        torch.cuda.reset_peak_memory_stats()
        print(json.dumps({"vram_after_load_mib": round(torch.cuda.memory_allocated() / 2**20)}), flush=True)
    ck = Path(a.out) / "ckpt"
    i0 = 0
    if a.save_every and (ck / "state.pt").exists():
        # Resume (F-023: a host app restart killed a 4.6 h run at step 61/70 with nothing saved).
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        for p_ in model.parameters():
            if p_.requires_grad:
                p_.data = p_.data.float()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 3) * max(0.1, 1 - s / max(1, steps)))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        random.setstate(st["py_random"])
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
        order, log, i0 = st["order"], st["log"], st["i"]
        t0 -= st["elapsed"]
        print(json.dumps({"resumed_from_step": len(log), "sequence": i0}), flush=True)
    for i in range(i0, total):
        if not order:
            order = list(range(len(data)))
            random.shuffle(order)
        kind, ch, rj = data[order.pop()]
        nll_w = seq_nll(*ch)  # mean NLL over assistant tokens
        if kind == "pair":
            # ORPO (Hong et al. 2024): SFT on the chosen plan + odds-ratio term preferring it over the rejected plan
            nll_l = seq_nll(*rj)
            lp_w, lp_l = -nll_w, -nll_l
            log_odds = (lp_w - torch.log1p(-torch.exp(lp_w).clamp(max=1 - 1e-6))) - (lp_l - torch.log1p(-torch.exp(lp_l).clamp(max=1 - 1e-6)))
            loss = (nll_w - a.orpo_lambda * torch.nn.functional.logsigmoid(log_odds)) / a.accum
            pref_log.append(float(log_odds.detach()))
        else:
            loss = nll_w / a.accum
        scaler.scale(loss).backward()
        run += loss.item()
        del loss
        if not a.cpu_test:
            torch.cuda.empty_cache()  # long variable-length sequences fragment the 6 GB card
        if (i + 1) % a.accum == 0 or i + 1 == total:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            log.append({"step": len(log) + 1, "loss": round(run, 4), "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1),
                        "log_odds_mean": round(sum(pref_log) / len(pref_log), 4) if pref_log else None})
            pref_log.clear()
            print(json.dumps(log[-1]), flush=True)
            run = 0.0
            if not all(math.isfinite(e["loss"]) for e in log[-1:]):
                raise SystemExit("non-finite loss")
            if a.save_every and len(log) % a.save_every == 0 and i + 1 < total:
                ck.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ck)
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                            "py_random": random.getstate(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": None if a.cpu_test else torch.cuda.get_rng_state(), "order": list(order), "log": log, "i": i + 1,
                            "elapsed": time.time() - t0}, ck / "state.tmp")
                os.replace(ck / "state.tmp", ck / "state.pt")
            if a.die_after_step and len(log) == a.die_after_step:
                raise SystemExit("test: simulated crash")
    out = Path(a.out)
    model.save_pretrained(out)
    if ck.exists():  # finished: a later run into the same directory must start fresh, not resume
        import shutil
        shutil.rmtree(ck)
    tok.save_pretrained(out)
    info = {"examples": len(rows), "kept": len(data), "lora_on": lora_names, "max_len": max(len(d[1][0]) for d in data), "pairs": sum(d[0] == "pair" for d in data), "sequences": total, "optimizer_steps": len(log), "trainable_params": trainable,
            "vram_peak_mib": None if a.cpu_test else round(torch.cuda.max_memory_allocated() / 2**20), "seconds": round(time.time() - t0, 1),
            "device": "cpu" if a.cpu_test else torch.cuda.get_device_name(0), "cc": None if a.cpu_test else list(torch.cuda.get_device_capability()),
            "torch": torch.__version__, "args": vars(a), "log": log}
    (out / "train_log.json").write_text(json.dumps(info, indent=1))
    (out / "RENAT_LINEAGE.json").write_text(json.dumps({"lineage": "renat-derived (LoRA)", "base": a.base, "revision": a.revision,
        "data": a.data, "parent_adapter": a.init_adapter, "data_source": "see provenance in data rows", "precision": f"nf4 base + fp32 LoRA, {a.compute} compute",
        "status": "research candidate, not promoted"}, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
