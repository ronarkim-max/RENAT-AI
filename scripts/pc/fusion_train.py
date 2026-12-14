"""Latent fusion (WM-F1): the frozen RENAT graph world model's per-node latent states enter the language model as soft
tokens, one per node, through a small trained projector; LoRA on the decoder learns to use them. Same data/test as
WM-3b (Act text + intent -> ops), so the only difference is the latent channel (graph-token LLMs: LLaGA, GraphGPT,
VNPool; here the graph encoder is a causal world model of Table, not a text-graph encoder).

  python scripts/pc/fusion_train.py train --base <hf> --revision <sha> --data sft.jsonl --states states.npz --out <dir>
  python scripts/pc/fusion_train.py eval  --base <hf> --revision <sha> --adapter <dir> --states states.npz
                                          --task-root var/wm3-test-act --out-dir <dir>
Placeholder: the soft tokens replace the embeddings of a run of a reserved token placed after the Act text, so the
per-layer embedding path sees ordinary token ids. Local only: no network, no other subcommands.
"""
import os

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import json
import random
import sys
import time
from pathlib import Path

GRAPH_MARK = "\nWorld-model view (one latent token per node, in sorted node-id order):\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--data")
    ap.add_argument("--states", required=True)
    ap.add_argument("--out")
    ap.add_argument("--adapter")
    ap.add_argument("--task-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1536)
    ap.add_argument("--cpu-modules", default="embed_tokens_per_layer,vision_tower,audio_tower,embed_vision,embed_audio")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latent", choices=["real", "shuffle", "zero", "none"], default="real",
                    help="real: this work's world-model states; shuffle: another work's states (fixed derangement); zero: zeros through "
                         "the same projector (same parameters and compute); none: no latent tokens at all (text-only, same LoRA/steps)")
    ap.add_argument("--allow-drop", type=float, default=0.02, help="max fraction of requested rows that may be dropped (else abort)")
    ap.add_argument("--grad-check", action="store_true", help="print gradient norms of the projector and the LoRA at the first step")
    a = ap.parse_args()

    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from accelerate.hooks import remove_hook_from_module
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    random.seed(a.seed); torch.manual_seed(a.seed)
    t0 = time.time()
    st = np.load(a.states)
    # revision pin: the local snapshot carries REVISION.json (commit + sha256 verified against the hub's LFS hash); refuse a mismatch
    rv = Path(a.base, "REVISION.json")
    if not rv.exists():
        sys.exit(json.dumps({"error": "base has no REVISION.json (unpinned snapshot)"}))
    rj = json.loads(rv.read_text())
    if rj.get("commit") != a.revision:
        sys.exit(json.dumps({"error": "revision mismatch", "pinned": rj.get("commit"), "asked": a.revision}))
    for fn, size in rj.get("sizes", {}).items():
        if Path(a.base, fn).stat().st_size != size:
            sys.exit(json.dumps({"error": "size mismatch", "file": fn}))
    tok = AutoTokenizer.from_pretrained(a.base)
    cfg = AutoConfig.from_pretrained(a.base)
    cdt = torch.float16
    cpu_mods = [x for x in a.cpu_modules.split(",") if x]
    with init_empty_weights():
        skel = AutoModelForImageTextToText.from_config(cfg)
    dm = {}

    def place(mod, prefix):
        for n_, ch in mod.named_children():
            full = f"{prefix}.{n_}" if prefix else n_
            if n_ in cpu_mods:
                dm[full] = "cpu"
            elif any(k.split(".")[-1] in cpu_mods for k in dict(ch.named_modules())):
                place(ch, full)
            else:
                dm[full] = 0
    place(skel, "")
    del skel
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=cdt, bnb_4bit_use_double_quant=True,
                             llm_int8_enable_fp32_cpu_offload=True)
    model = AutoModelForImageTextToText.from_pretrained(a.base, quantization_config=bnb, device_map=dm, dtype=cdt)
    for n_, m_ in model.named_modules():  # CPU-compute embedding tables (see qlora_train.py)
        if n_.split(".")[-1] in cpu_mods and "embed_tokens" in n_:
            hook = getattr(m_, "_hf_hook", None)
            w = None
            try:
                w = hook.weights_map["weight"] if hook is not None else None
            except Exception:  # noqa: BLE001
                w = None
            remove_hook_from_module(m_, recurse=True)
            if w is not None:
                m_.weight = torch.nn.Parameter(w.to(cdt), requires_grad=False)
            m_.register_forward_pre_hook(lambda mod, args: tuple(x.to("cpu") if hasattr(x, "to") else x for x in args))
            m_.register_forward_hook(lambda mod, inp, out: out.to("cuda"))
    for tower in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(model.model, tower, None) is not None:
            setattr(model.model, tower, torch.nn.Identity())
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    hdim = cfg.text_config.hidden_size
    gdim = int(next(v for k, v in st.items() if k.endswith("_h")).shape[1])
    proj = torch.nn.Sequential(torch.nn.Linear(gdim, hdim), torch.nn.GELU(), torch.nn.Linear(hdim, hdim)).cuda().float()
    target = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    if a.cmd == "train":
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=target))
    else:
        # Rebuild the same LoRA wrapper as in training and load its weights directly: PeftModel.from_pretrained re-dispatches the
        # model with accelerate and fails on our hand-placed CPU embedding tables ("need an offload_dir", F-038).
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        acfg = json.loads((Path(a.adapter) / "adapter_config.json").read_text())
        model = get_peft_model(model, LoraConfig(r=acfg["r"], lora_alpha=acfg["lora_alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=target))
        res = set_peft_model_state_dict(model, load_file(str(Path(a.adapter) / "adapter_model.safetensors")))
        if getattr(res, "unexpected_keys", None):
            sys.exit(json.dumps({"error": "adapter keys did not match", "unexpected": list(res.unexpected_keys)[:5]}))
        proj.load_state_dict(torch.load(Path(a.adapter) / "projector.pt", map_location="cuda"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    emb = model.get_input_embeddings()
    ph_id = tok.convert_tokens_to_ids(tok.pad_token) if tok.pad_token else 0
    inject = {"pos": None, "vec": None}

    def emb_hook(mod, inp, out):  # put the projected world-model latents where the placeholder run sits
        if inject["pos"] is not None:
            out = out.clone()
            v = inject["vec"].to(out.dtype)
            out[0, inject["pos"]:inject["pos"] + v.shape[0]] = v  # replaces the (already scaled) placeholder embeddings
        return out
    emb.register_forward_hook(emb_hook)
    softcap = getattr(cfg.text_config, "final_logit_softcapping", None)
    head = model.get_output_embeddings()

    seeds_all = sorted(int(k[1:-2]) for k in st.files if k.endswith("_h"))
    derange = {s_: seeds_all[(i + len(seeds_all) // 2) % len(seeds_all)] for i, s_ in enumerate(seeds_all)}  # fixed, no fixed points

    def latent_of(seed):
        if a.latent == "shuffle":
            return torch.tensor(st[f"w{derange[seed]}_h"], device="cuda")
        h_ = torch.tensor(st[f"w{seed}_h"], device="cuda")
        return torch.zeros_like(h_) if a.latent == "zero" else h_

    def build(seed, system, user, answer=None):
        h = latent_of(seed)
        if a.latent == "none":
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = []
            if answer is not None:
                full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False, enable_thinking=False)
                a_ids = tok(full[len(prompt):] if full.startswith(prompt) else answer, add_special_tokens=False)["input_ids"]
            return ids, a_ids, None, None
        sys_txt = system + GRAPH_MARK
        msgs = [{"role": "system", "content": sys_txt + "@" * 1}, {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = prompt.split(sys_txt + "@", 1)
        ids_pre = tok(pre + sys_txt, add_special_tokens=False)["input_ids"]
        ids_post = tok(post, add_special_tokens=False)["input_ids"]
        ids = ids_pre + [ph_id] * h.shape[0] + ids_post
        a_ids = []
        if answer is not None:
            full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False, enable_thinking=False)
            a_ids = tok(full[len(prompt):] if full.startswith(prompt) else answer, add_special_tokens=False)["input_ids"]
        return ids, a_ids, len(ids_pre), h

    if a.cmd == "train":
        rows = [json.loads(x) for x in Path(a.data).read_text("utf-8").splitlines() if x.strip()]
        n_all = len(rows)
        rows = [r for r in rows if f"w{r['provenance']['seed']}_h" in st.files]
        n_state = len(rows)
        random.shuffle(rows)  # same order in every --latent arm (seeded, filtered identically)
        if a.max_seqs:
            rows = rows[: a.max_seqs]
        # length check uses the real-latent layout (the longest of all arms), so every arm trains on the same rows
        keep, too_long = [], 0
        for r in rows:
            ms = r["messages"]
            h_ = st[f"w{r['provenance']['seed']}_h"]
            sys_txt = ms[0]["content"] + GRAPH_MARK
            n_tok = len(tok(sys_txt + ms[1]["content"] + ms[2]["content"], add_special_tokens=False)["input_ids"]) + h_.shape[0] + 32
            if n_tok > a.seq:
                too_long += 1
            else:
                keep.append(r)
        acct = {"rows_file": n_all, "with_states": n_state, "requested": len(rows), "too_long": too_long, "kept": len(keep),
                "row_ids_sha": __import__("hashlib").sha256("|".join(f"{r['provenance']['seed']}:{r['provenance']['intent']}" for r in keep).encode()).hexdigest()[:16]}
        print(json.dumps({"data": acct}), flush=True)
        if len(rows) and (len(rows) - len(keep)) / len(rows) > a.allow_drop:
            sys.exit(json.dumps({"error": "too many rows dropped", **acct}))
        rows = keep
        params = [p for p in model.parameters() if p.requires_grad] + list(proj.parameters())
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        steps = max(1, len(rows) // a.accum)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 3) * max(0.1, 1 - s / steps))
        log, run, n_tokens = [], 0.0, 0
        model.train()  # gradient checkpointing is active only in train mode (without it run R hit 12.4 GiB at step 2, F-036)
        proj.train()
        torch.cuda.reset_peak_memory_stats()

        def _chunk_ce(hc, yc):  # lm_head + softcap in checkpointed chunks, as qlora_train.py (never the whole answer's logits)
            with torch.autocast("cuda", dtype=torch.float16):
                lg_ = head(hc)
            lg_ = lg_.float()
            if softcap:
                lg_ = softcap * torch.tanh(lg_ / softcap)
            return torch.nn.functional.cross_entropy(lg_, yc, reduction="sum")
        for i, r in enumerate(rows):
            ms = r["messages"]
            ids, a_ids, pos, h = build(r["provenance"]["seed"], ms[0]["content"], ms[1]["content"], ms[2]["content"])
            n_tokens += len(ids) + len(a_ids)
            inject["pos"], inject["vec"] = (pos, proj(h)) if h is not None else (None, None)
            x = torch.tensor([ids + a_ids], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=x, logits_to_keep=1, output_hidden_states=True)
            hs = out.hidden_states[-1][0, -(len(a_ids) + 1):-1]
            yv = torch.tensor(a_ids, device="cuda")
            tot = 0.0
            for c0 in range(0, len(a_ids), 128):
                tot = tot + torch.utils.checkpoint.checkpoint(_chunk_ce, hs[c0:c0 + 128], yv[c0:c0 + 128], use_reentrant=False)
            loss = tot / len(a_ids) / a.accum
            lg = None
            loss.backward()
            if a.grad_check and i == 0:
                gp = sum(float(p.grad.norm()) ** 2 for p in proj.parameters() if p.grad is not None) ** 0.5
                gl = sum(float(p.grad.norm()) ** 2 for p in model.parameters() if p.requires_grad and p.grad is not None) ** 0.5
                print(json.dumps({"grad_check": {"projector": gp, "lora": gl, "latent": a.latent}}), flush=True)
                if a.latent in ("real", "shuffle") and gp == 0.0:
                    sys.exit(json.dumps({"error": "no gradient reaches the projector"}))
            run += loss.item()
            del out, lg, loss
            torch.cuda.empty_cache()
            if (i + 1) % a.accum == 0 or i + 1 == len(rows):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                log.append({"step": len(log) + 1, "loss": round(run, 4), "s": round(time.time() - t0, 1),
                            "vram_peak_mib": torch.cuda.max_memory_allocated() // 2**20})
                print(json.dumps(log[-1]), flush=True)
                run = 0.0
        inject["pos"] = None
        Path(a.out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(a.out)
        torch.save(proj.state_dict(), Path(a.out) / "projector.pt")
        Path(a.out, "train_log.json").write_text(json.dumps({"log": log, "rows": len(rows), "vram_peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                                                             "seconds": round(time.time() - t0, 1), "tokens": n_tokens, "data": acct,
                                                             "trainable_params": sum(p.numel() for p in params), "args": vars(a)}))
        Path(a.out, "RENAT_LINEAGE.json").write_text(json.dumps({"base": a.base, "revision": a.revision, "kind": "latent-fusion LoRA + projector",
                                                                  "data": a.data, "states": a.states, "candidate_only": True}))
        print(json.dumps({"done": True, "vram_peak_mib": torch.cuda.max_memory_allocated() // 2**20}))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from genesis import obs_edit
        model.eval()
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        for td in sorted(Path(a.task_root).glob("w*")):
            seed = int(td.name[1:])
            dig = (td / "digest.txt").read_text()
            rows = []
            for line in (td / "tasks.jsonl").read_text().splitlines():
                t = json.loads(line)
                ids, _, pos, h = build(seed, obs_edit.SYSTEM + dig, t["instruction"])
                with torch.no_grad():
                    inject["pos"], inject["vec"] = (pos, proj(h)) if h is not None else (None, None)
                    x = torch.tensor([ids], device="cuda")
                    gen = []
                    past = None
                    cur = x
                    for _ in range(160):  # greedy decode (the soft tokens only at prefill)
                        with torch.autocast("cuda", dtype=torch.float16):
                            o = model(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1)
                        inject["pos"] = None
                        past = o.past_key_values
                        lg = o.logits[0, -1].float()  # already soft-capped inside the model's forward (do not cap twice)
                        nxt = int(lg.argmax())
                        if nxt in (tok.eos_token_id,) or tok.decode([nxt]) in ("<turn|>", "<end_of_turn>"):
                            break
                        gen.append(nxt)
                        cur = torch.tensor([[nxt]], device="cuda")
                txt = tok.decode(gen, skip_special_tokens=True)
                try:
                    s0, s1 = txt.find("{"), txt.rfind("}")
                    ops = json.loads(txt[s0:s1 + 1]).get("ops", [])
                    err = None
                except Exception as e:  # noqa: BLE001
                    ops, err = [], str(e)[:120]
                rows.append({"id": t["id"], "ops": ops, "error": err, "raw": txt[:400]})
            Path(a.out_dir, f"{td.name}.json").write_text(json.dumps({"rows": rows}))
            print(td.name, flush=True)


if __name__ == "__main__":
    main()
